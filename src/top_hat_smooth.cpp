/// @file top_hat_smooth.cpp
/// @brief Top-hat (disc) smoother for HEALPix RING-ordered maps.
///
/// The module convolves a HEALPix map with a disc kernel whose angular
/// radius is either fixed or supplied per pixel in a companion map. Only
/// output pixels whose declination lies inside [dec_min_rad, dec_max_rad]
/// are computed. All other output pixels are set to UNSEEN, which enforces
/// the field of view of the experiment.
///
/// The Python entry point is:
///
/// @code{.py}
///     smooth(map_in, radius_rad, dec_min_rad, dec_max_rad)
/// @endcode
///
/// Here radius_rad is either a positive float (a single scalar radius) or a
/// 1-D NumPy array of per-pixel radii with the same length as map_in. The
/// module also exposes set_num_threads(n) and get_num_threads() for
/// controlling the OpenMP team size.
///
/// @section impl Implementation
///
/// Two implementations of the disc sum are provided.
///
/// - smooth_impl_v2 is the fast path. It decomposes the disc sum by HEALPix
///   ring. Because declination is constant within a ring, the intersection
///   of the disc with any input ring is a contiguous arc in longitude, and
///   the sum over that arc reduces to a single prefix-sum query. The
///   per-output-pixel cost is O(N_rings_in_disc) instead of
///   O(N_pixels_in_disc), which is roughly an order of magnitude faster at
///   nside = 1024 for HAWC PSF radii. This path is used whenever the radius
///   map is constant within each ring. That condition holds by construction
///   for any PSF that is a function of declination alone.
///
/// - smooth_impl is the fallback. It sums the disc with query_disc and is
///   used only when the radius map varies within a ring. It is slower, but
///   it imposes no structure on the radius map.
///
/// The dispatcher in tophat_smooth_dec_dependent selects between them after
/// a single O(npix) constancy check.
///
/// @section poisson Poisson statistics
///
/// The output is a sum over the disc, not an average. For a counts map
/// whose pixels follow independent Poisson statistics, the sum over any
/// deterministic subset of pixels is itself Poisson with a mean equal to the
/// sum of the input means. The smoothed map therefore remains valid input
/// for Poisson likelihoods and for sqrt(N) error propagation. Averaging by
/// the number of pixels in the disc would introduce a 1/|D| factor into the
/// variance and break that property. Do not add normalization.
///
/// @section unseen UNSEEN propagation
///
/// UNSEEN is propagated conservatively: an output pixel is set to UNSEEN
/// whenever its disc intersects any UNSEEN pixel of the input map inside the
/// declination band. This is the standard convention in the HAWC, Fermi, and
/// IceCube pipelines. It preserves the Poisson property of the surviving
/// pixels, since their discs lie entirely within the region where the input
/// is defined. The alternative, skipping UNSEEN pixels and returning a
/// partial sum, would break the property, because the effective subset would
/// then depend on the data.
///
/// @section threading Threading
///
/// Every loop over pixels or rings is parallelized with OpenMP. Each thread
/// owns its own Healpix_Base, its own rangeset, and its own scratch buffers,
/// so no shared writable state is touched inside a parallel region.

#include <cstdlib>
#include <healpix_base.h>
#include <healpix_cxx/healpix_map.h>
#include <healpix_cxx/healpix_tables.h>
#include <healpix_cxx/pointing.h>
#include <healpix_cxx/rangeset.h>
#include <omp.h>
#include <pybind11/cast.h>
#include <pybind11/detail/common.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/pytypes.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <numbers>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace py = pybind11;

/// @brief HEALPix sentinel for undefined pixels.
///
/// Used both to mark output pixels outside the declination band and to
/// propagate UNSEEN from the input map. An output pixel whose disc touches
/// any UNSEEN input pixel is itself set to UNSEEN. See the file-level
/// documentation for the full propagation policy.
const double UNSEEN{Healpix_undef};

/// @brief Thrown by smooth_impl_v2_pfx<float> when the ring prefix sum
/// exceeds the float exact-integer range.
///
/// The exception is caught by the smooth_impl_v2 dispatcher, which retries
/// with PfxT = double.
struct pfx_precision_overflow : std::runtime_error {
  pfx_precision_overflow()
      : std::runtime_error("ring prefix sum exceeds 2^24; retrying with double pfx") {}
};

/// @brief Precomputed ring layout for a HEALPix RING-ordered map.
///
/// Declination is constant within a HEALPix ring, and the pixels of a ring
/// are stored contiguously in RING order. The fields below exploit both
/// facts. The declination band [dec_min, dec_max] maps to a contiguous
/// range of ring indices, and the intersection of any disc with any input
/// ring is a contiguous arc of pixels that can be summed with a prefix-sum
/// query.
///
/// Instances are cheap to build, requiring O(nrings) trigonometric calls,
/// and are constructed once per smooth() call.
struct RingGeometry {

  int nside{};                  ///< HEALPix resolution parameter
  int nrings{};                 ///< 4 * nside - 1
  int npix{};                   ///< 12 * nside^2
  std::vector<int> start;       ///< first pixel index of ring r
  std::vector<int> n_pix;       ///< Number of pixels in ring r
  std::vector<double> theta;    ///< colatitude of ring r
  std::vector<double> phi0;     ///< phi of first pixel in ring r
  std::vector<double> dphi;     ///< 2 * pi / n_pix[r]
  std::vector<int> pfx_off;     ///< offset of ring r into the prefix-sum array
  std::vector<double> sin_th;   ///< sin of colatitude
  std::vector<double> cos_th;   ///< cos of colatitude
  std::vector<double> inv_dphi; ///< inverse of dphi
};

/// @brief Build the ring geometry for a HEALPix map at the given nside.
///
/// Iterates over the 4 * nside - 1 rings and computes the starting pixel
/// index, the pixel count, the colatitude, the first-pixel longitude, and
/// the longitude step of each ring. The n_pix(r) formula follows the
/// standard RING layout: rings near the poles have 4*r pixels, equatorial
/// rings have 4*nside, and the counts mirror back toward the south pole.
///
/// @param nside HEALPix resolution parameter. Must be a power of two and at
///        least 1.
/// @return A populated RingGeometry.
[[nodiscard]] RingGeometry build_geometry(int nside) {
  RingGeometry g;
  g.nside = nside;
  g.nrings = 4 * nside - 1;
  g.npix = 12 * nside * nside;
  g.start.resize(g.nrings);
  g.n_pix.resize(g.nrings);
  g.theta.resize(g.nrings);
  g.phi0.resize(g.nrings);
  g.dphi.resize(g.nrings);
  g.pfx_off.resize(g.nrings);
  g.sin_th.resize(g.nrings);
  g.cos_th.resize(g.nrings);
  g.inv_dphi.resize(g.nrings);

  Healpix_Base hbase(nside, RING, SET_NSIDE);
  int pix = 0;
  for (int r = 0; r < g.nrings; ++r) {
    const int ring = r + 1; // 1-based
    int n;
    if (ring < nside) {
      n = 4 * ring;
    } else if (ring <= 3 * nside) {
      n = 4 * nside;
    } else {
      n = 4 * (4 * nside - ring);
    }

    g.start[r] = pix;
    g.n_pix[r] = n;
    g.pfx_off[r] = pix + r; // +1 slot per ring for prefix

    pointing pt = hbase.pix2ang(pix);
    g.theta[r] = pt.theta;
    g.phi0[r] = pt.phi;
    g.dphi[r] = 2.0 * std::numbers::pi_v<double> / n;
    g.sin_th[r] = std::sin(pt.theta);
    g.cos_th[r] = std::cos(pt.theta);
    g.inv_dphi[r] = 1.0 / (2.0 * std::numbers::pi_v<double> / n);
    pix += n;
  }
  return g;
}

/// @brief One input ring's contribution to the disc of one output ring.
///
/// For a given output ring and radius, the disc intersects a contiguous
/// range of input rings. For each such ring, the intersection is a
/// contiguous arc of pixels. This struct carries the geometry needed to
/// reduce that arc to a single prefix-sum query, along with the flags used
/// for UNSEEN propagation.
///
/// The arc is expressed in output-pixel index j within the output ring. Its
/// center in input-ring units is A*j + B and its half-width is half_width.
/// The input pixels satisfying
/// ceil(center - half_width) <= i <= floor(center + half_width) are summed.
/// The arc may wrap around the ring; the caller handles the modular case.
struct Neighbor {
  int ring{};          ///< Index of the input ring
  int pfx_off{};       ///< Offset of this ring in the prefix array
  int n{};             ///< Pixels in this input ring
  bool full_ring{};    ///< True if the disc contains the whole ring
  bool has_bad{};      ///< True if any pixel in this ring is UNSEEN
  double A{};          ///< dphi_out / dphi_in
  double B{};          ///< (phi0_out - phi0_in) / dphi_in
  double half_width{}; ///< acos(c) / dphi_in (partial arcs only)
  double total{};      ///< Sum of all clean (non-UNSEEN) in the ring.
};

/// @brief Positive modulo for int.
///
/// @param a Dividend. May be negative.
/// @param n Divisor. Must be positive.
/// @return A value in [0, n) even when @p a is negative. Use this for ring
///         pixel indices that may fall below zero or exceed the ring length
///         after the arc's half-width extension.
inline int imod(int a, int n) {
  int r = a % n;
  return r < 0 ? r + n : r;
}

/// @brief Convert a declination in radians to a HEALPix colatitude.
///
/// @param dec_rad Declination in radians.
/// @return Colatitude in radians, in @c [0, pi].
[[nodiscard]] constexpr double dec_to_theta(double dec_rad) {
  return std::numbers::pi_v<double> / 2 - dec_rad;
}

/// @brief Convert a HEALPix colatitude to a declination in radians.
///
/// Inverse of @ref dec_to_theta.
///
/// @param theta Colatitude in radians.
/// @return Declination in radians.
[[maybe_unused]] constexpr double theta_to_dec(double theta) {
  return std::numbers::pi_v<double> / 2 - theta;
}

/// @brief Set the number of OpenMP threads used by the smoothing kernel.
///
/// A non-positive @p n leaves the current setting untouched. This matches
/// the way omp_set_num_threads treats invalid input, rather than silently
/// disabling parallelism.
///
/// @param n Desired number of threads. Ignored if n <= 0.
void set_omp_threads(int n) {
  if (n > 0) {
    omp_set_num_threads(n);
  }
}

/// @brief Return true if @p obj is a real (float-like) scalar.
///
/// Accepts Python float, np.float16/32/64, and any user-defined type
/// registered with numbers.Real. Rejects Python int, np.int8/16/32/64, and
/// bool. A radius in radians that happens to be an integer is not a
/// meaningful PSF scale, since the smallest such radius is about 57 degrees.
/// Silently coercing smooth(m, 5, ...) to 5 radians would be a footgun.
[[nodiscard]] bool is_real_scalar(const py::object& obj) {
  const py::module_ numbers = py::module_::import("numbers");
  return py::isinstance(obj, numbers.attr("Real")) &&
         !py::isinstance(obj, numbers.attr("Integral"));
}

/// @brief Query the number of OpenMP threads available.
///
/// @return The value returned by omp_get_max_threads, that is, the upper
///         bound on the team size the next parallel region may use.
int get_omp_threads() { return omp_get_max_threads(); }

/// @brief Validate a pixel count as a full HEALPix map.
///
/// A full HEALPix map has npix = 12 * nside^2 for some positive integer
/// nside. The function recovers nside and confirms the identity exactly.
///
/// @param npix Number of pixels in the input map.
/// @return nside on success, or an error string on failure.
[[nodiscard]] std::expected<int, std::string> validate_nside(int npix) {
  const int nside{static_cast<int>(std::round(std::sqrt(npix / 12.)))};
  if (12 * nside * nside != npix) {
    return std::unexpected("Input size does not correspond to a full HEALPix map!");
  }
  return nside;
}

/// @brief query_disc-based disc smoother (fallback path).
///
/// Builds a validity mask for the requested declination band
/// [ring_min, ring_max], then for every valid pixel queries the disc of the
/// requested radius and sums the valid pixels it contains. Pixels outside
/// the band, and pixels whose radius is non-positive or non-finite, are
/// left at UNSEEN. Pixels whose disc intersects any UNSEEN input pixel are
/// also set to UNSEEN.
///
/// This implementation is used only when the radius map is not constant
/// within each ring, as determined by tophat_smooth_dec_dependent. It is
/// slower than smooth_impl_v2, but it imposes no structure on the radius
/// map.
///
/// @tparam RadiusFn Callable double(int) -> double, returning the smoothing
///         radius in radians for pixel index i.
/// @param g RingGeometry for the map's nside.
/// @param data Flat view of the input map, length g.npix.
/// @param ring_min First ring of the declination band, inclusive.
/// @param ring_max Last ring of the declination band, inclusive.
/// @param radius_of Radius provider, invoked once per valid pixel.
/// @return New py::array_t<double> of length g.npix. Pixels outside the
///         declination band, pixels whose radius is non-positive, and
///         pixels whose disc intersects an UNSEEN input pixel are UNSEEN.
template <class RadiusFn>
py::array_t<double> smooth_impl(const RingGeometry& g, std::span<const double> data, int ring_min,
                                int ring_max, RadiusFn&& radius_of) {
  const int npix = g.npix;

  // Declination band is a contiguous ring range, fill it in once call.
  std::vector<std::uint8_t> valid(npix);
  std::fill(valid.begin() + g.start[ring_min],
            valid.begin() + g.start[ring_max] + g.n_pix[ring_max], 1);

  py::array_t<double> smoothed(npix);
  auto out = std::span(smoothed.mutable_data(), static_cast<std::size_t>(npix));
  std::ranges::fill(out, UNSEEN);

#pragma omp parallel
  {
    // per-thread: avoids race conditions
    Healpix_Base hbase_local(g.nside, RING, SET_NSIDE);
    rangeset<int> pixset;

#pragma omp for schedule(dynamic, 64)
    for (int i = 0; i < npix; ++i) {
      if (!valid[i]) {
        continue;
      }

      const double radius = radius_of(i);
      if (!(radius > 0.0) || !std::isfinite(radius)) {
        continue;
      }

      pixset.clear();
      hbase_local.query_disc(hbase_local.pix2ang(i), radius, pixset);
      const auto& ranges = pixset.data();

      double sum = 0.0;
      bool poisoned = false;
      for (std::size_t k = 0; k + 1 < ranges.size(); k += 2) {
        const int lo = ranges[k];
        const int hi = ranges[k + 1];
        for (int p = lo; p < hi; ++p) {
          if (!valid[p]) {
            continue;
          }
          const double v = data[p];
          if (v == UNSEEN) {
            poisoned = true;
            break;
          }
          sum += v;
        }
        if (poisoned) {
          break;
        }
      }
      out[i] = poisoned ? UNSEEN : sum;
    }
  }

  return smoothed;
}

/// @brief Internal templated kernel behind smooth_impl_v2.
///
/// This is the internal implementation of smooth_impl_v2, parameterized on
/// the prefix-sum scalar type. Callers should not use it directly; the
/// smooth_impl_v2 dispatcher below picks the right PfxT.
///
/// For each output ring in [ring_min, ring_max], the kernel computes the
/// disc sum for every pixel in the ring using a per-ring prefix-sum
/// decomposition of the input map. The disc sum at output pixel (r_out, j)
/// is the sum over the input rings r_in whose colatitude satisfies
/// |theta_out - theta_in| <= R, and, for each such ring, the sum over the
/// contiguous arc of pixels whose index lies within
/// ceil(center - half_width) .. floor(center + half_width), where
/// center = A*j + B.
///
/// Because each arc sum reduces to two prefix-array reads, the
/// per-output-pixel cost is O(N_rings_in_disc) rather than
/// O(N_pixels_in_disc).
///
/// UNSEEN is propagated conservatively. A parallel array bad_pfx stores,
/// for each ring, the running count of UNSEEN pixels. If the arc of any
/// input ring contains at least one UNSEEN pixel, the output pixel is set
/// to UNSEEN. Rings outside [ring_min, ring_max] are treated as zero-valued
/// and UNSEEN-free, which matches the declination-cut semantics.
///
/// @tparam RadiusFn Callable double(int) -> double, returning the smoothing
///         radius in radians for output ring index r.
/// @tparam PfxT Scalar type of the prefix-sum array. Either float or double.
/// @param g Ring geometry for the map's nside.
/// @param data Pointer to the input map data, length g.npix.
/// @param ring_min First ring of the declination band, inclusive.
/// @param ring_max Last ring of the declination band, inclusive.
/// @param radius_of_ring Radius provider, invoked once per valid output ring.
/// @return New py::array_t<double> of length g.npix. Pixels outside the
///         declination band, pixels whose ring radius is non-positive, and
///         pixels whose disc intersects an UNSEEN input pixel are UNSEEN.
/// @throws pfx_precision_overflow If PfxT is float and the in-band ring
///         totals could exceed 2^24.
template <class RadiusFn, class PfxT>
py::array_t<double> smooth_impl_v2_pfx(const RingGeometry& g, const double* __restrict__ data,
                                       int ring_min, int ring_max, RadiusFn radius_of_ring) {

  if constexpr (std::is_same_v<PfxT, float>) {
    double max_abs_val = 0.0;
#pragma omp parallel for reduction(max : max_abs_val) schedule(static)
    for (auto i = g.start[ring_min]; i < g.start[ring_max] + g.n_pix[ring_max]; ++i) {
      max_abs_val = std::max(max_abs_val, std::abs(data[i]));
    }
    const double worst_ring_total = max_abs_val * (4.0 * g.nside);
    const bool use_float = worst_ring_total < 16777216.0; // 2^24

    if (!use_float) {
      throw pfx_precision_overflow{};
    }
  }

  const int nrings = g.nrings;
  const int npix = g.npix;
  std::vector<PfxT> pfx(static_cast<std::size_t>(npix) + nrings, 0.0);
  std::vector<std::int16_t> bad_pfx(static_cast<std::size_t>(npix) + nrings, 0);
  std::vector<std::uint8_t> ring_has_bad(nrings, 0);

  py::array_t<double> smoothed(npix);
  {
    auto out = std::span{smoothed.mutable_data(), static_cast<std::size_t>(npix)};
    std::ranges::fill(out, UNSEEN);
  }
  double* __restrict__ out_ptr = smoothed.mutable_data();

#pragma omp parallel for schedule(dynamic, 32)
  for (int r = ring_min; r <= ring_max; ++r) {
    const int s = g.start[r];
    const int n = g.n_pix[r];
    const int off = g.pfx_off[r];

    double acc = 0.0;
    std::int16_t bad = 0;
    for (int i = 0; i < n; ++i) {
      const double v = data[s + i];
      if (v == UNSEEN) {
        ++bad;
      } else {
        acc += v;
      }
      pfx[off + i + 1] = acc;
      bad_pfx[off + i + 1] = bad;
    }
    ring_has_bad[r] = (bad > 0) ? 1 : 0;
  }

#pragma omp parallel
  {
    // reserve once per thread
    std::vector<Neighbor> neigh;
    std::vector<Neighbor> partial;
    neigh.reserve(2 * g.nside);
    partial.reserve(2 * g.nside);
    std::vector<double> out_sum(4 * g.nside);
    std::vector<std::uint8_t> out_bad(4 * g.nside);
#pragma omp for schedule(dynamic, 4)
    for (int r_out = ring_min; r_out <= ring_max; ++r_out) {
      const double R = radius_of_ring(r_out);
      if (!(R > 0) || !std::isfinite(R)) {
        continue; // leave UNSEEN
      }

      const double theta_out = g.theta[r_out];
      const double phi0_out = g.phi0[r_out];
      const double dphi_out = g.dphi[r_out];
      const int n_out = g.n_pix[r_out];
      const double cosR = std::cos(R);
      const double sin_out = std::sin(theta_out);
      const double cos_out = std::cos(theta_out);

      // Build the neighbour list (binary search on theta, since it
      // it is monotonic in ring index).
      neigh.clear();
      const int r_lo = std::max(
          ring_min,
          static_cast<int>(std::lower_bound(g.theta.begin(), g.theta.end(), theta_out - R) -
                           g.theta.begin()));
      const int r_hi = std::min(
          ring_max + 1,
          static_cast<int>(std::upper_bound(g.theta.begin(), g.theta.end(), theta_out + R) -
                           g.theta.begin()));

      for (int r_in = r_lo; r_in < r_hi; ++r_in) {
        const int n_in = g.n_pix[r_in];
        const double dphi_in = g.dphi[r_in];
        const double sin_in = g.sin_th[r_in];
        const double cos_in = g.cos_th[r_in];
        const double inv_dphi_in = g.inv_dphi[r_in];

        Neighbor nb{
            .ring = r_in,
            .pfx_off = g.pfx_off[r_in],
            .n = n_in,
            .has_bad = ring_has_bad[r_in] != 0,
            .A = dphi_out * inv_dphi_in,
            .B = (phi0_out - g.phi0[r_in]) * dphi_in,
            .total = pfx[g.pfx_off[r_in] + n_in] - pfx[g.pfx_off[r_in]],
        };

        if (sin_out < 1e-12 || sin_in < 1e-12) {
          // Polar degeneracy: disc is symmetric about the pole,
          // the theta test has already been passed -> full ring.
          nb.full_ring = true;
        } else {
          const double c = (cosR - cos_out * cos_in) / (sin_out * sin_in);
          if (c <= -1.0) {
            nb.full_ring = true;
          } else if (c >= 1.0) {
            continue; // no pixels
          } else {
            nb.full_ring = false;
            nb.half_width = std::acos(c) / dphi_in;
            // TODO: is this unreachable code?
            if (2.0 * nb.half_width >= static_cast<double>(n_in)) {
              nb.full_ring = true; // arc covers full ring
            }
          }
        }

        neigh.push_back(nb);
      }

      double base = 0.0;
      bool base_bad = false;
      partial.clear();
      for (const auto& nb : neigh) {
        if (nb.full_ring) {
          base_bad |= nb.has_bad;
          base += nb.total;
        } else {
          partial.push_back(nb);
        }
      }

      // per-pixel sum
      const int s_out = g.start[r_out];
      if (base_bad) {
        std::fill(out_ptr + s_out, out_ptr + s_out + n_out, UNSEEN);
        continue;
      }

      for (int j = 0; j < n_out; ++j) {
        out_sum[j] = base;
        out_bad[j] = 0;
      }

      for (const auto& nb : partial) {
        double center = nb.B;
        const double A = nb.A;
        const double hw = nb.half_width;
        const int n = nb.n;
        const int off = nb.pfx_off;
        for (int j = 0; j < n_out; ++j, center += A) {
          if (out_bad[j]) {
            continue;
          }

          const int i_lo = static_cast<int>(std::ceil(center - hw));
          const int i_hi = static_cast<int>(std::floor(center + hw));

          if (i_hi < i_lo) {
            continue; // empty arc -> contributes nothing
          }

          if (i_hi - i_lo + 1 >= n) {
            if (nb.has_bad) {
              out_bad[j] = 1;
              continue;
            }
            out_sum[j] += nb.total;
            continue;
          }

          const int lo_m = imod(i_lo, n);
          const int hi_m = imod(i_hi, n);

          if (nb.has_bad) {
            const std::int32_t bad_in_range = (lo_m <= hi_m)
                                                  ? bad_pfx[off + hi_m + 1] - bad_pfx[off + lo_m]
                                                  : (bad_pfx[off + n] - bad_pfx[off + lo_m]) +
                                                        (bad_pfx[off + hi_m + 1] - bad_pfx[off]);
            if (bad_in_range > 0) {
              out_bad[j] = 1;
              continue;
            }
          }
          out_sum[j] += (lo_m <= hi_m)
                            ? pfx[off + hi_m + 1] - pfx[off + lo_m]
                            : (pfx[off + n] - pfx[off + lo_m]) + (pfx[off + hi_m + 1] - pfx[off]);
        }
      }
      for (int j = 0; j < n_out; ++j) {
        out_ptr[s_out + j] = out_bad[j] ? UNSEEN : out_sum[j];
      }
    }
  }
  return smoothed;
}

/// @brief Ring-decomposed disc smoother (fast path).
///
/// Dispatches to smooth_impl_v2_pfx with a float prefix array by default,
/// then falls back to double precision when the in-band ring totals could
/// exceed 2^24, the largest integer a float represents exactly. The float
/// path is about 25 to 40 percent faster on counts maps. The double path is
/// exact for high dynamic range inputs such as long-term exposure maps.
///
/// See smooth_impl_v2_pfx for the full description of the algorithm, the
/// declination-band semantics, and UNSEEN propagation.
///
/// @tparam RadiusFn Callable double(int) -> double, returning the smoothing
///         radius in radians for output ring index r.
/// @param g Ring geometry for the map's nside.
/// @param data Pointer to the input map data, length g.npix.
/// @param ring_min First ring of the declination band, inclusive.
/// @param ring_max Last ring of the declination band, inclusive.
/// @param radius_of_ring Radius provider, invoked once per valid output ring.
/// @return Smoothed map of length g.npix.
template <class RadiusFn>
py::array_t<double> smooth_impl_v2(const RingGeometry& g, const double* __restrict__ data,
                                   int ring_min, int ring_max, RadiusFn radius_of_ring) {
  try {
    return smooth_impl_v2_pfx<RadiusFn, float>(g, data, ring_min, ring_max, radius_of_ring);
  } catch (const pfx_precision_overflow&) {
    return smooth_impl_v2_pfx<RadiusFn, double>(g, data, ring_min, ring_max, radius_of_ring);
  }
}

/// @brief Inclusive range of ring indices.
struct RingRange {
  int lo; ///< First ring index, inclusive.
  int hi; ///< Last ring index, inclusive.
};

/// @brief Map a declination band to a contiguous range of HEALPix rings.
///
/// Colatitude is monotonically non-decreasing in ring index in RING order,
/// so the rings whose colatitude lies within
/// [dec_to_theta(dec_max), dec_to_theta(dec_min)] form a contiguous range.
/// This function finds that range by binary search.
///
/// @param g Ring geometry.
/// @param dec_min Lower declination bound in radians, inclusive.
/// @param dec_max Upper declination bound in radians, inclusive.
/// @return Inclusive [lo, hi] ring index range.
/// @throws std::runtime_error If the band selects no rings.
RingRange dec_band_to_rings(const RingGeometry& g, double dec_min, double dec_max) {
  const double theta_min = dec_to_theta(dec_max);
  const double theta_max = dec_to_theta(dec_min);
  const int lo = static_cast<int>(std::lower_bound(g.theta.begin(), g.theta.end(), theta_min) -
                                  g.theta.begin());
  const int hi = static_cast<int>(std::upper_bound(g.theta.begin(), g.theta.end(), theta_max) -
                                  g.theta.begin()) -
                 1;

  if (lo > hi) {
    throw std::runtime_error("empty declination band");
  }

  return {lo, hi};
}

/// @brief Top-hat smooth a map with a single, constant radius.
///
/// Fast-path entry point for the common case where every valid pixel uses
/// the same smoothing radius. It calls smooth_impl_v2 directly.
///
/// @param m Input HEALPix map, length 12 * nside^2, C-contiguous.
/// @param r Smoothing radius in radians. Must be finite and strictly
///        positive.
/// @param lo Lower declination bound in radians of the valid band.
/// @param hi Upper declination bound in radians of the valid band.
/// @return Smoothed map of the same length as @p m.
/// @throws std::runtime_error If @p r is non-positive or non-finite, the
///         input length overflows int, or the input is not a full HEALPix
///         map.
auto tophat_smooth_fixed(py::array_t<double, py::array::c_style | py::array::forcecast> m, double r,
                         double lo, double hi) {
  // Reject non-finite and non-positive scalar radii up front.
  if (!(r > 0.0) || !std::isfinite(r)) {
    throw std::runtime_error("radius must be positive for a scalar radius");
  }

  auto buf = m.request();
  if (buf.size <= 0 || buf.size != static_cast<py::ssize_t>(static_cast<int>(buf.size))) {
    throw std::runtime_error("input size out of range");
  }

  const auto nside = validate_nside(static_cast<int>(buf.size));
  if (!nside) {
    throw std::runtime_error(nside.error());
  }

  const RingGeometry g = build_geometry(*nside);
  const auto [r_lo, r_hi] = dec_band_to_rings(g, lo, hi);

  const double* data = static_cast<const double*>(buf.ptr);
  return smooth_impl_v2(g, data, r_lo, r_hi, [r](int) { return r; });
}

/// @brief Top-hat smooth a map with a per-pixel radius map.
///
/// If the radius map is constant within each ring, which is the usual case
/// for any declination-dependent PSF, the fast path smooth_impl_v2 is used.
/// Otherwise the function falls back to the query_disc-based smooth_impl.
///
/// @param m Input HEALPix map, length 12 * nside^2.
/// @param radiusmap Per-pixel radii in radians, same length and layout as
///        @p m. All entries must be finite and strictly positive.
/// @param lo Lower declination bound in radians of the valid band.
/// @param hi Upper declination bound in radians of the valid band.
/// @return Smoothed map of the same length as @p m.
/// @throws std::runtime_error If @p radiusmap contains a non-positive or
///         non-finite entry, the input length overflows int, the input is
///         not a full HEALPix map, or the radius map size mismatches.
auto tophat_smooth_dec_dependent(
    py::array_t<double, py::array::c_style | py::array::forcecast> m,
    py::array_t<double, py::array::c_style | py::array::forcecast> radiusmap, double lo,
    double hi) {

  auto buf = m.request();
  if (buf.size <= 0 || buf.size != static_cast<py::ssize_t>(static_cast<int>(buf.size))) {
    throw std::runtime_error("input size out of range");
  }

  const auto nside = validate_nside(static_cast<int>(buf.size));
  if (!nside) {
    throw std::runtime_error(nside.error());
  }

  auto rbuf = radiusmap.request();
  if (rbuf.size != buf.size) {
    throw std::runtime_error("radius map size mismatch");
  }

  const RingGeometry g = build_geometry(*nside);
  const double* radii = static_cast<const double*>(rbuf.ptr);

  auto radii_span =
      std::span(static_cast<const double*>(rbuf.ptr), static_cast<std::size_t>(rbuf.size));
  if (auto it{std::ranges::find_if(radii_span,
                                   [](double r) { return !(r > 0.0) || !std::isfinite(r); })};
      it != radii_span.end()) {
    const auto idx{static_cast<std::ptrdiff_t>(it - radii_span.begin())};
    throw std::runtime_error("radius map contains a negative value at pixel " +
                             std::to_string(idx));
  }

  const auto [r_lo, r_hi] = dec_band_to_rings(g, lo, hi);

  // Verify ring-constancy. Fall back to the query_disc-based path if the
  // radius map genuinely varies within a string.
  for (int r = 0; r < g.nrings; ++r) {
    const int s = g.start[r];
    const int n = g.n_pix[r];
    const double first = radii[s];
    for (int i = 1; i < n; ++i) {
      if (std::abs(radii[s + i] - first) > 1e-14 * std::abs(first)) {
        return smooth_impl(
            g, std::span(static_cast<const double*>(buf.ptr), static_cast<std::size_t>(buf.size)),
            r_lo, r_hi, [=](int i) { return radii[i]; });
      }
    }
  }
  const double* data = static_cast<const double*>(buf.ptr);
  return smooth_impl_v2(g, data, r_lo, r_hi, [&](int r) { return radii[g.start[r]]; });
}

/// @brief Dispatch the fixed- or variable-radius smoother.
///
/// Accepts either a floating-point scalar radius or a 1-D NumPy array of
/// per-pixel radii. Integers (Python int, NumPy integer scalars, and bool)
/// are rejected with an explanatory error, on the grounds that a radius in
/// radians that happens to be an integer is not a meaningful PSF scale.
///
/// @param map_in Input HEALPix map, length 12 * nside^2.
/// @param radius_arg Floating-point scalar, or a 1-D NumPy array of
///        per-pixel radii with the same length as @p map_in.
/// @param dec_min_rad Lower declination bound in radians.
/// @param dec_max_rad Upper declination bound in radians.
/// @return Smoothed map of the same length as @p map_in.
/// @throws std::runtime_error If @p radius_arg is of an unsupported type,
///         or if either downstream call fails validation.
[[nodiscard]] py::array_t<double>
top_hat_smooth(py::array_t<double, py::array::c_style | py::array::forcecast> map_in,
               py::object radius_arg, double dec_min_rad, double dec_max_rad) {

  if (is_real_scalar(radius_arg)) {
    double r = radius_arg.cast<double>();
    return tophat_smooth_fixed(map_in, r, dec_min_rad, dec_max_rad);
  }

  // Array path: per-pixel radius map
  if (py::isinstance<py::array>(radius_arg)) {
    try {
      auto rarr = radius_arg.cast<py::array_t<double, py::array::c_style | py::array::forcecast>>();
      return tophat_smooth_dec_dependent(map_in, rarr, dec_min_rad, dec_max_rad);
    } catch (const py::cast_error&) {
      throw std::runtime_error("radius array must be a 1-D Numpy array of numeric values");
    }
  }

  if (py::isinstance<py::int_>(radius_arg) || py::hasattr(radius_arg, "dtype")) {
    throw std::runtime_error("radius must be a floating-point scalar (e.g. 0.087), not an integer; "
                             "if you meant degrees, convert with np.deg2rad(...)");
  }

  // Reached for list, strings, None, and other non-numeric objects.
  throw std::runtime_error("radius_arg must be a Python float/int, a Numpy scalar, "
                           "or a 1-D Numpy array of per-pixel radii");
}

// Python module definition. Exposes set_num_threads, get_num_threads, and
// smooth.
PYBIND11_MODULE(top_hat_smooth, m) {
  m.doc() = R"doc(
HEALPix top-hat (disc) smoother for RING-ordered maps.

The module exposes one main entry point, :func:`smooth`, which convolves a
map with a disc of the given angular radius and returns the sum over the
disc at every output pixel. Pixels outside the declination band
``[dec_min_rad, dec_max_rad]``, pixels whose disc intersects any UNSEEN
input pixel, and pixels whose radius is non-positive or non-finite are
returned as UNSEEN.

``radius_rad`` may be a floating-point scalar or a 1-D NumPy array of
per-pixel radii.

The output is a sum, not an average, so Poisson statistics are preserved.
For a counts map, the smoothed value is itself Poisson with a mean equal to
the smoothed expected value, and sqrt(N) error propagation is valid.
)doc";

  m.def("set_num_threads", &set_omp_threads, py::arg("n"),
        R"doc(
Set the number of OpenMP threads used by the smoothing kernel.

A non-positive ``n`` leaves the current setting untouched, which matches
the way ``omp_set_num_threads`` treats invalid input.

:param n: Desired number of threads. Ignored if ``n <= 0``.
:type n: int
)doc");

  m.def("get_num_threads", &get_omp_threads,
        R"doc(
Return the maximum number of OpenMP threads the next parallel region may use.

This is the value of ``omp_get_max_threads``.

:returns: Upper bound on the next OpenMP team size.
:rtype: int
)doc");

  m.def("smooth", &top_hat_smooth, py::arg("map_in"), py::arg("radius_rad"), py::arg("dec_min_rad"),
        py::arg("dec_max_rad"),
        R"doc(
Top-hat smooth a HEALPix RING-ordered map over a disc of the given radius.

The output is the sum over the disc at each output pixel, with UNSEEN
propagated conservatively.

:param map_in: Input HEALPix map in RING order, length ``12 * nside**2``.
:type map_in: numpy.ndarray
:param radius_rad: Disc radius in radians. Either a floating-point scalar,
    applied to every output pixel, or a 1-D NumPy array of per-pixel radii
    with the same length as ``map_in``.
:type radius_rad: float or numpy.ndarray
:param dec_min_rad: Lower declination bound in radians, inclusive.
:type dec_min_rad: float
:param dec_max_rad: Upper declination bound in radians, inclusive.
:type dec_max_rad: float
:returns: A new ``float64`` array of the same length as ``map_in``, holding
    the sum over the disc at each output pixel. Pixels outside the
    declination band, pixels whose disc intersects an UNSEEN input pixel,
    and pixels whose radius is non-positive or non-finite are set to
    UNSEEN.
:rtype: numpy.ndarray
:raises RuntimeError: If ``map_in`` is not a valid HEALPix map, if the
    declination band is empty, or if ``radius_rad`` is invalid.
)doc");
}
