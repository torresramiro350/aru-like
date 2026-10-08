/// @file top_hat_smooth.cpp
/// @brief Top-hat smoother of HEALPix RING-ordered maps.
///
///
/// This translation unit exposes a small pybind11 module that convolves
/// a HEALPix map with a top-hat (disc) kernel of either a fixed angular
/// radius or a per-pixel radius supplied as a companion map. Only pixels
/// whose declination lies within `[dec_min_rad, dec_max_rad]` are valid;
/// others return as `UNSEEN`. This ensures the field of view of an
/// experiment is respected.
///
/// The kernel is applied directly in pixel space: for every valid output
/// pixel, `query_disc` enumerates the neighbouring pixels within the
/// requested radius and their values are summed.
///
/// @note The output is a **sum** over the disc, not an average. This is
/// deliberate: for a counts map whose pixels follow independent Poisson
/// statistics, the sum over a disc is itself Poisson (mean equals variance),
/// so the smoothed map remains valid input for Poisson likelihoods and `sqrt(N)`
/// error propagation. Averaging by the number of pixels in the disc would
/// introduce a `1/|D|` factor into the variance and break that property. Do not
/// add a normalization here.

#include <cstdlib>
#include <healpix_base.h>
#include <healpix_cxx/healpix_map.h>
#include <healpix_cxx/healpix_tables.h>
#include <healpix_cxx/pointing.h>
#include <healpix_cxx/rangeset.h>
#include <omp.h>
#include <print>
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
#include <vector>

namespace py = pybind11;

const double UNSEEN{Healpix_undef}; ///< HEALPix sentinel value used to mark pixels
                                    ///< outside the valid declination range

struct RingGeometry {

  int nside{};
  int nrings{};              ///< 4 * nside - 1
  int npix{};                ///< 12 * nside^2
  std::vector<int> start;    ///< first pixel index of ring r
  std::vector<int> n_pix;    ///< Number of pixels in ring r
  std::vector<double> theta; ///< colatitude of ring r
  std::vector<double> phi0;  ///< phi of first pixel in ring r
  std::vector<double> dphi;  ///< 2 * pi / n_pix[r]
  std::vector<int> pfx_off;  ///< offset into the per-map prefix array
};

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
    g.dphi[r] = 2 * std::numbers::pi_v<double> / n;
    pix += n;
  }
  return g;
}

struct Neighbor {
  int ring{};
  int pfx_off{};
  int n{}; ///< pixels in this input ring
  bool full_ring{};
  bool has_bad{};
  double A{};          ///< dphi_out / dphi_in
  double B{};          ///< (phi0_out -phi0_in) / dphi_in
  double half_width{}; ///< acos(c) / dphi_in (partial arcs only)
  double total{};      ///< sum of all pixels in this ring (full ring)
};

inline int imod(int a, int n) {
  int r = a % n;
  return r < 0 ? r + n : r;
}

/// @brief Convert a declination (radians) to a HEALPix colatitude.
/// @param dec_rad Declination in radians.
/// @return Colatitude in radians in @c [0, pi].
[[nodiscard]] constexpr double dec_to_theta(double dec_rad) {
  return std::numbers::pi_v<double> / 2 - dec_rad;
}

/// @brief Convert a HEALPix colatitude to a declination (radians).
///
/// Inverse of @ref dec_to_theta.
///
/// @param theta Colatitude in radians.
/// @return Declination in radians.
[[maybe_unused]] constexpr double theta_to_dec(double theta) {
  return std::numbers::pi_v<double> / 2 - theta;
}

/// @brief Set number of OpenMP threads used by the smoothing kernel.
///
/// A non-positive @p leaves the current setting untouched, matching
/// the behavior of @c omp_set_num_threads for invalid inputs rather
/// than silently disabling parallelism.
/// @param n Desired number of threads. Ignored if @c n <= 0.
void set_omp_threads(int n) {
  if (n > 0) {
    omp_set_num_threads(n);
  }
}

/// @brief Return true if @p obj is a real (float-like) scalar.
///
/// Accepts Python `float`, `np.float16/32/64` and any-user defined type
/// registered with `numbers.Real`. Rejects Python `int`, `np.int8/16/32/64`,
/// and `bool`, because a radius in radians that is exactly an integer would
/// be a meaningless PSF scale (>= 57 deg), and silently coercing `smooth(m, 5,...)`
/// to 5 radians is a footgun.
[[nodiscard]] bool is_real_scalar(const py::object& obj) {
  const py::module_ numbers = py::module_::import("numbers");
  return py::isinstance(obj, numbers.attr("Real")) &&
         !py::isinstance(obj, numbers.attr("Integral"));
}

/// @brief Query the number of OpenMP threads available.
///
/// @return The value returned by @c omp_get_max_threads, i.e., the
///         upper bound on the team size the next parallel region may use.
int get_omp_threads() { return omp_get_max_threads(); }

/// @brief Validate that a pixel count corresponds to a full HEALPix map.
///
/// A valid HEALPix map has `npix = 12 * nside^2` for some positive integer
/// `nside`. This helper recovers `nside` and confirms identity exactly.
///
/// @param npix Number of pixels in the input map.
/// @return The inferred `nside` on success, or a human-readable error
///         string on failure.
[[nodiscard]] std::expected<int, std::string> validate_nside(int npix) {
  const int nside{static_cast<int>(std::round(std::sqrt(npix / 12.)))};
  if (12 * nside * nside != npix) {
    return std::unexpected("Input size does not correspond to a full HEALPix map!");
  }
  return nside;
}

/// @brief Shared implementation of the fixed- and variable-radius smoothers.
///
/// Builds a validity mask for the requested declination band, then for
/// every valid pixel queries the disc of the given radius and sums
/// the values of the valid pixels it contains. Pixels outside the band, and
/// pixels whose radius evaluates to a non-positive value, are written as
/// @ref UNSEEN.
///
/// The template parameter decouples the geometry from the source of the radius,
/// so the fixed case (constant radius) and the dec-dependent case (per-pixel radius
/// map) share the same code path.
///
/// @tparam RadiusFn Callable `double(int)` returning the smoothing radius
///         in radians for pixel index @c i.
/// @param g RingGeometry
/// @param data Flat view of the input map, length `12 * nside^2`.
/// @param dec_min_rad Lower declination bound (radians) of the valid band.
/// @param dec_max_rad Upper declination bound (radians) of the valid band.
/// @param radius_of Radius provider invoked once per valid pixel.
/// @return A new @c `py::array_t<double>` length of `data.size()`; invalid pixels
///         are set to @ref UNSEEN
template <class RadiusFn>
py::array_t<double> smooth_impl(const RingGeometry& g, std::span<const double> data, int ring_min,
                                int ring_max, RadiusFn&& radius_of) {
  // Healpix_Base hbase(nside, RING, SET_NSIDE);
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

template <class RadiusFn>
py::array_t<double> smooth_impl_v2(const RingGeometry& g, const double* __restrict__ data,
                                   int ring_min, int ring_max, RadiusFn&& radius_of_ring) {
  const int nrings = g.nrings;
  const int npix = g.npix;
  std::vector<double> pfx(static_cast<std::size_t>(npix) + nrings, 0.0);
  std::vector<std::int32_t> bad_pfx(static_cast<std::size_t>(npix) + nrings, 0);
  std::vector<std::uint8_t> ring_has_bad(nrings, 0);

  py::array_t<double> smoothed(npix);
  {
    auto out = std::span{smoothed.mutable_data(), static_cast<std::size_t>(npix)};
    std::ranges::fill(out, UNSEEN);
  }
  double* __restrict__ out_ptr = smoothed.mutable_data();

#pragma omp parallel for schedule(static)
  for (int r = ring_min; r <= ring_max; ++r) {
    const int s = g.start[r];
    const int n = g.n_pix[r];
    const int off = g.pfx_off[r];

    double acc = 0.0;
    std::int32_t bad = 0;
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
    std::vector<Neighbor> neigh;
    neigh.reserve(512);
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
      const int r_lo = static_cast<int>(
          std::lower_bound(g.theta.begin(), g.theta.end(), theta_out - R) - g.theta.begin());
      const int r_hi = static_cast<int>(
          std::upper_bound(g.theta.begin(), g.theta.end(), theta_out + R) - g.theta.begin());

      for (int r_in = r_lo; r_in < r_hi; ++r_in) {
        const int n_in = g.n_pix[r_in];
        const double dphi_in = g.dphi[r_in];
        const double sin_in = std::sin(g.theta[r_in]);
        const double cos_in = std::cos(g.theta[r_in]);

        Neighbor nb{
            .ring = r_in,
            .pfx_off = g.pfx_off[r_in],
            .n = n_in,
            .has_bad = ring_has_bad[r_in] != 0,
            .A = dphi_out / dphi_in,
            .B = (phi0_out - g.phi0[r_in]) / dphi_in,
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
            if (2.0 * nb.half_width >= static_cast<double>(n_in)) {
              nb.full_ring = true; // arc covers full ring
            }
          }
        }

        neigh.push_back(nb);
      }

      // per-pixel sum
      const int s_out = g.start[r_out];
      for (int j = 0; j < n_out; ++j) {
        double sum = 0.0;
        bool poisoned = false;
        for (const auto& nb : neigh) {
          if (nb.full_ring) {
            if (nb.has_bad) {
              poisoned = true;
              break;
            }
            sum += nb.total;
            continue;
          }

          const double center = nb.A * j + nb.B;
          const int i_lo = static_cast<int>(std::ceil(center - nb.half_width));
          const int i_hi = static_cast<int>(std::floor(center + nb.half_width));

          if (i_hi < i_lo) {
            continue; // empty arc -> contributes nothing
          }

          if (i_hi - i_lo + 1 >= nb.n) {
            if (nb.has_bad) {
              poisoned = true;
              break;
            }
            sum += nb.total;
            continue;
          }

          const int lo_m = imod(i_lo, nb.n);
          const int hi_m = imod(i_hi, nb.n);
          const int off = nb.pfx_off;

          if (nb.has_bad) {
            const std::int32_t bad_in_range = (lo_m <= hi_m)
                                                  ? bad_pfx[off + hi_m + 1] - bad_pfx[off + lo_m]
                                                  : (bad_pfx[off + nb.n] - bad_pfx[off + lo_m]) +
                                                        (bad_pfx[off + hi_m + 1] - bad_pfx[off]);
            if (bad_in_range > 0) {
              poisoned = true;
              break;
            }
          }
          sum += (lo_m <= hi_m)
                     ? pfx[off + hi_m + 1] - pfx[off + lo_m]
                     : (pfx[off + nb.n] - pfx[off + lo_m]) + (pfx[off + hi_m + 1] - pfx[off]);

          // if (lo_m <= hi_m) {
          //   sum += pfx[off + hi_m + 1] - pfx[off + lo_m];
          // } else {
          //   sum += (pfx[off + nb.n] - pfx[off + lo_m]) + (pfx[off + hi_m + 1] - pfx[off]);
          // }
        }
        out_ptr[s_out + j] = poisoned ? UNSEEN : sum;
      }
    }
  }
  return smoothed;
}

struct RingRange {
  int lo;
  int hi;
};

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
/// Convenience wrapper around @ref smooth_impl for the common case where
/// every valid pixel uses the same smoothing radius.
///
/// @param m Input HEALPix map, length `12 * nside^2`, C-contiguous.
/// @param r Smoothing radius in radians. Must be strictly positive.
/// @param lo Lower declination bound (radians) of the valid band.
/// @param hi Upper declination bound (radians) of the valid band.
/// @return Smoothed map of the same length as @p m.
///
/// @throws std::runtime_error If @p r <= 0 (scalar) or non-finite,
///         the input length overflows @c int, or if it does not
///         correspond to a full HEALPix map.
auto tophat_smooth_fixed(py::array_t<double, py::array::c_style | py::array::forcecast> m, double r,
                         double lo, double hi) {
  // validation upstream guarantess radius > 0;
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
/// @param m Input HEALPix map, length `12 * nside^2`.
/// @param radiusmap Per-pixel smoothing radii in radians, same length
///        and layout as @p m. All entries must be strictly positive.
/// @param lo Lower declination bound (radians) of the valid band.
/// @param hi Upper declination bound (radians) of the valid band.
/// @return Smoothed map of the same length as @p m
///
/// @throws std::runtime_error If @p radiusmap contains a non-positive entry (array),
///         the input length overflows @c int, or if it does not correspond to a full
///         HEALPix map.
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

  // Very ring-constancy with a small tolerance.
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

/// @brief Dispatch the fixed- or variable-radius smoother
/// @param map_in Input HEALPix map, length of `12 * nside^2`.
/// @param radius_arg Scalar radius in radians, or a Numpy array of per-pixel radii
///                   with the same length as @p map_in.
/// @param dec_min_rad Lower declination bound (radians).
/// @param dec_max_rad Upper declination bound (radians).
/// @return Smoothed map of the same length map as @p map_in.
///
/// @throws std::runtime_error If @p radius_arg is neither a scalar nor a
///        Numpy array, or if either downstream call fails validation.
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

  throw std::runtime_error("radius_arg must be a Python float/int, a Numpy scalar, "
                           "or a 1-D Numpy array of per-pixel radii");
}

/// @brief Python module definition.
///
/// Exposes:
///
/// - `set_num_threads(n)` / `get_num_threads()`
/// - `smooth(map_in, radius_rad, dec_min_rad, dec_max_rad)`
PYBIND11_MODULE(top_hat_smooth, m) {
  m.doc() = "HEALPix top-hat smoothing kernel";
  m.def("set_num_threads", &set_omp_threads, py::arg("n"), "Set the number of OpenMP threads.");
  m.def("get_num_threads", &get_omp_threads, "Get the number of OpenMP threads.");
  m.def("smooth", &top_hat_smooth, py::arg("map_in"), py::arg("radius_rad"), py::arg("dec_min_rad"),
        py::arg("dec_max_rad"),
        "Top-hat smooth a HEALPix RING-ordered map over a disc radius (radians)\n"
        "radius_rad can be a scalar or a Numpy array of per-pixel radii "
        "(radians).");
}
