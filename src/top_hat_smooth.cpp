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
/// The module exposes two entry points:
///
/// - `smooth(map_in, radius, dec_min, dec_max)`: processes one skymap, scalar or
/// per-declination band radius.
/// - `set_num_threads` / `get_num_threads`: OpenMP thread control.
///
/// @note The output is a **sum** over the disc, not an average. This is
/// deliberate: for a counts map whose pixels follow independent Poisson
/// statistics, the sum over a disc is itself Poisson (mean equals variance),
/// so the smoothed map remains valid input for Poisson likelihoods and `sqrt(N)`
/// error propagation. Averaging by the number of pixels in the disc would
/// introduce a `1/|D|` factor into the variance and break that property. Do not
/// add a normalization here.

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
#include <vector>

namespace py = pybind11;

const double UNSEEN{Healpix_undef}; ///< HEALPix sentinel value used to mark pixels
                                    ///< outside the valid declination range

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
/// A non-positive @p n leaves the current setting untouched, matching
/// the behavior of @c omp_set_num_threads for invalid inputs rather
/// than silently disabling parallelism.
/// @param n Desired number of threads. Ignored if @c n <= 0.
void set_omp_threads(int n) {
  if (n > 0) {
    omp_set_num_threads(n);
  }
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
/// @param data Flat view of the input map, length `12 * nside^2`.
/// @param nside HEALPix resolution parameter.
/// @param dec_min_rad Lower declination bound (radians) of the valid band.
/// @param dec_max_rad Upper declination bound (radians) of the valid band.
/// @param radius_of Radius provider invoked once per valid pixel.
/// @return A new @c py::array_t<double> of length `data.size()`; invalid pixels
///         are set to @ref UNSEEN
template <class RadiusFn>
py::array_t<double> smooth_impl(std::span<const double> data, int nside, double dec_min_rad,
                                double dec_max_rad, RadiusFn&& radius_of) {
  Healpix_Base hbase(nside, RING, SET_NSIDE);
  const double theta_min{dec_to_theta(dec_max_rad)};
  const double theta_max{dec_to_theta(dec_min_rad)};
  const int npix{static_cast<int>(data.size())};

  // Mark pixels that fall inside the requested declination band.
  std::vector<std::uint8_t> valid(npix);
#pragma omp parallel for
  for (int i = 0; i < npix; ++i) {
    const double theta{hbase.pix2ang(i).theta};
    valid[i] = (theta >= theta_min && theta <= theta_max) ? 1 : 0;
  }

  py::array_t<double> smoothed(npix);
  {
    auto out = std::span{smoothed.mutable_data(), static_cast<std::size_t>(npix)};
    std::ranges::fill(out, UNSEEN);
  }

  const double* __restrict__ data_ptr = data.data();
  const std::uint8_t* __restrict__ valid_ptr = valid.data();
  double* __restrict__ out_ptr = smoothed.mutable_data();

#pragma omp parallel
  {
    rangeset<int> pixset; // one per thread not per pixel
#pragma omp for schedule(dynamic, 64)
    for (int i = 0; i < npix; ++i) {
      if (!valid_ptr[i]) {
        continue;
      }
      const double radius = radius_of(i);

      pixset.clear();
      hbase.query_disc(hbase.pix2ang(i), radius, pixset);
      const auto& ranges = pixset.data();
      const int* __restrict__ ranges_ptr = ranges.data();
      const std::size_t nranges = ranges.size();

      double sum{0.0};
      for (std::size_t k = 0; k + 1 < nranges; k += 2) {
        const int lo = ranges_ptr[k];
        const int hi = ranges_ptr[k + 1];
        for (int p = lo; p < hi; ++p) {
          if (valid_ptr[p]) {
            sum += data_ptr[p];
          }
        }
      }
      out_ptr[i] = sum;
    }
  }

  return smoothed;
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
/// @throws std::runtime_error If @p r <= 0 (scalar), the input length
///         overflows @c int, or if it does not correspond to a full
///         HEALPix map.
auto tophat_smooth_fixed(py::array_t<double, py::array::c_style | py::array::forcecast> m, double r,
                         double lo, double hi) {
  // Scalar radii must be strictly positive; a non-positive almost
  // certainly indicates an upstream bug rather than a deliberate mask.
  if (r <= 0.0) {
    throw std::runtime_error("radius must be positive for a scalar radius");
  }

  auto buf{m.request()};
  if (buf.size <= 0 || buf.size != static_cast<py::ssize_t>(static_cast<int>(buf.size))) {
    throw std::runtime_error("input size out of range");
  }

  const auto nside{validate_nside(static_cast<int>(buf.size))};
  if (!nside) {
    throw std::runtime_error(nside.error());
  }

  auto data{std::span{static_cast<const double*>(buf.ptr), static_cast<std::size_t>(buf.size)}};
  return smooth_impl(data, *nside, lo, hi, [r](int) { return r; });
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
  auto rbuf = radiusmap.request();
  const auto nside = validate_nside(static_cast<int>(buf.size));
  if (!nside) {
    throw std::runtime_error(nside.error());
  }
  if (rbuf.size != buf.size) {
    throw std::runtime_error("radius map size mismatch");
  }

  auto radii = std::span{static_cast<const double*>(rbuf.ptr), static_cast<std::size_t>(rbuf.size)};

  if (auto it = std::ranges::find_if(radii, [](double r) { return r <= 0.0; }); it != radii.end()) {
    const auto idx = static_cast<std::ptrdiff_t>(it - radii.begin());
    throw std::runtime_error("radius map contains a non-positive value at pixel " +
                             std::to_string(idx));
  }
  auto data{std::span{static_cast<const double*>(buf.ptr), static_cast<std::size_t>(buf.size)}};

  return smooth_impl(data, *nside, lo, hi, [=](int i) { return radii[i]; });
}

/// @brief Dispatch the fixed- or variable-radius smoother
/// @param map_in Input HEALPix map, length of `12 * nside^2`.
/// @param radius_arg Scalar radius in radians, or a Numpy array of per-pixel radii
///                   with the same length as @p map_in.
/// @param dec_min_rad Lower declination bound (radians).
/// @param dec_max_rad Upper declination bound (radians).
/// @return Smoothed map of the same length as @p map_in.
///
/// @throws std::runtime_error If @p radius_arg is neither a scalar nor a
///        Numpy array, or if either downstream call fails validation.
[[nodiscard]] py::array_t<double>
top_hat_smooth(py::array_t<double, py::array::c_style | py::array::forcecast> map_in,
               py::object radius_arg, double dec_min_rad, double dec_max_rad) {
  if (py::isinstance<py::float_>(radius_arg) || py::isinstance<py::int_>(radius_arg)) {
    double r{radius_arg.cast<double>()};
    return tophat_smooth_fixed(map_in, r, dec_min_rad, dec_max_rad);
  }
  if (py::isinstance<py::array>(radius_arg)) {
    auto rarr{radius_arg.cast<py::array_t<double, py::array::c_style | py::array::forcecast>>()};
    return tophat_smooth_dec_dependent(map_in, rarr, dec_min_rad, dec_max_rad);
  }
  // Reachable for anything that is neither a Python scalar nor a Numpy
  // array, e.g., lists, np.float32 scalars, and None.
  throw std::runtime_error(
      "radius_arg must be a Python float/int or a 1-D Numpy array of per-pixel radii");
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
