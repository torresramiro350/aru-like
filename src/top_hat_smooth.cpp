/**
 * @file
 * @brief Top-hat smoother for the aru-like package
 */

#include <healpix_base.h>
#include <healpix_cxx/healpix_map.h>
#include <healpix_cxx/healpix_map_fitsio.h>
#include <healpix_cxx/healpix_tables.h>
#include <healpix_cxx/pointing.h>
#include <healpix_cxx/rangeset.h>
#include <pybind11/cast.h>
#include <pybind11/detail/common.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <omp.h>
#include <pybind11/pytypes.h>
#include <sys/stat.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace py = pybind11;

const double UNSEEN = Healpix_undef;

inline double dec_to_theta(double dec_rad) { return M_PI_2 - dec_rad; }
inline double theta_to_dec(double theta) { return M_PI_2 - theta; }

void set_opm_threads(int n) {
  if (n > 0) {
    omp_set_num_threads(n);
  }
}

int get_omp_threads() { return omp_get_max_threads(); }

py::array_t<double> tophat_smooth_fixed(py ::array_t<double> map_in,
                                        double radius_rad, double dec_min_rad,
                                        double dec_max_rad) {
  if (radius_rad <= 0.) {
    throw std::runtime_error("Radius must be positive");
  }

  // NOTE: order is swapped because theta = pi/2 - dec
  const double theta_max = dec_to_theta(dec_min_rad);
  const double theta_min = dec_to_theta(dec_max_rad);

  auto in = map_in.request();
  int npix = in.size;
  int nside = static_cast<int>(std::round(std::sqrt(npix / 12.)));
  if (12 * nside * nside != static_cast<int>(npix)) {
    throw std::runtime_error(
        "Input size does not correspond to a full HEALPix map!");
  }

  Healpix_Map<double> hmap(nside, RING, SET_NSIDE);
  auto *ptr = static_cast<double *>(in.ptr);
  std::copy(ptr, ptr + npix, &hmap[0]);

  // precompute a validity mask (true if pixel is inside declination range)
  std::vector<bool> valid_pixel(npix, false);
#pragma omp parallel for
  for (size_t i = 0; i < npix; ++i) {
    double theta = hmap.pix2ang(i).theta;
    if (theta >= theta_min && theta <= theta_max) {
      valid_pixel[i] = true;
    }
  }

  // Hold the smoothed map
  py::array_t<double> smoothed(npix);
  auto out_counts = smoothed.mutable_unchecked<1>();
  std::fill(out_counts.mutable_data(0), out_counts.mutable_data(0) + npix,
            UNSEEN);

  // pixels to iterate  for openMP parallelization
  std::vector<int> pixels(npix);
  std::iota(pixels.begin(), pixels.end(), 0);

#pragma omp parallel for schedule(dynamic, 64)
  for (int idx = 0; idx < npix; ++idx) {
    // Only include pointings within the FOV
    size_t i = pixels[idx];
    if (!valid_pixel[i]) {
      continue;
    }

    pointing ptg = hmap.pix2ang(i);
    rangeset<int> pixset;
    hmap.query_disc(ptg, radius_rad, pixset);

    double sum = 0.;
    const auto &ranges = pixset.data();
    for (size_t r = 0; r < ranges.size(); r += 2) {
      for (int p = ranges[r]; p < ranges[r + 1]; ++p) {
        // only include pixels within the FOV
        if (!valid_pixel[p]) {
          continue;
        }
        sum += hmap[p];
      }
    }
    out_counts(i) = sum;
  }
  return smoothed;
}

/**
 * @brief Pass declination dependent psf radii
 *
 */
py::array_t<double> tophat_smooth_dec_dependent(py ::array_t<double> map_in,
                                                py::array_t<double> radius_map,
                                                double dec_min_rad,
                                                double dec_max_rad) {
  const double theta_min = dec_to_theta(dec_max_rad);
  const double theta_max = dec_to_theta(dec_min_rad);

  auto in = map_in.request();
  auto rad_in = radius_map.request();
  size_t npix = in.size;

  if (rad_in.size != npix) {
    throw std::runtime_error(
        "radius map must have the same size as original map");
  }

  int nside = static_cast<int>(std::round(std::sqrt(npix / 12.)));

  Healpix_Map<double> hmap(nside, RING, SET_NSIDE);
  auto *ptr = static_cast<double *>(in.ptr);
  std::copy(ptr, ptr + npix, &hmap[0]);

  // Access radius data (read-only ensures thread safety)
  const double *radius_data = static_cast<const double *>(rad_in.ptr);

  std::vector<bool> valid_pixel(npix, false);
#pragma omp parallel for
  for (size_t i = 0; i < npix; ++i) {
    double theta = hmap.pix2ang(i).theta;
    if (theta >= theta_min && theta <= theta_max) {
      valid_pixel[i] = true;
    }
  }
  py::array_t<double> smoothed(npix);
  auto out = smoothed.mutable_unchecked<1>();
  std::fill(out.mutable_data(0), out.mutable_data(0) + npix, UNSEEN);

  std::vector<int> pixels(npix);
  std::iota(pixels.begin(), pixels.end(), 0);
#pragma omp parallel for schedule(dynamic, 64)
  for (size_t idx = 0; idx < npix; ++idx) {
    size_t i = pixels[idx];
    if (!valid_pixel[i]) {
      continue;
    }

    double radius = radius_data[i];
    if (radius <= 0.) {
      continue;
    }
    pointing ptg = hmap.pix2ang(i);
    rangeset<int> pixset;
    hmap.query_disc(ptg, radius, pixset);

    double sum = 0.;
    const auto &ranges = pixset.data();
    for (size_t r = 0; r < ranges.size(); r += 2) {
      for (int p = ranges[r]; p < ranges[r + 1]; ++p) {
        if (!valid_pixel[p]) {
          continue;
        }
        sum += hmap[p];
      }
    }
    out(i) = sum;
  }
  return smoothed;
}

py::array_t<double> top_hat_smooth(py::array_t<double> map_in,
                                   py::object radius_arg, double dec_min_rad,
                                   double dec_max_rad) {
  if (py::isinstance<py::float_>(radius_arg) ||
      py::isinstance<py::int_>(radius_arg)) {
    double r = radius_arg.cast<double>();
    return tophat_smooth_fixed(map_in, r, dec_min_rad, dec_max_rad);
  }
  if (py::isinstance<py::array>(radius_arg)) {
    py::array_t<double> rarr = radius_arg.cast<py::array_t<double>>();
    return tophat_smooth_dec_dependent(map_in, rarr, dec_min_rad, dec_max_rad);
  }
  // Should not get here
  throw std::runtime_error("Radius argument must be a number or a Numpy array");
}

PYBIND11_MODULE(top_hat_smooth, m) {
  m.doc() = "HEALPix top-hat smoothing kernel";
  m.def("set_num_threads", &set_opm_threads, py::arg("n"),
        "Set the number of OpenMP threads.");
  m.def("get_num_threads", &get_omp_threads,
        "Get the number of OpenMP threads.");
  m.def(
      "smooth", &top_hat_smooth, py::arg("map_in"), py::arg("radius_rad"),
      py::arg("dec_min_rad"), py::arg("dec_max_rad"),
      "Top-hat smooth a HEALPix RING-ordered map over a disc radius (radians)\n"
      "radius_rad can be a scalar or a Numpy arrayof per-pixel radii "
      "(radians).");
}
