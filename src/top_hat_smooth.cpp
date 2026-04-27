/**
 * @file
 * @brief Top-hat smoother for the aru-like package
 */

#include <healpix_base.h>
#include <healpix_cxx/healpix_map.h>
#include <healpix_cxx/healpix_tables.h>
#include <healpix_cxx/pointing.h>
#include <healpix_cxx/rangeset.h>
#include <pybind11/cast.h>
#include <pybind11/detail/common.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <omp.h>
#include <pybind11/pytypes.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace py = pybind11;

const double UNSEEN = Healpix_undef;

constexpr double dec_to_theta(double dec_rad) { return M_PI_2 - dec_rad; }
constexpr double theta_to_dec(double theta) { return M_PI_2 - theta; }

void set_omp_threads(int n) {
  if (n > 0) {
    omp_set_num_threads(n);
  }
}

int get_omp_threads() { return omp_get_max_threads(); }

[[nodiscard]] inline int validate_nside(int npix) {
  const int nside = static_cast<int>(std::round(std::sqrt(npix / 12.)));
  if (12 * nside * nside != npix) {
    throw std::runtime_error("Input size does not correspond to a full HEALPix map!");
  }
  return nside;
}

[[nodiscard]] py::array_t<double> tophat_smooth_fixed(py ::array_t<double> map_in,
                                                      double radius_rad,
                                                      double dec_min_rad,
                                                      double dec_max_rad) {
  if (radius_rad <= 0.) {
    throw std::runtime_error("Radius must be positive");
  }

  // NOTE: order is swapped because theta = pi/2 - dec
  const double theta_max = dec_to_theta(dec_min_rad);
  const double theta_min = dec_to_theta(dec_max_rad);

  auto in         = map_in.request();
  const int npix  = static_cast<int>(in.size);
  const int nside = validate_nside(npix);

  const double *data = static_cast<const double *>(in.ptr);
  Healpix_Base hbase(nside, RING, SET_NSIDE);

  // parallel writes to vector<bool> are a data race (adjacent bits share a byte)
  std::vector<uint8_t> valid_pixel(npix, 0);
#pragma omp parallel for
  for (int i = 0; i < npix; ++i) {
    double theta   = hbase.pix2ang(i).theta;
    valid_pixel[i] = (theta >= theta_min && theta <= theta_max) ? 1 : 0;
  }

  py::array_t<double> smoothed(npix);
  auto out_counts = smoothed.mutable_unchecked<1>();
  std::fill(out_counts.mutable_data(0), out_counts.mutable_data(0) + npix, UNSEEN);

  rangeset<int> pixset;
#pragma omp parallel for schedule(dynamic, 64) private(pixset)
  for (int i = 0; i < npix; ++i) {
    if (!valid_pixel[i]) {
      continue;
    }

    pointing ptg = hbase.pix2ang(i);
    hbase.query_disc(ptg, radius_rad, pixset);

    double sum         = 0.;
    const auto &ranges = pixset.data();
    for (std::size_t r = 0; r < ranges.size(); r += 2) {
      for (int p = ranges[r]; p < ranges[r + 1]; ++p) {
        if (!valid_pixel[p]) {
          continue;
        }
        sum += data[p];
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
[[nodiscard]] py::array_t<double>
tophat_smooth_dec_dependent(py ::array_t<double> map_in, py::array_t<double> radius_map,
                            double dec_min_rad, double dec_max_rad) {
  const double theta_min = dec_to_theta(dec_max_rad);
  const double theta_max = dec_to_theta(dec_min_rad);

  auto in         = map_in.request();
  auto rad_in     = radius_map.request();
  const int npix  = static_cast<int>(in.size);
  const int nside = validate_nside(npix);

  if (rad_in.size != static_cast<std::size_t>(npix)) {
    throw std::runtime_error("radius map must have the same size as original map");
  }

  Healpix_Base hbase(nside, RING, SET_NSIDE);
  const double *data        = static_cast<const double *>(in.ptr);
  const double *radius_data = static_cast<const double *>(rad_in.ptr);

  std::vector<uint8_t> valid_pixel(npix, 0);
#pragma omp parallel for
  for (int i = 0; i < npix; ++i) {
    double theta   = hbase.pix2ang(i).theta;
    valid_pixel[i] = (theta >= theta_min && theta <= theta_max) ? 1 : 0;
  }

  py::array_t<double> smoothed(npix);
  auto out = smoothed.mutable_unchecked<1>();
  std::fill(out.mutable_data(0), out.mutable_data(0) + npix, UNSEEN);

  rangeset<int> pixset;
#pragma omp parallel for schedule(dynamic, 64) private(pixset)
  for (int i = 0; i < npix; ++i) {
    if (!valid_pixel[i]) {
      continue;
    }

    double radius = radius_data[i];
    if (radius <= 0.) {
      continue;
    }
    pointing ptg = hbase.pix2ang(i);
    hbase.query_disc(ptg, radius, pixset);

    double sum         = 0.;
    const auto &ranges = pixset.data();
    for (std::size_t r = 0; r < ranges.size(); r += 2) {
      for (int p = ranges[r]; p < ranges[r + 1]; ++p) {
        if (!valid_pixel[p]) {
          continue;
        }
        sum += data[p];
      }
    }
    out(i) = sum;
  }
  return smoothed;
}

[[nodiscard]] py::array_t<double> top_hat_smooth(py::array_t<double> map_in,
                                                 py::object radius_arg,
                                                 double dec_min_rad, double dec_max_rad) {
  if (py::isinstance<py::float_>(radius_arg) || py::isinstance<py::int_>(radius_arg)) {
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
  m.def("set_num_threads", &set_omp_threads, py::arg("n"),
        "Set the number of OpenMP threads.");
  m.def("get_num_threads", &get_omp_threads, "Get the number of OpenMP threads.");
  m.def("smooth", &top_hat_smooth, py::arg("map_in"), py::arg("radius_rad"),
        py::arg("dec_min_rad"), py::arg("dec_max_rad"),
        "Top-hat smooth a HEALPix RING-ordered map over a disc radius (radians)\n"
        "radius_rad can be a scalar or a Numpy arrayof per-pixel radii "
        "(radians).");
}
