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

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace py = pybind11;

constexpr double UNSEEN = -1.6375e30;

inline double dec_to_theta(double dec_rad) { return M_PI_2 - dec_rad; }
inline double theta_to_dec(double theta) { return M_PI_2 - theta; }

py::array_t<double> tophat_smooth(py ::array_t<double> map_in,
                                  double radius_rad, double dec_min_rad,
                                  double dec_max_rad) {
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
    int i = pixels[idx];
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

PYBIND11_MODULE(top_hat_smooth, m) {
  m.doc() = "HEALPix top-hat smoothing kernel";
  m.def(
      "smooth_skymaps", &tophat_smooth, py::arg("map_in"),
      py::arg("radius_rad"), py::arg("dec_min_rad"), py::arg("dec_max_rad"),
      "Top-hat smooth a HEALPix RING-ordered map over a disc radius (radians)");
}
