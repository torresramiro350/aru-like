#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;

double sum_array(py::array_t<double> arr) {
  auto buf = arr.request();
  double *ptr = static_cast<double *>(buf.ptr);
  double sum = 0.;
  for (size_t i = 0; i < buf.size; i++) {
    sum += ptr[i];
  }
  return sum;
}

PYBIND11_MODULE(my_smoothing, m) {
  m.def("sum_array", &sum_array, "Sum a numpy array of doubles");
}
