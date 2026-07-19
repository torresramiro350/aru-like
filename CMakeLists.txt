cmake_minimum_required(VERSION 3.25)
project(aru_like CXX)

set(CMAKE_CXX_STANDARD 17)
set(PYBIND11_FINDPYTHON ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(PkgConfig REQUIRED)
pkg_check_modules(HEALPIX REQUIRED IMPORTED_TARGET healpix_cxx)
pkg_check_modules(CFITSIO REQUIRED IMPORTED_TARGET cfitsio)

find_package(pybind11 REQUIRED)

find_package(OpenMP REQUIRED)

pybind11_add_module(top_hat_smooth src/top_hat_smooth.cpp)

target_link_libraries(
    top_hat_smooth
    PRIVATE PkgConfig::HEALPIX PkgConfig::CFITSIO OpenMP::OpenMP_CXX
)

target_compile_options(
    top_hat_smooth
    PRIVATE $<$<CONFIG:Release>:-O3 -march=native>
)

install(TARGETS top_hat_smooth DESTINATION aru_like)
