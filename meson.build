project(
  'aru_like',
  'cpp',
  version: '0.1.0',
  meson_version: '>=1.1.0',
  default_options: ['cpp_std=c++23', 'warning_level=3', 'buildtype=release'],
)

healpix_dep = dependency('healpix_cxx', method: 'pkg-config', required: true)
cfitsio_dep = dependency('cfitsio', method: 'pkg-config', required: true)
pybind11_dep = dependency('pybind11', required: true)
open_mp_dep = dependency('openmp', required: true)

py = import('python').find_installation(pure: false)
py_dep = py.dependency()

if get_option('buildtype') == 'release'
  extra_flags = get_option('extra_opt_flags')
  if get_option('march_native')
    extra_flags += ['-march=native']
  endif
endif
extra_flags += ['-D_GLIBCXX_ASSERTIONS=0']
add_project_arguments(extra_flags, language: 'cpp')

top_hat_smooth = py.extension_module(
  'top_hat_smooth',
  'src/top_hat_smooth.cpp',
  dependencies: [healpix_dep, cfitsio_dep, pybind11_dep, py_dep, open_mp_dep],
  install: true,
  install_dir: py.get_install_dir() / 'aru_like',
  override_options: ['buildtype=release'],
)

install_subdir(
  'src/aru_like',
  install_dir: py.get_install_dir(),
  exclude_directories: ['__pycache__', '.pytest_cache', '.mypy_cache', '.ruff_cache'],
  exclude_files: ['*.pyc', '*.pyo', '.DS_Store'],
)
