from pathlib import Path

import pybind11
from setuptools import Extension, setup

aru_like = Path("aru_like")
ext_modules = [
    Extension(
        name="my_smoothing",
        sources=[aru_like / "smoothing/include/smoothing.cpp"],
        include_dirs=[pybind11.get_include()],
        language="c++",
        extra_compile_args=["-std=c++17"],
    )
]

setup(ext_modules=ext_modules)
