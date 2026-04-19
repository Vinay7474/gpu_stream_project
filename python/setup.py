"""
setup.py — builds the faststream Python extension.

Uses torch.utils.cpp_extension which handles:
  - finding CUDA toolkit automatically
  - linking against PyTorch's CUDA libraries
  - setting the right -I paths for pybind11 and torch headers

Build:
    pip install pybind11 torch --break-system-packages   # if not already installed
    cd python/
    python setup.py build_ext --inplace

This produces faststream.cpython-3XX-x86_64-linux-gnu.so
in the python/ directory.

Then from the project root:
    python test_stream.py
"""

from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension, BuildExtension
import torch
import os

# Path to the project include/ directory (one level up from python/)
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
include_dir  = os.path.join(project_root, "include")

setup(
    name="faststream",

    ext_modules=[
        CUDAExtension(
            name="faststream",
            sources=[
                "bindings.cpp",   # pure C++ — compiled by gcc
                "kernels.cu",     # CUDA kernel — compiled by nvcc
            ],
            include_dirs=[
                include_dir,        # buffer.h, buffer_pool.h, etc.
            ],
            extra_compile_args={
                "cxx":  ["-O3", "-std=c++17"],
                "nvcc": [
                    "-O3",
                    "--expt-relaxed-constexpr",
                    "-std=c++17",
                ],
            },
            libraries=["cuda", "cudart"],
        )
    ],

    cmdclass={
        "build_ext": BuildExtension
    }
)