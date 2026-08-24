#!/usr/bin/env python3

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension


setup(
    name="correlation_cuda",
    ext_modules=[
        CUDAExtension(
            name="correlation_cuda",
            sources=[
                "correlation_cuda.cc",
                "correlation_cuda_kernel.cu",
            ],
            extra_compile_args={
                "cxx": [
                    "-O3",
                    "-std=c++17",
                ],
                "nvcc": [
                    "-O3",
                ],
            },
        )
    ],
    cmdclass={
        "build_ext": BuildExtension.with_options(
            use_ninja=True
        )
    },
)
