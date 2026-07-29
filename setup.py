"""Build the small optional native candidate-scoring extension."""

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup


setup(
    ext_modules=[
        Pybind11Extension(
            "adaptive_resource_lab._native",
            ["src/adaptive_resource_lab/native/selection.cpp"],
            cxx_std=17,
            optional=True,
        )
    ],
    cmdclass={"build_ext": build_ext},
)
