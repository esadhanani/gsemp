import sys

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

# -fcx-limited-range: multiply complex numbers by the textbook formula, without
# the fallback for infinities that the C++ standard asks for. The results are
# the same for finite numbers and the kernel is several times faster.
flags = [] if sys.platform == "win32" else ["-O3", "-fcx-limited-range"]

setup(
    ext_modules=[
        Pybind11Extension(
            "gsemp._core",
            ["src/gsemp/_core.cpp"],
            cxx_std=17,
            extra_compile_args=flags,
        )
    ],
    cmdclass={"build_ext": build_ext},
)
