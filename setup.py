"""Compile libcospart.so when the package is installed.

ctypes loads a fixed filename next to ``_native.py``. The Makefile writes
that file; this command copies it into the wheel under the same name.
"""

import shutil
import subprocess
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

ROOT = Path(__file__).resolve().parent
LIBRARY = ROOT / "src" / "cospart" / "libcospart.so"
EXT_NAME = "cospart.libcospart"


def compile_native() -> None:
    subprocess.check_call(["make"], cwd=str(ROOT))
    if not LIBRARY.is_file():
        raise RuntimeError(f"make did not write {LIBRARY}")


class BuildExt(build_ext):
    def build_extension(self, ext):
        compile_native()
        dest = Path(self.get_ext_fullpath(ext.name))
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.resolve() != LIBRARY.resolve():
            shutil.copy2(LIBRARY, dest)

    def get_ext_filename(self, fullname):
        # distutils passes only the last component ("libcospart") and joins
        # the package path itself. setuptools' inplace copy passes the dotted
        # name ("cospart.libcospart") and joins that with build_lib.
        parts = fullname.split(".")
        if parts[-1] != "libcospart":
            return super().get_ext_filename(fullname)
        filename = "libcospart.so"
        if len(parts) == 1:
            return filename
        return str(Path(*parts[:-1]) / filename)


setup(
    ext_modules=[
        Extension(
            EXT_NAME,
            sources=["cpp/halo_prop.cpp", "cpp/galaxy_prop.cpp", "cpp/environment.cpp"],
            language="c++",
        )
    ],
    cmdclass={"build_ext": BuildExt},
)
