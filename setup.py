"""Optional WIFF, Agilent and mzML accelerators. Interpreted development remains supported."""
from pathlib import Path
import runpy
import sys

from setuptools import Extension, setup

libdeflate = Path("Sources/KmzConvertCore/vendor/libdeflate")
minimum = runpy.run_path("Sources/KmzCore/kmzcore/version.py")["MINIMUM_MACOS"]
deployment = [f"-mmacosx-version-min={minimum}"] if sys.platform == "darwin" else []

# Contraction would change float rounding; the native results must equal NumPy's.
setup(ext_modules=[
    Extension("kmzconvert_core._native", ["Sources/KmzConvertCore/kmzconvert_core/_native.c",
              *sorted(str(p) for p in libdeflate.rglob("*.c"))], optional=True,
              include_dirs=[str(libdeflate)], depends=sorted(str(p) for p in libdeflate.rglob("*.h")),
              extra_compile_args=["-ffp-contract=off", *deployment], extra_link_args=deployment),
    Extension("kmzconvert_core._agilent", ["Sources/KmzConvertCore/kmzconvert_core/_agilent.c"], optional=True),
    Extension("kmzviewer._native", ["Apps/KmzViewer/kmzviewer/_native.c"], libraries=["z"], optional=True),
])
