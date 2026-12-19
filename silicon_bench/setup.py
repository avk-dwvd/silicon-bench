"""Prepare Apple Silicon backends in the Python environment running this command."""

from __future__ import annotations

import argparse
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

COREML_VERSION = "9.0"
NATIVE_MODULES = ("libcoremlpython.so", "libmilstoragepython.so")


def run(args: list[str], **kwargs) -> None:
    subprocess.run(args, check=True, **kwargs)


def native_bindings_work() -> bool:
    """Check in a fresh interpreter so a failed native import is not cached."""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import coremltools.libcoremlpython, coremltools.libmilstoragepython",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return result.returncode == 0


def build_native_bindings() -> None:
    """Build Core ML Tools bindings for this interpreter and install them locally."""
    if not shutil.which("git"):
        raise RuntimeError("Git is required to build Core ML Tools native bindings")
    if not shutil.which("xcode-select"):
        raise RuntimeError("Xcode Command Line Tools are required")
    run(["xcode-select", "-p"], stdout=subprocess.DEVNULL)
    spec = importlib.util.find_spec("coremltools")
    if spec is None or spec.origin is None:
        raise RuntimeError(
            "Core ML Tools was not installed into this Python environment"
        )
    destination = Path(spec.origin).resolve().parent
    include = sysconfig.get_path("include")
    libdir = sysconfig.get_config_var("LIBDIR")
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    if not include or not libdir:
        raise RuntimeError("Cannot locate the active Python headers and library")
    python_library = Path(libdir) / f"libpython{version}.dylib"
    if not Path(include).is_dir() or not python_library.is_file():
        raise RuntimeError(
            f"Python headers or shared library not found for {sys.executable}: "
            f"{include}, {python_library}"
        )
    cmake = Path(sys.executable).parent / "cmake"
    if not cmake.is_file():
        raise RuntimeError(f"CMake executable not found at {cmake}")
    with tempfile.TemporaryDirectory(prefix="silicon-bench-coreml-build-") as tmp:
        source = Path(tmp) / "coremltools"
        build = source / "build"
        run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--branch",
                COREML_VERSION,
                "https://github.com/apple/coremltools.git",
                str(source),
            ]
        )
        env = os.environ.copy()
        env["PATH"] = (
            str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
        )
        run(
            [
                str(cmake),
                "-S",
                str(source),
                "-B",
                str(build),
                f"-DPYTHON_EXECUTABLE={sys.executable}",
                f"-DPYTHON_INCLUDE_DIRS={include}",
                f"-DPYTHON_LIBRARY={python_library}",
                "-DCMAKE_BUILD_TYPE=Release",
                "-DCMAKE_POLICY_VERSION_MINIMUM=3.5",
            ],
            env=env,
        )
        run(
            [
                str(cmake),
                "--build",
                str(build),
                "--parallel",
                str(os.cpu_count() or 4),
                "--target",
                "coremlpython",
                "milstoragepython",
            ],
            env=env,
        )
        for name in NATIVE_MODULES:
            artifact = source / "coremltools" / name
            if not artifact.is_file():
                raise RuntimeError(f"Core ML build did not produce {artifact}")
        for name in NATIVE_MODULES:
            shutil.copy2(source / "coremltools" / name, destination / name)
    if not native_bindings_work():
        raise RuntimeError("Built Core ML native bindings could not be imported")


def setup() -> None:
    if sys.platform != "darwin" or platform.machine() != "arm64":
        raise RuntimeError("Apple backend setup requires macOS on Apple Silicon")
    print(f"Preparing Apple backends in {sys.executable}", flush=True)
    run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "numpy>=1.26",
            "mlx>=0.20",
            f"coremltools=={COREML_VERSION}",
        ]
    )
    run([sys.executable, "-c", "import numpy; import mlx.core"])
    if native_bindings_work():
        print("Core ML native bindings already available; no build needed.")
        return
    print("Core ML native bindings are missing or unusable; building them.", flush=True)
    run([sys.executable, "-m", "pip", "install", "cmake", "setuptools"])
    build_native_bindings()
    print("Apple backends are ready.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        setup()
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"Setup failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
