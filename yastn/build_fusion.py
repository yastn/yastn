# SPDX-License-Identifier: Apache-2.0
"""Build the optional SU2xU1 fusion planners in this Python environment."""
import argparse
import importlib.util
import os
from pathlib import Path
import shlex
import subprocess
import sys
import sysconfig
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openmp", action="store_true", help="enable OpenMP for large tables")
    args = parser.parse_args()
    src = Path(__file__).resolve().parent / "tensor" / "_swap_native.cpp"
    out = src.with_name(src.stem + sysconfig.get_config_var("EXT_SUFFIX"))
    torch = importlib.util.find_spec("torch")
    torch_root = Path(torch.origin).parent if torch is not None else None
    if importlib.util.find_spec("pybind11"):
        import pybind11
        include = pybind11.get_include()
    elif torch_root and (torch_root / "include/pybind11/pybind11.h").is_file():
        include = str(torch_root / "include")
    else:
        parser.error("Provide pybind11 headers via pybind11 or torch")
    cmd = shlex.split(os.environ.get("CXX", "c++"))
    cmd += ["-std=c++17", "-O3", "-ffp-contract=off", "-fPIC", "-fvisibility=hidden",
            "-I" + sysconfig.get_path("include"), "-I" + include]
    if sys.platform == "darwin":
        cmd += ["-bundle", "-undefined", "dynamic_lookup"]
        if args.openmp:
            lib = torch_root / "lib" if torch_root else None
            if not lib or not (lib / "libomp.dylib").is_file():
                lib = Path(subprocess.check_output(["brew", "--prefix", "libomp"], text=True).strip()) / "lib"
            cmd += ["-Xpreprocessor", "-fopenmp", "-L" + str(lib), "-Wl,-rpath," + str(lib), "-lomp"]
    else:
        cmd += ["-shared"]
        if args.openmp:
            cmd += ["-fopenmp"]
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        binary = Path(tmp) / out.name
        subprocess.run(cmd + [str(src), "-o", str(binary)], check=True)
        if sys.platform == "darwin" and args.openmp:
            name = subprocess.check_output(["otool", "-D", str(lib / "libomp.dylib")], text=True).splitlines()[1].strip()
            if name.startswith("/") and name != str(lib / "libomp.dylib"):
                subprocess.run(["install_name_tool", "-change", name, str(lib / "libomp.dylib"), str(binary)], check=True)
                subprocess.run(["codesign", "--force", "--sign", "-", str(binary)], check=True)
        binary.replace(out)
    print(out)


if __name__ == "__main__":
    main()
