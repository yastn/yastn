"""Compatibility entry point for builds from a source checkout."""
from pathlib import Path
import runpy

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "yastn/build_fusion.py"), run_name="__main__")
