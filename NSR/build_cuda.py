"""Shared build step for the CUDA libraries of the NSR GPU implementations.

Compile every ``.cu`` file that has a Python loader into ``NSR/lib*.so`` with the flags the
libraries in the repository were built with (sm_86, CUDA 13.0):

    .venv/bin/python NSR/build_cuda.py            # build all
    .venv/bin/python NSR/build_cuda.py dynamic    # only nsr_dynamic_scalable.cu
    .venv/bin/python NSR/build_cuda.py --list

The compilation is done into a temporary file which replaces the library only when nvcc succeeds,
so a failed build never leaves a broken ``.so`` next to the Python code.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TARGETS = {
    "dynamic": ("nsr_dynamic_scalable.cu", "libnsr_dynamic_scalable.so"),
    "scalable": ("nsr_scalable_kernels.cu", "libnsr_scalable.so"),
    "gpu": ("nsr_gpu_kernels.cu", "libnsr_gpu.so"),
    "kernels": ("nsr_kernels.cu", "libnsr_kernels.so"),
}


def find_nvcc() -> str:
    for cand in (shutil.which("nvcc"), "/usr/local/cuda/bin/nvcc", "/usr/local/cuda-13.0/bin/nvcc"):
        if cand and Path(cand).exists():
            return cand
    raise FileNotFoundError("nvcc not found; install the CUDA toolkit or add it to PATH")


def build(name: str, arch: str = "sm_86") -> Path:
    src, lib = TARGETS[name]
    nvcc = find_nvcc()
    out = HERE / lib
    with tempfile.TemporaryDirectory() as tmp:
        tmp_out = Path(tmp) / lib
        cmd = [nvcc, "-O3", f"-arch={arch}", "-std=c++17", "-diag-suppress", "780",
               "-shared", "-Xcompiler", "-fPIC", str(HERE / src), "-o", str(tmp_out)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            sys.stderr.write(proc.stderr)
            raise SystemExit(f"nvcc failed for {src} (exit {proc.returncode})")
        shutil.copy2(tmp_out, out)
    return out


def main(argv: list[str]) -> int:
    if "--list" in argv:
        for key, (src, lib) in TARGETS.items():
            print(f"{key:10s} {src} -> {lib}")
        return 0
    arch = "sm_86"
    names = [a for a in argv if not a.startswith("--")]
    if "--arch" in argv:
        arch = argv[argv.index("--arch") + 1]
        names = [a for a in names if a != arch]
    if not names:
        names = list(TARGETS)
    for name in names:
        if name not in TARGETS:
            raise SystemExit(f"unknown target {name!r}; choose from {sorted(TARGETS)}")
        out = build(name, arch)
        print(f"built {out.name} ({out.stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
