"""
Builds and loads the C++/CUDA extension in kernels/csrc/ (compiled on first use, cached).

With a CUDA compiler (nvcc) and a GPU, it builds the CUDA kernel; without, it builds only the
CPU version, which is what the tests here check. `torch.utils.cpp_extension.load` needs a
C++ compiler and ninja.
"""
from __future__ import annotations

import pathlib
import shutil

import torch
from torch.utils.cpp_extension import load

CSRC = pathlib.Path(__file__).resolve().parent / "csrc"


def load_extension(verbose: bool = False):
    with_cuda = torch.cuda.is_available() and shutil.which("nvcc") is not None
    sources = [str(CSRC / "gather_dequant.cpp")]
    if with_cuda:
        sources.append(str(CSRC / "gather_dequant_cuda.cu"))
    ext = load(name="gather_dequant_ext" + ("_cuda" if with_cuda else "_cpu"), sources=sources,
               extra_cflags=["-O3"] + (["-DWITH_CUDA"] if with_cuda else []),
               extra_cuda_cflags=["-O3", "-DWITH_CUDA"], verbose=verbose)
    ext.with_cuda = with_cuda
    return ext
