"""The fused INT8 gather + dequantize kernel against plain PyTorch, on CPU via Triton's interpreter."""
from __future__ import annotations

import os
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]

CHECK = r"""
import sys, torch
sys.path.insert(0, %r)
from kernels.embedding_gather import gather_dequant, gather_dequant_reference, quantize_rows, table_offsets
torch.manual_seed(0)
for rows, dim, batch in (([50, 7, 300], 64, 5), ([10] * 26, 100, 3), ([1000], 300, 1)):
    table = torch.randn(sum(rows), dim) * torch.logspace(-2, 1, sum(rows))[:, None]   # varied row scales
    q, scale = quantize_rows(table)
    off = table_offsets(rows)
    ids = torch.stack([torch.randint(0, n, (batch,)) for n in rows], dim=1)
    ids[0] = torch.tensor([n - 1 for n in rows])                                      # last row of every table
    got, ref = gather_dequant(q, scale, off, ids), gather_dequant_reference(q, scale, off, ids)
    assert got.shape == (batch, len(rows), dim) and got.dtype == torch.float32
    torch.testing.assert_close(got, ref, rtol=0, atol=0)                               # bit-identical
    exact = table[ids + off[None, :]]
    assert ((got - exact).abs() <= scale[ids + off[None, :]][..., None] / 2 + 1e-6).all()   # within half a step
try:
    gather_dequant(q, scale, off, torch.tensor([[1000]]))
    raise AssertionError("out-of-range ID accepted")
except IndexError:
    pass
print("ok")
"""


def test_fused_kernel_matches_pytorch_bit_for_bit():
    pytest.importorskip("triton")
    env = {**os.environ, "TRITON_INTERPRET": "1"}
    r = subprocess.run([sys.executable, "-c", CHECK % str(ROOT)], env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stderr[-2000:]


def test_cpp_extension_cpu_build_matches_pytorch_bit_for_bit():
    """kernels/csrc/: the C++ version compiled here (CPU); the CUDA kernel needs nvcc and a GPU."""
    import shutil
    if not (shutil.which("c++") and shutil.which("ninja")):
        pytest.skip("needs a C++ compiler and ninja")
    import torch
    sys.path.insert(0, str(ROOT))
    from kernels.cuda_ext import load_extension
    from kernels.embedding_gather import gather_dequant_reference, quantize_rows, table_offsets
    ext = load_extension()
    torch.manual_seed(0)
    for rows, dim, batch in (([50, 7, 300], 64, 5), ([10] * 26, 100, 3), ([5], 1, 2)):
        q, scale = quantize_rows(torch.randn(sum(rows), dim))
        off = table_offsets(rows)
        ids = torch.stack([torch.randint(0, n, (batch,)) for n in rows], dim=1)
        ids[0] = torch.tensor([n - 1 for n in rows])
        torch.testing.assert_close(ext.gather_dequant(q, scale, off, ids),
                                   gather_dequant_reference(q, scale, off, ids), rtol=0, atol=0)
    with pytest.raises(RuntimeError):
        ext.gather_dequant(q, scale, off, torch.tensor([[99]]))


def test_cpp_extension_bounds_check_catches_an_id_past_its_own_table():
    """check_bounds runs before dispatch, so the CPU build tests the same check the GPU path uses."""
    import shutil
    if not (shutil.which("c++") and shutil.which("ninja")):
        pytest.skip("needs a C++ compiler and ninja")
    import torch
    sys.path.insert(0, str(ROOT))
    from kernels.cuda_ext import load_extension
    from kernels.embedding_gather import quantize_rows, table_offsets
    ext = load_extension()
    rows = [10, 20]
    q, scale = quantize_rows(torch.randn(sum(rows), 8))
    off = table_offsets(rows)
    spill = torch.tensor([[12, 0]])      # ID 12 is past table 0's 10 rows but lands on row 12 (table 1)
    ext.gather_dequant(q, scale, off, spill)                               # unchecked: silently wrong row
    for bad in (spill, torch.tensor([[0, -1]]), torch.tensor([[0, 20]])):
        with pytest.raises(IndexError, match="outside its feature's table"):
            ext.gather_dequant(q, scale, off, bad, check_bounds=True)
    ok = torch.tensor([[9, 19], [0, 0]])
    torch.testing.assert_close(ext.gather_dequant(q, scale, off, ok, check_bounds=True),
                               ext.gather_dequant(q, scale, off, ok), rtol=0, atol=0)
