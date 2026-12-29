"""
A fused GPU kernel for the bid path's embedding lookup: INT8 hot cache -> FP32 embeddings.

Each bid request carries one ID per sparse feature (26 here). The serving path turns each
(feature, ID) into a row of the hot cache, reads that row, and converts it to floats for
the dense scorer. In the production design the hot cache stores rows as INT8 with one scale
per row (section 2 of the README), so every lookup is: offset + gather + dequantize.

Done with PyTorch operations, that is several GPU kernels with intermediate tensors in
memory between them (offset add, int8 gather, scale gather, multiply), and the model's own
EmbeddingStore is one lookup per table plus a stack - 27 launches per batch. This kernel
does it in one pass: each program instance takes one (request, feature) pair, reads one
INT8 row and its scale, and writes the FP32 row. The work is pure memory traffic, so the
number that matters is effective bandwidth against the GPU's peak.

Written in Triton (OpenAI's Python GPU-kernel language - not NVIDIA's Triton Inference
Server). It runs on an NVIDIA GPU, or on CPU through Triton's interpreter
(TRITON_INTERPRET=1), which is how the tests here check it against PyTorch.

Run the GPU benchmark:  python kernels/bench_gather.py --out results/gpu/kernel_bench.json
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - triton ships with CUDA builds of PyTorch
    triton = None


def quantize_rows(table: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric INT8 per row: row ~= q * scale, scale = max|row| / 127."""
    scale = table.abs().amax(dim=1).clamp(min=1e-12) / 127.0
    q = torch.round(table / scale[:, None]).clamp(-127, 127).to(torch.int8)
    return q, scale.to(torch.float32)


def table_offsets(rows_per_table: list[int], device=None) -> torch.Tensor:
    """Start row of each feature's table inside the one concatenated cache."""
    starts = [0]
    for n in rows_per_table[:-1]:
        starts.append(starts[-1] + n)
    return torch.tensor(starts, dtype=torch.int64, device=device)


def gather_dequant_reference(q: torch.Tensor, scale: torch.Tensor, offsets: torch.Tensor,
                             ids: torch.Tensor) -> torch.Tensor:
    """PyTorch version: [B, F] ids -> [B, F, D] float32. Several kernels on a GPU."""
    rows = ids + offsets[None, :]
    return q[rows].to(torch.float32) * scale[rows][..., None]


if triton is not None:
    @triton.jit
    def _gather_dequant_kernel(q_ptr, scale_ptr, offsets_ptr, ids_ptr, out_ptr,
                               num_features, dim, BLOCK_D: tl.constexpr):
        pair = tl.program_id(0)                     # one (request, feature) pair per program
        feature = pair % num_features
        row = tl.load(ids_ptr + pair) + tl.load(offsets_ptr + feature)
        s = tl.load(scale_ptr + row)
        for start in range(0, dim, BLOCK_D):        # dims beyond BLOCK_D handled in chunks
            col = start + tl.arange(0, BLOCK_D)
            mask = col < dim
            v = tl.load(q_ptr + row * dim + col, mask=mask, other=0).to(tl.float32)
            tl.store(out_ptr + pair * dim + col, v * s, mask=mask)


def gather_dequant(q: torch.Tensor, scale: torch.Tensor, offsets: torch.Tensor, ids: torch.Tensor,
                   check_bounds: bool = True) -> torch.Tensor:
    """Fused version of gather_dequant_reference, one kernel launch for the whole batch."""
    if triton is None:
        raise RuntimeError("triton is not installed")
    assert q.dtype == torch.int8 and q.is_contiguous() and ids.dim() == 2
    batch, num_features = ids.shape
    dim = q.shape[1]
    if check_bounds:                                # the kernel itself does no bounds checks
        sizes = torch.diff(torch.cat([offsets, offsets.new_tensor([q.shape[0]])]))
        if bool((ids < 0).any()) or bool((ids >= sizes[None, :]).any()):
            raise IndexError("an ID is outside its feature's table")
    ids = ids.to(torch.int64).contiguous()
    out = torch.empty(batch, num_features, dim, dtype=torch.float32, device=q.device)
    block = min(triton.next_power_of_2(dim), 256)
    _gather_dequant_kernel[(batch * num_features,)](q, scale, offsets, ids, out,
                                                    num_features, dim, BLOCK_D=block)
    return out
