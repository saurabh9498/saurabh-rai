"""
GPU benchmark: the fused Triton kernel against the PyTorch ways of doing the same lookup.

Compared, at serving batch (128) and a large batch (4,096), 26 features, 128-dim rows,
500k rows per table, IDs drawn uniformly (every lookup a fresh row, the worst case for caches):
  model_fp32_tables   the model's EmbeddingStore: one FP32 lookup per table, then a stack
  torch_int8          gather_dequant_reference in eager PyTorch (several kernels)
  torch_compile_int8  the same function through torch.compile, which can fuse it too
  triton_fused_int8   kernels/embedding_gather.py, one launch
  cuda_cpp_fused_int8 kernels/csrc/gather_dequant_cuda.cu (CUDA C++, 4-byte loads, 16-byte stores)

Reported: median time (triton.testing.do_bench), and effective bandwidth = bytes the
lookup must move (INT8 rows + scales + IDs read, FP32 rows written) / time, against the
GPU's peak memory bandwidth where known. Needs an NVIDIA GPU. Run once on an H100 PCIe; results in results/gpu/.

Run:  python kernels/bench_gather.py --out results/gpu/kernel_bench.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kernels.cuda_ext import load_extension  # noqa: E402
from kernels.embedding_gather import gather_dequant, gather_dequant_reference, quantize_rows, table_offsets  # noqa: E402

PEAK_GBPS = {"L40S": 864, "L4": 300, "A10G": 600, "A100": 2039, "H100 PCIe": 2000, "H100": 3350}   # vendor figures; first match wins, so L40S before L4 and H100 PCIe before H100 (SXM)


def main() -> None:
    import triton.testing
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--rows", type=int, default=500_000)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--features", type=int, default=26)
    args = ap.parse_args()
    assert torch.cuda.is_available(), "needs an NVIDIA GPU"
    dev = "cuda"
    torch.manual_seed(0)
    F, D, R = args.features, args.dim, args.rows
    q = torch.empty(F * R, D, dtype=torch.int8, device=dev)         # built one table at a time,
    scale = torch.empty(F * R, dtype=torch.float32, device=dev)    # so peak memory stays small
    for f in range(F):
        q[f * R:(f + 1) * R], scale[f * R:(f + 1) * R] = quantize_rows(torch.randn(R, D, device=dev))
    off = table_offsets([R] * F, device=dev)
    fp32_tables = [torch.nn.Embedding(R, D).to(dev) for _ in range(F)]
    compiled = torch.compile(gather_dequant_reference, dynamic=False)   # one static kernel per batch size
    try:
        ext = load_extension()
        ext = ext if ext.with_cuda else None
    except Exception as e:                                               # noqa: BLE001 - reported
        print(f"CUDA C++ extension not built: {e!r}"[:300], flush=True)
        ext = None
    name = torch.cuda.get_device_name()
    peak = next((v for k, v in PEAK_GBPS.items() if k in name), None)

    rows, bounds_check_on_gpu = [], None
    for batch in (128, 4096):
        ids = torch.randint(0, R, (batch, F), device=dev)
        ref = gather_dequant_reference(q, scale, off, ids)
        torch.testing.assert_close(gather_dequant(q, scale, off, ids, check_bounds=False), ref, rtol=0, atol=0)
        if ext is not None:
            torch.testing.assert_close(ext.gather_dequant(q, scale, off, ids), ref, rtol=0, atol=0)
            bad = ids.clone()
            bad[0, 0] = R                                     # one past table 0: lands in table 1
            try:
                ext.gather_dequant(q, scale, off, bad, check_bounds=True)
                bounds_check_on_gpu = "FAILED: out-of-table ID accepted"
            except IndexError:
                bounds_check_on_gpu = "ok: out-of-table ID refused on the GPU path"
        moved = batch * F * (D * 1 + 4 + 8 + D * 4)           # int8 row, scale, id, fp32 out
        cases = {
            "model_fp32_tables": lambda: torch.stack([t(ids[:, i]) for i, t in enumerate(fp32_tables)], 1),
            "torch_int8": lambda: gather_dequant_reference(q, scale, off, ids),
            "torch_compile_int8": lambda: compiled(q, scale, off, ids),
            "triton_fused_int8": lambda: gather_dequant(q, scale, off, ids, check_bounds=False),
        }
        if ext is not None:
            cases["cuda_cpp_fused_int8"] = lambda: ext.gather_dequant(q, scale, off, ids)
        with torch.no_grad():
            for label, fn in cases.items():
                ms = triton.testing.do_bench(fn, warmup=50, rep=300, return_mode="median")
                gbps = moved / (ms / 1e3) / 1e9
                rows.append({"batch": batch, "method": label, "median_us": round(ms * 1e3, 2),
                             "effective_GBps": round(gbps, 1),
                             "fraction_of_peak": round(gbps / peak, 3) if peak else None})
                print(json.dumps(rows[-1]), flush=True)
    out = {"gpu": name, "peak_GBps": peak, "cuda_cpp_built": ext is not None,
           "cuda_bounds_check": bounds_check_on_gpu if ext is not None else None, "torch": torch.__version__, "triton": triton.__version__,
           "features": F, "dim": D, "rows_per_table": R, "results": rows,
           "note": "model_fp32_tables reads FP32 rows (4x the bytes); its bandwidth uses the INT8 byte count "
                   "for comparability, so its fraction_of_peak is understated."}
    if args.out:
        pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(args.out).write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    import triton  # noqa: F401
    main()
