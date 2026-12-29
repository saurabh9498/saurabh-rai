"""
INT8 quantization of the exported dense scorer, the TensorRT 10 way: explicit Q/DQ nodes.

TensorRT 8.6 calibrated INT8 inside the engine build (build/calibrator.py). TensorRT 10
deprecates that; the supported path is to insert QuantizeLinear/DequantizeLinear pairs into
the ONNX graph first, with NVIDIA TensorRT Model Optimizer (modelopt), and let TensorRT build
an engine that follows them. This runs on CPU (calibration through ONNX Runtime), so the
INT8 graph and its agreement with FP32 are checked here; the GPU only builds and benchmarks
(build/gpu_build_and_bench.sh).

Calibration data: batches of (dense features, embeddings) from the model's own synthetic
traffic. In production it is a few thousand real bid requests sampled across the day.

Agreement is measured against the FP32 graph on separate synthetic batches: the largest
change in predicted click probability, and how often the INT8 model ranks a pair of
requests in the same order as FP32 (ranking is what an auction uses).

Run:  python model/export_onnx.py && python build/quantize_onnx.py --out results/int8_agreement.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
from dlrm import DLRM, synthetic_batch  # noqa: E402


def batches(n: int, batch: int, seed: int) -> dict[str, np.ndarray]:
    """(dense, embeddings) exactly as the serving path feeds the engine."""
    torch.manual_seed(0)                      # same weights as model/export_onnx.py
    model = DLRM().eval()
    dense, sparse = synthetic_batch(model.cfg, batch=n * batch, seed=seed)
    with torch.no_grad():
        emb = model.embeddings(sparse)
    return {"dense": dense.numpy().astype(np.float32), "embeddings": emb.numpy().astype(np.float32)}


def pairwise_order_agreement(a: np.ndarray, b: np.ndarray, pairs: int = 200_000, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    i, j = rng.integers(0, len(a), pairs), rng.integers(0, len(a), pairs)
    keep = a[i] != a[j]
    return float(np.mean(np.sign(a[i] - a[j])[keep] == np.sign(b[i] - b[j])[keep]))


def main() -> None:
    from modelopt.onnx.quantization import quantize
    import onnxruntime as ort

    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default=str(ROOT / "artifacts" / "dense_scorer.onnx"))
    ap.add_argument("--int8", default=str(ROOT / "artifacts" / "dense_scorer.int8.onnx"))
    ap.add_argument("--method", default="entropy", choices=("entropy", "max"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cal = batches(n=32, batch=64, seed=1)                 # 2,048 calibration requests
    quantize(onnx_path=args.onnx, quantize_mode="int8", calibration_data=cal,
             calibration_method=args.method, output_path=args.int8, high_precision_dtype="fp32",
             op_types_to_quantize=["Gemm", "MatMul"],
             # Without shapes, modelopt assumes batch 1, treats every layer as a GEMV that
             # cannot use Tensor Cores, and leaves it in FP32. Serving batches are 32-128.
             calibration_shapes="dense:64x13,embeddings:64x26x64")

    test = batches(n=1, batch=20_000, seed=2)              # separate requests for scoring
    run = lambda path: ort.InferenceSession(path, providers=["CPUExecutionProvider"]).run(  # noqa: E731
        None, test)[0].ravel()
    fp32, int8 = run(args.onnx), run(args.int8)
    import onnx
    g = onnx.load(args.int8).graph
    result = {
        "method": args.method, "calibration_requests": len(cal["dense"]), "test_requests": len(fp32),
        "qdq_nodes": sum(n.op_type == "QuantizeLinear" for n in g.node),
        "max_abs_click_prob_change": round(float(np.abs(fp32 - int8).max()), 5),
        "mean_abs_click_prob_change": round(float(np.abs(fp32 - int8).mean()), 6),
        "pairwise_order_agreement": round(pairwise_order_agreement(fp32, int8), 5),
        "note": "Agreement with FP32 on synthetic requests through ONNX Runtime's Q/DQ emulation (CPU). "
                "Accuracy on real traffic and TensorRT's own INT8 kernels are measured on the GPU.",
    }
    print(json.dumps(result, indent=2))
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
