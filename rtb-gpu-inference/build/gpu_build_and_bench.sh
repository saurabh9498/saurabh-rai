#!/usr/bin/env bash
# Build the dense scorer into TensorRT engines and benchmark them behind Triton, on one
# NVIDIA GPU. Run once on an NVIDIA H100 PCIe; results in results/gpu/.
#
# Needs: Linux, an NVIDIA GPU (the design targets an A10G; an L4 also works), the NVIDIA
# driver, Docker with the NVIDIA Container Toolkit, Python 3.11+. Run from rtb-gpu-inference/:
#     bash build/gpu_build_and_bench.sh
# Writes results/gpu/: the kernel benchmark, trtexec logs for FP16 and INT8, perf_analyzer
# CSVs, GPU details.
set -euo pipefail
cd "$(dirname "$0")/.."

REL=24.08                                    # one NGC release for TensorRT and Triton, so
TRT_IMAGE=nvcr.io/nvidia/tensorrt:$REL-py3   # the engine is built by the same TensorRT that
TRITON_IMAGE=nvcr.io/nvidia/tritonserver:$REL-py3            # serves it (TensorRT 10.3)
SDK_IMAGE=nvcr.io/nvidia/tritonserver:$REL-py3-sdk
PYTORCH_IMAGE=nvcr.io/nvidia/pytorch:$REL-py3         # has nvcc, ninja and Triton
OUT=results/gpu
mkdir -p "$OUT" serving/model_repository/dlrm_dense/1 .home

pip install -q -r requirements.txt "nvidia-modelopt[onnx]"       # brings onnxruntime
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader > "$OUT/gpu.txt"
# The fused INT8 gather + dequantize kernels (Triton language and CUDA C++) against PyTorch.
# Run in NVIDIA's PyTorch container, which has the CUDA compiler the C++ extension needs.
# The container runs as your user ID, which it has no name for; torch.compile asks for a user
# name to place its cache, so give it one (USER) and a cache folder it can write to.
docker run --rm --gpus all --ipc host --user "$(id -u):$(id -g)" -v "$PWD":/w -w /w \
    -e HOME=/w/.home -e TORCH_EXTENSIONS_DIR=/w/.torch_ext -e TRITON_CACHE_DIR=/w/.triton \
    -e TORCHINDUCTOR_CACHE_DIR=/w/.triton/inductor -e USER="$(id -un)" \
    "$PYTORCH_IMAGE" python kernels/bench_gather.py --out "$OUT/kernel_bench.json" > "$OUT/kernel_bench.log" 2>&1 \
    || echo "kernel benchmark failed (see $OUT/kernel_bench.log)"

python model/export_onnx.py
python build/quantize_onnx.py --out "$OUT/int8_agreement.json"        # Q/DQ INT8 graph


# Batch 1 to 128, tuned for 64: the range Triton's dynamic batcher sends (config.pbtxt).
SHAPES="--minShapes=dense:1x13,embeddings:1x26x64 --optShapes=dense:64x13,embeddings:64x26x64 \
--maxShapes=dense:128x13,embeddings:128x26x64 --shapes=dense:64x13,embeddings:64x26x64"
docker run --rm --gpus all --user "$(id -u):$(id -g)" -v "$PWD":/w -w /w "$TRT_IMAGE" bash -c "
  set -e
  trtexec --onnx=artifacts/dense_scorer.onnx --fp16 $SHAPES \
      --saveEngine=artifacts/dense_scorer.fp16.plan > $OUT/trtexec_fp16.log 2>&1
  trtexec --onnx=artifacts/dense_scorer.int8.onnx --int8 --fp16 $SHAPES \
      --saveEngine=serving/model_repository/dlrm_dense/1/model.plan > $OUT/trtexec_int8.log 2>&1
"

# Serve the INT8 engine with the repo's Triton config and measure end to end: one request
# per client, so the dynamic batcher does the batching, at rising concurrency.
docker rm -f triton-rtb >/dev/null 2>&1 || true
docker run -d --name triton-rtb --gpus all --net host \
    -v "$PWD/serving/model_repository":/models "$TRITON_IMAGE" \
    tritonserver --model-repository=/models > /dev/null
trap 'docker logs triton-rtb > "$OUT/triton.log" 2>&1 || true; docker rm -f triton-rtb >/dev/null 2>&1 || true' EXIT
for i in $(seq 1 60); do curl -sf localhost:8000/v2/models/dlrm_dense/ready && break; sleep 5; done
curl -sf localhost:8000/v2/models/dlrm_dense/ready || { echo "Triton did not load the model"; exit 1; }
for c in 1 4 16 64; do
  docker run --rm --net host --user "$(id -u):$(id -g)" -v "$PWD/$OUT":/out "$SDK_IMAGE" \
      perf_analyzer -m dlrm_dense -u localhost:8001 -i grpc -b 1 --concurrency-range "$c" \
      --percentile=99 --measurement-interval 5000 -f "/out/perf_c$c.csv" > "$OUT/perf_c$c.txt" 2>&1 \
      || echo "perf_analyzer failed at concurrency $c (see $OUT/perf_c$c.txt)"
done
echo "done: $OUT/"
