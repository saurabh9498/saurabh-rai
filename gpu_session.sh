#!/usr/bin/env bash
# One GPU rental, three projects (four runs). Runs the GPU parts this repo cannot run on CPU, then packs
# every result into gpu_results.tgz. Each part is independent and gets its own Python
# environment: one failing does not stop the others, and its log says why.
#
# Needs: Ubuntu 24.04 (or any Linux with Python 3.11+), one NVIDIA GPU with 24 GB (an L4 is
# the safer choice: it supports an FP8 KV cache natively; an A10G also works), NVIDIA driver
# 580 or newer (the CUDA 13 PyTorch build that vLLM 0.33 pins needs it), Docker with the
# NVIDIA Container Toolkit, about 100 GB of free disk. About 2 hours.
#     git clone https://github.com/saurabh9498/saurabh-rai && cd saurabh-rai && bash gpu_session.sh
# Run once on an NVIDIA H100 PCIe (driver 580, Ubuntu 24.04): all four parts in about 50 minutes.
set -uo pipefail
cd "$(dirname "$0")"

nvidia-smi > /dev/null || { echo "no NVIDIA GPU visible"; exit 1; }
driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
[ "${driver%%.*}" -ge 580 ] || { echo "NVIDIA driver $driver is older than 580; pick an image with a newer driver"; exit 1; }
PY=$(command -v python3.12 || command -v python3.11 || true)
[ -n "$PY" ] || { echo "needs Python 3.11 or newer (Ubuntu 24.04 ships 3.12)"; exit 1; }
$PY -m venv --help > /dev/null 2>&1 || { echo "install the venv module first: sudo apt-get install -y python3-venv"; exit 1; }
# Triton (the kernel language, which torch.compile and vLLM also use) compiles a small C launcher
# at run time and needs a C compiler and the Python headers.
command -v cc > /dev/null && [ -f "$($PY -c 'import sysconfig; print(sysconfig.get_paths()["include"])')/Python.h" ] || {
  echo "needs a C compiler and Python headers: sudo apt-get install -y build-essential python3-dev python3-venv"; exit 1; }
df -BG --output=avail . | tail -1 | tr -dc 0-9 | { read -r gb; [ "$gb" -ge 100 ] || echo "warning: ${gb} GB free; about 100 GB is needed"; }
docker info > /dev/null 2>&1 || echo "warning: Docker not usable; the TensorRT/Triton part will fail"

run() {  # name, folder, script - each in a fresh virtual environment
  echo "=== $1"
  (
    $PY -m venv ".venv-$1" && . ".venv-$1/bin/activate" || exit 1
    pip install -q --upgrade pip || exit 1
    cd "$2" && bash "$3"
  ) > "gpu_session_$1.log" 2>&1 && echo "    ok" || echo "    FAILED - see gpu_session_$1.log"
  # Make sure nothing from this run still holds a port or GPU memory before the next one.
  pkill -f "vllm serve" 2>/dev/null; docker rm -f triton-rtb trtllm > /dev/null 2>&1
  for i in $(seq 1 30); do [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break; sleep 2; done
}
run nl2sql-vllm-lora      gpu-analytics-nl2sql serving/vllm/serve_and_eval.sh
run rtb-tensorrt-triton   rtb-gpu-inference    build/gpu_build_and_bench.sh
run edge-kv-cache         rtb-edge-scale-out   sizing/measure_kv_vllm.sh
run edge-trtllm-vs-vllm   rtb-edge-scale-out   serving/compare_trtllm_vllm.sh

nvidia-smi > gpu_session_nvidia-smi.txt
tar czf gpu_results.tgz gpu_session_* \
    gpu-analytics-nl2sql/eval/results/vllm-* rtb-gpu-inference/results/gpu rtb-edge-scale-out/results/gpu 2>/dev/null
echo "send back: gpu_results.tgz"
