#!/usr/bin/env bash
# Check the KV-cache sizing formula in sizing/kv_cache.py against what vLLM allocates on a
# real GPU. Run once on an NVIDIA H100 PCIe; results in results/gpu/.
#
# A 70B model on TP=4 does not fit a rented GPU, but the formula is the same for any model:
# bytes per token = 2 (K and V) x layers x KV heads x head dim x bytes per element. vLLM logs
# how much memory it gave the KV cache and how many tokens that holds; their ratio is the
# measured bytes per token. Done for a 16-bit and an FP8 KV cache.
#
# Needs: Linux, one NVIDIA GPU with 16 GB+, NVIDIA driver 580+, Python 3.11+. An FP8 KV cache
# is native on Ada (L4) and newer; on Ampere (A10G) vLLM may refuse it - the bf16 result is
# kept either way.
# Run from rtb-edge-scale-out/:   bash sizing/measure_kv_vllm.sh
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL=Qwen/Qwen2.5-1.5B-Instruct            # 28 layers, 2 KV heads, head dim 128
REVISION=989aa7980e4cf806f80c7fef2b1adb7bc71aa306
PORT=8010
mkdir -p results/gpu
pip install -q vllm==0.33.0 pyyaml

for dtype in auto fp8; do
  log=results/gpu/vllm_kv_$dtype.log
  vllm serve "$MODEL" --revision "$REVISION" --port "$PORT" --max-model-len 4096 \
      --gpu-memory-utilization 0.85 --kv-cache-dtype "$dtype" > "$log" 2>&1 &
  pid=$!
  trap 'kill $pid 2>/dev/null; wait $pid 2>/dev/null || true' EXIT
  until curl -sf "http://localhost:$PORT/v1/models" > /dev/null; do
    kill -0 $pid 2>/dev/null || { echo "vLLM exited with --kv-cache-dtype $dtype; see $log"; break; }
    sleep 5
  done
  kill $pid 2>/dev/null; wait $pid 2>/dev/null || true
done
trap - EXIT
python sizing/parse_kv_logs.py results/gpu/vllm_kv_auto.log results/gpu/vllm_kv_fp8.log \
    --out results/gpu/kv_measured.json
