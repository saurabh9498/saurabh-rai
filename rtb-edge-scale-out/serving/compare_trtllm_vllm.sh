#!/usr/bin/env bash
# TensorRT-LLM vs vLLM on one GPU: same model weights, same client, same prompts.
# Run once on an NVIDIA H100 PCIe; results in results/gpu/.
#
# Needs: Linux, one NVIDIA GPU with 24 GB, NVIDIA driver 580+, Docker with the NVIDIA
# Container Toolkit (TensorRT-LLM runs from NVIDIA's container), Python 3.11+.
# Run from rtb-edge-scale-out/:   bash serving/compare_trtllm_vllm.sh
# Writes results/gpu/serving_trtllm.json, serving_vllm.json and both server logs.
#
# Prefix caching is switched on explicitly in both servers and recorded in the results. The
# main run gives every request its own prompt, so caching cannot help; a second run with a
# shared opening shows what it saves (serving/bench_openai.py).
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL_ID=Qwen/Qwen2.5-1.5B-Instruct
REVISION=989aa7980e4cf806f80c7fef2b1adb7bc71aa306
TRTLLM_IMAGE=nvcr.io/nvidia/tensorrt-llm/release:1.2.1
OUT=results/gpu
mkdir -p "$OUT"
docker manifest inspect "$TRTLLM_IMAGE" > /dev/null 2>&1 || docker pull "$TRTLLM_IMAGE" > /dev/null \
    || { echo "cannot pull $TRTLLM_IMAGE - check the tag on catalog.ngc.nvidia.com"; exit 1; }
pip install -q vllm==0.33.0 huggingface_hub

# One pinned download, served by both, so both run exactly the same weights.
WEIGHTS="$PWD/.models/qwen2.5-1.5b-instruct"
python -c "from huggingface_hub import snapshot_download as d; d('$MODEL_ID', revision='$REVISION', local_dir='$WEIGHTS')"

alive() {  # pid or container name
  if [[ "$1" =~ ^[0-9]+$ ]]; then kill -0 "$1" 2>/dev/null
  else [ "$(docker inspect -f '{{.State.Running}}' "$1" 2>/dev/null)" = "true" ]; fi
}
wait_ready() {  # port, pid-or-container, log
  for i in $(seq 1 120); do
    curl -sf "http://localhost:$1/v1/models" > /dev/null && return 0
    alive "$2" || { echo "server on port $1 exited; see $3"; return 1; }
    sleep 5
  done
  echo "server on port $1 did not start in 10 minutes; see $3"; return 1
}
served_id() { curl -sf "http://localhost:$1/v1/models" | python -c "import json,sys; print(json.load(sys.stdin)['data'][0]['id'])"; }

# TensorRT-LLM: trtllm-serve from NVIDIA's container (default PyTorch backend of TensorRT-LLM 1.x),
# with the same limits vLLM gets below: 4,096-token sequences, 85% of free GPU memory for KV,
# and KV-cache block reuse (its name for prefix caching) switched on.
printf 'kv_cache_config:\n  enable_block_reuse: true\n' > "$OUT/trtllm_options.yaml"
start_trtllm() {
  docker rm -f trtllm >/dev/null 2>&1 || true
  docker run -d --name trtllm --gpus all --net host --ipc host -v "$WEIGHTS":/model \
      -v "$PWD/$OUT/trtllm_options.yaml":/options.yaml "$TRTLLM_IMAGE" \
      trtllm-serve /model --host 0.0.0.0 --port 8020 "$@" > /dev/null
}
TRTLLM_CACHE="enabled (kv_cache_config.enable_block_reuse: true)"
trap 'docker logs trtllm > "$OUT/trtllm_server.log" 2>&1 || true; docker rm -f trtllm >/dev/null 2>&1 || true' EXIT
start_trtllm --max_seq_len 4096 --kv_cache_free_gpu_memory_fraction 0.85 --extra_llm_api_options /options.yaml
if ! wait_ready 8020 trtllm "$OUT/trtllm_server.log"; then      # flag names differ between versions
  docker logs trtllm > "$OUT/trtllm_server_first_try.log" 2>&1 || true
  echo "TensorRT-LLM refused the matching settings; retrying with its defaults (noted in the results)"
  echo "defaults" > "$OUT/trtllm_limits.txt"
  TRTLLM_CACHE="server default (explicit setting refused; see trtllm_server_first_try.log)"
  start_trtllm
fi
if wait_ready 8020 trtllm "$OUT/trtllm_server.log"; then
  python serving/bench_openai.py --url http://localhost:8020/v1 --model "$(served_id 8020)" --server trtllm \
      --prefix-caching "$TRTLLM_CACHE" --shared-prefix \
      --out "$OUT/serving_trtllm.json" || echo "TensorRT-LLM benchmark failed"
fi
docker logs trtllm > "$OUT/trtllm_server.log" 2>&1 || true
docker rm -f trtllm >/dev/null 2>&1 || true
trap - EXIT

# vLLM, same weights, same client.
vllm serve "$WEIGHTS" --served-model-name /model --port 8021 --max-model-len 4096 \
    --gpu-memory-utilization 0.85 --enable-prefix-caching > "$OUT/vllm_server.log" 2>&1 &
VLLM=$!
trap 'kill $VLLM 2>/dev/null; wait $VLLM 2>/dev/null || true' EXIT
if wait_ready 8021 $VLLM "$OUT/vllm_server.log"; then
  python serving/bench_openai.py --url http://localhost:8021/v1 --model "$(served_id 8021)" --server vllm \
      --prefix-caching "enabled (--enable-prefix-caching)" --shared-prefix \
      --out "$OUT/serving_vllm.json" || echo "vLLM benchmark failed"
fi
echo "done: $OUT/serving_*.json"
