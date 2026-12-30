#!/usr/bin/env bash
# Serve the base model and the LoRA adapter with vLLM on one NVIDIA GPU, then run the
# same 12-question evaluation against both. Run once on an NVIDIA H100 PCIe (vLLM 0.33.0);
# results in eval/results/vllm-*.
#
# Needs: Linux, one NVIDIA GPU with ~8 GB+ (an A10G or L4 is plenty for 0.5B), NVIDIA driver
# 580+, Python 3.11+. Run from gpu-analytics-nl2sql/:   bash serving/vllm/serve_and_eval.sh
# Writes eval/results/vllm-*.json and eval/results/vllm-env.txt.
set -euo pipefail
cd "$(dirname "$0")/../.."

BASE=Qwen/Qwen2.5-Coder-0.5B-Instruct
REVISION=ea3f2471cf1b1f0db85067f1ef93848e38e88c25   # same revision the adapter was trained on
ADAPTER=lora/adapter
PORT=8000

pip install -q -r requirements.txt vllm==0.33.0
./run_all.sh > /dev/null                            # synthetic data + segments the eval needs

# One server, two models: the base and the base + adapter. vLLM applies the adapter per
# request, so both are served from one copy of the base weights.
vllm serve "$BASE" --revision "$REVISION" --tokenizer-revision "$REVISION" --port "$PORT" --max-model-len 4096 \
    --enable-lora --max-lora-rank 16 --lora-modules nl2sql-lora="$ADAPTER" \
    > eval/results/vllm-server.log 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null; wait $SERVER 2>/dev/null || true' EXIT
until curl -sf "http://localhost:$PORT/v1/models" > /dev/null; do
    kill -0 $SERVER 2>/dev/null || { echo "vLLM exited; see eval/results/vllm-server.log"; exit 1; }
    sleep 5
done

{ vllm --version 2>/dev/null || python -c "import vllm; print(vllm.__version__)"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; } > eval/results/vllm-env.txt

export NL2SQL_BASE_URL="http://localhost:$PORT/v1"
NL2SQL_MODEL="$BASE"       python eval/run_eval.py --out eval/results/vllm-qwen2.5-coder-0.5b-base.json
NL2SQL_MODEL=nl2sql-lora   python eval/run_eval.py --out eval/results/vllm-qwen2.5-coder-0.5b-lora.json
echo "done: eval/results/vllm-*.json"
