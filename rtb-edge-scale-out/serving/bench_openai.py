"""
Streaming latency benchmark for any OpenAI-compatible LLM server (TensorRT-LLM's trtllm-serve,
vLLM). The same client, prompts and settings against each server, so the numbers compare.

For each concurrency level it sends a fixed number of chat requests with the same synthetic
prompt (about 512 tokens) and max_tokens, streaming the reply, and records per request:
  TTFT   time to first token (prefill plus queueing)
  ITL    mean time between tokens after the first (decode speed one user sees)
and per level the output tokens per second across all requests. p50 and p99 are reported.

Token counts come from the server's usage report when it sends one (stream_options), else
from the number of streamed content chunks.

Run:  python serving/bench_openai.py --url http://localhost:8020/v1 --model <name> --out x.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import threading
import time
import urllib.error
import urllib.request

WORDS = ("auction bid floor publisher impression creative latency budget region device "
         "segment campaign pacing inventory viewability").split()
PROMPT = "Summarise these ad-serving log notes in detail:\n" + " ".join(WORDS[i % len(WORDS)] for i in range(380))


USAGE = {"ok": True}   # cleared if the server rejects stream_options; chunks are counted instead


def one_request(url: str, model: str, max_tokens: int) -> dict:
    payload = {"model": model, "messages": [{"role": "user", "content": PROMPT}],
               "max_tokens": max_tokens, "temperature": 0.0, "stream": True}
    if USAGE["ok"]:
        payload["stream_options"] = {"include_usage": True}
    try:
        return _stream(url, json.dumps(payload).encode())
    except urllib.error.HTTPError as e:
        if e.code == 400 and USAGE["ok"]:
            USAGE["ok"] = False
            return one_request(url, model, max_tokens)
        raise


def _stream(url: str, body: bytes) -> dict:
    req = urllib.request.Request(f"{url}/chat/completions", data=body, method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer none"})
    t0 = time.perf_counter()
    first = last = None
    chunks, usage = 0, None
    with urllib.request.urlopen(req, timeout=300) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            msg = json.loads(line[5:])
            if msg.get("usage"):
                usage = msg["usage"]
            for ch in msg.get("choices") or []:
                if (ch.get("delta") or {}).get("content"):
                    now = time.perf_counter()
                    first = first or now
                    last = now
                    chunks += 1
    tokens = (usage or {}).get("completion_tokens") or chunks
    return {"ttft_s": (first - t0) if first else None,
            "itl_s": ((last - first) / (tokens - 1)) if first and tokens > 1 else None,
            "tokens": tokens, "total_s": time.perf_counter() - t0, "usage_reported": usage is not None}


def pct(xs, p):
    xs = sorted(x for x in xs if x is not None)
    return round(xs[min(len(xs) - 1, int(p / 100 * len(xs)))], 4) if xs else None


def level(url, model, concurrency, requests, max_tokens):
    results, errors, lock, todo = [], [], threading.Lock(), list(range(requests))

    def worker():
        while True:
            with lock:
                if not todo:
                    return
                todo.pop()
            try:
                r = one_request(url, model, max_tokens)
            except Exception as e:                       # noqa: BLE001 - counted, not hidden
                with lock:
                    errors.append(repr(e)[:200])
                continue
            with lock:
                results.append(r)
    t0 = time.perf_counter()
    threads = [threading.Thread(target=worker) for _ in range(concurrency)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0
    if not results:
        return {"concurrency": concurrency, "requests": 0, "errors": len(errors), "first_error": errors[:1]}
    return {"concurrency": concurrency, "requests": len(results), "errors": len(errors),
            "ttft_p50_s": pct([r["ttft_s"] for r in results], 50), "ttft_p99_s": pct([r["ttft_s"] for r in results], 99),
            "itl_p50_s": pct([r["itl_s"] for r in results], 50), "itl_p99_s": pct([r["itl_s"] for r in results], 99),
            "output_tokens_per_s": round(sum(r["tokens"] for r in results) / wall, 1),
            "mean_output_tokens": round(statistics.mean(r["tokens"] for r in results), 1),
            "usage_reported": all(r["usage_reported"] for r in results)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--server", required=True, help="label, e.g. trtllm or vllm")
    ap.add_argument("--concurrency", default="1,8,32")
    ap.add_argument("--requests", type=int, default=64)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--out")
    args = ap.parse_args()
    one_request(args.url, args.model, 8)                                  # warm-up (fails loudly)
    out = {"server": args.server, "model": args.model, "prompt_words": len(PROMPT.split()),
           "max_tokens": args.max_tokens, "levels": []}
    for c in (int(x) for x in args.concurrency.split(",")):
        out["levels"].append(level(args.url, args.model, c, args.requests, args.max_tokens))
        print(json.dumps(out["levels"][-1]), flush=True)
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
