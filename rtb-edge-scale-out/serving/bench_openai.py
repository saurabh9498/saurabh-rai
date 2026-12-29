"""
Streaming latency benchmark for any OpenAI-compatible LLM server (TensorRT-LLM's trtllm-serve,
vLLM). The same client, prompts and settings against each server, so the numbers compare.

Prompts. Every request gets its own synthetic prompt of about the same length (about 380
words), generated from a fixed seed, so TensorRT-LLM and vLLM receive exactly the same
prompts in the same order. The prompts differ from their first words, because prefix caching
matches from the first token: a shared opening would let the server reuse cached work and make
time to first token look better than real traffic. (The chat template's own system message is
the same on every request, on both servers - about one cache block.) The warm-up request uses a prompt from a
separate seed, so it caches nothing the test uses. An optional second run (--shared-prefix)
gives every prompt the same opening and is reported separately, to show what caching saves.

Per request it records:
  TTFT   time to first token (prefill plus queueing)
  ITL    mean time between tokens after the first (decode speed one user sees)
and per level the output tokens per second across all requests.

Sample sizes. p99 needs enough requests to be more than the single worst one: with 64
values the 99th percentile is the maximum. Defaults: 500 requests at concurrency 8 and 32
(p50 and p99), 64 at concurrency 1 (p50 only). Each percentile is saved with its count.

Output length. Requests ask for max_tokens with ignore_eos, so every reply is the same
length on both servers. If a server rejects ignore_eos, the client drops it, says so in the
results, and reports the mean output length next to the throughput.

Token counts come from the server's usage report (stream_options) when it sends one, else
from the number of streamed content chunks.

Run:  python serving/bench_openai.py --url http://localhost:8020/v1 --model <name> --server trtllm \\
          --prefix-caching "enabled (...)" --out x.json [--shared-prefix]
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import statistics
import threading
import time
import urllib.error
import urllib.request

WORDS = ("auction bid floor publisher impression creative latency budget region device "
         "segment campaign pacing inventory viewability click conversion frequency cap "
         "advertiser exchange supply demand creative-id deal-id geo daypart format").split()
PROMPT_WORDS = 380
SHARED_OPENING_WORDS = 300          # --shared-prefix: common opening, then 80 unique words
TEST_SEED, WARMUP_SEED = 1234, 999

# Request options a server may reject. Each is dropped on the first HTTP 400 that it causes,
# and the results say which were dropped.
OPTIONAL = {"stream_options": {"include_usage": True}, "ignore_eos": True}
ACCEPTED = {k: True for k in OPTIONAL}


def make_prompts(n: int, seed: int, shared_prefix: bool = False) -> list[str]:
    """n prompts of PROMPT_WORDS words. Unique from the first word, unless shared_prefix."""
    rng = random.Random(seed)
    opening = [rng.choice(WORDS) for _ in range(SHARED_OPENING_WORDS)] if shared_prefix else []
    prompts = []
    for i in range(n):
        body = [rng.choice(WORDS) for _ in range(PROMPT_WORDS - len(opening))]
        words = opening + body                       # random from the first word unless shared
        prompts.append(" ".join(words) + f"\n(batch {i}) Summarise these ad-serving log notes in detail.")
    return prompts


def one_request(url: str, model: str, prompt: str, max_tokens: int) -> dict:
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}],
               "max_tokens": max_tokens, "temperature": 0.0, "stream": True}
    payload.update({k: v for k, v in OPTIONAL.items() if ACCEPTED[k]})
    try:
        return _stream(url, json.dumps(payload).encode())
    except urllib.error.HTTPError as e:
        if e.code == 400:
            detail = e.read().decode(errors="replace")
            # Drop the option the error message names; if it names none, the first one still on.
            named = [k for k in OPTIONAL if ACCEPTED[k] and k in detail]
            victim = named[0] if named else next((k for k in OPTIONAL if ACCEPTED[k]), None)
            if victim:
                ACCEPTED[victim] = False
                return one_request(url, model, prompt, max_tokens)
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
    """Nearest-rank percentile, with the number of values it came from."""
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return {"value_s": None, "n": 0}
    return {"value_s": round(xs[max(0, math.ceil(p / 100 * len(xs)) - 1)], 4), "n": len(xs)}


def level(url, model, prompts, concurrency, max_tokens, with_p99):
    results, errors, lock = [], [], threading.Lock()
    todo = list(reversed(prompts))                    # popped from the end: sent in prompt order

    def worker():
        while True:
            with lock:
                if not todo:
                    return
                prompt = todo.pop()
            try:
                r = one_request(url, model, prompt, max_tokens)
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
    out = {"concurrency": concurrency, "requests": len(results), "errors": len(errors)}
    if not results:
        return {**out, "first_error": errors[:1]}
    tokens = [r["tokens"] for r in results]
    for metric in ("ttft", "itl"):
        vals = [r[f"{metric}_s"] for r in results]
        out[f"{metric}_p50"] = pct(vals, 50)
        if with_p99:
            out[f"{metric}_p99"] = pct(vals, 99)
    out.update({"output_tokens_per_s": round(sum(tokens) / wall, 1),
                "mean_output_tokens": round(statistics.mean(tokens), 1),
                "replies_at_max_tokens": sum(t == max_tokens for t in tokens),
                "usage_reported": all(r["usage_reported"] for r in results)})
    return out


def requests_for(concurrency: int, low: int, high: int) -> int:
    return low if concurrency == 1 else high


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--server", required=True, help="label, e.g. trtllm or vllm")
    ap.add_argument("--prefix-caching", required=True, help="the server's prefix-caching setting, as launched")
    ap.add_argument("--concurrency", default="1,8,32")
    ap.add_argument("--requests-c1", type=int, default=64)
    ap.add_argument("--requests", type=int, default=500, help="per level above concurrency 1")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--shared-prefix", action="store_true", help="also run with a shared opening, reported separately")
    ap.add_argument("--out")
    args = ap.parse_args()

    levels = [int(x) for x in args.concurrency.split(",")]
    one_request(args.url, args.model, make_prompts(1, WARMUP_SEED)[0], 8)      # warm-up, not in the test set
    out = {"server": args.server, "model": args.model, "prefix_caching": args.prefix_caching,
           "prompt_words": PROMPT_WORDS, "prompt_seed": TEST_SEED, "max_tokens": args.max_tokens, "runs": {}}
    runs = [("unique_prompts", False)] + ([("shared_prefix", True)] if args.shared_prefix else [])
    for label, shared in runs:
        out["runs"][label] = {"shared_opening_words": SHARED_OPENING_WORDS if shared else 0, "levels": []}
        seed = TEST_SEED + (1 if shared else 0)
        for c in levels:
            n = requests_for(c, args.requests_c1, args.requests)
            # A fresh prompt set per level (seed varies with concurrency), so no level reuses
            # prompts another level already cached.
            prompts = make_prompts(n, seed * 100 + c, shared)
            res = level(args.url, args.model, prompts, c, args.max_tokens, with_p99=c > 1)
            out["runs"][label]["levels"].append(res)
            print(label, json.dumps(res), flush=True)
    out["request_options_accepted"] = dict(ACCEPTED)
    if not ACCEPTED["ignore_eos"]:
        out["note"] = ("server rejected ignore_eos: replies may stop early, so compare throughput "
                       "together with mean_output_tokens")
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
