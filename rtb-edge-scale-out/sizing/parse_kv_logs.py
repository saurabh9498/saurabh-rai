"""
Turn vLLM's start-up log into measured KV-cache bytes per token, and compare with the
formula in sizing/kv_cache.py for the same model. Used by sizing/measure_kv_vllm.sh.

vLLM logs the memory it reserved for the KV cache ("Available KV cache memory: X GiB") and
the number of tokens that fits ("GPU KV cache size: N tokens"). The wording has changed
between vLLM versions, so the patterns are loose and every matching line is kept verbatim.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from kv_cache import Model, kv_bytes_per_token  # noqa: E402

QWEN_1_5B = Model(name="Qwen2.5-1.5B-Instruct", params_b=1.5, layers=28, kv_heads=2, head_dim=128)
MEM = re.compile(r"KV cache memory[^0-9]*([0-9.]+)\s*(GiB|GB|MiB)", re.I)
TOK = re.compile(r"KV cache size[^0-9]*([0-9,]+)\s*tokens", re.I)
UNIT = {"GiB": 2**30, "GB": 1e9, "MiB": 2**20}


def parse(path: str) -> dict:
    if not pathlib.Path(path).exists():
        return {"log": path, "matched_lines": [], "error": "no log"}
    text = pathlib.Path(path).read_text(errors="replace")
    mem, tok = MEM.findall(text), TOK.findall(text)
    lines = [l.strip() for l in text.splitlines() if MEM.search(l) or TOK.search(l)]
    out = {"log": path, "matched_lines": lines}
    if mem and tok:
        value, unit = mem[-1]
        out["kv_memory_bytes"] = float(value) * UNIT[unit]
        out["kv_tokens"] = int(tok[-1].replace(",", ""))
        out["measured_bytes_per_token"] = round(out["kv_memory_bytes"] / out["kv_tokens"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("auto_log")
    ap.add_argument("fp8_log")
    ap.add_argument("--out")
    args = ap.parse_args()
    res = {"model": QWEN_1_5B.name, "runs": []}
    for path, label, nbytes in ((args.auto_log, "bf16", 2), (args.fp8_log, "fp8", 1)):
        r = parse(path)
        r["kv_dtype"] = label
        r["formula_bytes_per_token"] = kv_bytes_per_token(QWEN_1_5B, nbytes)
        if "measured_bytes_per_token" in r:
            r["measured_over_formula"] = round(r["measured_bytes_per_token"] / r["formula_bytes_per_token"], 3)
        res["runs"].append(r)
    text = json.dumps(res, indent=2)
    print(text)
    if args.out:
        pathlib.Path(args.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
