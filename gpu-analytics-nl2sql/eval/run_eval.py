"""
Does the Judge reduce failed queries? Builder only vs Builder + Judge, on a real model.

Run with a local open model on CPU (what produced eval/results/):

    pip install llama-cpp-python
    NL2SQL_BACKEND=local NL2SQL_GGUF=models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf \\
        python eval/run_eval.py --out eval/results/qwen2.5-coder-1.5b-q4_k_m.json

or against any OpenAI-compatible endpoint that returns log-probabilities (vLLM,
TensorRT-LLM, OpenAI):

    NL2SQL_BASE_URL=http://localhost:8000/v1 NL2SQL_MODEL=<model> python eval/run_eval.py

Three modes, each on the same questions and the same model at temperature 0:
    builder_only        one attempt, executed as-is, no checks
    builder_judge       the Judge (parse, read-only, role check, EXPLAIN dry-run) with one
                        retry on rejection; the confidence gate switched off
    builder_judge_gate  the full pipeline: Judge plus the log-probability confidence gate
                        at its default thresholds

Every question ends in exactly one outcome per mode:
    correct    - result set equals the gold query's (order-insensitive unless the gold
                 query's outer SELECT has an ORDER BY)
    wrong      - ran but returned a different result
    error      - did not run (error, timeout, or rejected by the Judge)
    clarified  - asked a clarifying question instead (gate mode only)

All four are reported for every mode, so a clarification is never counted as a success.
The confidence thresholds are untuned defaults: there is no separate calibration split.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import platform
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nl2sql.confidence import score  # noqa: E402
from nl2sql.llm import HFLocalLLM, LocalGGUFLLM, OpenAICompatibleLLM  # noqa: E402
from nl2sql.pipeline import BUILDER_PROMPT, Pipeline, extract_sql  # noqa: E402
from nl2sql.rbac import ADMIN  # noqa: E402
from nl2sql.warehouse import execute, with_data  # noqa: E402

OUTCOMES = ("correct", "wrong", "error", "clarified")
MODES = ("builder_only", "builder_judge", "builder_judge_gate")


def same_result(a: list[tuple], b: list[tuple], ordered: bool) -> bool:
    norm = lambda rows: [tuple(round(v, 6) if isinstance(v, float) else v for v in r) for r in rows]  # noqa: E731
    a, b = norm(a), norm(b)
    return a == b if ordered else sorted(map(repr, a)) == sorted(map(repr, b))


def outcome(result, gold, ordered) -> str:
    if result.status == "clarify":
        return "clarified"
    if result.status == "ok":
        return "correct" if same_result(result.rows, gold, ordered) else "wrong"
    return "error"


class Cached:
    """Temperature 0 is deterministic, so an identical prompt gets the identical answer.
    Caching lets the three modes share completions instead of recomputing them."""
    def __init__(self, llm):
        self.llm, self.memo, self.calls = llm, {}, 0

    def complete(self, prompt):
        if prompt not in self.memo:
            self.calls += 1
            self.memo[prompt] = self.llm.complete(prompt)
        return self.memo[prompt]


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):   # 1 MiB at a time, not the whole file
            h.update(block)
    return h.hexdigest()


def make_llm():
    if os.environ.get("NL2SQL_BACKEND", "openai") == "local":
        llm = LocalGGUFLLM()
        p = pathlib.Path(llm.model_path)
        meta = {"backend": "llama.cpp (in-process, CPU)", "model_file": p.name, "n_ctx": llm.n_ctx,
                "model_sha256": sha256(p)}
        try:
            import llama_cpp
            meta["llama_cpp_python"] = llama_cpp.__version__
        except ImportError:
            pass
        return llm, meta
    if os.environ.get("NL2SQL_BACKEND") == "hf":
        llm = HFLocalLLM()
        meta = {"backend": "transformers (in-process, CPU, fp32, greedy)",
                "model": pathlib.Path(llm.model_path).name, "lora_adapter": llm.adapter_path}
        if llm.adapter_path:
            run = pathlib.Path(llm.adapter_path) / "training_run.json"
            if run.exists():
                t = json.loads(run.read_text())
                meta["base_revision"] = t.get("base_revision")
        return llm, meta
    llm = OpenAICompatibleLLM()
    return llm, {"backend": "openai-compatible", "model": llm.model, "base_url": llm.base_url}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--tables-k", type=int, default=2,
                    help="tables the schema retriever puts in the prompt (pipeline default 2)")
    args = ap.parse_args()

    questions = json.loads((ROOT / "eval" / "questions.json").read_text())
    data_dir = ROOT / "data" / "generated"
    data = with_data(data_dir)
    raw, meta = make_llm()
    llm = Cached(raw)
    k = args.tables_k
    pipes = {
        "builder_judge": Pipeline.for_role(llm, ADMIN, data_dir, mean_threshold=0.0, min_threshold=0.0,
                                           tables_k=k),
        "builder_judge_gate": Pipeline.for_role(llm, ADMIN, data_dir, tables_k=k),
    }
    gate = pipes["builder_judge_gate"]
    # Guard: a gold query that returns nothing makes "correct" meaningless (empty == empty).
    # This happens if the segmentation step was skipped and segments is empty.
    for q in questions:
        _, gold = execute(data, q["gold"])
        if not gold or all(v is None for row in gold for v in row):
            sys.exit(f"{q['id']}: gold query returns no data - run ./run_all.sh first")
    rows, t0 = [], time.time()
    for q in questions:
        _, gold = execute(data, q["gold"])
        tail = q["gold"].lower().rsplit("order by", 1)
        ordered = len(tail) == 2 and ")" not in tail[1]      # ORDER BY on the outer query only

        # Builder only: one attempt, executed as-is, no checks.
        comp = llm.complete(BUILDER_PROMPT.format(
            schema=gate.schema_for(q["question"]), question=q["question"], feedback=""))
        sql, conf = extract_sql(comp.text), score(comp.token_logprobs)
        try:
            _, got = execute(data, sql)
            b = "correct" if same_result(got, gold, ordered) else "wrong"
        except Exception:
            b = "error"
        row = {"id": q["id"], "question": q["question"], "builder_only": b, "builder_sql": sql,
               "geo_mean_prob": round(conf.geo_mean_prob, 4), "min_prob": round(conf.min_prob, 4)}
        for mode, pipe in pipes.items():
            r = pipe.ask(q["question"])
            row[mode] = outcome(r, gold, ordered)
            row[f"{mode}_attempts"] = r.attempts
            row[f"{mode}_sql"] = r.sql
            if r.reasons:
                row[f"{mode}_reasons"] = r.reasons
        rows.append(row)
        print(q["id"], {m: row[m] for m in MODES}, file=sys.stderr)

    n = len(rows)
    summary = {"questions": n, "tables_k": k, "model_calls": llm.calls,
               "thresholds": {"geo_mean_prob": gate.mean_threshold, "min_prob": gate.min_threshold}}
    for mode in MODES:
        summary[mode] = {o: sum(r[mode] == o for r in rows) for o in OUTCOMES}
    out = {"model": meta, "machine": {"cpu_count": os.cpu_count(), "python": platform.python_version()},
           "wall_clock_s": round(time.time() - t0), "summary": summary, "per_question": rows}
    text = json.dumps(out, indent=2)
    print(text)
    if args.out:
        pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(args.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
