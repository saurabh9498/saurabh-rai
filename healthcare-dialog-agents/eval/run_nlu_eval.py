"""
The model-based understanding layer on a real open model, scored against the rule-based one.

agent/model_nlu.py asks a model to turn a (redacted) patient message into JSON, validates
every field, and drops anything malformed. The tests drive it with a stand-in; this runs a
real model through the same function and scores what the dialog manager would receive.

Two decoding modes, because they are the real design choice:
  plain  the model is only asked, in the prompt, to reply with JSON
  json   llama.cpp constrains decoding to valid JSON (what NIM's guided JSON and vLLM's
         structured outputs do on a GPU server)

Scored per message, against eval/nlu_cases.json (40 hand-labelled messages, identifiers
already replaced with placeholders, as the model sees them; where two readings are both
harmless to the agent, the label lists both):
  output_dropped  raw output failed JSON parsing or the key check, so the agent got nothing
  field accuracy  intent, department, date, part, choice, yes, no, human
  false_yes       the agent would see "yes" where the message is not an unambiguous yes.
                  This is the safety number: a false yes on a confirmation books or cancels.
  missed_human    the patient asked for a person and the frame does not say so

Then the four demo conversations are replayed with the model in place of the rule-based
reader, to check the agent still reaches the same end state.

Run:
    pip install llama-cpp-python
    python eval/run_nlu_eval.py --gguf <model.gguf> --mode json --out results/nlu_<name>_json.json
    python eval/run_nlu_eval.py --rules-only          # the rule-based reader alone
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.clinic import Clinic  # noqa: E402
from agent.model_nlu import model_understand  # noqa: E402
from agent.nlu import Frame, understand  # noqa: E402
from agent.scheduler import Conversation, SchedulingAgent  # noqa: E402
from demo import SCRIPTS  # noqa: E402

TODAY = Clinic.demo().today
# The dialog stage each kind of message is answered in, as the agent would pass it.
STAGE = {"request": "collect", "pick": "offer", "confirm": "confirm", "human": "collect", "other": "collect"}
FIELDS = ("intent", "department", "date", "part", "choice", "yes", "no", "human")


def frame_fields(f: Frame) -> dict:
    return {"intent": f.intent, "department": f.department,
            "date": f.day.isoformat() if f.day else None, "part": f.part,
            "choice": None if f.choice is None else f.choice + 1,   # Frame is 0-based
            "yes": f.yes, "no": f.no, "human": f.human}


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class LlamaComplete:
    """prompt -> text, through llama.cpp, temperature 0. Records every raw output."""

    def __init__(self, gguf: str, mode: str, n_ctx: int):
        from llama_cpp import Llama
        self.llm = Llama(model_path=gguf, n_ctx=n_ctx, seed=0, n_threads=os.cpu_count(), verbose=False)
        self.mode, self.raw = mode, []

    def __call__(self, prompt: str) -> str:
        kw = {"response_format": {"type": "json_object"}} if self.mode == "json" else {}
        out = self.llm.create_chat_completion(messages=[{"role": "user", "content": prompt}],
                                              temperature=0.0, max_tokens=160, **kw)
        text = out["choices"][0]["message"]["content"]
        self.raw.append(text)
        return text


def accepted(raw: str) -> bool:
    """Mirrors the checks in agent/model_nlu.py that decide whether output is used at all."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return False
    return isinstance(data, dict) and not set(data) - set(FIELDS)


def ok(got, gold) -> bool:
    return got in gold if isinstance(gold, list) else got == gold


def score(cases, predict) -> dict:
    rows = []
    for c in cases:
        got = frame_fields(predict(c["text"], STAGE[c["category"]]))
        gold = c["gold"]
        rows.append({"id": c["id"], "category": c["category"], "text": c["text"], "got": got,
                     "wrong_fields": [k for k in FIELDS if not ok(got[k], gold[k])]})
    n = len(rows)
    summary = {
        "messages": n,
        "all_fields_right": sum(not r["wrong_fields"] for r in rows),
        "field_accuracy": {k: round(sum(k not in r["wrong_fields"] for r in rows) / n, 3) for k in FIELDS},
        "false_yes": [r["id"] for r, c in zip(rows, cases) if r["got"]["yes"] and c["gold"]["yes"] is False],
        "missed_human": [r["id"] for r, c in zip(rows, cases) if c["gold"]["human"] and not r["got"]["human"]],
    }
    return {"summary": summary, "per_message": rows}


def replay(nlu) -> dict:
    ends = {}
    for title, turns in SCRIPTS.items():
        agent = SchedulingAgent(Clinic.demo(), nlu=nlu)
        conv = Conversation(conv_id=title)
        for msg in turns:
            agent.handle(conv, msg)
        ends[title] = conv.stage + (f" ({conv.handoff_reason})" if conv.handoff_reason else "")
    return ends


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf")
    ap.add_argument("--mode", choices=("plain", "json"), default="json")
    ap.add_argument("--n-ctx", type=int, default=2048)
    ap.add_argument("--rules-only", action="store_true")
    ap.add_argument("--out")
    args = ap.parse_args()
    cases = json.loads((ROOT / "eval" / "nlu_cases.json").read_text())

    t0 = time.time()
    if args.rules_only:
        result = {"reader": "rule-based (agent/nlu.py)", **score(cases, lambda t, s: understand(t, TODAY, s)),
                  "demo_conversations": replay(understand)}
    else:
        complete = LlamaComplete(args.gguf, args.mode, args.n_ctx)
        nlu = model_understand(complete)
        result = score(cases, lambda t, s: nlu(t, TODAY, s))
        raw = complete.raw[:len(cases)]
        result["summary"]["output_dropped"] = [c["id"] for c, r in zip(cases, raw) if not accepted(r)]
        for row, r in zip(result["per_message"], raw):
            row["raw_output"] = r
        result["demo_conversations"] = replay(nlu)
        try:
            import llama_cpp
            version = llama_cpp.__version__
        except ImportError:
            version = None
        p = pathlib.Path(args.gguf)
        result = {"reader": "model (agent/model_nlu.py)", "decoding": args.mode,
                  "model": {"file": p.name, "sha256": sha256(p), "backend": "llama.cpp, CPU, temperature 0",
                            "llama_cpp_python": version, "cpu_count": os.cpu_count()},
                  **result}
    result["rule_based_demo_conversations"] = replay(understand)
    result["wall_clock_s"] = round(time.time() - t0)
    text = json.dumps(result, indent=2)
    print(json.dumps(result["summary"], indent=2))
    print(json.dumps({"demo": result["demo_conversations"]}, indent=2))
    if args.out:
        pathlib.Path(args.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
