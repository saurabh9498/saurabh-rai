"""
LoRA fine-tune of a small code model on this warehouse's question -> SQL pairs.

LoRA (low-rank adaptation) freezes the base model and trains two small matrices per
targeted layer, so the trainable part is a few million parameters instead of hundreds of
millions, and the result is a small adapter file loaded on top of the unchanged base model.
vLLM can serve such adapters directly next to the base model (serving/vllm/).

Base: Qwen2.5-Coder-0.5B-Instruct, small enough to train on a 2-core CPU in under an hour.
Loss is computed on the SQL completion only, not the prompt, so the model learns what to
write rather than to repeat the schema.

Run:
    python lora/make_train_data.py
    python lora/train_lora.py --base <path or HF id> --out lora/adapter
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import random
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parents[1]
BASE_ID = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
BASE_REVISION = "ea3f2471cf1b1f0db85067f1ef93848e38e88c25"


def encode(tok, prompt: str, completion: str):
    """Chat-formatted prompt + completion; labels are -100 (ignored) on the prompt part."""
    head = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                   add_generation_prompt=True)
    p_ids = tok(head, add_special_tokens=False)["input_ids"]
    c_ids = tok(completion + tok.eos_token, add_special_tokens=False)["input_ids"]
    return p_ids + c_ids, [-100] * len(p_ids) + c_ids


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("NL2SQL_HF_MODEL", BASE_ID))
    ap.add_argument("--data", default=str(ROOT / "lora" / "data" / "train.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "lora" / "adapter"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--accum", type=int, default=8, help="examples per optimizer step")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(os.cpu_count() or 1)
    kw = {} if os.path.isdir(args.base) else {"revision": BASE_REVISION}
    tok = AutoTokenizer.from_pretrained(args.base, **kw)
    model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.float32, **kw)
    cfg = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                     "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    rows = [json.loads(line) for line in pathlib.Path(args.data).read_text().splitlines()]
    examples = [encode(tok, r["prompt"], r["completion"]) for r in rows]
    steps = math.ceil(len(examples) * args.epochs / args.accum)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0 - s / max(steps, 1))

    model.train()
    log, t0, step, running, seen = [], time.time(), 0, 0.0, 0
    for epoch in range(args.epochs):
        order = list(range(len(examples)))
        random.shuffle(order)
        for i, idx in enumerate(order, 1):
            ids, labels = examples[idx]
            out = model(input_ids=torch.tensor([ids]), labels=torch.tensor([labels]))
            (out.loss / args.accum).backward()
            running += out.loss.item()
            seen += 1
            if seen % args.accum == 0 or (epoch == args.epochs - 1 and i == len(order)):
                opt.step()
                sched.step()
                opt.zero_grad()
                step += 1
                n = args.accum if seen % args.accum == 0 else seen % args.accum
                log.append({"step": step, "epoch": epoch + 1, "loss": round(running / n, 4),
                            "elapsed_s": round(time.time() - t0)})
                print(json.dumps(log[-1]), flush=True)
                running = 0.0

    out_dir = pathlib.Path(args.out)
    model.save_pretrained(out_dir)
    meta = {"base": BASE_ID, "base_revision": BASE_REVISION, "examples": len(examples),
            "epochs": args.epochs, "lr": args.lr, "examples_per_step": args.accum,
            "lora_rank": args.rank, "lora_alpha": 2 * args.rank,
            "trainable_params": trainable, "total_params": total,
            "train_seconds": round(time.time() - t0), "cpu_threads": torch.get_num_threads(),
            "torch": torch.__version__, "loss_log": log}
    (out_dir / "training_run.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({k: v for k, v in meta.items() if k != "loss_log"}))


if __name__ == "__main__":
    main()
