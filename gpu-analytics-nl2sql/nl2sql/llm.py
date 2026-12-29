"""
Model interface, plus a scripted stand-in for tests.

The pipeline needs two things from a model: the generated text, and the log-probability
of each generated token. Log-probabilities are how the Builder's confidence is measured
(nl2sql/confidence.py). Not every hosted API returns them; OpenAI-compatible endpoints,
including vLLM and TensorRT-LLM servers, do via `logprobs: true`.

ScriptedLLM replays canned completions so the control flow can be tested deterministically
without a model or an API key. It says nothing about how well a real model writes SQL.
"""
from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class Completion:
    text: str
    token_logprobs: list[float]


class LLM(Protocol):
    def complete(self, prompt: str) -> Completion: ...


@dataclass
class ScriptedLLM:
    """Returns the next scripted completion each call and records every prompt."""
    script: list[Completion]
    prompts: list[str] = field(default_factory=list)

    def complete(self, prompt: str) -> Completion:
        self.prompts.append(prompt)
        if not self.script:
            raise RuntimeError("ScriptedLLM ran out of completions")
        return self.script.pop(0)


@dataclass
class LocalGGUFLLM:
    """A local open model run in-process with llama.cpp (CPU). Used for eval/results/.

    Same contract as an OpenAI-compatible server: chat completion at temperature 0, with
    the log-probability of every generated token. Requires `pip install llama-cpp-python`.
    """
    model_path: str = os.environ.get("NL2SQL_GGUF", "models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf")
    # logits_all keeps n_ctx x vocabulary floats (~0.6 GB per 1,024 tokens for Qwen2.5);
    # lower it to fit larger models in memory. Prompts here are well under 1,024 tokens.
    n_ctx: int = int(os.environ.get("NL2SQL_N_CTX", "4096"))
    seed: int = 0
    max_tokens: int = 256
    _llm: object = field(default=None, init=False, repr=False)

    def complete(self, prompt: str) -> Completion:
        if self._llm is None:
            from llama_cpp import Llama          # optional dependency, imported on first use
            # logits_all is required for log-probabilities in llama-cpp-python
            self._llm = Llama(model_path=self.model_path, n_ctx=self.n_ctx, seed=self.seed,
                              n_threads=os.cpu_count(), logits_all=True, verbose=False)
        out = self._llm.create_chat_completion(
            messages=[{"role": "user", "content": prompt}], temperature=0.0,
            max_tokens=self.max_tokens, logprobs=True, top_logprobs=1)   # llama.cpp needs both
        choice = out["choices"][0]
        content = (choice.get("logprobs") or {}).get("content") or []
        # llama-cpp-python returns logprobs as strings
        return Completion(choice["message"]["content"], [float(t["logprob"]) for t in content])


@dataclass
class HFLocalLLM:
    """A Hugging Face model run in-process (CPU), optionally with a LoRA adapter on top.

    Used to compare the base model with the fine-tuned one (lora/). Greedy decoding; the
    log-probability of each generated token comes from the model's own scores. Requires
    torch, transformers and (for an adapter) peft.
    """
    model_path: str = os.environ.get("NL2SQL_HF_MODEL", "Qwen/Qwen2.5-Coder-0.5B-Instruct")
    adapter_path: str | None = os.environ.get("NL2SQL_HF_ADAPTER") or None
    max_new_tokens: int = 256
    _model: object = field(default=None, init=False, repr=False)
    _tok: object = field(default=None, init=False, repr=False)

    def _load(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.set_num_threads(os.cpu_count() or 1)
        self._tok = AutoTokenizer.from_pretrained(self.model_path)
        model = AutoModelForCausalLM.from_pretrained(self.model_path, dtype=torch.float32)
        if self.adapter_path:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, self.adapter_path)
        self._model = model.eval()

    def complete(self, prompt: str) -> Completion:
        import torch
        if self._model is None:
            self._load()
        text = self._tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                             add_generation_prompt=True)
        ids = self._tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
        with torch.no_grad():
            out = self._model.generate(ids, max_new_tokens=self.max_new_tokens, do_sample=False,
                                       output_scores=True, return_dict_in_generate=True,
                                       pad_token_id=self._tok.eos_token_id)
        new = out.sequences[0, ids.shape[1]:]
        lps = []
        for step, token in enumerate(new.tolist()):
            if token == self._tok.eos_token_id:
                break
            lps.append(torch.log_softmax(out.scores[step][0].float(), dim=-1)[token].item())
        return Completion(self._tok.decode(new, skip_special_tokens=True), lps)


@dataclass
class OpenAICompatibleLLM:
    """Chat-completions client that requests token log-probabilities (vLLM, TensorRT-LLM, OpenAI)."""
    base_url: str = os.environ.get("NL2SQL_BASE_URL", "http://localhost:8000/v1")
    model: str = os.environ.get("NL2SQL_MODEL", "meta-llama/Llama-3.1-8B-Instruct")
    api_key: str = os.environ.get("NL2SQL_API_KEY", "none")
    temperature: float = 0.0

    def complete(self, prompt: str) -> Completion:
        body = json.dumps({"model": self.model, "temperature": self.temperature, "logprobs": True,
                           "max_tokens": 256,          # same cap as the local backends
                           "messages": [{"role": "user", "content": prompt}]}).encode()
        req = urllib.request.Request(f"{self.base_url}/chat/completions", data=body, method="POST")
        req.add_header("Content-Type", "application/json")
        req.add_header("Authorization", f"Bearer {self.api_key}")
        with urllib.request.urlopen(req, timeout=60) as r:
            choice = json.loads(r.read())["choices"][0]
        content = choice["logprobs"]["content"] or []
        return Completion(choice["message"]["content"], [t["logprob"] for t in content])
