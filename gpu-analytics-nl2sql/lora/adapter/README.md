# LoRA adapter: Qwen2.5-Coder-0.5B-Instruct for this warehouse's NL-to-SQL

Trained by [`../train_lora.py`](../train_lora.py) on the 136 question → SQL pairs in
[`../data/train.jsonl`](../data/train.jsonl). Base model `Qwen/Qwen2.5-Coder-0.5B-Instruct` at
revision `ea3f2471cf1b1f0db85067f1ef93848e38e88c25`. Rank 16, alpha 32, on all attention and
MLP projections; 8.8M trainable parameters (1.7% of the model). Three epochs on a 2-core
CPU in about 25 minutes. Settings and the loss curve are in
[`training_run.json`](training_run.json).

Load it on the unchanged base model with PEFT, or serve it next to the base model with
vLLM (`--enable-lora --lora-modules nl2sql-lora=lora/adapter`, see
[`../../serving/vllm/`](../../serving/vllm)).

A demonstration on synthetic data, not a production model.
