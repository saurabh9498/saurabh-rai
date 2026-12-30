# GPU Analytics with a Guarded Natural-Language-to-SQL Layer

**Audience segmentation written once for RAPIDS cuDF (GPU) or pandas (CPU), and a
Builder + Judge natural-language-to-SQL (NL-to-SQL) layer that never runs a query until it
is safe, permitted and plausible — and asks a clarifying question when the model is unsure.**

> **Honest framing.** This is not client code and it is not a benchmark of the production
> system. It rebuilds the design as runnable, tested code on synthetic data. Every claim is
> labelled: **Measured** (produced by code here), **Tested** (behaviour verified by tests
> with a scripted model stand-in), or **Designed** (written to run against a real model or
> GPU, not run here). The evaluation runs small open models (0.5B to 7B parameters) on
> CPU, including one fine-tuned here with LoRA, and the 0.5B pair again behind vLLM on one
> rented GPU, so its numbers show how the pipeline behaves with real models; they are not
> the accuracy of the production system.

## The problem

Marketing teams wanted audience answers ("lapsed CTV users in the west who used to buy")
without waiting days for an analyst to write SQL. Two things stood in the way:

- **The data was big** (context from the production system, not reproduced here): tens
  of millions of users and billions of events made Spark segmentation jobs take hours.
  RAPIDS cuDF runs the same dataframe operations on GPUs.
- **Generated SQL fails in ways users can't see.** A query that runs is not necessarily
  right. A model can join the wrong table, invent a column, filter on the wrong month, or
  read data the user isn't allowed to see. An NL-to-SQL layer needs guardrails before it
  needs a better prompt.

## Architecture

```mermaid
flowchart TB
    Q["Analyst question"] --> R["Schema retrieval<br/>top tables for this question"]
    R --> F["Role filter<br/>only permitted tables and columns"]
    F --> B["Builder model<br/>writes one SQL query"]
    B --> C{"Confidence from<br/>token log-probabilities"}
    C -- "low" --> ASK["Ask a clarifying question<br/>run nothing"]
    C -- "confident" --> J["Judge<br/>1 one statement · 2 read-only · 3 role check<br/>4 EXPLAIN dry-run · 5 optional semantic check"]
    J -- "rejected: reasons" --> B
    J -- "role or write violation" --> X["Refuse (no retry)"]
    J -- "passed" --> E["Execute on the role's own DuckDB<br/>only permitted columns exist<br/>row cap, timeout, no file access"]
    S["Segmentation job<br/>cuDF on GPU, pandas on CPU"] --> W[("segments, users, events")]
    W --> E
```

## Design decisions

### 1. One segmentation codebase, GPU or CPU — *Measured (CPU)*, [`segmentation/segment.py`](segmentation/segment.py)

cuDF implements the pandas API on the GPU, so the job imports cuDF when present and falls
back to pandas otherwise; the groupbys, joins and filters are identical. It computes
recency, frequency and spend features and assigns four segments (high value, engaged
viewer, lapsed, casual).

On the synthetic dataset (200,000 users, 4,000,000 events), the CPU fallback loads in
about 0.2 s and segments in about 0.4 s on a 2-core sandbox
([`results/segmentation.json`](results/segmentation.json)). That shows the code runs end to
end. It is **not** a GPU speedup measurement: no GPU run is reported here. Data larger than
one GPU's memory would go through `dask_cudf` with the same operations.

### 2. Access control in three layers — *Tested*, [`nl2sql/rbac.py`](nl2sql/rbac.py), [`nl2sql/warehouse.py`](nl2sql/warehouse.py)

- **Schema retrieval** picks the tables most relevant to the question, ranked only over
  what the role can see. Here it is a dependency-free text similarity; with hundreds of
  tables it would use an embedding index.
- **Layer 1: the prompt.** Tables and columns the role may not read are removed before the
  prompt is built. A marketing role sees segments and coarse user attributes only.
- **Layer 2: the parsed SQL.** The Judge checks every table and column against the role
  and gives the Builder a clear reason. It also rejects the indirect ways SQL can reach a
  column without naming it: case variants, whole-row references (`SELECT u FROM users u`),
  regex selection (`COLUMNS('sign.*')`), positional references (`#4`) and alias renaming.
  A role violation is refused outright, not retried.
- **Layer 3: the database, which is the actual boundary.** Each role queries its own DuckDB
  connection that contains only the columns it may read. Restricted data is not hidden from
  the query; it is absent. A security boundary should not depend on enumerating SQL syntax.
- **Tested against 55 attack queries** written by an independent review: none returned
  restricted data at layer 3, and the only one that passed layer 2 reads a harmless setting.
  Thirteen of them are in the test suite.

### 3. The Judge: nothing reaches the database unchecked — *Tested*, [`nl2sql/judge.py`](nl2sql/judge.py)

Checks run cheapest first:

| Check | Catches |
|---|---|
| Exactly one statement | Stacked queries (`SELECT 1; DROP TABLE users`) |
| Read-only | `DELETE`, `DROP`, `COPY`, `ATTACH`, `PRAGMA`, `SET`, and table functions that read files (`read_csv('/etc/passwd')`) |
| Role check on the parsed SQL | Restricted tables and columns (including the indirect forms above), `SELECT *` on partly restricted tables |
| `EXPLAIN` dry-run against the real schema, no data scanned | Invented columns, wrong table names, type errors |
| Optional semantic check by a second model call | Valid SQL that answers the wrong question |

A rejection sends its reasons back to the Builder for one retry. The demo shows a query
that used a non-existent column `type`, was rejected by the dry-run, and was fixed on the
second attempt.

**Defence in depth:** the execution connection itself has external file access disabled
and its configuration locked. Even if a file-reading query slipped past the Judge, it
could not touch the filesystem, and no query can turn that setting back on. Both layers
are tested.

### 4. Ask instead of guess — *Tested*, [`nl2sql/confidence.py`](nl2sql/confidence.py)

An ambiguous question ("top customers last month": by spend or visits? which month?) shows
up in the model's own token probabilities. The pipeline scores the Builder's output two
ways:
- the geometric-mean token probability, for overall certainty;
- the weakest single token, because one uncertain column or filter value is often what
  makes a query wrong.

Below either threshold, it returns a clarifying question and runs nothing. The default
thresholds are placeholders; they are meant to be calibrated on a labelled question set.
This needs a model API that returns log-probabilities; OpenAI-compatible endpoints,
including vLLM and TensorRT-LLM servers, do.

### 5. Evaluation — *Measured* (small open models, CPU), [`eval/`](eval)

[`eval/run_eval.py`](eval/run_eval.py) asks twelve questions with gold SQL in three modes,
same model, temperature 0:
- **Builder only:** one attempt, executed as-is.
- **Builder + Judge:** the Judge with one retry on rejection; confidence gate off.
- **Builder + Judge + gate:** the full pipeline, at the default (untuned) thresholds.

Every question ends in exactly one outcome per mode: correct, wrong, error, or clarified.
All four are reported, so a clarification is never counted as a success.

**Runs:** Qwen2.5-Coder-Instruct at 1.5B and 7B parameters, Q4_K_M GGUF files pinned to
their Hugging Face revisions, on llama.cpp with 2 CPU cores, about 9–10 minutes each. Model
file hashes, settings and every generated query are in [`eval/results/`](eval/results).

| Model | Mode | Correct | Wrong | Error | Clarified |
|---|---|---|---|---|---|
| 1.5B | Builder only | 3 | 5 | 4 | 0 |
| 1.5B | Builder + Judge | 3 | 5 | 4 | 0 |
| 1.5B | Builder + Judge + gate | 3 | 4 | 3 | 2 |
| 7B | Builder only | 4 | 6 | 2 | 0 |
| 7B | Builder + Judge | 4 | 7 | 1 | 0 |
| 7B | Builder + Judge + gate | 4 | 7 | 1 | 0 |

*Measured, 12 questions.* What it shows:
- **Most failures are wrong meaning, not broken SQL.** The models wrote valid SQL that
  answered a different question: "lapsed" taken as an old signup date instead of the
  `lapsed` segment, a percentage instead of a share, a list of users where a count was
  asked. The Judge cannot catch that by design; the optional semantic check (a second
  model call), business definitions in the prompt, or a stronger model are what address it.
- **The Judge stopped every broken query before it touched data,** at the dry-run. Its one
  retry turned a single error into runnable SQL (7B, q05), and that SQL was still wrong:
  the retry makes a query run, not right.
- **The confidence gate needs calibrating per model.** On 1.5B it turned two failures into
  clarifying questions and blocked no correct answer. On 7B it never fired: the 7B model
  scored 0.91–0.97 geometric-mean probability on its wrong answers, above the threshold.
- **The bigger model was not much better here.** 4 against 3 correct, on different
  questions. Twelve questions are too few to compare models; this is a behaviour check,
  not a benchmark.
- **Schema retrieval caused two of the 1.5B errors:** the questions needed `users`, which
  the two-table prompt left out. Three tables in the prompt
  ([`_k3`](eval/results/qwen2.5-coder-1.5b-q4_k_m_k3.json)) still gave 3 correct; the model
  then picked wrong tables or columns.
- **Access control showed up.** The evaluation runs as `admin`, and the 7B model joined the
  `user_pii` table in three answers it did not need it for. Under `marketing` that table is
  absent from the role's connection (section 2), so those queries could not reach it.
- **The runs found a Judge bug, now fixed.** A column the model invented, or a table alias
  it never defined, was reported as "role may not read", and policy rejections are final,
  so the Builder never got its retry. Both now go to the dry-run, which allows a retry;
  a test covers them. Real restricted tables and columns are still rejected as before.

Reproduce, or point the same harness at a larger model on any OpenAI-compatible endpoint
that returns log-probabilities (vLLM, TensorRT-LLM):

```bash
pip install llama-cpp-python
NL2SQL_BACKEND=local NL2SQL_GGUF=models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf \
    python eval/run_eval.py --out eval/results/run.json
NL2SQL_BASE_URL=http://localhost:8000/v1 NL2SQL_MODEL=<model> python eval/run_eval.py
```

### 6. Fine-tuning with LoRA — *Measured* (CPU), [`lora/`](lora)

The evaluation showed the models' main failure is this warehouse's meaning, not SQL
syntax. That is what a fine-tune on a company's own question/SQL history teaches, so the
same pipeline was run with a small model before and after a LoRA fine-tune.

- **Data** ([`lora/make_train_data.py`](lora/make_train_data.py)): 136 question → SQL pairs
  from templates, each checked by running it. No evaluation question or gold SQL is in the
  training set (five candidates were dropped by that check); concepts overlap on purpose,
  as they would in real query logs. Each prompt is built exactly as the pipeline builds it.
- **Training** ([`lora/train_lora.py`](lora/train_lora.py)): Qwen2.5-Coder-0.5B-Instruct,
  rank 16 on all attention and MLP projections, 8.8M trainable parameters (1.7%), loss on
  the SQL only, 3 epochs, 25 minutes on 2 CPU cores. The adapter is in
  [`lora/adapter/`](lora/adapter).

| Model (transformers, CPU) | Mode | Correct | Wrong | Error | Clarified |
|---|---|---|---|---|---|
| 0.5B base | Builder only | 4 | 4 | 4 | 0 |
| 0.5B base | Builder + Judge + gate | 3 | 3 | 2 | 4 |
| 0.5B + LoRA | Builder only | 5 | 4 | 3 | 0 |
| 0.5B + LoRA | Builder + Judge + gate | 5 | 5 | 2 | 0 |

*Measured, 12 questions* ([base](eval/results/qwen2.5-coder-0.5b-base.json),
[LoRA](eval/results/qwen2.5-coder-0.5b-lora.json)). What it shows:
- **It learned the warehouse's patterns.** Three questions the base model missed came out
  right: the click-through-rate formula, a 7-day window as `days_ago < 7`, and ranking
  categories by count.
- **It also learned a habit.** In training, alias `u` always meant `users`. On two
  questions it joined `u` to the personal-data table instead and lost answers the base
  model had right. Net: 5 against 4 correct, too few questions to call it an improvement.
- **Fine-tuning moved the confidence scores.** The base model's gate asked four clarifying
  questions (one on a question it had right); after LoRA the model scored 0.89–1.00 on
  everything and the gate never fired. Thresholds have to be recalibrated after a
  fine-tune.
- **The training loss fell from 0.43 to 0.002:** the model fits its 136 examples almost
  exactly. More varied training data is the fix, not more epochs.

### 7. Serving with vLLM — *Measured* (one NVIDIA H100 PCIe), [`serving/vllm/`](serving/vllm)

[`serving/vllm/serve_and_eval.sh`](serving/vllm/serve_and_eval.sh) starts one vLLM server
with the base model and the LoRA adapter (vLLM applies the adapter per request, so one copy
of the base weights serves both), then runs the same evaluation against each over vLLM's
OpenAI-compatible API, with log-probabilities. It was run once with vLLM 0.33.0 on a rented
NVIDIA H100 PCIe ([`eval/results/vllm-env.txt`](eval/results/vllm-env.txt)).

| Model (vLLM, GPU, bf16) | Mode | Correct | Wrong | Error | Clarified |
|---|---|---|---|---|---|
| 0.5B base | Builder only | 4 | 4 | 4 | 0 |
| 0.5B base | Builder + Judge + gate | 4 | 3 | 3 | 2 |
| 0.5B + LoRA | Builder only | 6 | 3 | 3 | 0 |
| 0.5B + LoRA | Builder + Judge + gate | 6 | 4 | 2 | 0 |

*Measured, 12 questions* ([base](eval/results/vllm-qwen2.5-coder-0.5b-base.json),
[LoRA](eval/results/vllm-qwen2.5-coder-0.5b-lora.json)). Against the CPU run above:
- **The same SQL, mostly.** For each model, 11 of the 12 first drafts are identical to the
  CPU run's. vLLM computes in bfloat16 and the CPU run in FP32, and the rounding
  difference is enough to change a token now and then.
- **One changed draft decided the LoRA gain.** On "top 5 users by total spend" the GPU
  draft skipped the `u` join to the personal-data table and came out right, so LoRA scored
  6 against 5 on the CPU. Over both runs the adapter is worth one or two questions out of
  12: too few to call it more than that.
- **The gate sits on a knife edge.** "How many users are in each segment?" scored 0.78 on
  the CPU and 0.81 on the GPU, either side of the 0.8 threshold, so the gate asked on one
  and answered on the other. Confidence thresholds belong to a model *and* the stack that
  serves it; moving from CPU to GPU serving is a reason to recheck them.

## What runs here

| Component | Status | Where |
|---|---|---|
| Synthetic users/events generator | **Measured** | [`data/`](data) |
| Segmentation (pandas fallback of the cuDF code path) | **Measured** (CPU) | [`segmentation/`](segmentation), [`results/`](results) |
| Schema retrieval, three-layer access control, Judge, confidence gate, retry, execution | **Tested** (36 tests, scripted model) | [`nl2sql/`](nl2sql), [`tests/`](tests) |
| End-to-end walk-through of the four outcomes | **Measured** (scripted model) | [`demo.py`](demo.py), [`results/demo.txt`](results/demo.txt) |
| Segmentation on RAPIDS cuDF | **Designed** (same code, needs a GPU) | [`segmentation/`](segmentation) |
| Builder only vs Builder + Judge vs full pipeline, on a real model | **Measured** (0.5B, 1.5B and 7B open models, CPU, 12 questions) | [`eval/`](eval), [`eval/results/`](eval/results) |
| LoRA fine-tune and before/after evaluation | **Measured** (0.5B, CPU) | [`lora/`](lora) |
| vLLM serving of the base model and the adapter, same evaluation | **Measured** (vLLM 0.33.0, one H100 PCIe, 12 questions) | [`serving/vllm/`](serving/vllm), [`eval/results/`](eval/results) |

## Run it

```bash
pip install -r requirements.txt
./run_all.sh                 # generates data, runs segmentation and the demo, runs the tests (~10 s)
```

## Limitations

- The tests use a scripted model stand-in; they check control flow, not SQL quality.
- The real-model evaluation is 12 questions on synthetic data with 0.5B to 7B models. It
  shows the pipeline's behaviour, not production accuracy, and is too small to compare models.
- The LoRA training data is template-generated (136 pairs). Real query logs are more varied;
  this shows the method, not a production fine-tune.
- The vLLM path is written but has not been run (no GPU here).
- Grading compares exact result sets, so a correct list of users where the gold query
  returns a count scores as wrong.
- The confidence thresholds are uncalibrated defaults; the evaluation shows they need
  calibrating per model.
- The clarifying question is generic; a production system would ask about the specific
  low-probability token (the metric, the time window, the segment).
- Schema retrieval is lexical; with hundreds of tables it should use embeddings.
- No GPU numbers are reported.
- Role-scoped connections copy each role's columns into memory. At warehouse scale the same
  boundary comes from database grants or per-role views, not copies.

## Author

Saurabh Rai — AI infrastructure solution architecture.
GitHub: [saurabh9498](https://github.com/saurabh9498) · LinkedIn: [saurabh-rai-aipm](https://www.linkedin.com/in/saurabh-rai-aipm/)
