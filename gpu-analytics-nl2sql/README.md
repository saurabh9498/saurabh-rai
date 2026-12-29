# GPU Analytics with a Guarded Natural-Language-to-SQL Layer

**Audience segmentation written once for RAPIDS cuDF (GPU) or pandas (CPU), and a
Builder + Judge natural-language-to-SQL (NL-to-SQL) layer that never runs a query until it
is safe, permitted and plausible — and asks a clarifying question when the model is unsure.**

> **Honest framing.** This is not client code and it is not a benchmark of the production
> system. It rebuilds the design as runnable, tested code on synthetic data. Every claim is
> labelled: **Measured** (produced by code here), **Tested** (behaviour verified by tests
> with a scripted model stand-in), or **Designed** (written to run against a real model or
> GPU, not run here). The evaluation runs two small open models (1.5B and 7B parameters)
> on CPU, so its numbers show how the pipeline behaves with real models; they are not the
> accuracy of the production system.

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
- **The run found a Judge bug, now fixed.** A column the model invented was reported as
  "role may not read", and policy rejections are final, so the Builder never got its
  retry. Non-existent columns now go to the dry-run, which allows a retry; a test covers it.

Reproduce, or point the same harness at a larger model on any OpenAI-compatible endpoint
that returns log-probabilities (vLLM, TensorRT-LLM):

```bash
pip install llama-cpp-python
NL2SQL_BACKEND=local NL2SQL_GGUF=models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf \
    python eval/run_eval.py --out eval/results/run.json
NL2SQL_BASE_URL=http://localhost:8000/v1 NL2SQL_MODEL=<model> python eval/run_eval.py
```

## What runs here

| Component | Status | Where |
|---|---|---|
| Synthetic users/events generator | **Measured** | [`data/`](data) |
| Segmentation (pandas fallback of the cuDF code path) | **Measured** (CPU) | [`segmentation/`](segmentation), [`results/`](results) |
| Schema retrieval, three-layer access control, Judge, confidence gate, retry, execution | **Tested** (36 tests, scripted model) | [`nl2sql/`](nl2sql), [`tests/`](tests) |
| End-to-end walk-through of the four outcomes | **Measured** (scripted model) | [`demo.py`](demo.py), [`results/demo.txt`](results/demo.txt) |
| Segmentation on RAPIDS cuDF | **Designed** (same code, needs a GPU) | [`segmentation/`](segmentation) |
| Builder only vs Builder + Judge vs full pipeline, on a real model | **Measured** (1.5B and 7B open models, CPU, 12 questions) | [`eval/`](eval), [`eval/results/`](eval/results) |

## Run it

```bash
pip install -r requirements.txt
./run_all.sh                 # generates data, runs segmentation and the demo, runs the tests (~10 s)
```

## Limitations

- The tests use a scripted model stand-in; they check control flow, not SQL quality.
- The real-model evaluation is 12 questions on synthetic data with 1.5B and 7B models. It
  shows the pipeline's behaviour, not production accuracy, and is too small to compare models.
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
