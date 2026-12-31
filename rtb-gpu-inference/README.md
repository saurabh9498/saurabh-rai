# Real-Time Bidding on GPUs: DLRM Inference Under a 100 ms Timeout

**A reconstruction of the architecture behind a CPU-to-GPU migration for real-time ad
bidding: a 1.2 TB DLRM trained on one 8×H100 node, compiled to INT8 TensorRT, and served
by Triton on a fleet of 24 GB A10G GPUs in EKS.**

> **Honest framing.** This is not client code and it is not a benchmark of the production
> system. It rebuilds the design as runnable code, configuration and sizing math. Every
> number below is labelled: **Measured** (produced by code in this folder), **Derived**
> (arithmetic from stated inputs, reproduced by a script here), or **Designed** (a
> configuration or script for GPU hardware that is not run here).

## The problem

An ad exchange gives a bidder **100 ms** from request to bid price. A late bid is a lost
bid. A gradient-boosted model on CPUs was fast enough until the feature space grew and
the platform moved to a **Deep Learning Recommendation Model (DLRM)**. On CPUs the DLRM
forward pass pushed latency past the timeout, so a large share of bids on the most
valuable audience segments were dropped. Adding CPUs does not fix that: it is a
throughput-per-request problem, so the silicon had to change.

## Architecture

```mermaid
flowchart TB
    subgraph Train["Training — one 8×H100 node, retrained on a schedule"]
        T1["PyTorch DLRM, 1.2 TB FP32<br/>row-wise Adagrad on embeddings, Adam on dense layers"]
        T2["Hot rows replicated on all 8 GPUs<br/>cold tail in host DRAM via UVM"]
        T3["Checkpoints via GPUDirect Storage<br/>to local NVMe RAID 0"]
    end
    subgraph Build["Build pipeline — every scheduled model update"]
        B1["Export dense scorer to ONNX"] --> B2["TensorRT INT8 build on an A10G<br/>KL-divergence calibration on real traffic"]
    end
    subgraph Serve["Serving — A10G fleet on EKS"]
        S1["Triton: INT8 engine ~5 GB<br/>dynamic batching ≤128, ≤5 ms queue"]
        S2["VRAM hot cache ~7 GB<br/>most-requested embedding rows"]
        S3[("Redis cold tail<br/>~293 GB")]
        S4["KEDA scales on Triton queue time"]
    end
    Train --> Build --> Serve
    S1 -- lookup --> S2
    S2 -- miss --> S3
```

The model is split on purpose. The **embedding tables** (almost all of the 1.2 TB) are
served outside the inference engine, from a VRAM hot cache with a Redis cold tail. Only
the **dense scorer** (bottom MLP, feature interaction, top MLP) is compiled into the
TensorRT engine. [`model/dlrm.py`](model/dlrm.py) implements exactly that split, and a
test confirms it computes the same function as the unsplit model.

## Design decisions and the numbers behind them

### 1. Training a 1.2 TB model on a 640 GB node — *Derived*, [`sizing/training_memory.py`](sizing/training_memory.py)

| Problem | Numbers | Fix |
|---|---|---|
| Naive Adam training needs weights + gradients + two optimizer states | 4 × 1.2 TB = **4.8 TB** vs **640 GB** HBM (7.5× over) | Row-wise sparse Adagrad on embedding tables: one FP32 accumulator per row, **9.4 GB** instead of 2.4 TB of Adam state. Adam kept for the small dense layers. Cold rows tiered to the node's 2 TB host DRAM via Unified Virtual Memory (UVM). |
| Zipfian traffic sends most lookups to one or two GPUs and saturates the AllToAll | — | Replicate the hottest **3% (36 GB)** of rows on every GPU: **288 GB** of HBM traded for local reads. |
| `torch.save` goes through a CPU bounce buffer | 1.2 TB at ~5 GB/s ≈ **240 s** of idle H100s per checkpoint | GPUDirect Storage straight to NVMe: at 45 GB/s, **27 s**. |

The UVM trade-off is deliberate: a host-memory lookup crosses PCIe Gen5 at ~64 GB/s
against ~3,350 GB/s of HBM3, about **52× slower**, so it is confined to rows that are
rarely touched.

### 2. Fitting the serving footprint in 24 GB — *Derived*, [`sizing/vram_budget.py`](sizing/vram_budget.py)

INT8 post-training quantization cuts the 1.2 TB FP32 embeddings to **300 GB**: still
12× the GPU. So each A10G's 24 GB is split three ways:

| Slice | Size | Why |
|---|---|---|
| INT8 TensorRT engine (dense layers) | ~5 GB | Reserved for the production scorer. (The stand-in model in this repo compiles to a few MB.) |
| Runtime workspace | ~12 GB | Activations for 128-request batches, TensorRT scratch, CUDA context. Cutting it to grow the cache causes out-of-memory errors at peak. |
| Hot embedding cache | ~7 GB | **54.7M rows of 2.34B (2.33%)**, assuming 128-dim INT8 rows. Small tables (device type, ad format) sit here in full. |
| Redis cold tail | ~293 GB | One network hop away. |

### 3. Does a 2.3% cache absorb the traffic? — *Measured (simulation)*, [`sim/hot_cache_sim.py`](sim/hot_cache_sim.py)

It depends on how skewed the traffic is. Under a Zipf law with exponent *s*, the
per-lookup hit rate for a cache holding the top 2.33% of 2.34B rows is:

| Zipf *s* | 0.9 | 1.0 | 1.1 | 1.2 |
|---|---|---|---|---|
| Hit rate per lookup | 64.8% | 83.0% | 94.4% | 98.6% |

A **98% hit rate needs *s* ≥ 1.17.** The analytic formula agrees with a Monte Carlo
simulation to within 0.03 percentage points in the committed run; the tests enforce
0.2 points.

Training's skew is lower: if the top 3% of rows carry 80% of lookups, *s* ≈ 0.97. My
reading is that the serving cache refreshes its hot list from a short recent window, which
is more concentrated than a training window covering days. Either way, the skew of your own
traffic decides how big the cache must be, so measure it before sizing.

### 4. The latency budget — *Derived*, [`sizing/latency_budget.py`](sizing/latency_budget.py)

| Stage | ms |
|---|---|
| Network in (exchange → load balancer → pod) | 5 |
| Triton queue (dynamic-batching cap) | 5 |
| INT8 forward pass | 25–30 |
| Network out | 5 |
| **Hot path p99** | **45** |
| Cold path (+ one Redis round trip, ~15 ms) | 60 |

Two traps sit in this table.

- **The hit rate is per lookup, not per request.** A request goes cold if *any* of its
  lookups into a big table misses. Only the two huge ID tables (user and device) have cold
  tails; the small tables live in VRAM in full. At 98% per lookup, 1 − 0.98² ≈ **4% of
  requests** go cold. All of a request's misses go in one batched Redis call, so it pays one
  hop, not several. If all 26 tables could miss, 41% of requests would go cold.
- **4% is more than the 1% tail that p99 describes.** So the blended p99 is bounded by the
  cold path, **~60 ms, not a weighted average.** That still clears 100 ms. Treat 60 ms as
  conservative: it assumes the cold requests run at the cold path's own p99. Getting p99
  back onto the hot path needs fewer than 1% cold requests, which means a **per-lookup hit
  rate above 99.5%**.

### 5. Build and serving configuration — *Designed*; GPU run *Measured*

- **Compile on the target silicon.** TensorRT picks kernels for the exact GPU it builds on,
  so the engine is built on a transient A10G builder node
  ([`build/build_engine.sh`](build/build_engine.sh)).
- **KL-divergence (entropy) INT8 calibration** on real traffic, so rare activation outliers
  do not stretch the quantization scale. Two versions: TensorRT 8.6's in-build calibrator
  ([`build/calibrator.py`](build/calibrator.py)), and the TensorRT 10 path, explicit Q/DQ
  nodes inserted by NVIDIA TensorRT Model Optimizer
  ([`build/quantize_onnx.py`](build/quantize_onnx.py)), which runs here (below).
- **Dynamic batching capped at 5 ms and 128 requests**, matching the queue slice of the
  latency budget ([`config.pbtxt`](serving/model_repository/dlrm_dense/config.pbtxt)).
- **Autoscaling on GPU queue time, not CPU.** CPU lags bursty bid traffic. KEDA scales
  when Triton's average queue time passes 15 ms
  ([`keda-scaledobject.yaml`](deploy/k8s/keda-scaledobject.yaml)).
- **A 5-minute startup probe.** An init container pulls ~12 GB (engine plus hot-cache
  snapshot), then Triton loads both into VRAM and warms up. A liveness probe tuned for
  steady state would kill Triton mid-load and loop forever, so the startup probe holds it
  off for up to 5 minutes ([`triton-deployment.yaml`](deploy/k8s/triton-deployment.yaml)).
- **A 5-second preStop hook**, so a spot-instance reclaim drains the in-flight batch
  instead of dropping it.

**INT8 graph, checked on CPU — *Measured*.** Model Optimizer quantizes the exported scorer
with entropy calibration on 2,048 requests; ONNX Runtime then compares it with the FP32
graph on 20,000 other requests ([`results/int8_agreement.json`](results/int8_agreement.json)):
- All six linear layers and the feature interaction are quantized (10 Q/DQ pairs).
- The INT8 graph ranks **99.1%** of request pairs in the same order as FP32 (ranking is
  what the auction uses); predicted click probability moves by 0.0024 on average, at most
  0.022.
- Two defaults had to be overridden to get there, both worth knowing: Model Optimizer
  quantizes only MatMul unless told to include Gemm, and without serving shapes it assumes
  batch 1, treats every layer as a matrix-vector product that cannot use Tensor Cores, and
  leaves it in FP32.

The stand-in scorer is not trained and the requests are synthetic, so this is agreement
with FP32, not accuracy on bid traffic.

**On a GPU — *Measured*, one NVIDIA H100 PCIe.** [`build/gpu_build_and_bench.sh`](build/gpu_build_and_bench.sh)
builds FP16 and INT8 engines with `trtexec` (NGC TensorRT 24.08, TensorRT 10.3), serves the
INT8 engine with the repo's Triton configuration, and measures end-to-end throughput and
latency with `perf_analyzer`, one request per client so the dynamic batcher does the
batching. It ran once, on an H100 PCIe rather than the A10G the design targets, so the
absolute numbers are faster than an A10G's would be; the shape of the results is what
carries over ([`results/gpu/`](results/gpu)).

| Engine, batch 64 (`trtexec`) | GPU time per batch (median) | Batches per second |
|---|---|---|
| FP16 | 48 µs | 12,299 |
| INT8 (Q/DQ) | 50 µs | 10,289 |

- **INT8 did not make this scorer faster.** The stand-in scorer compiles to a few MB: at
  batch 64 the GPU finishes it in about 50 µs either way. What the logs do show is that
  the CPU takes longer to launch each INT8 batch (median 57 µs against 41 µs for FP16),
  and `trtexec` warns that both runs may be limited by launch time rather than GPU work.
  The likely cause is the extra layers that convert between INT8 and higher precision,
  but these logs do not prove it; a per-layer profile would. The production scorer
  (~5 GB, 25–30 ms in the latency budget) is the case INT8 is for, and a model this small
  cannot show it. What carries over is the habit: build both engines and time them
  before choosing.

| Clients (`perf_analyzer`) | Requests per second | p99 latency | Average time in Triton's queue |
|---|---|---|---|
| 1 | 168 | 6.2 ms | 5.2 ms |
| 4 | 626 | 6.8 ms | 5.1 ms |
| 16 | 2,542 | 7.0 ms | 4.7 ms |
| 64 | 21,045 | 4.7 ms | 0.8 ms |

- **At low load, latency is the batching window.** The stand-in model runs in about 0.15 ms.
  Each client sends one request at a time, so at most that many requests are waiting.
  Triton sends a batch early only when it reaches a preferred size, and the smallest is
  32. With 16 clients or fewer it never gets there, so every request waits out the 5 ms
  `max_queue_delay`. With 64 clients, 32 requests gather quickly, batches go out early,
  and p99 *falls* to 4.7 ms while throughput rises 125×.
- **The queue roughly matched its budget.** The latency budget (section 4) gives Triton's
  queue 5 ms. The measured average was slightly above that at 1 and 4 clients (5.2 and
  5.1 ms) and below it at 16 and 64 clients. The full wait is paid only when traffic is
  light.

### 6. Fused kernels for the embedding lookup — *Tested* on CPU, *Measured* on one H100 PCIe, [`kernels/`](kernels)

Every bid turns 26 (feature, ID) pairs into rows of the INT8 hot cache and converts them to
FP32 for the scorer: offset, gather, dequantize. In PyTorch that is several GPU kernels with
intermediate tensors between them, and the model's own `EmbeddingStore` is 26 lookups plus a
stack. [`kernels/embedding_gather.py`](kernels/embedding_gather.py) does it in one Triton
kernel (OpenAI's Python GPU-kernel language, not NVIDIA's Triton server): one program per
(request, feature) pair reads one INT8 row and its scale and writes the FP32 row. Work like
this is pure memory traffic, so the measure is effective bandwidth against the GPU's peak.

The same operation is also written in CUDA C++ as a PyTorch extension
([`kernels/csrc/`](kernels/csrc)): one thread block per pair, each thread reading four INT8
values as one 32-bit load and writing four floats as one 128-bit store when the row length
allows it.

- **Tested:** run through Triton's CPU interpreter, its output is bit-identical to the
  PyTorch version, including rows wider than one block, widths that are not a power of
  two, and the last row of every table; dequantized values stay within half a step of the
  original FP32 rows; out-of-range IDs are refused ([`tests/test_kernel.py`](tests/test_kernel.py)).
  The C++ extension's CPU build is compiled and checked the same way, including its
  optional bounds check, which also catches an ID past the end of its own table that would
  otherwise read a row of the next one (off in timed runs). Its CUDA kernel needs
  a CUDA compiler and a GPU, so it is compiled for the first time on the GPU run, inside
  NVIDIA's PyTorch container, and checked bit-for-bit against PyTorch before it is timed.
- **Measured:** [`kernels/bench_gather.py`](kernels/bench_gather.py) times the Triton and
  CUDA C++ kernels against eager PyTorch, `torch.compile` (which can fuse the same
  operations) and the model's per-table FP32 lookups, inside NVIDIA's PyTorch 24.08
  container on an H100 PCIe (peak 2,000 GB/s). Both kernels compiled on the GPU and the
  CUDA bounds check refused an out-of-table ID ([`results/gpu/kernel_bench.json`](results/gpu/kernel_bench.json)).

| Method, median per call | Batch 128 | Batch 4,096 | Share of peak bandwidth at 4,096 |
|---|---|---|---|
| Model's FP32 lookups (26 tables) | 291 µs | 323 µs | — (reads 4× the bytes) |
| Eager PyTorch, INT8 | 29 µs | 223 µs | 16% |
| `torch.compile`, INT8 | 7.7 µs | **51 µs** | **68%** |
| Triton kernel (this repo) | 7.7 µs | 93 µs | 37% |
| CUDA C++ kernel (this repo) | 7.7 µs | 75 µs | 46% |

- **Fusing pays.** The CUDA C++ kernel is 3× faster than eager PyTorch at batch 4,096 and
  4× faster than the model's per-table FP32 lookups.
- **`torch.compile` beat both hand-written kernels** at batch 4,096. Its generated kernel
  chooses its own block shape; these kernels use one fixed block per (request, feature)
  pair and 4-byte loads. On an operation this simple the compiler is the better default.
- **At batch 128 every fused version takes the same 7.7 µs.** At that size the time is the
  fixed cost of launching a GPU kernel, not the work, so no kernel can do better.

## What runs here

| Component | Status | Where |
|---|---|---|
| DLRM model and serving split, verified equal to the full model | **Measured** (test) | [`model/`](model) |
| ONNX export, verified against PyTorch output | **Measured** (test) | [`model/export_onnx.py`](model/export_onnx.py) |
| Training memory, VRAM and latency sizing | **Derived** (scripts + tests) | [`sizing/`](sizing) |
| Hot-cache hit rate vs traffic skew | **Measured** (simulation) | [`sim/`](sim) |
| Batch-size vs latency/throughput on CPU | **Measured** (CPU only) | [`bench/`](bench), [`results/bench_cpu.json`](results/bench_cpu.json) |
| INT8 Q/DQ graph (TensorRT Model Optimizer) and its agreement with FP32 | **Measured** (CPU, ONNX Runtime) | [`build/quantize_onnx.py`](build/quantize_onnx.py), [`results/int8_agreement.json`](results/int8_agreement.json) |
| TensorRT FP16/INT8 engines, Triton serving, `perf_analyzer` latency and throughput | **Measured** (one H100 PCIe, not the A10G target) | [`build/gpu_build_and_bench.sh`](build/gpu_build_and_bench.sh), [`results/gpu/`](results/gpu) |
| Fused INT8 gather + dequantize kernels: Triton language and CUDA C++ | **Tested** on CPU (Triton interpreter; C++ CPU build), bit-identical to PyTorch; **Measured** on one H100 PCIe | [`kernels/`](kernels), [`results/gpu/`](results/gpu) |
| Kubernetes and KEDA manifests | **Designed** (YAML and key fields validated by tests) | [`deploy/`](deploy) |
| Triton model configuration | **Designed** for the A10G; served on one H100 PCIe in the GPU run | [`serving/`](serving) |

**The CPU benchmark** shows the trade-off Triton's batcher manages. In the committed run
on a 2-core sandbox, batch 128 delivered about **3.9×** the throughput of batch 1 while
median latency rose from 0.04 ms to 1.2 ms. On shared hardware the multiple moves between
runs, roughly 4× to 8× across the runs made while building this; the shape is the point,
not the number. The model is a laptop-sized stand-in, so these are not A10G numbers.

## Run it

```bash
pip install -r requirements.txt
./run_all.sh          # regenerates results/ and runs the tests (~1 minute, CPU only)
```

## Limitations

- The model is a small stand-in (26 tables × 100k rows). Production scale is handled by
  the sizing scripts, not by instantiating a 1.2 TB model.
- Nothing in `build/`, `serving/` or `deploy/` has been run against GPUs from this repo.
- The latency budget assumes each path runs at its own p99; real distributions overlap,
  so the real blended p99 sits below the 60 ms bound.
- The INT8 build uses TensorRT 8.6 implicit calibration. TensorRT 10 replaces it with
  explicit Q/DQ quantization from TensorRT Model Optimizer.
- The Zipf model is an assumption. Real traffic drifts with time of day and live events,
  which is why the hot list has to be refreshed rather than computed once.

## Author

Saurabh Rai — AI infrastructure solution architecture.
GitHub: [saurabh9498](https://github.com/saurabh9498) · LinkedIn: [saurabh-rai-aipm](https://www.linkedin.com/in/saurabh-rai-aipm/)
