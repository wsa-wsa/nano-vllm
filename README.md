<p align="center">
<img width="300" src="assets/logo.png">
</p>

<p align="center">
<a href="https://trendshift.io/repositories/15323" target="_blank"><img src="https://trendshift.io/api/badge/repositories/15323" alt="GeeeekExplorer%2Fnano-vllm | Trendshift" style="width: 250px; height: 55px;" width="250" height="55"/></a>
</p>

# Nano-vLLM

A lightweight vLLM implementation built from scratch.

## Key Features

* 🚀 **Fast offline inference** - Comparable inference speeds to vLLM
* 📖 **Readable codebase** - A focused implementation with explicit runtime contracts
* ⚡ **Optimization Suite** - Prefix caching, Tensor Parallelism, Torch compilation, CUDA graph, etc.

## Installation

```bash
pip install git+https://github.com/GeeeekExplorer/nano-vllm.git
```

## Model Download

To download the model weights manually, use the following command:
```bash
huggingface-cli download --resume-download Qwen/Qwen3-0.6B \
  --local-dir ~/huggingface/Qwen3-0.6B/ \
  --local-dir-use-symlinks False
```

## Quick Start

See `example.py` for usage. The API mirrors vLLM's interface with minor differences in the `LLM.generate` method:
```python
from nanovllm import LLM, SamplingParams
llm = LLM("/YOUR/MODEL/PATH", enforce_eager=True, tensor_parallel_size=1)
sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
prompts = ["Hello, Nano-vLLM."]
outputs = llm.generate(prompts, sampling_params)
outputs[0]["text"]
```

### Prefix and pinned-CPU KV cache

The Prefix runtime and its bounded pinned-CPU tier are opt-in and currently
support one GPU (`tensor_parallel_size=1`):

```python
llm = LLM(
    "/YOUR/MODEL/PATH",
    enable_prefix_cache=True,
    cpu_kv_cache_bytes=512 * 1024**2,
    cpu_kv_cache_max_inflight_transfers=2,
)

# Fixed-label gauges and lifetime counters; returns {"enabled": False}
# when the CPU tier is disabled.
snapshot = llm.tier_snapshot()
```

Pinned capacity is a hard limit and never falls back to pageable memory. The
runtime restores or recomputes CPU-resident prefixes using its measured cost
policy. Transfer failures only fall back when explicitly classified as
recoverable; other CUDA failures remain visible to the caller.

The TP=1 implementation includes generation-checked GPU/CPU leases,
transactional D2H and H2D copies on a dedicated CUDA stream, H2D
single-flight, pressure-driven offload/reclamation, H2D restore, partial-page COW,
and adaptive restore-versus-recompute decisions. `tier_snapshot()` reports
fixed-schema gauges, transfer/decision counters, and H2D, Prefill, and cached
read-only-query observations. It intentionally does not claim exact
GPU-hit/CPU-hit/miss classification or independent queue, device-copy, and
TTFT traces yet. The repository suite currently contains 155 passing tests,
including real-CUDA transfer and failure-convergence gates.

## Benchmark

See `bench.py` for benchmark.

Prefix-cache ABBA workloads live in `benchmarks/prefix_cache_benchmark.py`;
restore-versus-recompute workloads live in
`benchmarks/tiered_kv_benchmark.py`.

### Cache benchmark method

The following results were measured on an NVIDIA RTX 4060 Laptop GPU with
Qwen3-0.6B in BF16, PyTorch 2.9.1+cu130, and CUDA 13.0. Every value is the
median of six timed samples: two fresh processes, one warmup per process, and
three repeats per process. The process order is symmetric ABBA, timing is
CUDA-synchronized, and model loading is excluded. Greedy output SHA-256
digests matched for every compared route.

```bash
python benchmarks/prefix_cache_benchmark.py \
  --model /PATH/TO/QWEN3-0.6B \
  --workload same_wave_shared:8:257 \
  --workload no_share:8:257 \
  --workload completed_partial_reuse:4:200 \
  --repeats 3 --warmups 1

python benchmarks/tiered_kv_benchmark.py \
  --model /PATH/TO/QWEN3-0.6B \
  --scenario restore_only --scenario lifecycle \
  --prompt-tokens 256 --repeats 3 --warmups 1
```

Prefix speedup is `Legacy / Prefix`, so values above 1 are faster:

| Workload | Legacy | Prefix | Speedup | Query tokens | COW copies |
|---|---:|---:|---:|---:|---:|
| Shared prefix, 8 x 257 | 93.29 ms | 77.13 ms | **1.210x** | 2056 -> 264 | 0 |
| No shared prefix, 8 x 257 | 91.79 ms | 93.20 ms | 0.985x | 2056 -> 2056 | 0 |
| Completed partial reuse, 4 x 200 | 82.78 ms | 45.03 ms | **1.838x** | 800 -> 203 | 3 |

`restore_only` measures follower materialization after producer and D2H setup;
`lifecycle` includes producer Prefill, D2H, GPU drop, and the follower. The
ratio column is `forced recompute / adaptive`:

| Execution | Scope | Adaptive | Forced restore | Forced recompute | Ratio | Adaptive decisions |
|---|---|---:|---:|---:|---:|---|
| CUDA Graph | Restore only | 26.55 ms | 12.00 ms | 37.76 ms | **1.422x** | 4 restore / 2 recompute |
| CUDA Graph | Lifecycle | 54.20 ms | 56.61 ms | 91.56 ms | **1.689x** | 6 restore |
| Eager | Restore only | 40.95 ms | 35.36 ms | 38.56 ms | 0.942x | 6 recompute |
| Eager | Lifecycle | 83.94 ms | 89.92 ms | 80.84 ms | 0.963x | 6 recompute |

Each sample starts from one 29,360,128-byte D2H-offloaded page. Restore performs
one H2D and a one-token cached query; recompute performs no H2D and processes
256 query tokens. The Graph path benefits materially from restoring. Eager
correctly chooses recompute, but the measured adaptive path remains 3.8-5.9%
slower than the forced-recompute oracle. The no-share Prefix path is 1.5%
slower than Legacy. These local single-model results should not be extrapolated
to other GPUs, models, context lengths, or concurrent serving workloads.

### Regression coverage

`python -m unittest discover -v tests` runs 155 tests. The performance workloads
cover shared-prefix coalescing, no-share fallback, partial-page COW, D2H/H2D,
Graph/Eager execution, lifecycle cost, and adaptive materialization. The
correctness suite additionally covers generation reuse, stale completions,
single-flight fanout, cancellation, pressure eviction, host reclamation,
failure rollback, accounting convergence, and default-off Legacy behavior.
CUDA-specific tests skip automatically when CUDA pinned memory is unavailable.

**Original vLLM comparison configuration:**
- Hardware: RTX 4070 Laptop (8GB)
- Model: Qwen3-0.6B
- Total Requests: 256 sequences
- Input Length: Randomly sampled between 100–1024 tokens
- Output Length: Randomly sampled between 100–1024 tokens

**Performance Results:**
| Inference Engine | Output Tokens | Time (s) | Throughput (tokens/s) |
|----------------|-------------|----------|-----------------------|
| vLLM           | 133,966     | 98.37    | 1361.84               |
| Nano-vLLM      | 133,966     | 93.41    | 1434.13               |


## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=GeeeekExplorer/nano-vllm&type=Date)](https://www.star-history.com/#GeeeekExplorer/nano-vllm&Date)
