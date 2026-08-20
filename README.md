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

The attribution/throughput workloads live in
`benchmarks/cache_throughput_benchmark.py` and
`benchmarks/tier_throughput_benchmark.py`. The smaller latency probes remain in
`benchmarks/prefix_cache_benchmark.py` and `benchmarks/tiered_kv_benchmark.py`.

### Cache benchmark method

The following results were measured on an NVIDIA RTX 4060 Laptop GPU with
Qwen3-0.6B in BF16, PyTorch 2.9.1+cu130, and CUDA 13.0. Every cell contains ten
timed samples: two fresh processes, one warmup and five repeats per process.
The Prefix process order is upstream/tree-only/full/full/tree-only/upstream;
the tier order is adaptive/restore/recompute/recompute/restore/adaptive. CUDA
is synchronized after every engine step, model loading is excluded, request
tokens are fixed, and Greedy output SHA-256 digests match across every route.

`upstream` is the actual `bb823b3` worktree, not the current Legacy mode.
`tree-only` enables the new Prefix Tree and partial COW but disables in-flight
coalescing. `full` enables producer/follower coalescing. Effective hit rate is
defined consistently across versions as one minus executed Prefill Query Token
divided by logical timed Prompt Token; it is not presented as an internal hit
counter.

```bash
git worktree add --detach /tmp/nanovllm-upstream-bb823b3 bb823b3
python benchmarks/cache_throughput_benchmark.py \
  --model /PATH/TO/QWEN3-0.6B \
  --upstream-root /tmp/nanovllm-upstream-bb823b3 \
  --current-commit 7a9d072 --upstream-commit bb823b3 \
  --repeats 5 --warmups 1 \
  --output-json benchmarks/results/cache_throughput_rtx4060_20260820.json

python benchmarks/tier_throughput_benchmark.py \
  --model /PATH/TO/QWEN3-0.6B \
  --cpu-kv-cache-mib 512 --repeats 5 --warmups 1 \
  --output-json benchmarks/results/tier_throughput_rtx4060_20260820.json
```

### Functional attribution

Output length is one token here to isolate Prefill. Throughput ratio is
`experiment / baseline`; values above one are faster.

| Feature / workload | Correct baseline | Experiment | Baseline req/s | Experiment req/s | Ratio | Prefill Query Token |
|---|---|---|---:|---:|---:|---:|
| Partial-block reuse, completed 200-token prefix, fanout 4 | upstream whole-block Hash Cache | tree-only partial COW | 44.90 | 328.82 | **7.32x** | 804 -> 4 |
| In-flight coalescing, same-wave 1K prefix, fanout 8 | tree-only | full producer/follower | 14.61 | 40.55 | **2.78x** | 8200 -> 1032 |
| Completed aligned 1K prefix, fanout 8 | upstream Hash Cache | full | 185.07 | 217.00 | **1.17x** | 8 -> 8 |
| No shared prefix, 1K prompts, fanout 8 | upstream | full | 17.93 | 12.75 | **0.71x** | 8200 -> 8200 |
| Coalescing at fanout 2, 1K prefix | tree-only | full | 21.39 | 10.07 | **0.47x** | 2050 -> 1026 |

This is a mixed result, not an unconditional speedup: partial COW and fanout
8+ coalescing are strong, while the current full scheduler has a 28.9%
no-share throughput penalty and over-serializes fanout 2.

### Prefix length, fanout, and arrival rate

TTFT is P50/P95. With one output token it also equals end-to-end latency.

| Shared prefix / fanout | upstream req/s | tree-only req/s | full req/s | full/upstream | full TTFT ms | Query Token | Effective hit |
|---|---:|---:|---:|---:|---:|---:|---:|
| 256 / 8 | 35.35 | 34.18 | 87.15 | **2.47x** | 90.5 / 149.2 | 2056 -> 264 | 87.2% |
| 1K / 8 | 15.27 | 14.61 | 40.55 | **2.66x** | 196.3 / 205.9 | 8200 -> 1032 | 87.4% |
| 4K / 4 | 4.35 | 4.34 | 6.27 | **1.44x** | 630.7 / 713.7 | 16388 -> 4100 | 75.0% |

| 1K same-wave fanout | upstream req/s | tree-only req/s | full req/s | full/tree-only | full TTFT ms |
|---:|---:|---:|---:|---:|---:|
| 2 | 21.50 | 21.39 | 10.07 | 0.47x | 173.0 / 211.1 |
| 4 | 22.10 | 22.06 | 23.16 | 1.05x | 161.2 / 179.6 |
| 8 | 15.27 | 14.61 | 40.55 | **2.78x** | 196.3 / 205.9 |
| 16 | 22.34 | 22.23 | 86.10 | **3.87x** | 167.4 / 188.9 |

| 1K fanout 8 arrival gap | upstream req/s | tree-only req/s | full req/s | full TTFT ms |
|---:|---:|---:|---:|---:|
| 0 ms | 15.27 | 14.61 | 40.55 | 196.3 / 205.9 |
| 10 ms | 58.96 | 40.88 | 40.32 | 44.5 / 155.1 |
| 50 ms | 19.94 | 20.17 | 20.06 | 43.4 / 155.3 |

At nonzero gaps, earlier requests can publish before later arrivals, so the
upstream Hash Cache also executes only 1032 Prefill Query Token. Coalescing no
longer provides the same-wave benefit and its scheduler overhead remains.

### Decode guard: 128 output tokens

| Mode | Request req/s | Output tok/s | TTFT ms P50/P95 | E2E ms P50/P95 | TPOT ms P50/P95 | Peak GPU allocated |
|---|---:|---:|---:|---:|---:|---:|
| upstream | 3.42 | 438.39 | 666.6 / 819.8 | 2336.4 / 2710.0 | 13.15 / 14.88 | 4.62 GiB |
| tree-only | 2.79 | 357.32 | 822.2 / 892.2 | 2866.2 / 3062.3 | 16.02 / 17.12 | 4.62 GiB |
| full | 2.87 | 367.59 | **194.6 / 201.2** | 2785.7 / 2832.0 | 20.41 / 20.77 | 4.43 GiB |

The full path cuts TTFT substantially but is 16.1% below upstream request and
output throughput; TPOT regresses. Prefix Prefill is working, but Decode-path
overhead still dominates long-output end-to-end performance.

### Pinned-CPU tier throughput

Every timed wave starts from a CPU-only prefix (initial CPU candidate rate
100%, GPU candidate rate 0%). Producer Prefill and D2H setup are excluded from
request latency but retained in raw data. Coalescing is disabled to isolate
H2D single-flight. `Adaptive/best` compares request throughput with the faster
fixed policy, so values near one are desired.

| Graph workload | Adaptive req/s | Forced restore | Forced recompute | Adaptive/best | Adaptive TTFT ms | Query Token A/R | H2D ops / bytes / ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 256, fanout 8, output 1 | 190.42 | 178.61 | 32.45 | 1.066 | 42.0 / 49.4 | 8 / 2056 | 1 / 28 MiB / 4.1 |
| 1K, fanout 8, output 1 | 141.89 | 141.61 | 13.87 | 1.002 | 56.4 / 72.9 | 8 / 8200 | 4 / 112 MiB / 12.6 |
| 4K, fanout 4, output 1 | 32.71 | 35.70 | 4.32 | 0.916 | 122.3 / 131.5 | 4 / 16388 | 16 / 448 MiB / 52.6 |
| 1K, fanout 8, output 128 | 2.98 | 3.00 | 3.13 | 0.954 | 56.7 / 71.3 | 8 / 8200 | 4 / 112 MiB / 12.5 |

Every restoring route performs exactly one H2D per prefix page, independent
of waiter count, proving single-flight. Adaptive chose Restore for all of these
Graph and Eager throughput fixtures; on this hardware concurrent reuse makes
Restore faster even for 256 tokens. It stays within 8.4% of the best fixed
route, but the current global EWMA did not demonstrate a length crossover.
For the 128-token case, Adaptive output throughput is 381.9 tok/s versus 400.2
tok/s for forced recompute and TPOT is 20.69 ms versus 14.62 ms.

Raw request-level samples, fixed token IDs, hashes, peak memory, D2H/H2D
counts, bytes, synchronized time, decisions, and P50/P95 aggregates are stored
in [Prefix JSON](benchmarks/results/cache_throughput_rtx4060_20260820.json),
[Tier Graph JSON](benchmarks/results/tier_throughput_rtx4060_20260820.json),
[Tier Eager JSON](benchmarks/results/tier_throughput_eager_rtx4060_20260820.json),
and [Tier Eager single-request JSON](benchmarks/results/tier_throughput_eager_single_rtx4060_20260820.json).
The 4K sweep uses fanout 4: 4K x 8/16 needs 136/272 logical pages before
Decode, beyond the 134-page upstream fixture. Results are local relative
measurements and should not be extrapolated to another model, GPU, or power
state.

### Regression coverage

`python -m unittest discover -v tests` runs 162 tests. The performance workloads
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
