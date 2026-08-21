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
* 📖 **Readable codebase** - Focused implementation in about 3,000 lines of Python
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

## Prefix Cache Performance

The fixed matrix uses 1K-token prefixes with fan-out 8; Partial COW uses a
200-token prefix. Output is the number of generated completion tokens.

| Workload | Output | Metric | Upstream | Prefix cache | Change | Prefill query tokens |
|---|---:|---|---:|---:|---:|---:|
| No sharing | 1 | req/s | 22.69 | 22.82 | 1.006x | 8,200 → 8,200 |
| No sharing | 128 | output tok/s | 594.27 | 605.73 | 1.019x | 8,200 → 8,200 |
| Completed prefix | 1 | req/s | 192.54 | 681.76 | 3.541x | 8 → 8 |
| Completed prefix | 128 | output tok/s | 813.55 | 841.67 | 1.035x | 8 → 8 |
| In-flight sharing | 1 | req/s | 22.32 | 129.76 | 5.814x | 8,200 → 1,032 |
| In-flight sharing | 128 | output tok/s | 598.09 | 808.74 | 1.352x | 8,200 → 1,032 |
| Partial COW | 1 | req/s | 125.68 | 879.48 | 6.998x | 1,608 → 8 |
| Partial COW | 128 | output tok/s | 982.44 | 1,069.34 | 1.088x | 1,608 → 8 |

## Benchmark

See `bench.py` for benchmark.

**Test Configuration:**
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
