import os
from dataclasses import dataclass
from transformers import AutoConfig


@dataclass(slots=True)
class Config:
    model: str
    max_num_batched_tokens: int = 16384
    max_num_prefill_tokens: int | None = None
    max_num_seqs: int = 512
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enable_prefix_cache: bool = False
    prefix_coalescing_min_tokens: int = 256
    prefix_coalescing_min_saved_tokens: int = 5120
    prefix_coalescing_max_output_tokens: int = 0
    enforce_eager: bool = False
    hf_config: AutoConfig | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1

    def __post_init__(self):
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        if self.enable_prefix_cache and self.tensor_parallel_size > 1:
            raise NotImplementedError(
                "the Prefix KV path currently supports tensor_parallel_size=1 only; "
                "disable enable_prefix_cache to use the Legacy TP path"
            )
        if self.prefix_coalescing_min_tokens < 0:
            raise ValueError(
                "prefix_coalescing_min_tokens must be non-negative"
            )
        if self.prefix_coalescing_min_saved_tokens < 0:
            raise ValueError(
                "prefix_coalescing_min_saved_tokens must be non-negative"
            )
        if self.prefix_coalescing_max_output_tokens < 0:
            raise ValueError(
                "prefix_coalescing_max_output_tokens must be non-negative"
            )
        if self.max_num_prefill_tokens is None:
            self.max_num_prefill_tokens = self.max_num_batched_tokens
        if self.max_num_batched_tokens <= 0 or self.max_num_prefill_tokens <= 0:
            raise ValueError("scheduler token budgets must be positive")
        self.hf_config = AutoConfig.from_pretrained(self.model)
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
