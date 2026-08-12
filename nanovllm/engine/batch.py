from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    import torch

    from nanovllm.engine.sequence import Sequence


class BatchPhase(str, Enum):
    FRESH_PREFILL = "fresh_prefill"
    DECODE = "decode"
    RESUMED_PREFILL = "resumed_prefill"

    @property
    def is_prefill(self) -> bool:
        return self is not BatchPhase.DECODE


@dataclass(frozen=True, slots=True)
class COWAction:
    """A pinned partial-page copy committed only after a successful forward."""

    transaction_id: int
    sequence_id: int
    logical_block_index: int
    source_block_id: int
    destination_block_id: int
    valid_tokens: int
    cached_tokens_before: int
    cached_tokens_on_commit: int
    source_generation: int
    destination_generation: int


@dataclass(frozen=True, slots=True)
class ScheduledSequence:
    """Immutable execution snapshot derived from ``Sequence.block_table``."""

    sequence: Sequence
    query_start: int
    valid_block_ids: tuple[int, ...]
    slot_mapping: tuple[int, ...]
    cached_tokens_after: int

    @property
    def sequence_id(self) -> int:
        return self.sequence.seq_id

    @property
    def query_end(self) -> int:
        return self.query_start + self.query_token_count

    @property
    def query_token_count(self) -> int:
        return len(self.slot_mapping)

    @property
    def kv_context_len(self) -> int:
        return self.cached_tokens_after

    @property
    def write_kv(self) -> bool:
        return bool(self.slot_mapping) and self.slot_mapping[0] >= 0

    @classmethod
    def from_sequence(
        cls,
        sequence: Sequence,
        *,
        block_size: int,
        query_start: int,
        query_token_count: int,
        kv_context_len: int,
        cached_tokens_before: int,
        cached_tokens_after: int,
        write_kv: bool = True,
    ) -> ScheduledSequence:
        """Build the effective pages and KV slots from the sole table owner."""

        if kv_context_len != cached_tokens_after:
            raise ValueError("KV context and computed frontier must agree")
        num_pages = (kv_context_len + block_size - 1) // block_size
        pages = tuple(sequence.block_table[:num_pages])
        if len(pages) != num_pages:
            raise RuntimeError("Sequence does not own every effective KV page")
        if write_kv:
            slots = tuple(
                pages[index // block_size] * block_size + index % block_size
                for index in range(query_start, query_start + query_token_count)
            )
        else:
            slots = (-1,) * query_token_count
        return cls(
            sequence,
            query_start,
            pages,
            slots,
            cached_tokens_after,
        )


@dataclass(frozen=True, slots=True)
class SampleTarget:
    sequence_index: int
    query_row: int


@dataclass(frozen=True, slots=True)
class SchedulerBatch:
    """One homogeneous sub-forward and its transactional side effects."""

    batch_id: int
    phase: BatchPhase
    sequences: tuple[ScheduledSequence, ...]
    cow_actions: tuple[COWAction, ...] = ()
    sample_targets: tuple[SampleTarget, ...] = ()

    @property
    def is_prefill(self) -> bool:
        return self.phase.is_prefill


@dataclass(frozen=True, slots=True)
class SchedulerOutput:
    step_id: int
    batches: tuple[SchedulerBatch, ...]

    @property
    def num_query_tokens(self) -> int:
        return sum(
            plan.query_token_count
            for batch in self.batches
            for plan in batch.sequences
        )

    @property
    def num_prefill_query_tokens(self) -> int:
        return sum(
            plan.query_token_count
            for batch in self.batches
            if batch.is_prefill
            for plan in batch.sequences
        )

    @property
    def num_sequences(self) -> int:
        return sum(len(batch.sequences) for batch in self.batches)


@dataclass(frozen=True, slots=True)
class RunnerOutput:
    batch_id: int
    samples: tuple[tuple[int, int], ...]
    completed_cow_transaction_ids: tuple[int, ...]


class KVBlockCopyAdapter(Protocol):
    """Return an optional completion whose ``wait`` quiesces async work."""

    def __call__(
        self,
        kv_cache: torch.Tensor,
        action: COWAction,
    ) -> object | None: ...
