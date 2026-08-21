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
class BlockCopy:
    """Partial-page copy guarded by physical block generations."""

    copy_id: int
    seq_id: int
    block_index: int
    source_block_id: int
    destination_block_id: int
    num_tokens: int
    source_generation: int
    destination_generation: int


@dataclass(frozen=True, slots=True)
class ScheduledSequence:
    """Immutable execution snapshot derived from ``Sequence.block_table``."""

    sequence: Sequence
    query_start: int
    block_ids: tuple[int, ...]
    slot_mapping: tuple[int, ...] | range

    @property
    def seq_id(self) -> int:
        return self.sequence.seq_id

    @property
    def query_token_count(self) -> int:
        return len(self.slot_mapping)

    @property
    def cached_tokens_after(self) -> int:
        return self.query_start + self.query_token_count

    @property
    def write_kv(self) -> bool:
        return bool(self.slot_mapping) and self.slot_mapping[0] >= 0

    @classmethod
    def from_sequence(
        cls,
        sequence: Sequence,
        block_size: int,
        query_start: int,
        query_token_count: int,
        write_kv: bool = True,
    ) -> ScheduledSequence:
        """Build the effective pages and KV slots from the sole table owner."""

        cached_tokens_after = query_start + query_token_count
        num_pages = (cached_tokens_after + block_size - 1) // block_size
        pages = tuple(sequence.block_table[:num_pages])
        if len(pages) != num_pages:
            raise RuntimeError("Sequence does not own every effective KV page")
        if not write_kv:
            slots = (-1,) * query_token_count
        elif not query_token_count:
            slots = ()
        else:
            first_page = query_start // block_size
            last_page = (cached_tokens_after - 1) // block_size
            touched_pages = pages[first_page:last_page + 1]
            first_block = touched_pages[0]
            contiguous = True
            for offset, block_id in enumerate(touched_pages):
                if block_id != first_block + offset:
                    contiguous = False
                    break
            if contiguous:
                first_slot = first_block * block_size + query_start % block_size
                slots = range(first_slot, first_slot + query_token_count)
            else:
                slots = tuple(
                    pages[index // block_size] * block_size + index % block_size
                    for index in range(query_start, query_start + query_token_count)
                )
        return cls(sequence, query_start, pages, slots)

    @classmethod
    def for_decode(cls, sequence: Sequence, block_size: int) -> ScheduledSequence:
        block_ids = tuple(sequence.block_table)
        expected_pages = (sequence.num_tokens + block_size - 1) // block_size
        if len(block_ids) != expected_pages:
            raise RuntimeError("Sequence does not own every Decode KV page")
        query_start = sequence.num_tokens - 1
        slot = block_ids[-1] * block_size + query_start % block_size
        return cls(sequence, query_start, block_ids, (slot,))


@dataclass(frozen=True, slots=True)
class SampleTarget:
    sequence_index: int
    query_row: int


@dataclass(frozen=True, slots=True)
class ScheduleBatch:
    """One homogeneous sub-forward and its transactional side effects."""

    batch_id: int
    phase: BatchPhase
    sequences: tuple[ScheduledSequence, ...]
    block_copies: tuple[BlockCopy, ...] = ()
    sample_targets: tuple[SampleTarget, ...] = ()

    @property
    def is_prefill(self) -> bool:
        return self.phase.is_prefill


@dataclass(frozen=True, slots=True)
class SchedulerOutput:
    batches: tuple[ScheduleBatch, ...]

    @property
    def num_query_tokens(self) -> int:
        return sum(item.query_token_count for batch in self.batches for item in batch.sequences)

    @property
    def num_prefill_query_tokens(self) -> int:
        return sum(
            seq.query_token_count
            for batch in self.batches if batch.is_prefill
            for seq in batch.sequences
        )

    @property
    def num_sequences(self) -> int:
        return sum(len(batch.sequences) for batch in self.batches)


@dataclass(frozen=True, slots=True)
class ModelRunnerOutput:
    batch_id: int
    samples: tuple[tuple[int, int], ...]
    completed_copy_ids: tuple[int, ...]


class BlockCopyCallback(Protocol):
    """Return an optional completion whose ``wait`` quiesces async work."""

    def __call__(
        self,
        kv_cache: torch.Tensor,
        action: BlockCopy,
    ) -> object | None: ...
