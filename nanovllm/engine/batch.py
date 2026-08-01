from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    import torch

    from nanovllm.engine.sequence import Sequence


class BatchPhase(str, Enum):
    """A homogeneous execution phase within one scheduler step."""

    FRESH_PREFILL = "fresh_prefill"
    DECODE = "decode"
    RESUMED_PREFILL = "resumed_prefill"

    @property
    def is_prefill(self) -> bool:
        return self is not BatchPhase.DECODE


@dataclass(frozen=True, slots=True)
class COWAction:
    """A provisional partial-page copy that must precede KV writes.

    The source remains pinned by the cache manager until the scheduler commits
    ``transaction_id`` after a successful runner return.  The runner only
    performs the device copy; it never mutates allocator or Sequence state.
    """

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

    def __post_init__(self) -> None:
        integer_fields = (
            self.transaction_id,
            self.sequence_id,
            self.logical_block_index,
            self.source_block_id,
            self.destination_block_id,
            self.valid_tokens,
            self.cached_tokens_before,
            self.cached_tokens_on_commit,
            self.source_generation,
            self.destination_generation,
        )
        if any(value < 0 for value in integer_fields):
            raise ValueError("COW action fields must be non-negative")
        if self.source_block_id == self.destination_block_id:
            raise ValueError("COW source and destination blocks must differ")
        if self.valid_tokens == 0:
            raise ValueError("COW must copy at least one valid token")
        if (
            self.cached_tokens_on_commit
            != self.cached_tokens_before + self.valid_tokens
        ):
            raise ValueError("COW commit frontier must cover the copied prefix")

    @property
    def src_block_id(self) -> int:
        return self.source_block_id

    @property
    def dst_block_id(self) -> int:
        return self.destination_block_id


@dataclass(frozen=True, slots=True)
class ScheduledSequence:
    """Immutable execution metadata derived from a Sequence block table.

    ``valid_block_ids`` is a per-forward snapshot, not a second mutable block
    table owner.  It must contain exactly the pages covering
    ``kv_context_len``.  ``slot_mapping`` has one entry per query token and
    uses ``-1`` for a read-only, fully cached query row.
    """

    sequence: Sequence
    query_start: int
    query_token_count: int
    kv_context_len: int
    valid_block_ids: tuple[int, ...]
    slot_mapping: tuple[int, ...]
    cached_tokens_before: int
    cached_tokens_after: int
    write_kv: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "valid_block_ids", tuple(self.valid_block_ids))
        object.__setattr__(self, "slot_mapping", tuple(self.slot_mapping))
        if self.query_start < 0:
            raise ValueError("query_start must be non-negative")
        if self.query_token_count <= 0:
            raise ValueError("query_token_count must be positive")
        if self.kv_context_len < self.query_end:
            raise ValueError("KV context cannot end before the query")
        if len(self.slot_mapping) != self.query_token_count:
            raise ValueError("slot_mapping must contain one slot per query token")
        if any(block_id < 0 for block_id in self.valid_block_ids):
            raise ValueError("valid block IDs must be non-negative")
        block_size = self.sequence.block_size
        expected_pages = (self.kv_context_len + block_size - 1) // block_size
        if len(self.valid_block_ids) != expected_pages:
            raise ValueError("valid block snapshot must cover exactly the KV context")
        if self.cached_tokens_before < 0:
            raise ValueError("cached_tokens_before must be non-negative")
        if not (
            self.cached_tokens_before
            <= self.cached_tokens_after
            <= self.kv_context_len
        ):
            raise ValueError("invalid cached-token success frontier")
        if self.write_kv:
            if any(slot < 0 for slot in self.slot_mapping):
                raise ValueError("writable queries require physical KV slots")
            expected_slots = tuple(
                self.valid_block_ids[token_index // block_size] * block_size
                + token_index % block_size
                for token_index in range(self.query_start, self.query_end)
            )
            if self.slot_mapping != expected_slots:
                raise ValueError("slot mapping disagrees with the Sequence pages")
        elif any(slot != -1 for slot in self.slot_mapping):
            raise ValueError("read-only queries must use the -1 KV slot sentinel")

    @property
    def sequence_id(self) -> int:
        return self.sequence.seq_id

    @property
    def query_end(self) -> int:
        return self.query_start + self.query_token_count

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
        """Build a validated forward snapshot from the sole block-table owner."""

        if block_size <= 0:
            raise ValueError("block_size must be positive")
        num_valid_blocks = (kv_context_len + block_size - 1) // block_size
        valid_block_ids = tuple(sequence.block_table[:num_valid_blocks])
        if len(valid_block_ids) != num_valid_blocks:
            raise ValueError("Sequence does not own every effective KV page")
        if write_kv:
            query_end = query_start + query_token_count
            slots = tuple(
                valid_block_ids[token_index // block_size] * block_size
                + token_index % block_size
                for token_index in range(query_start, query_end)
            )
        else:
            slots = (-1,) * query_token_count
        return cls(
            sequence=sequence,
            query_start=query_start,
            query_token_count=query_token_count,
            kv_context_len=kv_context_len,
            valid_block_ids=valid_block_ids,
            slot_mapping=slots,
            cached_tokens_before=cached_tokens_before,
            cached_tokens_after=cached_tokens_after,
            write_kv=write_kv,
        )

    @property
    def cached_tokens_on_success(self) -> int:
        """Compatibility alias for the post-forward computed frontier."""

        return self.cached_tokens_after


@dataclass(frozen=True, slots=True)
class SampleTarget:
    """Select one row in the batch's flattened query-token tensor."""

    sequence_index: int
    query_row: int

    def __post_init__(self) -> None:
        if self.sequence_index < 0 or self.query_row < 0:
            raise ValueError("sample target fields must be non-negative")


@dataclass(frozen=True, slots=True)
class SchedulerBatch:
    """One homogeneous sub-forward emitted by a scheduler."""

    batch_id: int
    phase: BatchPhase
    sequences: tuple[ScheduledSequence, ...]
    cow_actions: tuple[COWAction, ...] = ()
    sample_targets: tuple[SampleTarget, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "sequences", tuple(self.sequences))
        object.__setattr__(self, "cow_actions", tuple(self.cow_actions))
        object.__setattr__(self, "sample_targets", tuple(self.sample_targets))
        if self.batch_id < 0:
            raise ValueError("batch_id must be non-negative")
        if not self.sequences:
            raise ValueError("scheduler batches cannot be empty")

        plans = {plan.sequence_id: plan for plan in self.sequences}
        if len(plans) != len(self.sequences):
            raise ValueError("a sequence may appear only once in a batch")
        if self.phase is BatchPhase.DECODE and any(
            plan.query_token_count != 1 for plan in self.sequences
        ):
            raise ValueError("decode plans must contain exactly one query token")

        transactions: set[int] = set()
        for action in self.cow_actions:
            if action.transaction_id in transactions:
                raise ValueError("duplicate COW transaction in one batch")
            transactions.add(action.transaction_id)
            plan = plans.get(action.sequence_id)
            if plan is None:
                raise ValueError("COW action refers to a sequence outside the batch")
            if action.valid_tokens >= plan.sequence.block_size:
                raise ValueError("COW is only valid for a partial block")
            if action.logical_block_index >= len(plan.valid_block_ids):
                raise ValueError("COW logical block is outside effective KV pages")
            if (
                plan.valid_block_ids[action.logical_block_index]
                != action.destination_block_id
            ):
                raise ValueError("COW destination is not the Sequence-owned page")

        query_row_start = 0
        query_rows_by_sequence: list[range] = []
        for plan in self.sequences:
            query_rows_by_sequence.append(
                range(query_row_start, query_row_start + plan.query_token_count)
            )
            query_row_start += plan.query_token_count

        targeted_sequences: set[int] = set()
        for target in self.sample_targets:
            if target.sequence_index >= len(self.sequences):
                raise ValueError("sample target sequence index is outside the batch")
            if target.sequence_index in targeted_sequences:
                raise ValueError("a sequence may have at most one sample target")
            targeted_sequences.add(target.sequence_index)
            plan = self.sequences[target.sequence_index]
            query_rows = query_rows_by_sequence[target.sequence_index]
            if target.query_row not in query_rows:
                raise ValueError("sample target row belongs to another query")
            token_index = plan.query_start + target.query_row - query_rows.start
            if token_index != plan.sequence.num_tokens - 1:
                raise ValueError(
                    "only the final currently available token may be sampled"
                )

    @property
    def is_prefill(self) -> bool:
        return self.phase.is_prefill


@dataclass(frozen=True, slots=True)
class SchedulerOutput:
    """Ordered homogeneous sub-forwards for a single scheduling step."""

    step_id: int
    batches: tuple[SchedulerBatch, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "batches", tuple(self.batches))
        if self.step_id < 0:
            raise ValueError("step_id must be non-negative")
        batch_ids = [batch.batch_id for batch in self.batches]
        if len(set(batch_ids)) != len(batch_ids):
            raise ValueError("batch IDs must be unique within a scheduler step")
        fresh_batches = [
            batch
            for batch in self.batches
            if batch.phase is BatchPhase.FRESH_PREFILL
        ]
        if fresh_batches and len(self.batches) != 1:
            raise ValueError("fresh prefill must be exclusive within its step")
        phases = tuple(batch.phase for batch in self.batches)
        allowed_phases = {
            (),
            (BatchPhase.FRESH_PREFILL,),
            (BatchPhase.DECODE,),
            (BatchPhase.RESUMED_PREFILL,),
            (BatchPhase.DECODE, BatchPhase.RESUMED_PREFILL),
        }
        if phases not in allowed_phases:
            raise ValueError(
                "scheduler batches must be ordered decode then resumed prefill"
            )
        sequence_ids = [
            plan.sequence_id
            for batch in self.batches
            for plan in batch.sequences
        ]
        if len(set(sequence_ids)) != len(sequence_ids):
            raise ValueError("a sequence may run only once per scheduler step")
        transaction_ids = [
            action.transaction_id
            for batch in self.batches
            for action in batch.cow_actions
        ]
        if len(set(transaction_ids)) != len(transaction_ids):
            raise ValueError("COW transaction IDs must be unique per step")

    @property
    def cow_actions(self) -> tuple[COWAction, ...]:
        return tuple(
            action for batch in self.batches for action in batch.cow_actions
        )

    @property
    def sample_targets(self) -> tuple[SampleTarget, ...]:
        return tuple(
            target for batch in self.batches for target in batch.sample_targets
        )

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

    def __post_init__(self) -> None:
        object.__setattr__(self, "samples", tuple(self.samples))
        object.__setattr__(
            self,
            "completed_cow_transaction_ids",
            tuple(self.completed_cow_transaction_ids),
        )

    @property
    def token_ids(self) -> list[int]:
        return [token_id for _, token_id in self.samples]


class KVBlockCopyAdapter(Protocol):
    """Injectable COW copy operation.

    Implementations must enqueue the full copy on the current CUDA stream or
    return a completion whose ``wait()`` quiesces work even when it reports an
    asynchronous failure. An adapter must not raise after enqueueing work that
    is not ordered on the current stream and for which it returned no
    completion. Exceptions are propagated only after returned completions are
    drained, so the scheduler can safely roll back provisional pages.
    """

    def __call__(
        self,
        kv_cache: torch.Tensor,
        action: COWAction,
    ) -> object | None: ...
