"""Shared fixtures and invariants for Prefix cache tests."""

from collections import Counter
from types import SimpleNamespace

from nanovllm.config import Config
from nanovllm.engine.batch import ModelRunnerOutput
from nanovllm.engine.prefix_scheduler import PrefixScheduler
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.sampling_params import SamplingParams


BLOCK_SIZE = 4


def sequence(tokens, max_tokens=8):
    Sequence.block_size = BLOCK_SIZE
    return Sequence(
        list(tokens), SamplingParams(max_tokens=max_tokens, ignore_eos=True)
    )


def scheduler(total=8, prefill=8, max_sequences=8, blocks=32, **overrides):
    Sequence.block_size = BLOCK_SIZE
    values = dict(
        max_num_seqs=max_sequences,
        max_num_batched_tokens=total,
        max_num_prefill_tokens=prefill,
        eos=-1,
        kvcache_block_size=BLOCK_SIZE,
        num_kvcache_blocks=blocks,
        prefix_coalescing_min_tokens=0,
        prefix_coalescing_min_saved_tokens=0,
        prefix_coalescing_max_output_tokens=(
            Config.__dataclass_fields__["prefix_coalescing_max_output_tokens"].default
        ),
    )
    values.update(overrides)
    return PrefixScheduler(SimpleNamespace(**values))


def allocate(manager, seq):
    allocated, block_copy = manager.try_allocate(seq)
    assert allocated
    return block_copy


def publish(manager, seq, frontier):
    seq.num_scheduled_tokens = frontier - seq.num_cached_tokens
    manager.publish_computed_prefix(seq, frontier)
    seq.num_cached_tokens = frontier
    seq.num_scheduled_tokens = 0


def runner_output(batch):
    seq_ids = (
        batch.sequences[target.sequence_index].seq_id
        for target in batch.sample_targets
    )
    return ModelRunnerOutput(
        batch.batch_id,
        tuple((seq_id, 50_000 + index) for index, seq_id in enumerate(seq_ids)),
        tuple(block_copy.copy_id for block_copy in batch.block_copies),
    )


def active_decode(target, prompt, completion, *, max_tokens=8):
    seq = sequence(prompt, max_tokens=max_tokens)
    assert allocate(target.block_manager, seq) is None
    seq.num_scheduled_tokens = len(prompt)
    target.block_manager.publish_computed_prefix(seq, len(prompt))
    seq.num_cached_tokens = len(prompt)
    seq.num_scheduled_tokens = 0
    seq.append_token(completion)
    seq.status = SequenceStatus.RUNNING
    seq.is_prefill = False
    target.running.append(seq)
    return seq


def prefix_entries(manager):
    return tuple(manager._prefix_tree._nodes.values())


def block_state(manager, block_id: int) -> dict[str, int]:
    block = manager.blocks[block_id]
    return {
        "generation": block.generation,
        "sequence_refs": block.sequence_ref_count,
        "cache_ref_count": block.cache_ref_count,
        "copy_refs": block.copy_ref_count,
        "total_ref_count": block.total_ref_count,
    }


def copy_or_rollback(manager, block_copy, copy_callback) -> None:
    manager.validate_copy(block_copy)
    try:
        copy_callback(
            block_copy.source_block_id,
            block_copy.destination_block_id,
            block_copy.num_tokens,
        )
    except BaseException:
        manager.rollback_copy(block_copy)
        raise


def assert_manager_invariants(manager, seqs=()) -> bool:
    free_list = list(manager.free_block_ids)
    free = set(free_list)
    assert len(free_list) == len(free)
    entries = prefix_entries(manager)
    tree_cache_refs = Counter(entry.block_id for entry in entries)
    transaction_pins = Counter(
        transaction.action.source_block_id
        for transaction in manager._pending_copies.values()
    )
    for block in manager.blocks:
        assert block.sequence_ref_count >= 0
        assert block.cache_ref_count == tree_cache_refs[block.block_id]
        assert block.copy_ref_count == transaction_pins[block.block_id]
        assert (block.block_id in free) == (block.total_ref_count == 0)

    seqs = tuple(seqs)
    if seqs:
        sequence_refs = Counter(
            block_id for seq in seqs for block_id in seq.block_table
        )
        for block in manager.blocks:
            assert block.sequence_ref_count >= sequence_refs[block.block_id]

    for transaction in manager._pending_copies.values():
        manager.validate_copy(transaction.action)

    tree = manager._prefix_tree
    visited = {}

    def visit(entry, parent) -> None:
        assert entry.parent is parent
        assert 0 < len(entry.block_tokens) <= tree.block_size
        if entry.children:
            assert len(entry.block_tokens) == tree.block_size
        assert manager._get_block_generation(entry.block_id) == entry.block_generation
        assert entry.last_access > 0
        assert entry.identity not in visited
        assert tree._nodes.get(entry.identity) is entry
        visited[entry.identity] = entry
        for key, child in entry.children.items():
            assert key == child.block_tokens
            visit(child, entry)

    for key, root in tree._roots.items():
        assert key == root.block_tokens
        visit(root, None)
    assert visited == tree._nodes
    return True
