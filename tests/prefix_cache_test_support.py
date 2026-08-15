"""White-box assertions for the Prefix cache regression suite."""

from collections import Counter


def prefix_entries(manager):
    return tuple(manager._prefix_tree._nodes_by_identity.values())


def block_state(manager, block_id: int) -> dict[str, int]:
    block = manager.blocks[block_id]
    return {
        "generation": block.generation,
        "sequence_refs": block.sequence_ref_count,
        "cache_refs": block.cache_ref_count,
        "pin_refs": block.pin_ref_count,
        "ref_count": block.ref_count,
    }


def copy_cow_or_rollback(manager, action, copy_adapter) -> None:
    manager.validate_cow(action)
    try:
        copy_adapter(
            action.source_block_id,
            action.destination_block_id,
            action.valid_tokens,
        )
    except BaseException:
        manager.rollback_cow(action)
        raise


def assert_manager_invariants(manager, seqs=()) -> bool:
    free_list = list(manager.free_block_ids)
    free = set(free_list)
    assert len(free_list) == len(free)
    entries = prefix_entries(manager)
    tree_cache_refs = Counter(entry.block_id for entry in entries)
    transaction_pins = Counter(
        transaction.action.source_block_id
        for transaction in manager._pending_cows.values()
    )
    for block in manager.blocks:
        assert block.sequence_ref_count >= 0
        assert block.cache_ref_count == tree_cache_refs[block.block_id]
        assert block.pin_ref_count == transaction_pins[block.block_id]
        assert (block.block_id in free) == (block.ref_count == 0)

    seqs = tuple(seqs)
    if seqs:
        sequence_refs = Counter(
            block_id for seq in seqs for block_id in seq.block_table
        )
        for block in manager.blocks:
            assert block.sequence_ref_count >= sequence_refs[block.block_id]

    for transaction in manager._pending_cows.values():
        manager.validate_cow(transaction.action)

    tree = manager._prefix_tree
    visited = {}

    def visit(entry, namespace, parent) -> None:
        assert entry.namespace == namespace
        assert entry.parent is parent
        assert 0 < len(entry.block_tokens) <= tree.block_size
        if entry.children:
            assert len(entry.block_tokens) == tree.block_size
        assert manager._generation_of(entry.block_id) == entry.block_generation
        assert entry.last_access > 0
        assert entry.identity not in visited
        assert tree._nodes_by_identity.get(entry.identity) is entry
        visited[entry.identity] = entry
        for key, child in entry.children.items():
            assert key == child.block_tokens
            visit(child, namespace, entry)

    for namespace, roots in tree._roots.items():
        assert roots
        for key, root in roots.items():
            assert key == root.block_tokens
            visit(root, namespace, None)
    assert visited == tree._nodes_by_identity
    return True
