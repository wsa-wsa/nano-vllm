"""White-box assertions for the Prefix cache regression suite."""

from collections import Counter


def prefix_entries(manager):
    return tuple(manager._prefix_tree._entries_by_id.values())


def block_state(manager, block_id: int) -> dict[str, int]:
    block = manager.blocks[block_id]
    return {
        "generation": block.generation,
        "sequence_refs": block.sequence_ref_count,
        "cache_refs": block.cache_ref_count,
        "pin_refs": block.pin_ref_count,
        "transfer_pins": block.transfer_pin_count,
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
    tree = manager._prefix_tree
    free_list = list(manager.free_block_ids)
    free = set(free_list)
    assert len(free_list) == len(free)
    assert free <= set(range(len(manager.blocks)))

    entries = prefix_entries(manager)
    entry_ids = tuple(entry.entry_id for entry in entries)
    gpu_entries = tuple(entry for entry in entries if entry.gpu_lease is not None)
    cpu_entries = tuple(entry for entry in entries if entry.cpu_lease is not None)
    restore_claim_entries = {}
    for entry in entries:
        for waiter_id in entry.restore_waiters:
            restore_claim_entries.setdefault(waiter_id, set()).add(
                entry.entry_id
            )
    assert manager._restore_claim_entries == restore_claim_entries
    assert all(manager._restore_claim_entries.values())
    gpu_leases = tuple(entry.gpu_lease for entry in gpu_entries)
    cpu_leases = tuple(entry.cpu_lease for entry in cpu_entries)
    assert len(entry_ids) == len(set(entry_ids))
    assert len(gpu_leases) == len(set(gpu_leases))
    assert len(cpu_leases) == len(set(cpu_leases))
    assert all(type(entry_id) is int and entry_id > 0 for entry_id in entry_ids)
    assert all(
        type(entry.entry_epoch) is int and entry.entry_epoch >= 0
        for entry in entries
    )
    assert all(
        type(entry.cpu_last_access) is int and entry.cpu_last_access >= 0
        for entry in entries
    )
    assert all(entry.cpu_last_access > 0 for entry in cpu_entries)
    assert manager._cpu_clock >= max(
        (entry.cpu_last_access for entry in entries),
        default=0,
    )
    assert set(tree._entries_by_id) == set(entry_ids)
    assert set(tree._entry_id_by_gpu_lease) == set(gpu_leases)
    assert set(tree._entry_id_by_gpu_lease.values()) == {
        entry.entry_id for entry in gpu_entries
    }
    assert set(tree._entry_id_by_cpu_lease) == set(cpu_leases)
    assert set(tree._entry_id_by_cpu_lease.values()) == {
        entry.entry_id for entry in cpu_entries
    }
    for entry_id, entry in tree._entries_by_id.items():
        assert entry.entry_id == entry_id
        if entry.gpu_lease is not None:
            assert tree._entry_id_by_gpu_lease.get(entry.gpu_lease) == entry_id
        if entry.cpu_lease is not None:
            assert tree._entry_id_by_cpu_lease.get(entry.cpu_lease) == entry_id
    for gpu_lease, entry_id in tree._entry_id_by_gpu_lease.items():
        entry = tree._entries_by_id.get(entry_id)
        assert entry is not None
        assert entry.gpu_lease == gpu_lease
    for cpu_lease, entry_id in tree._entry_id_by_cpu_lease.items():
        entry = tree._entries_by_id.get(entry_id)
        assert entry is not None
        assert entry.cpu_lease == cpu_lease

    tree_cache_refs = Counter(entry.gpu_lease[0] for entry in gpu_entries)
    transaction_pins = Counter(
        transaction.action.source_block_id
        for transaction in manager._pending_cows.values()
    )
    transfer_pins = Counter(
        transaction.action.gpu_lease[0]
        for transaction in manager._pending_transfers.values()
    )
    for block in manager.blocks:
        assert block.sequence_ref_count >= 0
        assert block.cache_ref_count >= 0
        assert block.pin_ref_count >= 0
        assert block.transfer_pin_count >= 0
        assert block.cache_ref_count == tree_cache_refs[block.block_id]
        assert block.pin_ref_count == transaction_pins[block.block_id]
        assert block.transfer_pin_count == transfer_pins[block.block_id]
        assert (block.block_id in free) == (block.ref_count == 0)
    assert free.isdisjoint(tree_cache_refs)

    for entry in gpu_entries:
        block_id, generation = entry.gpu_lease
        assert 0 <= block_id < len(manager.blocks)
        block = manager.blocks[block_id]
        assert block.generation == generation
        assert block.cache_ref_count > 0
        assert block.ref_count > 0
        assert block_id not in free

    seqs = tuple(seqs)
    if seqs:
        sequence_refs = Counter(
            block_id for seq in seqs for block_id in seq.block_table
        )
        for block in manager.blocks:
            assert block.sequence_ref_count >= sequence_refs[block.block_id]

    for transaction in manager._pending_cows.values():
        manager.validate_cow(transaction.action)

    active_transfers = {
        transaction.action.transfer_id: transaction
        for transaction in manager._pending_transfers.values()
    }
    assert len(active_transfers) == len(manager._pending_transfers)
    assert {
        entry.active_transfer_id
        for entry in entries
        if entry.active_transfer_id is not None
    } == set(active_transfers)
    for transfer_id, transaction in active_transfers.items():
        action = transaction.action
        entry = tree.entry(action.entry_id)
        assert action.transfer_id == transfer_id
        assert entry.active_transfer_id == transfer_id
        assert entry.entry_epoch == action.entry_epoch
        if action.kind.value == "d2h":
            assert entry.gpu_lease == action.gpu_lease
            expected_host_refs = (0, 1)
        else:
            assert entry.gpu_lease is None
            assert entry.cpu_lease == action.cpu_lease
            assert action.gpu_lease not in tree._entry_id_by_gpu_lease
            expected_host_refs = (1, 1)
        if manager.pinned_kv_pool is not None:
            assert manager.pinned_kv_pool.refs(action.cpu_lease) == expected_host_refs

    if manager.pinned_kv_pool is not None:
        for entry in cpu_entries:
            transaction = manager._pending_transfers.get(
                entry.active_transfer_id
            )
            expected = (
                (1, 1)
                if transaction is not None
                and transaction.action.kind.value == "h2d"
                else (1, 0)
            )
            assert manager.pinned_kv_pool.refs(entry.cpu_lease) == expected

    visited = {}

    def visit(entry, namespace, parent) -> None:
        assert type(entry.entry_id) is int and entry.entry_id > 0
        assert type(entry.entry_epoch) is int and entry.entry_epoch >= 0
        assert entry.namespace == namespace
        assert entry.parent is parent
        assert 0 < len(entry.block_tokens) <= tree.block_size
        if entry.children:
            assert len(entry.block_tokens) == tree.block_size
        if entry.gpu_lease is not None:
            block_id, generation = entry.gpu_lease
            assert manager._generation_of(block_id) == generation
            assert block_id not in free
        assert entry.last_access > 0
        assert entry.entry_id not in visited
        assert tree._entries_by_id.get(entry.entry_id) is entry
        if entry.gpu_lease is not None:
            assert (
                tree._entry_id_by_gpu_lease.get(entry.gpu_lease)
                == entry.entry_id
            )
        if entry.cpu_lease is not None:
            assert (
                tree._entry_id_by_cpu_lease.get(entry.cpu_lease)
                == entry.entry_id
            )
        visited[entry.entry_id] = entry
        for key, child in entry.children.items():
            assert key == child.block_tokens
            visit(child, namespace, entry)

    for namespace, roots in tree._roots.items():
        assert roots
        for key, root in roots.items():
            assert key == root.block_tokens
            visit(root, namespace, None)
    assert visited == tree._entries_by_id
    assert {
        entry.gpu_lease: entry_id for entry_id, entry in visited.items()
        if entry.gpu_lease is not None
    } == tree._entry_id_by_gpu_lease
    assert {
        entry.cpu_lease: entry_id for entry_id, entry in visited.items()
        if entry.cpu_lease is not None
    } == tree._entry_id_by_cpu_lease
    return True
