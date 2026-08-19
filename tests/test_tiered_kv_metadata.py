import unittest

from nanovllm.engine.prefix_block_manager import PrefixBlockManager
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams
from tests.prefix_cache_test_support import assert_manager_invariants


BLOCK_SIZE = 2


def sequence(tokens):
    Sequence.block_size = BLOCK_SIZE
    return Sequence(
        list(tokens),
        SamplingParams(max_tokens=1, ignore_eos=True),
    )


def allocate(manager, seq):
    allocated, action = manager.try_allocate(seq)
    assert allocated and action is None


def publish(manager, seq):
    seq.num_scheduled_tokens = len(seq.prompt_token_ids)
    manager.publish_computed_prefix(seq, len(seq.prompt_token_ids))
    seq.num_cached_tokens = len(seq.prompt_token_ids)
    seq.num_scheduled_tokens = 0


def logical_match(manager, tokens):
    return manager._prefix_tree.match_entries(
        tokens,
        manager.default_namespace,
        touch=False,
    )


def entries(manager):
    return manager._prefix_tree._entries_by_id


def attach_gpu(manager, entry_id, gpu_lease):
    entry = manager._prefix_tree.entry(entry_id)
    if entry.active_transfer_id is not None:
        raise RuntimeError("cannot attach a GPU lease during a transfer")
    block_id, generation = gpu_lease
    if manager.blocks[block_id].generation != generation:
        raise RuntimeError("cannot attach a stale GPU lease")
    manager._prefix_tree._attach_gpu_lease(entry_id, gpu_lease)
    try:
        manager._retain(block_id, "cache_ref_count", generation)
    except BaseException:
        manager._prefix_tree._detach_gpu_lease(entry_id)
        raise


def detach_gpu(manager, entry_id):
    return manager._detach_gpu_lease(entry_id)


def attach_cpu(manager, entry_id, cpu_lease):
    entry = manager._prefix_tree.entry(entry_id)
    if entry.active_transfer_id is not None:
        raise RuntimeError("cannot attach a CPU lease during a transfer")
    manager._prefix_tree._attach_cpu_lease(entry_id, cpu_lease)
    manager._touch_cpu_entry(entry)


def detach_cpu(manager, entry_id):
    entry = manager._prefix_tree.entry(entry_id)
    if entry.active_transfer_id is not None:
        raise RuntimeError("cannot detach a CPU lease during a transfer")
    if entry.restore_waiters:
        raise RuntimeError("cannot detach a CPU lease with restore waiters")
    return manager._prefix_tree._detach_cpu_lease(entry_id)


def discard_entry(manager, entry_id):
    manager._discard_entry(entry_id)


class TieredPrefixMetadataTests(unittest.TestCase):
    def setUp(self):
        Sequence.block_size = BLOCK_SIZE

    def test_cpu_only_entry_remains_a_logical_match_not_a_gpu_hit(self):
        manager = PrefixBlockManager(1, BLOCK_SIZE)
        producer = sequence([1, 2])
        allocate(manager, producer)
        publish(manager, producer)
        entry = next(iter(entries(manager).values()))
        entry_id = entry.entry_id
        gpu_lease = entry.gpu_lease
        cpu_lease = (7, 3)

        attach_cpu(manager, entry_id, cpu_lease)
        manager.deallocate(producer)
        self.assertEqual(detach_gpu(manager, entry_id), gpu_lease)

        matched_ids, matched_tokens = logical_match(manager, producer.prompt_token_ids)
        self.assertEqual(matched_ids, (entry_id,))
        self.assertEqual(matched_tokens, BLOCK_SIZE)
        self.assertEqual(manager.cached_prefix_tokens(producer.prompt_token_ids), 0)
        self.assertIsNone(manager._prefix_tree.entry(entry_id).gpu_lease)
        self.assertEqual(manager._prefix_tree.entry(entry_id).cpu_lease, cpu_lease)
        self.assertEqual(
            manager._prefix_tree._entry_id_by_cpu_lease[cpu_lease], entry_id
        )
        self.assertNotIn(gpu_lease, manager._prefix_tree._entry_id_by_gpu_lease)
        self.assertTrue(assert_manager_invariants(manager, (producer,)))

    def test_gpu_and_cpu_leases_attach_and_detach_without_changing_identity(self):
        manager = PrefixBlockManager(1, BLOCK_SIZE)
        producer = sequence([10, 11])
        allocate(manager, producer)
        publish(manager, producer)
        entry = next(iter(entries(manager).values()))
        entry_id = entry.entry_id
        entry_epoch = entry.entry_epoch
        old_gpu = entry.gpu_lease
        cpu_lease = (0, 1)

        attach_cpu(manager, entry_id, cpu_lease)
        self.assertEqual(detach_cpu(manager, entry_id), cpu_lease)
        self.assertIsNone(entry.cpu_lease)
        self.assertEqual(entry.gpu_lease, old_gpu)
        self.assertEqual(manager.cached_prefix_tokens([10, 11]), BLOCK_SIZE)

        attach_cpu(manager, entry_id, (0, 2))
        manager.deallocate(producer)
        self.assertEqual(detach_gpu(manager, entry_id), old_gpu)
        self.assertIn(entry_id, entries(manager))

        holder = sequence([90])
        allocate(manager, holder)
        new_gpu = (
            holder.block_table[0],
            manager.blocks[holder.block_table[0]].generation,
        )
        self.assertEqual(new_gpu[0], old_gpu[0])
        self.assertGreater(new_gpu[1], old_gpu[1])
        attach_gpu(manager, entry_id, new_gpu)
        manager.deallocate(holder)

        self.assertEqual(entry.entry_id, entry_id)
        self.assertEqual(entry.entry_epoch, entry_epoch)
        self.assertEqual(entry.gpu_lease, new_gpu)
        self.assertEqual(entry.cpu_lease, (0, 2))
        self.assertEqual(manager.cached_prefix_tokens([10, 11]), BLOCK_SIZE)
        self.assertNotIn(old_gpu, manager._prefix_tree._entry_id_by_gpu_lease)
        self.assertEqual(
            manager._prefix_tree._entry_id_by_gpu_lease[new_gpu], entry_id
        )

    def test_reverse_indexes_reject_aliases_and_stale_gpu_generation(self):
        manager = PrefixBlockManager(4, BLOCK_SIZE)
        first = sequence([20, 21])
        second = sequence([30, 31])
        for item in (first, second):
            allocate(manager, item)
            publish(manager, item)
        first_entry, second_entry = entries(manager).values()
        cpu_lease = (4, 8)

        attach_cpu(manager, first_entry.entry_id, cpu_lease)
        with self.assertRaisesRegex(RuntimeError, "CPU lease"):
            attach_cpu(manager, second_entry.entry_id, cpu_lease)
        self.assertEqual(
            manager._prefix_tree._entry_id_by_cpu_lease,
            {cpu_lease: first_entry.entry_id},
        )

        manager.deallocate(first)
        detach_gpu(manager, first_entry.entry_id)
        stale_gpu = (
            second_entry.gpu_lease[0],
            second_entry.gpu_lease[1] - 1,
        )
        before = dict(manager._prefix_tree._entry_id_by_gpu_lease)
        with self.assertRaisesRegex(RuntimeError, "stale GPU lease"):
            attach_gpu(manager, first_entry.entry_id, stale_gpu)
        self.assertEqual(manager._prefix_tree._entry_id_by_gpu_lease, before)

        self.assertEqual(detach_cpu(manager, first_entry.entry_id), cpu_lease)
        newer_cpu = (cpu_lease[0], cpu_lease[1] + 1)
        attach_cpu(manager, first_entry.entry_id, newer_cpu)
        self.assertNotIn(cpu_lease, manager._prefix_tree._entry_id_by_cpu_lease)
        self.assertEqual(
            manager._prefix_tree._entry_id_by_cpu_lease[newer_cpu],
            first_entry.entry_id,
        )

    def test_gpu_frontier_stops_at_first_cpu_only_page(self):
        manager = PrefixBlockManager(4, BLOCK_SIZE)
        chain = sequence([1, 2, 3, 4])
        allocate(manager, chain)
        publish(manager, chain)
        root, child = entries(manager).values()
        attach_cpu(manager, child.entry_id, (1, 1))
        manager.deallocate(chain)
        detach_gpu(manager, child.entry_id)

        matched_ids, matched_tokens = logical_match(manager, chain.prompt_token_ids)
        self.assertEqual(matched_ids, (root.entry_id, child.entry_id))
        self.assertEqual(matched_tokens, 2 * BLOCK_SIZE)
        self.assertEqual(manager.cached_prefix_tokens(chain.prompt_token_ids), BLOCK_SIZE)

        attach_cpu(manager, root.entry_id, (0, 1))
        detach_gpu(manager, root.entry_id)
        self.assertEqual(manager.cached_prefix_tokens(chain.prompt_token_ids), 0)
        self.assertEqual(logical_match(manager, chain.prompt_token_ids)[1], 4)

    def test_gpu_parent_can_detach_after_descendants_become_cpu_only(self):
        manager = PrefixBlockManager(2, BLOCK_SIZE)
        chain = sequence([1, 2, 3, 4])
        allocate(manager, chain)
        publish(manager, chain)
        root, child = entries(manager).values()
        attach_cpu(manager, child.entry_id, (1, 1))
        manager.deallocate(chain)
        detach_gpu(manager, child.entry_id)
        self.assertEqual(len(manager.free_block_ids), 1)

        replacement = sequence([90, 91, 92, 93])
        allocate(manager, replacement)
        self.assertIsNone(root.gpu_lease)
        self.assertEqual(child.cpu_lease, (1, 1))
        self.assertEqual(len(replacement.block_table), 2)
        self.assertTrue(assert_manager_invariants(manager, (chain, replacement)))

    def test_reattached_gpu_residency_returns_to_eviction_heap(self):
        manager = PrefixBlockManager(1, BLOCK_SIZE)
        producer = sequence([30, 31])
        allocate(manager, producer)
        publish(manager, producer)
        entry = next(iter(entries(manager).values()))
        attach_cpu(manager, entry.entry_id, (0, 1))
        manager.deallocate(producer)
        detach_gpu(manager, entry.entry_id)
        self.assertIsNone(manager._prefix_tree.evict_leaf())

        holder = sequence([80])
        allocate(manager, holder)
        lease = (
            holder.block_table[0],
            manager.blocks[holder.block_table[0]].generation,
        )
        attach_gpu(manager, entry.entry_id, lease)
        manager.deallocate(holder)
        self.assertEqual(manager.evict_cached_blocks_until_free(1), 1)
        self.assertIsNone(entry.gpu_lease)
        self.assertEqual(entry.cpu_lease, (0, 1))
        self.assertEqual(len(manager.free_block_ids), 1)

    def test_non_leaf_can_become_topology_only_without_losing_children(self):
        manager = PrefixBlockManager(4, BLOCK_SIZE)
        chain = sequence([40, 41, 42, 43])
        allocate(manager, chain)
        publish(manager, chain)
        root, child = entries(manager).values()
        root_id = root.entry_id
        child_id = child.entry_id
        root_gpu = root.gpu_lease
        manager.deallocate(chain)

        self.assertEqual(detach_gpu(manager, root_id), root_gpu)
        root = manager._prefix_tree.entry(root_id)
        self.assertIsNone(root.gpu_lease)
        self.assertIsNone(root.cpu_lease)
        self.assertIs(root.children[child.block_tokens], child)
        self.assertIs(child.parent, root)
        self.assertEqual(logical_match(manager, chain.prompt_token_ids)[0], (root_id, child_id))
        self.assertEqual(manager.cached_prefix_tokens(chain.prompt_token_ids), 0)
        with self.assertRaisesRegex(RuntimeError, "non-leaf"):
            discard_entry(manager, root_id)
        self.assertTrue(assert_manager_invariants(manager, (chain,)))

        detach_gpu(manager, child_id)
        discard_entry(manager, child_id)
        self.assertNotIn(child_id, entries(manager))
        self.assertNotIn(root_id, entries(manager))
        self.assertEqual(logical_match(manager, chain.prompt_token_ids), ((), 0))

    def test_zero_residency_leaf_requires_explicit_discard(self):
        manager = PrefixBlockManager(2, BLOCK_SIZE)
        producer = sequence([50, 51])
        allocate(manager, producer)
        publish(manager, producer)
        entry = next(iter(entries(manager).values()))
        entry_id = entry.entry_id
        attach_cpu(manager, entry_id, (2, 9))
        manager.deallocate(producer)

        detach_gpu(manager, entry_id)
        detach_cpu(manager, entry_id)
        self.assertIn(entry_id, entries(manager))
        self.assertIsNone(entry.gpu_lease)
        self.assertIsNone(entry.cpu_lease)
        self.assertEqual(manager.cached_prefix_tokens([50, 51]), 0)

        discard_entry(manager, entry_id)
        self.assertNotIn(entry_id, entries(manager))
        self.assertEqual(logical_match(manager, [50, 51]), ((), 0))

    def test_active_transfer_blocks_leaf_discard_and_global_clear(self):
        manager = PrefixBlockManager(1, BLOCK_SIZE)
        producer = sequence([55, 56])
        allocate(manager, producer)
        publish(manager, producer)
        entry = next(iter(entries(manager).values()))
        entry_id = entry.entry_id
        manager.deallocate(producer)
        manager._detach_gpu_lease(entry_id)
        entry.active_transfer_id = 91

        with self.assertRaisesRegex(RuntimeError, "transferring"):
            manager._discard_entry(entry_id)
        with self.assertRaisesRegex(RuntimeError, "active transfers"):
            manager.clear_prefix_cache()
        self.assertIs(manager._prefix_tree.entry(entry_id), entry)

        entry.active_transfer_id = None
        manager._discard_entry(entry_id)
        self.assertEqual(entries(manager), {})

    def test_gpu_transfer_pin_is_a_distinct_physical_reference(self):
        manager = PrefixBlockManager(1, BLOCK_SIZE)
        producer = sequence([60, 61])
        allocate(manager, producer)
        publish(manager, producer)
        entry = next(iter(entries(manager).values()))
        entry_id = entry.entry_id
        gpu_lease = entry.gpu_lease
        block = manager.blocks[gpu_lease[0]]
        attach_cpu(manager, entry_id, (3, 1))
        manager._retain(gpu_lease[0], "transfer_pin_count", gpu_lease[1])
        manager.deallocate(producer)

        self.assertEqual(block.sequence_ref_count, 0)
        self.assertEqual(block.cache_ref_count, 1)
        self.assertEqual(block.transfer_pin_count, 1)
        self.assertEqual(
            block.ref_count,
            block.cache_ref_count + block.transfer_pin_count,
        )
        detach_gpu(manager, entry_id)
        self.assertEqual(block.cache_ref_count, 0)
        self.assertEqual(block.transfer_pin_count, 1)
        self.assertNotIn(block.block_id, manager.free_block_ids)

        manager._release(block.block_id, "transfer_pin_count", gpu_lease[1])
        self.assertEqual(block.transfer_pin_count, 0)
        self.assertIn(block.block_id, manager.free_block_ids)
        self.assertEqual(manager._prefix_tree.entry(entry_id).cpu_lease, (3, 1))
        self.assertTrue(assert_manager_invariants(manager, (producer,)))


if __name__ == "__main__":
    unittest.main()
