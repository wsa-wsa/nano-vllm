import unittest

from nanovllm.engine.prefix_block_manager import PrefixBlockManager
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams


BLOCK_SIZE = 4


def sequence(tokens):
    Sequence.block_size = BLOCK_SIZE
    return Sequence(
        list(tokens),
        SamplingParams(max_tokens=1, ignore_eos=True),
    )


def allocate(manager, seq):
    allocated, action = manager.try_allocate(seq)
    assert allocated
    assert action is None


def publish(manager, seq, frontier):
    seq.num_scheduled_tokens = frontier - seq.num_cached_tokens
    manager.publish_computed_prefix(seq, frontier)
    seq.num_cached_tokens = frontier
    seq.num_scheduled_tokens = 0


def only_entry(manager):
    tree = manager._prefix_tree
    assert len(tree._entries_by_id) == 1
    entry = next(iter(tree._entries_by_id.values()))
    assert tree._entries_by_id[entry.entry_id] is entry
    assert tree._entry_id_by_gpu_lease[entry.gpu_lease] == entry.entry_id
    return entry


def assert_empty_metadata(test, manager):
    tree = manager._prefix_tree
    test.assertEqual(tree._entries_by_id, {})
    test.assertEqual(tree._entry_id_by_gpu_lease, {})
    test.assertTrue(all(block.cache_ref_count == 0 for block in manager.blocks))


class StableEntryMetadataTests(unittest.TestCase):
    def setUp(self):
        Sequence.block_size = BLOCK_SIZE

    def test_reused_physical_block_gets_strictly_newer_entry_id(self):
        manager = PrefixBlockManager(1, BLOCK_SIZE)
        first = sequence([1, 2])
        allocate(manager, first)
        block_id = first.block_table[0]
        publish(manager, first, len(first.prompt_token_ids))
        old_entry = only_entry(manager)
        old_entry_id = old_entry.entry_id
        old_gpu_lease = old_entry.gpu_lease

        manager.deallocate(first)
        self.assertEqual(manager.clear_prefix_cache(), 1)
        self.assertNotIn(old_entry_id, manager._prefix_tree._entries_by_id)
        self.assertNotIn(
            old_gpu_lease, manager._prefix_tree._entry_id_by_gpu_lease
        )

        replacement = sequence([9, 10])
        allocate(manager, replacement)
        self.assertEqual(replacement.block_table, [block_id])
        publish(manager, replacement, len(replacement.prompt_token_ids))
        new_entry = only_entry(manager)

        self.assertGreater(new_entry.entry_id, old_entry_id)
        self.assertNotEqual(new_entry.gpu_lease, old_gpu_lease)
        self.assertNotIn(old_entry_id, manager._prefix_tree._entries_by_id)

    def test_partial_growth_keeps_entry_id_and_advances_epoch(self):
        manager = PrefixBlockManager(1, BLOCK_SIZE)
        producer = sequence([1, 2, 3, 4])
        allocate(manager, producer)
        block_id = producer.block_table[0]

        publish(manager, producer, 1)
        entry = only_entry(manager)
        entry_id = entry.entry_id
        gpu_lease = entry.gpu_lease
        epoch_at_one = entry.entry_epoch
        self.assertEqual(manager.blocks[block_id].cache_ref_count, 1)

        publish(manager, producer, 3)
        entry = only_entry(manager)
        self.assertEqual(entry.entry_id, entry_id)
        self.assertEqual(entry.gpu_lease, gpu_lease)
        self.assertEqual(entry.entry_epoch, epoch_at_one + 1)
        self.assertEqual(manager.blocks[block_id].cache_ref_count, 1)

        publish(manager, producer, BLOCK_SIZE)
        entry = only_entry(manager)
        self.assertEqual(entry.entry_id, entry_id)
        self.assertEqual(entry.gpu_lease, gpu_lease)
        self.assertEqual(entry.entry_epoch, epoch_at_one + 2)
        self.assertEqual(manager.blocks[block_id].cache_ref_count, 1)

    def test_exact_duplicate_publish_changes_no_identity_epoch_or_ref(self):
        manager = PrefixBlockManager(1, BLOCK_SIZE)
        producer = sequence([5, 6, 7, 8])
        allocate(manager, producer)
        block_id = producer.block_table[0]
        publish(manager, producer, 3)
        before = only_entry(manager)
        snapshot = (
            before.entry_id,
            before.entry_epoch,
            before.gpu_lease,
            manager.blocks[block_id].cache_ref_count,
        )

        publish(manager, producer, 3)
        after = only_entry(manager)

        self.assertIs(after, before)
        self.assertEqual(
            (
                after.entry_id,
                after.entry_epoch,
                after.gpu_lease,
                manager.blocks[block_id].cache_ref_count,
            ),
            snapshot,
        )

    def test_clear_converges_entry_indexes_and_cache_refs(self):
        manager = PrefixBlockManager(2, BLOCK_SIZE)
        producer = sequence(list(range(2 * BLOCK_SIZE)))
        allocate(manager, producer)
        publish(manager, producer, len(producer.prompt_token_ids))
        manager.deallocate(producer)

        self.assertEqual(len(manager._prefix_tree._entries_by_id), 2)
        self.assertEqual(manager.clear_prefix_cache(), 2)

        assert_empty_metadata(self, manager)
        self.assertEqual(set(manager.free_block_ids), {0, 1})
        self.assertTrue(all(block.ref_count == 0 for block in manager.blocks))

    def test_leaf_eviction_converges_entry_indexes_and_cache_refs(self):
        manager = PrefixBlockManager(2, BLOCK_SIZE)
        producer = sequence(list(range(2 * BLOCK_SIZE)))
        allocate(manager, producer)
        publish(manager, producer, len(producer.prompt_token_ids))
        manager.deallocate(producer)

        self.assertEqual(manager.evict_cached_blocks_until_free(2), 2)

        assert_empty_metadata(self, manager)
        self.assertEqual(set(manager.free_block_ids), {0, 1})
        self.assertTrue(all(block.ref_count == 0 for block in manager.blocks))

    def test_eviction_does_not_hide_tree_corruption_as_no_victim(self):
        manager = PrefixBlockManager(1, BLOCK_SIZE)
        producer = sequence([1, 2])
        allocate(manager, producer)
        publish(manager, producer, len(producer.prompt_token_ids))
        manager.deallocate(producer)
        entry = only_entry(manager)
        manager._prefix_tree._roots[entry.namespace][entry.block_tokens] = None

        with self.assertRaisesRegex(RuntimeError, "parent/child mapping"):
            manager.evict_cached_blocks_until_free(1)


if __name__ == "__main__":
    unittest.main()
