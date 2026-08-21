import unittest

from nanovllm.engine.prefix_block_manager import PrefixBlockManager
from tests.prefix_cache_test_support import (
    BLOCK_SIZE,
    allocate,
    assert_manager_invariants,
    block_state,
    copy_or_rollback,
    prefix_entries,
    publish,
    sequence,
)


class PrefixBlockManagerTests(unittest.TestCase):
    def test_partial_block_copy_failure_releases_pin_and_private_page(self):
        manager = PrefixBlockManager(3, BLOCK_SIZE)
        producer = sequence([1, 2, 3])
        self.assertIsNone(allocate(manager, producer))
        publish(manager, producer, 3)
        manager.deallocate(producer)

        follower = sequence([1, 2, 3, 9])
        block_copy = allocate(manager, follower)
        source = block_copy.source_block_id
        self.assertEqual(block_state(manager, source)["copy_refs"], 1)
        with self.assertRaisesRegex(RuntimeError, "copy failed"):
            copy_or_rollback(
                manager,
                block_copy,
                lambda *_: (_ for _ in ()).throw(RuntimeError("copy failed")),
            )
        self.assertEqual(follower.block_table, [])
        self.assertEqual(block_state(manager, source)["copy_refs"], 0)
        self.assertTrue(assert_manager_invariants(manager, (follower,)))

    def test_generation_invalidates_evicted_prefix(self):
        manager = PrefixBlockManager(1, BLOCK_SIZE)
        first = sequence([7])
        allocate(manager, first)
        publish(manager, first, 1)
        old_generation = block_state(manager, 0)["generation"]
        manager.deallocate(first)
        self.assertEqual(manager.clear_prefix_cache(), 1)

        replacement = sequence([9])
        allocate(manager, replacement)
        self.assertGreater(block_state(manager, 0)["generation"], old_generation)
        self.assertEqual(manager.match_prefix([7]), 0)
        self.assertTrue(assert_manager_invariants(manager, (replacement,)))

    def test_partial_entry_extends_to_full_and_branches(self):
        manager = PrefixBlockManager(7, BLOCK_SIZE)
        producer = sequence([1, 2, 3, 4])
        allocate(manager, producer)
        source = producer.block_table[0]
        publish(manager, producer, 1)
        publish(manager, producer, 3)
        self.assertEqual(manager.match_prefix([1, 2, 3, 8]), 3)
        self.assertEqual(block_state(manager, source)["cache_ref_count"], 1)

        branch = sequence([1, 2, 9, 10])
        block_copy = allocate(manager, branch)
        self.assertEqual(block_copy.num_tokens, 2)
        manager.commit_copy(block_copy)
        publish(manager, branch, 4)
        publish(manager, producer, 4)
        self.assertEqual(manager.match_prefix(branch.prompt_token_ids), 4)
        self.assertEqual(manager.match_prefix(producer.prompt_token_ids), 4)
        self.assertTrue(assert_manager_invariants(manager, (producer, branch)))

    def test_lazy_heap_skips_stale_physical_generation(self):
        manager = PrefixBlockManager(1, BLOCK_SIZE)
        old = sequence([62, 63])
        allocate(manager, old)
        publish(manager, old, 2)
        block_id = old.block_table[0]
        stale_entry = prefix_entries(manager)[0]
        manager.deallocate(old)
        self.assertEqual(manager.clear_prefix_cache(), 1)

        replacement = sequence([64, 65])
        allocate(manager, replacement)
        self.assertEqual(replacement.block_table, [block_id])
        self.assertGreater(
            block_state(manager, block_id)["generation"],
            stale_entry.block_generation,
        )
        publish(manager, replacement, 2)
        manager.deallocate(replacement)
        manager._prefix_tree._push_lru(stale_entry)
        self.assertEqual(manager.evict_cached_blocks(1), 1)
        self.assertEqual(manager.match_prefix(old.prompt_token_ids), 0)
        self.assertEqual(manager.match_prefix(replacement.prompt_token_ids), 0)
        self.assertTrue(assert_manager_invariants(manager, (old, replacement)))

    def test_capacity_eviction_protects_matched_page(self):
        manager = PrefixBlockManager(2, BLOCK_SIZE)
        retained = sequence([71, 72, 73, 74])
        other = sequence([81, 82, 83, 84])
        for item in (retained, other):
            allocate(manager, item)
            publish(manager, item, BLOCK_SIZE)
            manager.deallocate(item)

        follower = sequence([71, 72, 73, 74, 75])
        allocated, block_copy = manager.try_allocate(follower)
        self.assertTrue(allocated)
        self.assertIsNone(block_copy)
        self.assertEqual(follower.num_cached_tokens, BLOCK_SIZE)
        self.assertEqual(
            manager.match_prefix(retained.prompt_token_ids), BLOCK_SIZE
        )
        self.assertEqual(manager.match_prefix(other.prompt_token_ids), 0)
        self.assertTrue(assert_manager_invariants(manager, (follower,)))

    def test_leaf_eviction_requeues_touched_parent_without_heap_tie(self):
        manager = PrefixBlockManager(2, BLOCK_SIZE)
        chain = sequence(list(range(2 * BLOCK_SIZE)))
        allocate(manager, chain)
        publish(manager, chain, len(chain))
        manager.deallocate(chain)
        self.assertEqual(
            manager.match_prefix(chain.prompt_token_ids, touch=True), len(chain)
        )
        self.assertEqual(manager.evict_cached_blocks(2), 2)
        self.assertEqual(len(manager.free_block_ids), 2)
        self.assertTrue(assert_manager_invariants(manager, (chain,)))

    def test_repeated_hits_keep_lru_heap_bounded(self):
        manager = PrefixBlockManager(2, BLOCK_SIZE)
        cold = sequence([1, 2, 3, 4])
        hot = sequence([5, 6, 7, 8])
        for item in (cold, hot):
            allocate(manager, item)
            publish(manager, item, BLOCK_SIZE)
            manager.deallocate(item)

        for _ in range(100):
            self.assertEqual(
                manager.match_prefix(hot.prompt_token_ids, touch=True),
                BLOCK_SIZE,
            )

        tree = manager._prefix_tree
        self.assertLessEqual(len(tree._lru_heap), 2 * len(tree._nodes))
        self.assertEqual(manager.evict_cached_blocks(1), 1)
        self.assertEqual(manager.match_prefix(cold.prompt_token_ids), 0)
        self.assertEqual(manager.match_prefix(hot.prompt_token_ids), BLOCK_SIZE)


if __name__ == "__main__":
    unittest.main()
