import unittest
from unittest.mock import patch

import torch

from nanovllm.engine.kv_transfer import KVTransferCompletion
from tests.kv_offload_test_support import (
    complete_offload,
    make_scheduler,
    move_entries_to_cpu,
    pinned_pool,
    publish_cache_only,
    publish_entry_chain,
    sequence,
)
from tests.prefix_cache_test_support import assert_manager_invariants


def make_dual(target, tokens):
    _, entry = publish_cache_only(target, tokens)
    action = target.block_manager.prepare_offload(entry.entry_id)
    assert action is not None
    assert complete_offload(target.block_manager, action)
    assert entry.gpu_lease is not None and entry.cpu_lease is not None
    return entry


def make_cpu_only(target, tokens):
    entry = make_dual(target, tokens)
    target.block_manager._detach_gpu_lease(entry.entry_id)
    assert entry.gpu_lease is None and entry.cpu_lease is not None
    return entry


@unittest.skipUnless(torch.cuda.is_available(), "CUDA pinned memory is unavailable")
class CPUKVReclamationTests(unittest.TestCase):
    def test_cpu_lru_is_deterministic_and_independent_of_gpu_touch(self):
        target = make_scheduler(blocks=2, pool=pinned_pool(slots=2, transfers=2))
        first = make_dual(target, (1, 2, 3, 4))
        second = make_dual(target, (5, 6, 7, 8))
        manager = target.block_manager
        manager._detach_gpu_lease(first.entry_id)

        action, _ = manager.request_restore(first.entry_id, "cpu-touch")
        manager.abort_prepared_transfer(action)
        second_cpu_stamp = second.cpu_last_access
        for _ in range(5):
            manager._match_gpu_prefix(
                second.block_tokens,
                manager.default_namespace,
                touch=True,
            )

        self.assertGreater(first.cpu_last_access, second_cpu_stamp)
        self.assertGreater(second.last_access, first.last_access)
        self.assertTrue(manager.reclaim_cpu_cache_slot())
        self.assertIsNotNone(first.cpu_lease)
        self.assertIsNone(second.cpu_lease)
        self.assertIsNotNone(second.gpu_lease)
        self.assertTrue(assert_manager_invariants(manager))

    def test_cpu_lru_tie_breaks_by_stable_entry_identity(self):
        target = make_scheduler(blocks=2, pool=pinned_pool(slots=2, transfers=2))
        first = make_dual(target, (8, 9, 10, 11))
        second = make_dual(target, (12, 13, 14, 15))
        first.cpu_last_access = second.cpu_last_access

        self.assertLess(first.entry_id, second.entry_id)
        self.assertTrue(target.block_manager.reclaim_cpu_cache_slot())
        self.assertIsNone(first.cpu_lease)
        self.assertIsNotNone(second.cpu_lease)
        self.assertTrue(assert_manager_invariants(target.block_manager))

    def test_dual_and_cpu_only_leaf_reclamation_have_distinct_outcomes(self):
        dual_target = make_scheduler(blocks=1, pool=pinned_pool())
        dual = make_dual(dual_target, (10, 11, 12, 13))
        dual_gpu, dual_cpu = dual.gpu_lease, dual.cpu_lease
        self.assertTrue(dual_target.block_manager.reclaim_cpu_cache_slot())
        self.assertEqual((dual.gpu_lease, dual.cpu_lease), (dual_gpu, None))
        with self.assertRaisesRegex(RuntimeError, "stale"):
            dual_target.block_manager.pinned_kv_pool.refs(dual_cpu)
        self.assertTrue(assert_manager_invariants(dual_target.block_manager))

        cpu_target = make_scheduler(blocks=1, pool=pinned_pool())
        cpu_only = make_cpu_only(cpu_target, (14, 15, 16, 17))
        entry_id, cpu_lease = cpu_only.entry_id, cpu_only.cpu_lease
        self.assertTrue(cpu_target.block_manager.reclaim_cpu_cache_slot())
        with self.assertRaisesRegex(RuntimeError, "stale|inconsistent"):
            cpu_target.block_manager._prefix_tree.entry(entry_id)
        with self.assertRaisesRegex(RuntimeError, "stale"):
            cpu_target.block_manager.pinned_kv_pool.refs(cpu_lease)
        self.assertEqual(cpu_target.block_manager.pinned_kv_pool.num_free_slots, 1)
        self.assertTrue(assert_manager_invariants(cpu_target.block_manager))

    def test_nonleaf_cpu_residency_survives_until_its_child_is_reclaimed(self):
        target = make_scheduler(blocks=2, pool=pinned_pool(slots=2, transfers=2))
        _, entries = publish_entry_chain(target, tuple(range(20, 28)))
        parent, child = entries
        move_entries_to_cpu(target.block_manager, entries)
        self.assertTrue(parent.children)

        self.assertTrue(target.block_manager.reclaim_cpu_cache_slot())
        self.assertIsNotNone(parent.cpu_lease)
        self.assertEqual(parent.children, {})
        with self.assertRaisesRegex(RuntimeError, "stale|inconsistent"):
            target.block_manager._prefix_tree.entry(child.entry_id)
        self.assertTrue(assert_manager_invariants(target.block_manager))

        self.assertTrue(target.block_manager.reclaim_cpu_cache_slot())
        with self.assertRaisesRegex(RuntimeError, "stale|inconsistent"):
            target.block_manager._prefix_tree.entry(parent.entry_id)
        self.assertEqual(target.block_manager.pinned_kv_pool.num_free_slots, 2)
        self.assertTrue(assert_manager_invariants(target.block_manager))

    def test_gpu_parent_drop_then_cpu_child_reclaim_prunes_topology(self):
        target = make_scheduler(blocks=2, pool=pinned_pool())
        tokens = tuple(range(24, 32))
        _, entries = publish_entry_chain(target, tokens)
        parent, child = entries
        move_entries_to_cpu(target.block_manager, (child,))
        manager = target.block_manager

        self.assertEqual(manager.drop_pressure_gpu_cache(free_blocks=2), 1)
        self.assertEqual((parent.gpu_lease, parent.cpu_lease), (None, None))
        self.assertEqual((child.gpu_lease, parent.children), (
            None,
            {child.block_tokens: child},
        ))
        entry_ids, matched = manager._prefix_tree.match_entries(
            tokens,
            manager.default_namespace,
            touch=False,
        )
        self.assertEqual((entry_ids, matched), (
            (parent.entry_id, child.entry_id),
            len(tokens),
        ))
        self.assertEqual(manager._prefix_tree._entry_id_by_gpu_lease, {})
        self.assertEqual(
            manager._prefix_tree._entry_id_by_cpu_lease,
            {child.cpu_lease: child.entry_id},
        )
        self.assertTrue(assert_manager_invariants(manager))

        self.assertTrue(manager.reclaim_cpu_cache_slot())
        self.assertEqual(manager._prefix_tree._entries_by_id, {})
        self.assertEqual(manager._prefix_tree._entry_id_by_gpu_lease, {})
        self.assertEqual(manager._prefix_tree._entry_id_by_cpu_lease, {})
        self.assertEqual(manager.pinned_kv_pool.num_free_slots, 1)
        self.assertEqual(set(manager.free_block_ids), {0, 1})
        self.assertTrue(all(block.ref_count == 0 for block in manager.blocks))
        self.assertTrue(assert_manager_invariants(manager))

    def test_active_transfers_transfer_pins_and_ready_claims_are_protected(self):
        with self.subTest(protection="h2d"):
            target = make_scheduler(blocks=1, pool=pinned_pool())
            entry = make_cpu_only(target, (30, 31, 32, 33))
            action, _ = target.block_manager.request_restore(
                entry.entry_id,
                "active-h2d",
            )
            self.assertFalse(target.block_manager.reclaim_cpu_cache_slot())
            target.block_manager.abort_prepared_transfer(action)
            self.assertTrue(assert_manager_invariants(target.block_manager))

        with self.subTest(protection="ready-claim"):
            target = make_scheduler(blocks=1, pool=pinned_pool())
            entry = make_cpu_only(target, (34, 35, 36, 37))
            action, _ = target.block_manager.request_restore(
                entry.entry_id,
                "ready",
            )
            target.block_manager.mark_transfer_submitted(action)
            target.block_manager.complete_transfer(
                KVTransferCompletion(action, True)
            )
            self.assertFalse(target.block_manager.reclaim_cpu_cache_slot())
            target.block_manager.cancel_restore_waiter(entry.entry_id, "ready")
            self.assertTrue(target.block_manager.reclaim_cpu_cache_slot())
            self.assertTrue(assert_manager_invariants(target.block_manager))

        with self.subTest(protection="host-transfer-pin"):
            target = make_scheduler(blocks=1, pool=pinned_pool())
            entry = make_dual(target, (38, 39, 40, 41))
            host = target.block_manager.pinned_kv_pool
            self.assertTrue(host.try_pin_for_transfer(entry.cpu_lease))
            self.assertFalse(target.block_manager.reclaim_cpu_cache_slot())
            host.unpin_after_transfer(entry.cpu_lease)
            self.assertTrue(target.block_manager.reclaim_cpu_cache_slot())
            self.assertTrue(assert_manager_invariants(target.block_manager))

        with self.subTest(protection="d2h"):
            target = make_scheduler(blocks=1, pool=pinned_pool())
            _, entry = publish_cache_only(target, (42, 43, 44, 45))
            action = target.block_manager.prepare_offload(entry.entry_id)
            self.assertIsNotNone(action)
            self.assertFalse(target.block_manager.reclaim_cpu_cache_slot())
            self.assertEqual(entry.active_transfer_id, action.transfer_id)
            target.block_manager.abort_prepared_transfer(action)
            self.assertTrue(assert_manager_invariants(target.block_manager))

    def test_full_pool_reclaims_cpu_before_reserving_a_new_d2h_slot(self):
        target = make_scheduler(blocks=2, pool=pinned_pool())
        old = make_dual(target, (50, 51, 52, 53))
        old_gpu, old_cpu = old.gpu_lease, old.cpu_lease
        _, incoming = publish_cache_only(target, (54, 55, 56, 57))

        action = target.block_manager.prepare_offload(incoming.entry_id)
        self.assertIsNotNone(action)
        self.assertEqual(old.gpu_lease, old_gpu)
        self.assertIsNone(old.cpu_lease)
        self.assertEqual(action.cpu_lease[0], old_cpu[0])
        self.assertGreater(action.cpu_lease[1], old_cpu[1])
        self.assertEqual(incoming.active_transfer_id, action.transfer_id)
        target.block_manager.abort_prepared_transfer(action)
        self.assertTrue(assert_manager_invariants(target.block_manager))

    def test_transfer_credit_failure_does_not_evict_cpu_residency(self):
        target = make_scheduler(blocks=2, pool=pinned_pool(slots=1, transfers=1))
        resident = make_dual(target, (60, 61, 62, 63))
        _, incoming = publish_cache_only(target, (64, 65, 66, 67))
        host = target.block_manager.pinned_kv_pool
        cpu_lease = resident.cpu_lease
        cpu_stamp = resident.cpu_last_access
        self.assertTrue(host.try_pin_for_transfer(resident.cpu_lease))
        self.assertFalse(host.has_transfer_credit)

        self.assertIsNone(target.block_manager.prepare_offload(incoming.entry_id))
        self.assertEqual(resident.cpu_lease, cpu_lease)
        self.assertEqual(resident.cpu_last_access, cpu_stamp)
        self.assertEqual(
            target.block_manager._prefix_tree._entry_id_by_cpu_lease[cpu_lease],
            resident.entry_id,
        )
        self.assertEqual(host.refs(resident.cpu_lease), (1, 1))
        host.unpin_after_transfer(resident.cpu_lease)
        self.assertTrue(assert_manager_invariants(target.block_manager))

    def test_namespace_partial_and_host_generation_survive_slot_reuse(self):
        target = make_scheduler(blocks=1, pool=pinned_pool())
        manager = target.block_manager
        manager.default_namespace = "first"
        partial = make_cpu_only(target, (70, 71, 72))
        old_lease = partial.cpu_lease
        self.assertEqual(partial.namespace, "first")
        self.assertTrue(manager.reclaim_cpu_cache_slot())

        manager.default_namespace = "second"
        replacement = make_dual(target, (73, 74, 75, 76))
        self.assertEqual(replacement.namespace, "second")
        self.assertEqual(replacement.cpu_lease[0], old_lease[0])
        self.assertGreater(replacement.cpu_lease[1], old_lease[1])
        with self.assertRaisesRegex(RuntimeError, "stale"):
            manager.pinned_kv_pool.refs(old_lease)
        self.assertTrue(manager.reclaim_cpu_cache_slot())
        self.assertTrue(assert_manager_invariants(manager))

    def test_allocation_drop_protects_match_and_discards_unrelated_gpu_leaf(self):
        target = make_scheduler(blocks=2, pool=pinned_pool())
        _, matched = publish_cache_only(target, (80, 81, 82, 83))
        _, unrelated = publish_cache_only(target, (84, 85, 86, 87))
        matched_gpu = matched.gpu_lease
        matched.last_access, unrelated.last_access = 1, 2
        request = sequence((80, 81, 82, 83, 99, 100, 101, 102))

        self.assertEqual(target.block_manager.drop_allocation_gpu_cache(request), 1)
        self.assertEqual(matched.gpu_lease, matched_gpu)
        with self.assertRaisesRegex(RuntimeError, "stale|inconsistent"):
            target.block_manager._prefix_tree.entry(unrelated.entry_id)
        allocated, cow = target.block_manager.try_allocate(request)
        self.assertTrue(allocated)
        self.assertIsNone(cow)
        self.assertEqual(request.block_table[0], matched_gpu[0])
        target.block_manager.deallocate(request)
        self.assertTrue(assert_manager_invariants(target.block_manager))

    def test_reclaim_faults_never_leave_single_sided_cpu_ownership(self):
        for fault_site in ("pool_pre", "pool_post", "tree_pre", "tree_post"):
            with self.subTest(fault_site=fault_site):
                target = make_scheduler(blocks=1, pool=pinned_pool())
                entry = make_dual(target, (90, 91, 92, 93))
                manager = target.block_manager
                host, cpu_lease = manager.pinned_kv_pool, entry.cpu_lease

                if fault_site.startswith("pool"):
                    original = host.release_residency

                    def fail_pool(lease):
                        if fault_site == "pool_post":
                            original(lease)
                        raise RuntimeError("injected pool release failure")

                    fault = patch.object(
                        host,
                        "release_residency",
                        side_effect=fail_pool,
                    )
                else:
                    original = manager._prefix_tree._detach_cpu_lease

                    def fail_tree(entry_id):
                        if fault_site == "tree_post":
                            original(entry_id)
                        raise RuntimeError("injected tree detach failure")

                    fault = patch.object(
                        manager._prefix_tree,
                        "_detach_cpu_lease",
                        side_effect=fail_tree,
                    )

                with fault, self.assertRaisesRegex(RuntimeError, "injected"):
                    manager.reclaim_cpu_cache_slot()

                tree_live = (
                    entry.cpu_lease == cpu_lease
                    and manager._prefix_tree._entry_id_by_cpu_lease.get(cpu_lease)
                    == entry.entry_id
                )
                try:
                    pool_live = host.refs(cpu_lease) == (1, 0)
                except RuntimeError:
                    pool_live = False
                self.assertEqual(tree_live, pool_live)
                self.assertEqual(host.num_free_slots, 0 if pool_live else 1)
                self.assertTrue(assert_manager_invariants(manager))

    def test_disabled_tier_and_one_slot_long_churn_converge(self):
        disabled = make_scheduler(blocks=1)
        self.assertFalse(disabled.block_manager.reclaim_cpu_cache_slot())

        target = make_scheduler(blocks=12, pool=pinned_pool())
        manager = target.block_manager
        generations = []
        for index in range(12):
            entry = make_dual(
                target,
                tuple(range(1_000 + 4 * index, 1_004 + 4 * index)),
            )
            generations.append(entry.cpu_lease[1])
            self.assertEqual(len(manager._prefix_tree._entry_id_by_cpu_lease), 1)
            self.assertEqual(manager.pinned_kv_pool.num_free_slots, 0)
            self.assertTrue(assert_manager_invariants(manager))

        self.assertEqual(generations, sorted(set(generations)))
        self.assertTrue(manager.reclaim_cpu_cache_slot())
        self.assertEqual(manager.pinned_kv_pool.num_free_slots, 1)
        self.assertTrue(assert_manager_invariants(manager))


if __name__ == "__main__":
    unittest.main()
