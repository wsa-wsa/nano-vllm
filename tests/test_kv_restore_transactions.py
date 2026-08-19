from dataclasses import replace
import unittest
from unittest.mock import patch

import torch

from nanovllm.engine.kv_transfer import KVTransferCompletion, KVTransferKind
from nanovllm.engine.pinned_kv_pool import PinnedKVPool
from nanovllm.engine.prefix_block_manager import PrefixBlockManager
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams
from tests.prefix_cache_test_support import assert_manager_invariants


BLOCK_SIZE = 4
PAGE_SHAPE = (2, 2, BLOCK_SIZE)


class FailOnSetDefault(dict):
    def setdefault(self, key, default=None):
        raise RuntimeError("injected reverse claim map failure")


class FailAfterSetAdd(set):
    def add(self, item):
        super().add(item)
        raise RuntimeError("injected reverse claim set failure")


def sequence(tokens):
    Sequence.block_size = BLOCK_SIZE
    return Sequence(
        list(tokens),
        SamplingParams(max_tokens=1, ignore_eos=True),
    )


def manager_with_pool(blocks=4, slots=2, transfers=2):
    host = PinnedKVPool(
        slots,
        PAGE_SHAPE,
        torch.float16,
        max_inflight_transfers=transfers,
    )
    manager = PrefixBlockManager(
        blocks,
        BLOCK_SIZE,
        pinned_kv_pool=host,
    )
    return manager, host


def publish_entry(manager, tokens):
    seq = sequence(tokens)
    allocated, cow = manager.try_allocate(seq)
    assert allocated and cow is None
    seq.num_scheduled_tokens = len(tokens)
    manager.publish_computed_prefix(seq, len(tokens))
    seq.num_cached_tokens = len(tokens)
    seq.num_scheduled_tokens = 0
    ids, matched = manager._prefix_tree.match_entries(
        tokens,
        manager.default_namespace,
        touch=False,
    )
    assert matched == len(tokens)
    return seq, manager._prefix_tree.entry(ids[-1])


def make_cpu_only(manager, tokens):
    seq, entry = publish_entry(manager, tokens)
    manager.deallocate(seq)
    offload = manager.prepare_offload(entry.entry_id)
    assert offload is not None
    manager.mark_transfer_submitted(offload)
    assert manager.complete_transfer(KVTransferCompletion(offload, True)) is True
    manager._detach_gpu_lease(entry.entry_id)
    assert entry.gpu_lease is None and entry.cpu_lease is not None
    return entry


def request(manager, entry_id, waiter_id):
    return manager.request_restore(entry_id, waiter_id)


def assert_cpu_only(test, manager, host, entry):
    test.assertIsNone(entry.gpu_lease)
    test.assertIsNotNone(entry.cpu_lease)
    test.assertIsNone(entry.active_transfer_id)
    test.assertEqual(tuple(entry.restore_waiters), ())
    test.assertEqual(manager._pending_transfers, {})
    test.assertEqual(host.refs(entry.cpu_lease), (1, 0))
    test.assertEqual(host.inflight_transfers, 0)
    test.assertTrue(all(block.transfer_pin_count == 0 for block in manager.blocks))


@unittest.skipUnless(torch.cuda.is_available(), "CUDA pinned memory is unavailable")
class KVRestoreTransactionTests(unittest.TestCase):
    def setUp(self):
        Sequence.block_size = BLOCK_SIZE

    def test_fanout_uses_one_action_and_hidden_destination(self):
        for fanout in (2, 4, 8):
            with self.subTest(fanout=fanout):
                manager, host = manager_with_pool(blocks=3)
                entry = make_cpu_only(manager, [1, 2, 3, 4])
                followers = [sequence([1, 2, 3, 4, 20 + i]) for i in range(fanout)]
                results = [
                    request(manager, entry.entry_id, follower.seq_id)
                    for follower in followers
                ]
                action = results[0][0]
                self.assertTrue(results[0][1])
                self.assertTrue(all(item[0] == action for item in results))
                self.assertTrue(all(not item[1] for item in results[1:]))
                self.assertEqual(action.kind, KVTransferKind.H2D)
                self.assertEqual(tuple(entry.restore_waiters), tuple(
                    follower.seq_id for follower in followers
                ))
                self.assertEqual(len(manager._pending_transfers), 1)

                hidden = manager.blocks[action.gpu_lease[0]]
                self.assertEqual(
                    (
                        hidden.sequence_ref_count,
                        hidden.cache_ref_count,
                        hidden.pin_ref_count,
                        hidden.transfer_pin_count,
                    ),
                    (0, 0, 0, 1),
                )
                self.assertIsNone(entry.gpu_lease)
                self.assertNotIn(
                    action.gpu_lease,
                    manager._prefix_tree._entry_id_by_gpu_lease,
                )
                self.assertTrue(all(not follower.block_table for follower in followers))
                self.assertEqual(host.refs(action.cpu_lease), (1, 1))
                manager.abort_prepared_transfer(action)

    def test_late_joiner_joins_submitted_single_flight(self):
        manager, _ = manager_with_pool()
        entry = make_cpu_only(manager, [5, 6, 7, 8])
        action, leader = request(manager, entry.entry_id, "leader")
        self.assertTrue(leader)
        manager.mark_transfer_submitted(action)
        joined, is_leader = request(manager, entry.entry_id, "late")
        self.assertEqual(joined, action)
        self.assertFalse(is_leader)
        self.assertEqual(tuple(entry.restore_waiters), ("leader", "late"))
        self.assertEqual(
            manager.complete_transfer(KVTransferCompletion(action, True)),
            ("leader", "late"),
        )

    def test_restore_claim_index_faults_roll_back_both_sides(self):
        for fault_site in ("node_only", "reverse_set"):
            with self.subTest(fault_site=fault_site):
                manager, host = manager_with_pool()
                entry = make_cpu_only(manager, [5, 6, 7, 9])
                waiter = f"waiter-{fault_site}"
                faulty_index = (
                    FailOnSetDefault()
                    if fault_site == "node_only"
                    else {waiter: FailAfterSetAdd()}
                )

                with (
                    patch.object(
                        manager,
                        "_restore_claim_entries",
                        faulty_index,
                    ),
                    self.assertRaisesRegex(RuntimeError, "injected"),
                ):
                    request(manager, entry.entry_id, waiter)

                self.assertEqual(faulty_index, {})
                assert_cpu_only(self, manager, host, entry)
                self.assertTrue(assert_manager_invariants(manager))

    def test_prepared_all_waiter_cancellation_aborts_and_converges(self):
        manager, host = manager_with_pool()
        entry = make_cpu_only(manager, [9, 10, 11, 12])
        action, _ = request(manager, entry.entry_id, "a")
        request(manager, entry.entry_id, "b")
        manager.cancel_restore_waiter(entry.entry_id, "a")
        self.assertIn(action.transfer_id, manager._pending_transfers)
        manager.cancel_restore_waiter(entry.entry_id, "b")
        assert_cpu_only(self, manager, host, entry)

    def test_submitted_all_waiter_cancellation_waits_for_completion(self):
        manager, host = manager_with_pool()
        entry = make_cpu_only(manager, [13, 14, 15, 16])
        action, _ = request(manager, entry.entry_id, 1)
        request(manager, entry.entry_id, 2)
        manager.mark_transfer_submitted(action)
        manager.cancel_restore_waiter(entry.entry_id, 1)
        manager.cancel_restore_waiter(entry.entry_id, 2)

        self.assertIn(action.transfer_id, manager._pending_transfers)
        self.assertEqual(manager.blocks[action.gpu_lease[0]].transfer_pin_count, 1)
        self.assertEqual(host.refs(action.cpu_lease), (1, 1))
        self.assertEqual(
            manager.complete_transfer(KVTransferCompletion(action, True)),
            (),
        )
        self.assertEqual(entry.gpu_lease, action.gpu_lease)
        self.assertEqual(host.refs(action.cpu_lease), (1, 0))

    def test_success_is_dual_and_normal_allocation_reuses_restored_gpu(self):
        manager, host = manager_with_pool(blocks=3)
        entry = make_cpu_only(manager, [20, 21, 22, 23])
        action, _ = request(manager, entry.entry_id, "waiter")
        manager.mark_transfer_submitted(action)
        self.assertEqual(
            manager.complete_transfer(KVTransferCompletion(action, True)),
            ("waiter",),
        )
        self.assertEqual(entry.gpu_lease, action.gpu_lease)
        self.assertEqual(entry.cpu_lease, action.cpu_lease)
        self.assertEqual(host.refs(action.cpu_lease), (1, 0))

        follower = sequence([20, 21, 22, 23, 99])
        allocated, cow = manager.try_allocate(follower)
        self.assertTrue(allocated)
        self.assertIsNone(cow)
        self.assertEqual(follower.num_cached_tokens, BLOCK_SIZE)
        self.assertEqual(follower.block_table[0], action.gpu_lease[0])

    def test_partial_restore_requires_existing_cow_for_append(self):
        manager, _ = manager_with_pool(blocks=3)
        entry = make_cpu_only(manager, [30, 31, 32])
        action, _ = request(manager, entry.entry_id, "partial")
        self.assertEqual(action.valid_tokens, BLOCK_SIZE - 1)
        manager.mark_transfer_submitted(action)
        manager.complete_transfer(KVTransferCompletion(action, True))

        follower = sequence([30, 31, 32, 99])
        allocated, cow = manager.try_allocate(follower)
        self.assertTrue(allocated)
        self.assertIsNotNone(cow)
        self.assertEqual(cow.source_block_id, action.gpu_lease[0])
        self.assertNotEqual(cow.destination_block_id, cow.source_block_id)
        self.assertEqual(cow.valid_tokens, BLOCK_SIZE - 1)
        self.assertEqual(follower.num_cached_tokens, 0)
        manager.rollback_cow(cow)

    def test_reported_failure_returns_to_cpu_only(self):
        manager, host = manager_with_pool()
        entry = make_cpu_only(manager, [40, 41, 42, 43])
        action, _ = request(manager, entry.entry_id, "waiter")
        manager.mark_transfer_submitted(action)
        self.assertEqual(
            manager.complete_transfer(
                KVTransferCompletion(action, False, "injected_h2d_failure")
            ),
            (),
        )
        assert_cpu_only(self, manager, host, entry)
        self.assertIn(action.gpu_lease[0], manager.free_block_ids)

    def test_post_mutation_commit_failures_converge_to_cpu_only(self):
        for fault_site in (
            "tree_node_only",
            "tree_map_only",
            "tree_attach",
            "cache_retain",
            "gpu_transfer_release",
            "host_unpin",
        ):
            with self.subTest(fault_site=fault_site):
                manager, host = manager_with_pool()
                entry = make_cpu_only(manager, [44, 45, 46, 47])
                action, _ = request(manager, entry.entry_id, "waiter")
                manager.mark_transfer_submitted(action)

                if fault_site == "tree_node_only":
                    def expose_node_then_fail(entry_id, gpu_lease):
                        manager._prefix_tree._entries_by_id[
                            entry_id
                        ].gpu_lease = gpu_lease
                        raise RuntimeError(
                            "injected partial tree attach failure"
                        )

                    target = patch.object(
                        manager._prefix_tree,
                        "_attach_gpu_lease",
                        side_effect=expose_node_then_fail,
                    )
                elif fault_site == "tree_map_only":
                    def expose_map_then_fail(entry_id, gpu_lease):
                        manager._prefix_tree._entry_id_by_gpu_lease[
                            gpu_lease
                        ] = entry_id
                        raise RuntimeError(
                            "injected partial tree map failure"
                        )

                    target = patch.object(
                        manager._prefix_tree,
                        "_attach_gpu_lease",
                        side_effect=expose_map_then_fail,
                    )
                elif fault_site == "tree_attach":
                    original = manager._prefix_tree._attach_gpu_lease

                    def mutate_then_fail(*args, **kwargs):
                        original(*args, **kwargs)
                        raise RuntimeError("injected tree attach post-mutation failure")

                    target = patch.object(
                        manager._prefix_tree,
                        "_attach_gpu_lease",
                        side_effect=mutate_then_fail,
                    )
                elif fault_site == "cache_retain":
                    original = manager._retain

                    def mutate_then_fail(block_id, ref_name, generation=None):
                        original(block_id, ref_name, generation)
                        if ref_name == "cache_ref_count":
                            raise RuntimeError(
                                "injected cache retain post-mutation failure"
                            )

                    target = patch.object(
                        manager,
                        "_retain",
                        side_effect=mutate_then_fail,
                    )
                elif fault_site == "gpu_transfer_release":
                    original = manager._release

                    def mutate_then_fail(block_id, ref_name, generation=None):
                        original(block_id, ref_name, generation)
                        if ref_name == "transfer_pin_count":
                            raise RuntimeError(
                                "injected GPU release post-mutation failure"
                            )

                    target = patch.object(
                        manager,
                        "_release",
                        side_effect=mutate_then_fail,
                    )
                else:
                    original = host.unpin_after_transfer

                    def mutate_then_fail(*args, **kwargs):
                        original(*args, **kwargs)
                        raise RuntimeError("injected host unpin post-mutation failure")

                    target = patch.object(
                        host,
                        "unpin_after_transfer",
                        side_effect=mutate_then_fail,
                    )

                with target:
                    with self.assertRaisesRegex(RuntimeError, "injected"):
                        manager.complete_transfer(
                            KVTransferCompletion(action, True)
                        )

                assert_cpu_only(self, manager, host, entry)
                hidden = manager.blocks[action.gpu_lease[0]]
                self.assertEqual(
                    (
                        hidden.sequence_ref_count,
                        hidden.cache_ref_count,
                        hidden.pin_ref_count,
                        hidden.transfer_pin_count,
                    ),
                    (0, 0, 0, 0),
                )
                self.assertIn(action.gpu_lease[0], manager.free_block_ids)
                self.assertNotIn(
                    action.gpu_lease,
                    manager._prefix_tree._entry_id_by_gpu_lease,
                )

    def test_forged_completion_identity_does_not_mutate_real_restore(self):
        mutations = (
            dict(transfer_id=999_999),
            dict(entry_epoch=99),
            dict(cpu_lease=(99, 99)),
            dict(gpu_lease=(99, 99)),
        )
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                manager, host = manager_with_pool()
                entry = make_cpu_only(manager, [50, 51, 52, 53])
                action, _ = request(manager, entry.entry_id, "waiter")
                manager.mark_transfer_submitted(action)
                forged = replace(action, **mutation)
                with self.assertRaises(RuntimeError):
                    manager.complete_transfer(KVTransferCompletion(forged, True))
                self.assertEqual(entry.active_transfer_id, action.transfer_id)
                self.assertIn(action.transfer_id, manager._pending_transfers)
                self.assertEqual(host.refs(action.cpu_lease), (1, 1))
                self.assertEqual(
                    manager.blocks[action.gpu_lease[0]].transfer_pin_count,
                    1,
                )
                self.assertEqual(
                    manager.complete_transfer(KVTransferCompletion(action, False)),
                    (),
                )

    def test_capacity_and_transfer_credit_failure_are_atomic(self):
        manager, host = manager_with_pool(blocks=1, slots=2, transfers=1)
        entry = make_cpu_only(manager, [60, 61, 62, 63])
        holder = sequence([90])
        allocated, _ = manager.try_allocate(holder)
        self.assertTrue(allocated)
        self.assertEqual(request(manager, entry.entry_id, "capacity"), (None, False))
        self.assertEqual(host.refs(entry.cpu_lease), (1, 0))
        self.assertIsNone(entry.active_transfer_id)
        manager.deallocate(holder)

        occupied = host.try_reserve()
        self.assertEqual(request(manager, entry.entry_id, "credit"), (None, False))
        self.assertEqual(host.refs(entry.cpu_lease), (1, 0))
        self.assertIsNone(entry.active_transfer_id)
        host.rollback_reservation(occupied)

    def test_clear_rejects_active_restore_and_ready_gpu_needs_no_action(self):
        manager, host = manager_with_pool()
        entry = make_cpu_only(manager, [70, 71, 72, 73])
        action, _ = request(manager, entry.entry_id, "waiter")
        with self.assertRaisesRegex(
            RuntimeError,
            "active transfers|transfer references",
        ):
            manager.clear_prefix_cache()
        self.assertIn(action.transfer_id, manager._pending_transfers)
        manager.abort_prepared_transfer(action)

        ready, leader = request(manager, entry.entry_id, "ready")
        self.assertIsNotNone(ready)
        self.assertTrue(leader)
        manager.mark_transfer_submitted(ready)
        manager.complete_transfer(KVTransferCompletion(ready, True))
        self.assertEqual(request(manager, entry.entry_id, "already-gpu"), (None, False))
        self.assertEqual(manager._restore_claim_entries, {"ready": {entry.entry_id}})
        self.assertTrue(assert_manager_invariants(manager))

        self.assertEqual(manager.clear_prefix_cache(), 1)
        self.assertEqual(manager._restore_claim_entries, {})
        self.assertEqual(host.num_free_slots, host.num_slots)
        self.assertTrue(assert_manager_invariants(manager))


if __name__ == "__main__":
    unittest.main()
