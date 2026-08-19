from dataclasses import replace
import unittest
from unittest.mock import patch

import torch

from nanovllm.engine.kv_transfer import (
    KVTransferCompletion,
    KVTransferKind,
)
from nanovllm.engine.pinned_kv_pool import PinnedKVPool
from nanovllm.engine.prefix_block_manager import PrefixBlockManager
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams


BLOCK_SIZE = 4
PAGE_SHAPE = (2, 2, BLOCK_SIZE)


def sequence(tokens):
    Sequence.block_size = BLOCK_SIZE
    return Sequence(
        list(tokens),
        SamplingParams(max_tokens=1, ignore_eos=True),
    )


def pool(slots=1, transfers=1):
    return PinnedKVPool(
        slots,
        PAGE_SHAPE,
        torch.float16,
        max_inflight_transfers=transfers,
    )


def manager_with_pool(slots=1, blocks=2):
    host = pool(slots=slots, transfers=slots)
    return PrefixBlockManager(
        blocks,
        BLOCK_SIZE,
        pinned_kv_pool=host,
    ), host


def publish_entry(manager, tokens):
    seq = sequence(tokens)
    allocated, cow = manager.try_allocate(seq)
    assert allocated and cow is None
    seq.num_scheduled_tokens = len(tokens)
    manager.publish_computed_prefix(seq, len(tokens))
    seq.num_cached_tokens = len(tokens)
    seq.num_scheduled_tokens = 0
    entry_ids, matched = manager._prefix_tree.match_entries(
        tokens,
        manager.default_namespace,
        touch=False,
    )
    assert matched == len(tokens)
    entry = manager._prefix_tree.entry(entry_ids[-1])
    return seq, entry


def assert_gpu_only(test, manager, host, entry, gpu_lease):
    test.assertEqual(entry.gpu_lease, gpu_lease)
    test.assertIsNone(entry.cpu_lease)
    test.assertIsNone(entry.active_transfer_id)
    test.assertEqual(manager._pending_transfers, {})
    test.assertEqual(manager.blocks[gpu_lease[0]].transfer_pin_count, 0)
    test.assertEqual(host.num_free_slots, host.num_slots)
    test.assertEqual(host.inflight_transfers, 0)
    test.assertEqual(host.inflight_bytes, 0)


def submitted_offload(tokens):
    manager, host = manager_with_pool(blocks=1)
    seq, entry = publish_entry(manager, tokens)
    manager.deallocate(seq)
    action = manager.prepare_offload(entry.entry_id)
    manager.mark_transfer_submitted(action)
    return manager, host, entry, action


def assert_commit_fault_converged(test, manager, host, entry, action):
    gpu_lease = action.gpu_lease
    cpu_owner = manager._prefix_tree._entry_id_by_cpu_lease.get(
        action.cpu_lease
    )
    attached = (
        entry.cpu_lease == action.cpu_lease
        and cpu_owner == entry.entry_id
    )
    detached = entry.cpu_lease is None and cpu_owner is None
    test.assertTrue(attached or detached)
    test.assertEqual(entry.gpu_lease, gpu_lease)
    test.assertIsNone(entry.active_transfer_id)
    test.assertEqual(manager._pending_transfers, {})
    test.assertEqual(manager.blocks[gpu_lease[0]].transfer_pin_count, 0)
    test.assertEqual((host.inflight_transfers, host.inflight_bytes), (0, 0))
    if attached:
        test.assertEqual(host.refs(action.cpu_lease), (1, 0))
        test.assertTrue(manager.drop_offloaded_gpu(action))
    else:
        test.assertEqual(host.num_free_slots, host.num_slots)
        retry = manager.prepare_offload(entry.entry_id)
        test.assertIsNotNone(retry)
        manager.abort_prepared_transfer(retry)
    test.assertEqual(manager._pending_transfers, {})
    test.assertEqual(host.inflight_transfers, 0)


class _ExplodingRegistry(dict):
    def __setitem__(self, _key, _value):
        raise RuntimeError("injected transfer registry failure")


@unittest.skipUnless(torch.cuda.is_available(), "CUDA pinned memory is unavailable")
class KVOffloadTransactionTests(unittest.TestCase):
    def setUp(self):
        Sequence.block_size = BLOCK_SIZE

    def test_prepare_reservation_rejection_has_no_side_effect(self):
        manager, host = manager_with_pool()
        seq, entry = publish_entry(manager, [1, 2, 3, 4])
        manager.deallocate(seq)
        gpu_lease = entry.gpu_lease
        occupied = host.try_reserve()

        self.assertIsNone(manager.prepare_offload(entry.entry_id))
        self.assertEqual(entry.gpu_lease, gpu_lease)
        self.assertIsNone(entry.cpu_lease)
        self.assertIsNone(entry.active_transfer_id)
        self.assertEqual(manager._pending_transfers, {})
        self.assertEqual(manager.blocks[gpu_lease[0]].transfer_pin_count, 0)
        self.assertEqual(host.refs(occupied), (0, 1))
        host.rollback_reservation(occupied)

    def test_prepare_gpu_pin_failure_rolls_back_host_reservation(self):
        manager, host = manager_with_pool()
        seq, entry = publish_entry(manager, [5, 6, 7, 8])
        manager.deallocate(seq)
        gpu_lease = entry.gpu_lease
        original_retain = manager._retain

        def fail_transfer_pin(block_id, ref_name, generation=None):
            if ref_name == "transfer_pin_count":
                raise RuntimeError("injected GPU pin failure")
            return original_retain(block_id, ref_name, generation)

        with patch.object(manager, "_retain", side_effect=fail_transfer_pin):
            with self.assertRaisesRegex(RuntimeError, "GPU pin failure"):
                manager.prepare_offload(entry.entry_id)
        assert_gpu_only(self, manager, host, entry, gpu_lease)

    def test_prepare_registry_failure_rolls_back_every_owned_resource(self):
        manager, host = manager_with_pool()
        seq, entry = publish_entry(manager, [9, 10, 11, 12])
        manager.deallocate(seq)
        gpu_lease = entry.gpu_lease
        manager._pending_transfers = _ExplodingRegistry()

        with self.assertRaisesRegex(RuntimeError, "registry failure"):
            manager.prepare_offload(entry.entry_id)
        assert_gpu_only(self, manager, host, entry, gpu_lease)

    def test_pre_submit_abort_converges_but_submitted_transfer_cannot_abort(self):
        manager, host = manager_with_pool()
        seq, entry = publish_entry(manager, [13, 14, 15, 16])
        manager.deallocate(seq)
        gpu_lease = entry.gpu_lease

        prepared = manager.prepare_offload(entry.entry_id)
        self.assertEqual(host.refs(prepared.cpu_lease), (0, 1))
        manager.abort_prepared_transfer(prepared)
        assert_gpu_only(self, manager, host, entry, gpu_lease)

        submitted = manager.prepare_offload(entry.entry_id)
        manager.mark_transfer_submitted(submitted)
        with self.assertRaisesRegex(RuntimeError, "already-submitted"):
            manager.abort_prepared_transfer(submitted)
        self.assertEqual(entry.active_transfer_id, submitted.transfer_id)
        self.assertEqual(host.refs(submitted.cpu_lease), (0, 1))
        self.assertEqual(manager.blocks[gpu_lease[0]].transfer_pin_count, 1)
        self.assertFalse(
            manager.complete_transfer(KVTransferCompletion(submitted, False, "copy"))
        )
        assert_gpu_only(self, manager, host, entry, gpu_lease)

    def test_success_commits_dual_residency_and_failure_keeps_gpu_only(self):
        for succeeded in (True, False):
            with self.subTest(succeeded=succeeded):
                manager, host = manager_with_pool()
                seq, entry = publish_entry(manager, [20, 21, 22, 23])
                manager.deallocate(seq)
                gpu_lease = entry.gpu_lease
                action = manager.prepare_offload(entry.entry_id)
                manager.mark_transfer_submitted(action)

                result = manager.complete_transfer(
                    KVTransferCompletion(
                        action,
                        succeeded,
                        None if succeeded else "injected_copy_failure",
                    )
                )
                self.assertIs(result, succeeded)
                self.assertEqual(entry.gpu_lease, gpu_lease)
                self.assertIsNone(entry.active_transfer_id)
                self.assertEqual(manager.blocks[gpu_lease[0]].transfer_pin_count, 0)
                self.assertEqual(manager._pending_transfers, {})
                if succeeded:
                    self.assertEqual(entry.cpu_lease, action.cpu_lease)
                    self.assertEqual(host.refs(action.cpu_lease), (1, 0))
                    self.assertEqual(host.num_free_slots, 0)
                    self.assertEqual(
                        manager._prefix_tree._entry_id_by_cpu_lease[action.cpu_lease],
                        entry.entry_id,
                    )
                else:
                    assert_gpu_only(self, manager, host, entry, gpu_lease)

    def test_transfer_pin_release_fault_after_cpu_commit_converges(self):
        for mutation in ("pre", "post"):
            with self.subTest(mutation=mutation):
                manager, host, entry, action = submitted_offload(
                    [24, 25, 26, 27]
                )
                original_release = manager._release
                injected = False

                def fail_once(block_id, ref_name, generation=None):
                    nonlocal injected
                    if ref_name == "transfer_pin_count" and not injected:
                        injected = True
                        if mutation == "post":
                            original_release(block_id, ref_name, generation)
                        raise RuntimeError(
                            f"injected {mutation}-mutation release failure"
                        )
                    return original_release(block_id, ref_name, generation)

                with (
                    patch.object(manager, "_release", side_effect=fail_once),
                    self.assertRaisesRegex(RuntimeError, "release failure"),
                ):
                    manager.complete_transfer(
                        KVTransferCompletion(action, True)
                    )

                self.assertTrue(injected)
                assert_commit_fault_converged(
                    self, manager, host, entry, action
                )

    def test_half_written_cpu_index_attach_converges_both_sides(self):
        for written_side in ("node", "reverse_map"):
            with self.subTest(written_side=written_side):
                manager, host, entry, action = submitted_offload(
                    [28, 29, 30, 31]
                )
                tree = manager._prefix_tree

                def half_attach(entry_id, cpu_lease):
                    if written_side == "node":
                        tree.entry(entry_id).cpu_lease = cpu_lease
                    else:
                        tree._entry_id_by_cpu_lease[cpu_lease] = entry_id
                    raise RuntimeError(
                        f"injected {written_side} CPU attach failure"
                    )

                with (
                    patch.object(
                        tree,
                        "_attach_cpu_lease",
                        side_effect=half_attach,
                    ),
                    self.assertRaisesRegex(RuntimeError, "CPU attach failure"),
                ):
                    manager.complete_transfer(
                        KVTransferCompletion(action, True)
                    )

                assert_commit_fault_converged(
                    self, manager, host, entry, action
                )

    def test_partial_action_preserves_exact_valid_token_extent(self):
        for valid_tokens in (1, BLOCK_SIZE - 1):
            with self.subTest(valid_tokens=valid_tokens):
                manager, host = manager_with_pool()
                seq, entry = publish_entry(
                    manager,
                    list(range(30, 30 + valid_tokens)),
                )
                manager.deallocate(seq)
                action = manager.prepare_offload(entry.entry_id)
                self.assertEqual(action.kind, KVTransferKind.D2H)
                self.assertEqual(action.valid_tokens, valid_tokens)
                self.assertEqual(action.entry_epoch, entry.entry_epoch)
                manager.abort_prepared_transfer(action)
                self.assertEqual(host.num_free_slots, 1)

    def test_forged_completion_identity_never_mutates_real_transaction(self):
        mutations = (
            dict(transfer_id=999_999),
            dict(entry_epoch=99),
            dict(gpu_lease=(0, 99)),
            dict(cpu_lease=(99, 99)),
        )
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                manager, host = manager_with_pool()
                seq, entry = publish_entry(manager, [40, 41, 42, 43])
                manager.deallocate(seq)
                action = manager.prepare_offload(entry.entry_id)
                manager.mark_transfer_submitted(action)
                forged = replace(action, **mutation)

                with self.assertRaises(RuntimeError):
                    manager.complete_transfer(KVTransferCompletion(forged, True))
                self.assertEqual(entry.active_transfer_id, action.transfer_id)
                self.assertIn(action.transfer_id, manager._pending_transfers)
                self.assertEqual(host.refs(action.cpu_lease), (0, 1))
                self.assertEqual(
                    manager.blocks[action.gpu_lease[0]].transfer_pin_count, 1
                )
                self.assertFalse(
                    manager.complete_transfer(KVTransferCompletion(action, False))
                )

    def test_active_stale_epoch_completion_cleans_its_own_resources(self):
        manager, host = manager_with_pool()
        seq, entry = publish_entry(manager, [50, 51, 52, 53])
        manager.deallocate(seq)
        gpu_lease = entry.gpu_lease
        action = manager.prepare_offload(entry.entry_id)
        manager.mark_transfer_submitted(action)
        entry.entry_epoch += 1

        with self.assertRaisesRegex(RuntimeError, "stale D2H completion"):
            manager.complete_transfer(KVTransferCompletion(action, True))
        assert_gpu_only(self, manager, host, entry, gpu_lease)

    def test_active_transfer_blocks_extension_and_gpu_eviction(self):
        manager, host = manager_with_pool(blocks=1)
        seq, entry = publish_entry(manager, [60, 61, 62])
        manager.deallocate(seq)
        action = manager.prepare_offload(entry.entry_id)

        with self.assertRaisesRegex(RuntimeError, "during a transfer"):
            manager._prefix_tree.publish(
                [60, 61, 62, 63],
                [action.gpu_lease[0]],
                manager.default_namespace,
                manager._generation_of,
            )
        self.assertEqual(manager.evict_cached_blocks_until_free(1), 0)
        self.assertEqual(entry.gpu_lease, action.gpu_lease)
        self.assertEqual(entry.active_transfer_id, action.transfer_id)
        self.assertEqual(manager.blocks[action.gpu_lease[0]].transfer_pin_count, 1)
        manager.abort_prepared_transfer(action)
        self.assertEqual(host.num_free_slots, 1)

    def test_clear_releases_dual_residency_and_default_no_pool_is_compatible(self):
        manager, host = manager_with_pool(blocks=1)
        seq, entry = publish_entry(manager, [70, 71, 72, 73])
        manager.deallocate(seq)
        action = manager.prepare_offload(entry.entry_id)
        manager.mark_transfer_submitted(action)
        self.assertTrue(manager.complete_transfer(KVTransferCompletion(action, True)))
        self.assertEqual(manager.clear_prefix_cache(), 1)
        self.assertEqual(manager._prefix_tree._entries_by_id, {})
        self.assertEqual(len(manager.free_block_ids), 1)
        self.assertEqual(host.num_free_slots, 1)
        self.assertEqual(host.inflight_transfers, 0)

        plain = PrefixBlockManager(1, BLOCK_SIZE)
        plain_seq, plain_entry = publish_entry(plain, [80, 81, 82, 83])
        plain.deallocate(plain_seq)
        before = (
            plain_entry.gpu_lease,
            plain.blocks[plain_entry.gpu_lease[0]].ref_count,
            tuple(plain.free_block_ids),
        )
        self.assertIsNone(plain.prepare_offload(plain_entry.entry_id))
        self.assertEqual(
            (
                plain_entry.gpu_lease,
                plain.blocks[plain_entry.gpu_lease[0]].ref_count,
                tuple(plain.free_block_ids),
            ),
            before,
        )


if __name__ == "__main__":
    unittest.main()
