from dataclasses import replace
import pickle
import unittest

import torch

from nanovllm.engine.kv_transfer import KVTransferCompletion, KVTransferKind
from nanovllm.engine.prefix_scheduler import PrefixScheduler
from nanovllm.engine.sequence import SequenceStatus
from tests.kv_offload_test_support import (
    BLOCK_SIZE,
    complete_offload,
    make_scheduler,
    pinned_pool,
    publish_cache_only,
    scheduler_config,
    sequence,
)
from tests.prefix_cache_test_support import assert_manager_invariants


class KVOffloadDisabledIntegrationTests(unittest.TestCase):
    def test_explicitly_disabled_tier_preserves_pressure_schedule_bytes(self):
        targets = (
            make_scheduler(blocks=1),
            PrefixScheduler(scheduler_config(blocks=1), pinned_kv_pool=None),
        )
        for target in targets:
            publish_cache_only(target, seq_id=100)
            target.add(sequence((9, 10, 11, 12), seq_id=101))

        outputs = tuple(target.schedule() for target in targets)
        self.assertEqual(tuple(item.transfer_actions for item in outputs), ((), ()))
        self.assertEqual(
            pickle.dumps(outputs[0].batches, protocol=5),
            pickle.dumps(outputs[1].batches, protocol=5),
        )
        self.assertEqual(
            outputs[0].batches[0].sequences[0].valid_block_ids,
            outputs[1].batches[0].sequences[0].valid_block_ids,
        )
        for target, output in zip(targets, outputs):
            target.rollback_batch(output.batches[0])


@unittest.skipUnless(torch.cuda.is_available(), "CUDA pinned memory is unavailable")
class KVOffloadSchedulerIntegrationTests(unittest.TestCase):
    def test_pressure_is_transfer_only_and_gpu_lives_until_successful_drop(self):
        host = pinned_pool()
        target = make_scheduler(pool=host)
        _, entry = publish_cache_only(target)
        gpu_lease = entry.gpu_lease
        request = sequence((9, 10, 11, 12))
        target.add(request)

        output = target.schedule()
        action, = output.transfer_actions
        self.assertEqual(output.batches, ())
        self.assertEqual(action.kind, KVTransferKind.D2H)
        self.assertEqual(action.entry_id, entry.entry_id)
        self.assertEqual((request.status, request.block_table), (SequenceStatus.WAITING, []))
        self.assertEqual(entry.gpu_lease, gpu_lease)
        self.assertIsNone(entry.cpu_lease)
        self.assertEqual(target.block_manager.blocks[gpu_lease[0]].transfer_pin_count, 1)
        self.assertEqual(tuple(target.block_manager.free_block_ids), ())

        target.block_manager.mark_transfer_submitted(action)
        self.assertEqual(target.schedule().batches, ())
        self.assertEqual(entry.gpu_lease, gpu_lease)
        self.assertEqual(request.block_table, [])
        self.assertTrue(
            target.block_manager.complete_transfer(
                KVTransferCompletion(action, True)
            )
        )
        self.assertEqual(host.refs(entry.cpu_lease), (1, 0))
        self.assertEqual(tuple(target.block_manager.free_block_ids), ())
        self.assertTrue(target.block_manager.drop_offloaded_gpu(action))
        self.assertIsNone(entry.gpu_lease)

        retry = target.schedule()
        self.assertEqual((retry.transfer_actions, len(retry.batches)), ((), 1))
        self.assertEqual(len(request.block_table), 1)
        self.assertTrue(assert_manager_invariants(target.block_manager, (request,)))
        target.rollback_batch(retry.batches[0])

    def test_failed_copy_stays_gpu_only_then_later_attempt_progresses(self):
        host = pinned_pool()
        target = make_scheduler(pool=host)
        _, entry = publish_cache_only(target)
        gpu_lease = entry.gpu_lease
        request = sequence((20, 21, 22, 23))
        target.add(request)

        first = target.schedule().transfer_actions[0]
        self.assertFalse(complete_offload(target.block_manager, first, False))
        self.assertEqual(entry.gpu_lease, gpu_lease)
        self.assertIsNone(entry.cpu_lease)
        self.assertIsNone(entry.active_transfer_id)
        self.assertEqual((host.num_free_slots, host.inflight_transfers), (1, 0))

        second = target.schedule().transfer_actions[0]
        self.assertNotEqual(second.transfer_id, first.transfer_id)
        self.assertTrue(complete_offload(target.block_manager, second))
        self.assertTrue(target.block_manager.drop_offloaded_gpu(second))
        retry = target.schedule()
        self.assertEqual((retry.transfer_actions, len(retry.batches)), ((), 1))
        self.assertTrue(assert_manager_invariants(target.block_manager, (request,)))
        target.rollback_batch(retry.batches[0])

    def test_dual_resident_pressure_drops_gpu_without_dma(self):
        host = pinned_pool()
        target = make_scheduler(pool=host)
        _, entry = publish_cache_only(target)
        gpu_lease = entry.gpu_lease
        offload = target.block_manager.prepare_pressure_offload()
        self.assertTrue(complete_offload(target.block_manager, offload))

        request = sequence((30, 31, 32, 33))
        target.add(request)
        output = target.schedule()
        self.assertEqual((output.transfer_actions, len(output.batches)), ((), 1))
        self.assertIsNone(entry.gpu_lease)
        self.assertEqual(host.refs(entry.cpu_lease), (1, 0))
        self.assertEqual(request.block_table, [gpu_lease[0]])
        self.assertTrue(assert_manager_invariants(target.block_manager, (request,)))
        target.rollback_batch(output.batches[0])

    def test_drop_requires_exact_completed_d2h_identity(self):
        host = pinned_pool()
        target = make_scheduler(pool=host)
        _, entry = publish_cache_only(target)
        manager = target.block_manager
        action = manager.prepare_pressure_offload()
        self.assertTrue(complete_offload(manager, action))
        gpu_lease, cpu_lease = entry.gpu_lease, entry.cpu_lease
        block = manager.blocks[gpu_lease[0]]
        refs = (
            block.sequence_ref_count,
            block.cache_ref_count,
            block.pin_ref_count,
            block.transfer_pin_count,
        )
        forged_actions = (
            replace(action, entry_epoch=action.entry_epoch + 1),
            replace(action, gpu_lease=(gpu_lease[0], gpu_lease[1] + 1)),
            replace(action, cpu_lease=(cpu_lease[0], cpu_lease[1] + 1)),
        )
        for forged in forged_actions:
            with self.subTest(forged=forged):
                self.assertFalse(manager.drop_offloaded_gpu(forged))
                self.assertEqual((entry.gpu_lease, entry.cpu_lease), (gpu_lease, cpu_lease))
                self.assertEqual(
                    (
                        block.sequence_ref_count,
                        block.cache_ref_count,
                        block.pin_ref_count,
                        block.transfer_pin_count,
                    ),
                    refs,
                )
                self.assertEqual(host.refs(cpu_lease), (1, 0))
        with self.assertRaisesRegex(ValueError, "completed D2H"):
            manager.drop_offloaded_gpu(replace(action, kind=KVTransferKind.H2D))
        self.assertEqual((entry.gpu_lease, entry.cpu_lease), (gpu_lease, cpu_lease))
        self.assertTrue(manager.drop_offloaded_gpu(action))

    def test_pressure_protects_colder_matched_page_and_offloads_unrelated(self):
        target = make_scheduler(blocks=2, pool=pinned_pool())
        _, matched = publish_cache_only(target, (1, 2, 3, 4))
        _, unrelated = publish_cache_only(target, (50, 51, 52, 53))
        matched.last_access, unrelated.last_access = 1, 2
        matched_lease, unrelated_lease = matched.gpu_lease, unrelated.gpu_lease
        request = sequence((1, 2, 3, 4, 9, 10, 11, 12))

        action = target.block_manager.prepare_allocation_offload(request)
        self.assertEqual(
            (action.entry_id, action.gpu_lease),
            (unrelated.entry_id, unrelated_lease),
        )
        self.assertEqual((matched.gpu_lease, request.block_table), (matched_lease, []))
        self.assertTrue(complete_offload(target.block_manager, action))
        self.assertTrue(target.block_manager.drop_offloaded_gpu(action))
        target.add(request)
        retry = target.schedule()

        plan = retry.batches[0].sequences[0]
        self.assertEqual((retry.transfer_actions, plan.query_start), ((), BLOCK_SIZE))
        self.assertEqual(request.num_cached_tokens, BLOCK_SIZE)
        self.assertEqual(request.block_table, [matched_lease[0], unrelated_lease[0]])
        self.assertEqual(matched.gpu_lease, matched_lease)
        self.assertTrue(assert_manager_invariants(target.block_manager, (request,)))
        target.rollback_batch(retry.batches[0])

    def test_slot_and_credit_backpressure_drops_gpu_cache_and_progresses(self):
        for slots, transfers in ((1, 1), (2, 1)):
            with self.subTest(slots=slots, transfers=transfers):
                host = pinned_pool(slots=slots, transfers=transfers)
                target = make_scheduler(pool=host)
                _, entry = publish_cache_only(target)
                gpu_lease = entry.gpu_lease
                occupied = host.try_reserve()
                request = sequence((40, 41, 42, 43))
                target.add(request)

                output = target.schedule()
                self.assertEqual((output.transfer_actions, len(output.batches)), ((), 1))
                self.assertEqual((entry.gpu_lease, entry.cpu_lease), (None, None))
                self.assertIsNone(entry.active_transfer_id)
                self.assertEqual(request.block_table, [gpu_lease[0]])
                self.assertEqual(target.block_manager._pending_transfers, {})
                self.assertEqual(target.block_manager.blocks[gpu_lease[0]].transfer_pin_count, 0)
                self.assertEqual(host.refs(occupied), (0, 1))
                self.assertTrue(assert_manager_invariants(target.block_manager, (request,)))
                target.rollback_batch(output.batches[0])
                host.rollback_reservation(occupied)


if __name__ == "__main__":
    unittest.main()
