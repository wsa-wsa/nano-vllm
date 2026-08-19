import unittest
from unittest.mock import patch

import torch

from nanovllm.engine.kv_transfer import KVTransferCompletion, KVTransferKind
from tests.kv_offload_test_support import (
    complete_offload,
    make_scheduler,
    move_entries_to_cpu,
    pinned_pool,
    publish_cache_only,
    publish_entry_chain,
    runner_output,
    sequence,
)
from tests.prefix_cache_test_support import assert_manager_invariants


def cpu_only_entry(target, tokens):
    _, entries = publish_entry_chain(target, tokens)
    move_entries_to_cpu(target.block_manager, entries)
    return entries[-1]


@unittest.skipUnless(torch.cuda.is_available(), "CUDA pinned memory is unavailable")
class CPUKVLivenessTests(unittest.TestCase):
    def test_finished_scheduler_never_reclaims_or_moves_cache_without_work(self):
        for residency in ("gpu-only", "dual"):
            with self.subTest(residency=residency):
                host = pinned_pool()
                target = make_scheduler(blocks=1, pool=host)
                _, entry = publish_cache_only(target, (90, 91, 92, 93))
                if residency == "dual":
                    action = target.block_manager.prepare_offload(entry.entry_id)
                    self.assertTrue(complete_offload(target.block_manager, action))
                manager = target.block_manager
                gpu_lease, cpu_lease = entry.gpu_lease, entry.cpu_lease
                gpu_index = dict(manager._prefix_tree._entry_id_by_gpu_lease)
                cpu_index = dict(manager._prefix_tree._entry_id_by_cpu_lease)
                free_blocks = tuple(manager.free_block_ids)
                block_refs = tuple(
                    (
                        block.sequence_ref_count,
                        block.cache_ref_count,
                        block.pin_ref_count,
                        block.transfer_pin_count,
                    )
                    for block in manager.blocks
                )
                pool_state = (host.num_free_slots, host.inflight_transfers)
                clock_state = (
                    manager._prefix_tree._clock,
                    manager._cpu_clock,
                    entry.last_access,
                    entry.cpu_last_access,
                )
                cpu_refs = None if cpu_lease is None else host.refs(cpu_lease)
                self.assertTrue(target.is_finished())

                with (
                    patch.object(
                        manager,
                        "prepare_pressure_offload",
                        wraps=manager.prepare_pressure_offload,
                    ) as prepare,
                    patch.object(
                        manager,
                        "drop_pressure_gpu_cache",
                        wraps=manager.drop_pressure_gpu_cache,
                    ) as drop,
                    self.assertRaisesRegex(
                        RuntimeError,
                        "no request|no progress",
                    ),
                ):
                    target.schedule()

                prepare.assert_not_called()
                drop.assert_not_called()
                self.assertEqual((entry.gpu_lease, entry.cpu_lease), (
                    gpu_lease,
                    cpu_lease,
                ))
                self.assertEqual(
                    manager._prefix_tree._entry_id_by_gpu_lease,
                    gpu_index,
                )
                self.assertEqual(
                    manager._prefix_tree._entry_id_by_cpu_lease,
                    cpu_index,
                )
                self.assertEqual(tuple(manager.free_block_ids), free_blocks)
                self.assertEqual(
                    tuple(
                        (
                            block.sequence_ref_count,
                            block.cache_ref_count,
                            block.pin_ref_count,
                            block.transfer_pin_count,
                        )
                        for block in manager.blocks
                    ),
                    block_refs,
                )
                self.assertEqual(
                    (host.num_free_slots, host.inflight_transfers),
                    pool_state,
                )
                self.assertEqual(
                    (
                        manager._prefix_tree._clock,
                        manager._cpu_clock,
                        entry.last_access,
                        entry.cpu_last_access,
                    ),
                    clock_state,
                )
                if cpu_lease is not None:
                    self.assertEqual(host.refs(cpu_lease), cpu_refs)
                self.assertEqual(manager._pending_transfers, {})
                self.assertTrue(assert_manager_invariants(manager))

    def test_full_pool_reclaims_old_cpu_then_offloads_and_advances_waiter(self):
        host = pinned_pool()
        target = make_scheduler(blocks=1, pool=host)
        old = cpu_only_entry(target, (1, 2, 3, 4))
        old_entry_id, old_cpu = old.entry_id, old.cpu_lease
        _, victim = publish_cache_only(target, (5, 6, 7, 8))
        victim_gpu = victim.gpu_lease
        request = sequence((9, 10, 11, 12))
        target.add(request)

        pressure = target.schedule()
        action, = pressure.transfer_actions
        self.assertEqual((pressure.batches, action.kind), ((), KVTransferKind.D2H))
        self.assertEqual((action.entry_id, action.gpu_lease), (
            victim.entry_id,
            victim_gpu,
        ))
        self.assertEqual(action.cpu_lease[0], old_cpu[0])
        self.assertGreater(action.cpu_lease[1], old_cpu[1])
        with self.assertRaisesRegex(RuntimeError, "stale|inconsistent"):
            target.block_manager._prefix_tree.entry(old_entry_id)
        self.assertEqual(request.block_table, [])

        self.assertTrue(complete_offload(target.block_manager, action))
        self.assertTrue(target.block_manager.drop_offloaded_gpu(action))
        ready = target.schedule()
        self.assertEqual((ready.transfer_actions, len(ready.batches)), ((), 1))
        self.assertEqual(request.block_table, [victim_gpu[0]])
        target.commit_batch(ready.batches[0], runner_output(ready.batches[0]))

        self.assertTrue(target.is_finished())
        self.assertIsNone(victim.gpu_lease)
        self.assertEqual(victim.cpu_lease, action.cpu_lease)
        self.assertEqual(host.refs(victim.cpu_lease), (1, 0))
        self.assertTrue(assert_manager_invariants(target.block_manager, (request,)))

    def test_protected_cpu_claim_forces_gpu_drop_and_waiter_still_advances(self):
        host = pinned_pool()
        target = make_scheduler(blocks=2, pool=host)
        protected = cpu_only_entry(target, (20, 21, 22, 23))
        restore, _ = target.block_manager.request_restore(
            protected.entry_id,
            "ready-claim",
        )
        target.block_manager.mark_transfer_submitted(restore)
        target.block_manager.complete_transfer(
            KVTransferCompletion(restore, True)
        )
        protected_gpu, protected_cpu = (
            protected.gpu_lease,
            protected.cpu_lease,
        )
        _, victim = publish_cache_only(target, (24, 25, 26, 27))
        victim_gpu = victim.gpu_lease
        request = sequence((28, 29, 30, 31))
        target.add(request)

        output = target.schedule()
        self.assertEqual((output.transfer_actions, len(output.batches)), ((), 1))
        self.assertEqual(request.block_table, [victim_gpu[0]])
        self.assertEqual(
            (protected.gpu_lease, protected.cpu_lease),
            (protected_gpu, protected_cpu),
        )
        self.assertEqual(tuple(protected.restore_waiters), ("ready-claim",))
        self.assertEqual(host.refs(protected_cpu), (1, 0))
        with self.assertRaisesRegex(RuntimeError, "stale|inconsistent"):
            target.block_manager._prefix_tree.entry(victim.entry_id)
        self.assertEqual(target.block_manager._pending_transfers, {})

        target.commit_batch(output.batches[0], runner_output(output.batches[0]))
        self.assertTrue(target.is_finished())
        self.assertTrue(assert_manager_invariants(target.block_manager, (request,)))
        target.block_manager.cancel_restore_waiter(
            protected.entry_id,
            "ready-claim",
        )

    def test_drop_retry_is_bounded_when_every_gpu_page_is_sequence_owned(self):
        target = make_scheduler(blocks=1, pool=pinned_pool())
        holder = sequence((40, 41, 42, 43))
        allocated, cow = target.block_manager.try_allocate(holder)
        self.assertTrue(allocated)
        self.assertIsNone(cow)
        waiting = sequence((44, 45, 46, 47))
        target.add(waiting)

        with self.assertRaisesRegex(RuntimeError, "no request can make progress"):
            target.schedule()
        self.assertEqual(waiting.block_table, [])
        self.assertEqual(target.block_manager._pending_transfers, {})
        self.assertTrue(
            assert_manager_invariants(target.block_manager, (holder, waiting))
        )
        target.block_manager.deallocate(holder)


if __name__ == "__main__":
    unittest.main()
