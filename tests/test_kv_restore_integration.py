import pickle
import unittest

import torch

from nanovllm.engine.kv_materialization import (
    MaterializationKind,
    MaterializationReason,
)
from nanovllm.engine.kv_transfer import KVTransferCompletion, KVTransferKind
from nanovllm.engine.prefix_scheduler import PrefixScheduler
from nanovllm.engine.sequence import SequenceStatus
from tests.kv_offload_test_support import (
    BLOCK_SIZE,
    make_scheduler,
    move_entries_to_cpu,
    pinned_pool,
    publish_cache_only,
    publish_entry_chain,
    runner_output,
    scheduler_config,
    sequence,
)
from tests.prefix_cache_test_support import assert_manager_invariants


def complete_restore(manager, action, succeeded=True):
    manager.mark_transfer_submitted(action)
    return manager.complete_transfer(
        KVTransferCompletion(
            action,
            succeeded,
            None if succeeded else "fake_copy_failure",
        )
    )


def cpu_entries(target, tokens, indexes=None):
    _, entries = publish_entry_chain(target, tokens)
    selected = entries if indexes is None else tuple(entries[i] for i in indexes)
    move_entries_to_cpu(target.block_manager, selected)
    return entries


class KVRestoreDisabledIntegrationTests(unittest.TestCase):
    def test_explicitly_disabled_tier_preserves_schedule_bytes(self):
        targets = (
            make_scheduler(blocks=2),
            PrefixScheduler(scheduler_config(blocks=2), pinned_kv_pool=None),
        )
        requests = []
        for target in targets:
            publish_cache_only(target, (1, 2, 3, 4), seq_id=100)
            request = sequence((1, 2, 3, 4, 9), seq_id=101)
            self.assertEqual(
                target.block_manager.request_sequence_restore(request),
                (None, False),
            )
            target.add(request)
            requests.append(request)

        outputs = tuple(target.schedule() for target in targets)
        self.assertEqual(tuple(item.transfer_actions for item in outputs), ((), ()))
        self.assertEqual(
            pickle.dumps(outputs[0].batches, protocol=5),
            pickle.dumps(outputs[1].batches, protocol=5),
        )
        self.assertEqual(
            requests[0].block_table,
            requests[1].block_table,
        )
        for target, output in zip(targets, outputs):
            target.rollback_batch(output.batches[0])


@unittest.skipUnless(torch.cuda.is_available(), "CUDA pinned memory is unavailable")
class KVRestoreSchedulerIntegrationTests(unittest.TestCase):
    def test_full_chain_uses_available_transfer_credit_as_one_batch(self):
        target = make_scheduler(
            blocks=4,
            pool=pinned_pool(slots=2, transfers=2),
        )
        entries = cpu_entries(target, tuple(range(1, 9)))
        requests = (
            sequence(tuple(range(1, 10)), seq_id=101),
            sequence(tuple(range(1, 9)) + (10,), seq_id=102),
        )
        for request in requests:
            target.add(request)

        output = target.schedule()
        self.assertEqual(
            tuple(action.entry_id for action in output.transfer_actions),
            tuple(entry.entry_id for entry in entries),
        )
        self.assertEqual(
            tuple(tuple(entry.restore_waiters) for entry in entries),
            ((101, 102), (101, 102)),
        )
        for action in output.transfer_actions:
            complete_restore(target.block_manager, action)

        resumed = target.schedule()
        self.assertEqual(resumed.transfer_actions, ())
        self.assertEqual(len(resumed.batches[0].sequences), 2)
        self.assertEqual(
            tuple(plan.valid_block_ids[:2] for plan in resumed.batches[0].sequences),
            (resumed.batches[0].sequences[0].valid_block_ids[:2],) * 2,
        )
        target.rollback_batch(resumed.batches[0])
        self.assertTrue(
            assert_manager_invariants(target.block_manager, requests)
        )

    def test_cpu_only_chain_restores_one_page_at_a_time_before_allocation(self):
        target = make_scheduler(blocks=3, pool=pinned_pool(slots=2))
        entries = cpu_entries(target, tuple(range(1, 9)))
        request = sequence(tuple(range(1, 10)))
        target.add(request)

        first = target.schedule()
        first_action, = first.transfer_actions
        self.assertEqual((first.batches, first_action.kind), ((), KVTransferKind.H2D))
        self.assertEqual(first_action.entry_id, entries[0].entry_id)
        self.assertEqual((request.status, request.block_table), (SequenceStatus.WAITING, []))
        self.assertEqual(complete_restore(target.block_manager, first_action), (request.seq_id,))
        self.assertIn(request.seq_id, entries[0].restore_waiters)

        second = target.schedule()
        second_action, = second.transfer_actions
        self.assertEqual(second.batches, ())
        self.assertEqual(second_action.entry_id, entries[1].entry_id)
        self.assertEqual(request.block_table, [])
        self.assertEqual(complete_restore(target.block_manager, second_action), (request.seq_id,))

        ready = target.schedule()
        plan = ready.batches[0].sequences[0]
        self.assertEqual((ready.transfer_actions, plan.query_start), ((), 2 * BLOCK_SIZE))
        self.assertEqual(request.block_table[:2], [entry.gpu_lease[0] for entry in entries])
        self.assertTrue(all(request.seq_id not in entry.restore_waiters for entry in entries))
        self.assertTrue(assert_manager_invariants(target.block_manager, (request,)))
        target.rollback_batch(ready.batches[0])

    def test_partial_cpu_page_materializes_then_uses_normal_cow(self):
        target = make_scheduler(blocks=2, pool=pinned_pool())
        entry, = cpu_entries(target, (10, 11, 12))
        request = sequence((10, 11, 12, 99))
        target.add(request)

        action, = target.schedule().transfer_actions
        self.assertEqual((action.kind, action.valid_tokens), (KVTransferKind.H2D, 3))
        self.assertEqual(request.block_table, [])
        complete_restore(target.block_manager, action)
        ready = target.schedule()
        batch = ready.batches[0]
        cow, = batch.cow_actions

        self.assertEqual((batch.sequences[0].query_start, cow.valid_tokens), (3, 3))
        self.assertEqual(cow.source_block_id, entry.gpu_lease[0])
        self.assertNotEqual(cow.destination_block_id, cow.source_block_id)
        self.assertEqual(request.num_cached_tokens, 0)
        self.assertNotIn(request.seq_id, entry.restore_waiters)
        target.rollback_batch(batch)

    def test_partial_cpu_page_recomputes_when_cow_has_no_destination(self):
        target = make_scheduler(blocks=1, pool=pinned_pool())
        entry, = cpu_entries(target, (13, 14, 15))
        request = sequence((13, 14, 15, 99))
        target.add(request)

        output = target.schedule()
        self.assertEqual(output.transfer_actions, ())
        batch, = output.batches
        plan, = batch.sequences
        self.assertEqual((plan.query_start, plan.query_token_count), (0, BLOCK_SIZE))
        self.assertEqual(len(request.block_table), 1)
        self.assertIsNone(entry.gpu_lease)
        self.assertIsNotNone(entry.cpu_lease)
        self.assertIsNone(entry.active_transfer_id)
        self.assertEqual(entry.restore_waiters, {})
        self.assertEqual(target.block_manager._pending_transfers, {})
        self.assertEqual(
            target.block_manager.pinned_kv_pool.refs(entry.cpu_lease),
            (1, 0),
        )
        self.assertTrue(assert_manager_invariants(target.block_manager, (request,)))
        target.rollback_batch(batch)

    def test_partial_fanout_only_claims_requests_that_can_consume_restore(self):
        target = make_scheduler(blocks=2, pool=pinned_pool())
        entry, = cpu_entries(target, (16, 17, 18))
        leader = sequence((16, 17, 18, 19), seq_id=3_001)
        follower = sequence(
            (16, 17, 18, 19, 20, 21, 22, 23),
            seq_id=3_002,
        )
        target.add(leader)
        target.add(follower)

        action, = target.schedule().transfer_actions
        self.assertEqual(tuple(entry.restore_waiters), (leader.seq_id,))
        self.assertIn(follower.seq_id, target.block_manager._restore_recompute)
        self.assertEqual((leader.block_table, follower.block_table), ([], []))
        self.assertEqual(
            complete_restore(target.block_manager, action),
            (leader.seq_id,),
        )

        leader_output = target.schedule()
        leader_batch, = leader_output.batches
        self.assertEqual(
            tuple(plan.sequence.seq_id for plan in leader_batch.sequences),
            (leader.seq_id,),
        )
        self.assertEqual(len(leader_batch.cow_actions), 1)
        target.commit_batch(leader_batch, runner_output(leader_batch))

        follower_output = target.schedule()
        follower_batch, = follower_output.batches
        follower_plan, = follower_batch.sequences
        self.assertEqual(follower_plan.sequence.seq_id, follower.seq_id)
        self.assertEqual(follower_plan.query_start, BLOCK_SIZE)
        self.assertEqual(follower_output.transfer_actions, ())
        target.commit_batch(follower_batch, runner_output(follower_batch))

        self.assertTrue(target.is_finished())
        self.assertEqual(entry.restore_waiters, {})
        self.assertNotIn(follower.seq_id, target.block_manager._restore_recompute)
        self.assertEqual(target.block_manager._pending_transfers, {})
        self.assertEqual(
            target.block_manager.pinned_kv_pool.refs(entry.cpu_lease),
            (1, 0),
        )
        self.assertTrue(all(
            (
                block.sequence_ref_count,
                block.pin_ref_count,
                block.transfer_pin_count,
            ) == (0, 0, 0)
            for block in target.block_manager.blocks
        ))
        self.assertTrue(
            assert_manager_invariants(target.block_manager, (leader, follower))
        )

    def test_partial_fanout_single_flight_drops_stale_claim_after_full_publish(self):
        target = make_scheduler(blocks=3, pool=pinned_pool())
        entry, = cpu_entries(target, (24, 25, 26))
        leader = sequence((24, 25, 26, 27), seq_id=4_001)
        follower = sequence(
            (24, 25, 26, 27, 28, 29, 30, 31),
            seq_id=4_002,
        )
        target.add(leader)
        target.add(follower)

        action, = target.schedule().transfer_actions
        self.assertEqual(
            tuple(entry.restore_waiters),
            (leader.seq_id, follower.seq_id),
        )
        self.assertEqual(
            complete_restore(target.block_manager, action),
            (leader.seq_id, follower.seq_id),
        )

        leader_output = target.schedule()
        leader_batch, = leader_output.batches
        self.assertEqual(len(leader_batch.cow_actions), 1)
        target.commit_batch(leader_batch, runner_output(leader_batch))
        self.assertEqual(tuple(entry.restore_waiters), (follower.seq_id,))

        follower_output = target.schedule()
        follower_batch, = follower_output.batches
        follower_plan, = follower_batch.sequences
        self.assertEqual(follower_plan.query_start, BLOCK_SIZE)
        target.commit_batch(follower_batch, runner_output(follower_batch))

        self.assertTrue(target.is_finished())
        self.assertEqual(entry.restore_waiters, {})
        self.assertEqual(target.block_manager._pending_transfers, {})
        self.assertEqual(
            target.block_manager.pinned_kv_pool.refs(entry.cpu_lease),
            (1, 0),
        )
        self.assertTrue(all(
            (
                block.sequence_ref_count,
                block.pin_ref_count,
                block.transfer_pin_count,
            ) == (0, 0, 0)
            for block in target.block_manager.blocks
        ))
        self.assertTrue(
            assert_manager_invariants(target.block_manager, (leader, follower))
        )

    def test_partial_fanout_converges_after_leader_copy_or_forward_failure(self):
        for failure_site in ("copy", "forward"):
            with self.subTest(failure_site=failure_site):
                target = make_scheduler(blocks=2, pool=pinned_pool())
                entry, = cpu_entries(target, (32, 33, 34))
                leader = sequence((32, 33, 34, 35), seq_id=5_001)
                follower = sequence(
                    (32, 33, 34, 35, 36, 37, 38, 39),
                    seq_id=5_002,
                )
                target.add(leader)
                target.add(follower)

                action, = target.schedule().transfer_actions
                self.assertEqual(tuple(entry.restore_waiters), (leader.seq_id,))
                self.assertIn(
                    follower.seq_id,
                    target.block_manager._restore_recompute,
                )
                if failure_site == "copy":
                    self.assertEqual(
                        complete_restore(
                            target.block_manager,
                            action,
                            succeeded=False,
                        ),
                        (),
                    )
                    self.assertIsNone(entry.gpu_lease)
                    retry, = target.schedule().transfer_actions
                    complete_restore(target.block_manager, retry)
                    leader_output = target.schedule()
                else:
                    complete_restore(target.block_manager, action)
                    failed_output = target.schedule()
                    failed_batch, = failed_output.batches
                    target.rollback_batch(failed_batch)
                    self.assertEqual((leader.block_table, follower.block_table), ([], []))
                    leader_output = target.schedule()

                leader_batch, = leader_output.batches
                self.assertEqual(len(leader_batch.cow_actions), 1)
                target.commit_batch(leader_batch, runner_output(leader_batch))
                follower_output = target.schedule()
                follower_batch, = follower_output.batches
                follower_plan, = follower_batch.sequences
                self.assertEqual(follower_plan.query_start, BLOCK_SIZE)
                target.commit_batch(
                    follower_batch,
                    runner_output(follower_batch),
                )

                self.assertTrue(target.is_finished())
                self.assertEqual(entry.restore_waiters, {})
                self.assertNotIn(
                    follower.seq_id,
                    target.block_manager._restore_recompute,
                )
                self.assertEqual(target.block_manager._restore_claim_entries, {})
                self.assertEqual(target.block_manager._pending_transfers, {})
                self.assertEqual(
                    target.block_manager.pinned_kv_pool.refs(entry.cpu_lease),
                    (1, 0),
                )
                self.assertTrue(assert_manager_invariants(
                    target.block_manager,
                    (leader, follower),
                ))

    def test_mixed_gpu_cpu_chain_restores_only_the_missing_frontier(self):
        target = make_scheduler(blocks=3, pool=pinned_pool())
        entries = cpu_entries(target, tuple(range(20, 28)), indexes=(1,))
        parent_gpu = entries[0].gpu_lease
        request = sequence(tuple(range(20, 29)))
        target.add(request)

        action, = target.schedule().transfer_actions
        self.assertEqual(action.entry_id, entries[1].entry_id)
        self.assertEqual(entries[0].gpu_lease, parent_gpu)
        self.assertEqual(request.block_table, [])
        complete_restore(target.block_manager, action)

        ready = target.schedule()
        plan = ready.batches[0].sequences[0]
        self.assertEqual(plan.query_start, 2 * BLOCK_SIZE)
        self.assertEqual(
            request.block_table[:2],
            [parent_gpu[0], entries[1].gpu_lease[0]],
        )
        target.rollback_batch(ready.batches[0])

    def test_followers_share_one_hidden_restore_and_become_visible_together(self):
        for fanout in (2, 4, 8):
            with self.subTest(fanout=fanout):
                target = make_scheduler(blocks=1, pool=pinned_pool())
                entry, = cpu_entries(target, (30, 31, 32, 33))
                followers = [
                    sequence((30, 31, 32, 33), seq_id=1_000 + index)
                    for index in range(fanout)
                ]
                for follower in followers:
                    target.add(follower)

                output = target.schedule()
                action, = output.transfer_actions
                self.assertEqual(output.batches, ())
                self.assertEqual(tuple(entry.restore_waiters), tuple(
                    follower.seq_id for follower in followers
                ))
                self.assertTrue(all(not follower.block_table for follower in followers))
                hidden = target.block_manager.blocks[action.gpu_lease[0]]
                self.assertEqual(
                    (hidden.cache_ref_count, hidden.sequence_ref_count, hidden.transfer_pin_count),
                    (0, 0, 1),
                )

                self.assertEqual(
                    complete_restore(target.block_manager, action),
                    tuple(follower.seq_id for follower in followers),
                )
                ready = target.schedule()
                self.assertEqual(len(ready.batches[0].sequences), fanout)
                self.assertTrue(all(
                    follower.block_table == [entry.gpu_lease[0]]
                    for follower in followers
                ))
                self.assertEqual(entry.restore_waiters, {})
                target.rollback_batch(ready.batches[0])

    def test_submitted_restore_accepts_late_join_and_cancellation(self):
        target = make_scheduler(blocks=1, pool=pinned_pool())
        entry, = cpu_entries(target, (40, 41, 42, 43))
        leader = sequence((40, 41, 42, 43), seq_id=2_001)
        late = sequence((40, 41, 42, 43), seq_id=2_002)
        target.add(leader)
        action, = target.schedule().transfer_actions
        target.block_manager.mark_transfer_submitted(action)

        target.add(late)
        waiting = target.schedule()
        self.assertEqual((waiting.batches, waiting.transfer_actions), ((), ()))
        self.assertEqual(tuple(entry.restore_waiters), (leader.seq_id, late.seq_id))
        self.assertEqual(target.block_manager.cancel_sequence_restores(late), 1)
        target.waiting.remove(late)
        self.assertEqual(
            target.block_manager.complete_transfer(KVTransferCompletion(action, True)),
            (leader.seq_id,),
        )

        ready = target.schedule()
        self.assertEqual(
            tuple(plan.sequence.seq_id for plan in ready.batches[0].sequences),
            (leader.seq_id,),
        )
        self.assertEqual(late.block_table, [])
        target.rollback_batch(ready.batches[0])

    def test_destination_capacity_failure_sticks_to_recompute(self):
        target = make_scheduler(blocks=1, pool=pinned_pool())
        entry, = cpu_entries(target, (50, 51, 52, 53))
        blocker = sequence((90, 91, 92, 93))
        allocated, cow = target.block_manager.try_allocate(blocker)
        self.assertTrue(allocated)
        self.assertIsNone(cow)
        request = sequence((50, 51, 52, 53))
        target.add(request)

        with self.assertRaisesRegex(RuntimeError, "no request can make progress"):
            target.schedule()
        decision, = target.last_materialization_decisions
        self.assertEqual(decision[0], request.seq_id)
        self.assertEqual(
            (decision[1].kind, decision[1].reason),
            (
                MaterializationKind.RECOMPUTE,
                MaterializationReason.CAPACITY_UNAVAILABLE,
            ),
        )
        self.assertEqual((entry.gpu_lease, entry.active_transfer_id), (None, None))
        self.assertEqual(entry.restore_waiters, {})
        self.assertEqual(target.block_manager._pending_transfers, {})
        self.assertEqual(target.block_manager.pinned_kv_pool.refs(entry.cpu_lease), (1, 0))
        self.assertEqual(request.block_table, [])
        self.assertIn(request.seq_id, target.block_manager._restore_recompute)

        target.block_manager.deallocate(blocker)
        output = target.schedule()
        self.assertEqual(output.transfer_actions, ())
        plan, = output.batches[0].sequences
        self.assertEqual((plan.query_start, plan.query_token_count), (0, BLOCK_SIZE))
        self.assertEqual(target.last_materialization_decisions, ())
        target.rollback_batch(output.batches[0])

    def test_ready_claim_survives_pressure_until_full_allocation_succeeds(self):
        target = make_scheduler(blocks=2, pool=pinned_pool())
        entry, = cpu_entries(target, (60, 61, 62, 63))
        blocker = sequence((90, 91, 92, 93))
        self.assertEqual(target.block_manager.try_allocate(blocker), (True, None))
        request = sequence((60, 61, 62, 63, 99))
        target.add(request)

        action, = target.schedule().transfer_actions
        complete_restore(target.block_manager, action)
        restored_gpu = entry.gpu_lease
        with self.assertRaisesRegex(RuntimeError, "no request can make progress"):
            target.schedule()

        self.assertEqual(entry.gpu_lease, restored_gpu)
        self.assertIn(request.seq_id, entry.restore_waiters)
        self.assertEqual(request.block_table, [])
        self.assertEqual(target.block_manager._pending_transfers, {})

        target.block_manager.deallocate(blocker)
        ready = target.schedule()
        self.assertEqual(ready.transfer_actions, ())
        self.assertEqual(request.block_table[0], restored_gpu[0])
        self.assertNotIn(request.seq_id, entry.restore_waiters)
        self.assertTrue(assert_manager_invariants(target.block_manager, (request,)))
        target.rollback_batch(ready.batches[0])


if __name__ == "__main__":
    unittest.main()
