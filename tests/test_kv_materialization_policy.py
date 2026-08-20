import pickle
import unittest
from unittest.mock import Mock, patch

import torch

from nanovllm.engine.kv_materialization import (
    BoundedEWMA,
    KVMaterializationPolicy,
    MaterializationKind,
    MaterializationReason,
    MaterializationSnapshot,
)
from nanovllm.engine.kv_transfer import KVTransferCompletion
from nanovllm.engine.prefix_scheduler import PrefixScheduler
from tests.kv_offload_test_support import (
    BLOCK_SIZE,
    move_entries_to_cpu,
    pinned_pool,
    publish_cache_only,
    publish_entry_chain,
    runner_output,
    scheduler_config,
    sequence,
)
from tests.prefix_cache_test_support import assert_manager_invariants


def policy(*, bandwidth=1_000_000, throughput=1_000_000,
           readonly_us=1, max_restore_output_tokens=0, hysteresis=0):
    return KVMaterializationPolicy(
        h2d_bytes_per_second=bandwidth,
        prefill_tokens_per_second=throughput,
        h2d_fixed_overhead_us=0,
        readonly_query_us=readonly_us,
        max_restore_output_tokens=max_restore_output_tokens,
        restore_hysteresis_percent=hysteresis,
        ewma_sample_weight=1,
        ewma_weight_scale=1,
    )


def policy_scheduler(*, blocks, slots=1, transfers=1, strategy=None):
    return PrefixScheduler(
        scheduler_config(blocks=blocks),
        pinned_kv_pool=pinned_pool(slots=slots, transfers=transfers),
        materialization_policy=strategy or policy(bandwidth=1_000_000_000),
    )


def cpu_entries(target, tokens):
    _, entries = publish_entry_chain(target, tokens)
    move_entries_to_cpu(target.block_manager, entries)
    return entries


def complete_restore(target, action, *, succeeded=True):
    target.block_manager.mark_transfer_submitted(action)
    return target.block_manager.complete_transfer(
        KVTransferCompletion(
            action,
            succeeded,
            None if succeeded else "test_copy_failure",
        )
    )


class KVMaterializationPolicyTests(unittest.TestCase):
    def test_pure_policy_exposes_all_decisions_and_costs(self):
        strategy = policy()
        cases = (
            (
                MaterializationSnapshot(50, 100),
                MaterializationKind.RESTORE,
                MaterializationReason.RESTORE_FASTER,
                (50, 100),
            ),
            (
                MaterializationSnapshot(200, 100),
                MaterializationKind.RECOMPUTE,
                MaterializationReason.RECOMPUTE_FASTER,
                (200, 100),
            ),
            (
                MaterializationSnapshot(200, 100, join_admissible=True),
                MaterializationKind.JOIN_RESTORE,
                MaterializationReason.COMPATIBLE_INFLIGHT,
                (200, 100),
            ),
            (
                MaterializationSnapshot(
                    50,
                    100,
                    restore_admissible=False,
                    capacity_wait=True,
                ),
                MaterializationKind.WAIT_CAPACITY,
                MaterializationReason.CAPACITY_PENDING,
                (50, 100),
            ),
            (
                MaterializationSnapshot(50, 100, restore_admissible=False),
                MaterializationKind.RECOMPUTE,
                MaterializationReason.CAPACITY_UNAVAILABLE,
                (50, 100),
            ),
        )
        for snapshot, kind, reason, costs in cases:
            with self.subTest(kind=kind, reason=reason):
                decision = strategy.choose(snapshot)
                self.assertEqual((decision.kind, decision.reason), (kind, reason))
                self.assertEqual(
                    (decision.restore_us, decision.recompute_us),
                    costs,
                )

    def test_hysteresis_boundary_and_observations_change_the_choice(self):
        strategy = policy(hysteresis=10)
        at_margin = strategy.choose(MaterializationSnapshot(90, 100))
        inside_margin = strategy.choose(MaterializationSnapshot(91, 100))
        self.assertEqual(at_margin.kind, MaterializationKind.RESTORE)
        self.assertEqual(inside_margin.kind, MaterializationKind.RECOMPUTE)

        self.assertEqual(strategy.observe_h2d(100, 50), 2_000_000)
        self.assertEqual(
            strategy.choose(MaterializationSnapshot(100, 100)).kind,
            MaterializationKind.RESTORE,
        )
        self.assertEqual(strategy.observe_prefill(100, 10), 10_000_000)
        self.assertEqual(
            strategy.choose(MaterializationSnapshot(100, 100)).kind,
            MaterializationKind.RECOMPUTE,
        )

        bounded = BoundedEWMA(50, 10, 100, sample_weight=1, weight_scale=1)
        self.assertEqual((bounded.observe(1), bounded.observe(1_000)), (10, 100))
        with self.assertRaisesRegex(ValueError, "samples must be positive"):
            bounded.observe(0)

    def test_h2d_observation_does_not_charge_fixed_overhead_twice(self):
        strategy = KVMaterializationPolicy(
            h2d_bytes_per_second=1,
            prefill_tokens_per_second=1_000_000,
            h2d_fixed_overhead_us=20,
            restore_hysteresis_percent=0,
            ewma_sample_weight=1,
            ewma_weight_scale=1,
        )

        self.assertEqual(strategy.observe_h2d(800, 28), 100_000_000)
        restore_us, _ = strategy.estimate(MaterializationSnapshot(800, 1))
        self.assertEqual(restore_us, 28)

    def test_readonly_cost_and_one_observation_change_only_slow_restore(self):
        plain = MaterializationSnapshot(50, 100)
        readonly = MaterializationSnapshot(50, 100, needs_readonly_query=True)
        self.assertEqual(policy().estimate(plain), (50, 100))
        self.assertEqual(policy().estimate(readonly), (51, 100))

        for duration, expected in (
            (10, MaterializationKind.RESTORE),
            (100, MaterializationKind.RECOMPUTE),
        ):
            with self.subTest(duration=duration):
                strategy = policy()
                self.assertEqual(strategy.observe_readonly_query(duration), duration)
                self.assertEqual(strategy.choose(readonly).kind, expected)
        self.assertEqual(
            policy(readonly_us=1_000_000).choose(MaterializationSnapshot(
                50, 100, join_admissible=True, needs_readonly_query=True,
            )).kind,
            MaterializationKind.JOIN_RESTORE,
        )

    def test_shared_restore_amortizes_copy_but_not_readonly_queries(self):
        strategy = policy(readonly_us=25)
        one = MaterializationSnapshot(
            80,
            40,
            needs_readonly_query=True,
        )
        four = MaterializationSnapshot(
            80,
            40,
            needs_readonly_query=True,
            reuse_count=4,
        )
        self.assertEqual(strategy.estimate(one), (105, 40))
        self.assertEqual(strategy.estimate(four), (180, 160))
        self.assertEqual(strategy.choose(one).kind, MaterializationKind.RECOMPUTE)
        self.assertEqual(strategy.choose(four).kind, MaterializationKind.RECOMPUTE)

        without_readonly = MaterializationSnapshot(80, 40, reuse_count=4)
        self.assertEqual(strategy.estimate(without_readonly), (80, 160))
        self.assertEqual(
            strategy.choose(without_readonly).kind,
            MaterializationKind.RESTORE,
        )

    def test_long_shared_decode_load_can_cross_over_to_recompute(self):
        strategy = policy(max_restore_output_tokens=64)
        short = MaterializationSnapshot(
            20,
            40,
            needs_readonly_query=True,
            output_tokens=1,
        )
        long = MaterializationSnapshot(
            20,
            40,
            needs_readonly_query=True,
            output_tokens=128,
        )
        self.assertEqual(strategy.choose(short).kind, MaterializationKind.RESTORE)
        self.assertEqual(strategy.estimate(long), (21, 40))
        self.assertEqual(strategy.choose(long).kind, MaterializationKind.RECOMPUTE)
        self.assertEqual(
            strategy.choose(long).reason,
            MaterializationReason.DECODE_LOAD,
        )

    def test_disabled_tier_ignores_policy_and_preserves_schedule_bytes(self):
        unused = Mock(spec=KVMaterializationPolicy)
        targets = (
            PrefixScheduler(scheduler_config(blocks=2)),
            PrefixScheduler(
                scheduler_config(blocks=2),
                pinned_kv_pool=None,
                materialization_policy=unused,
            ),
        )
        requests = []
        for target in targets:
            publish_cache_only(target, (1, 2, 3, 4), seq_id=100)
            request = sequence((1, 2, 3, 4, 9), seq_id=101)
            target.add(request)
            requests.append(request)

        outputs = tuple(target.schedule() for target in targets)
        self.assertEqual(
            pickle.dumps(outputs[0].batches, protocol=5),
            pickle.dumps(outputs[1].batches, protocol=5),
        )
        self.assertEqual(requests[0].block_table, requests[1].block_table)
        self.assertTrue(all(target.materialization_policy is None for target in targets))
        self.assertIsNone(targets[1].observe_h2d(1, 1))
        self.assertIsNone(targets[1].observe_prefill(1, 1))
        self.assertIsNone(targets[1].observe_readonly_query(1, 1))
        self.assertEqual(targets[1].last_materialization_decisions, ())
        unused.choose.assert_not_called()
        unused.observe_h2d.assert_not_called()
        unused.observe_prefill.assert_not_called()
        unused.observe_readonly_query.assert_not_called()
        for target, output in zip(targets, outputs):
            target.rollback_batch(output.batches[0])


@unittest.skipUnless(torch.cuda.is_available(), "CUDA pinned memory is unavailable")
class KVMaterializationSchedulerTests(unittest.TestCase):
    def test_scheduler_observations_update_the_installed_policy(self):
        strategy = policy(hysteresis=10)
        target = policy_scheduler(blocks=1, strategy=strategy)

        self.assertEqual(target.observe_h2d(100, 50), 2_000_000)
        self.assertEqual(target.observe_prefill(100, 10), 10_000_000)
        self.assertEqual(strategy.h2d_bandwidth.value, 2_000_000)
        self.assertEqual(strategy.prefill_throughput.value, 10_000_000)

    def test_slow_restore_recomputes_without_preparing_hidden_resources(self):
        target = policy_scheduler(
            blocks=1,
            strategy=policy(bandwidth=1, throughput=1_000_000_000),
        )
        entry, = cpu_entries(target, (10, 11, 12, 13))
        request = sequence((10, 11, 12, 13))
        target.add(request)
        manager = target.block_manager

        with patch.object(
            manager,
            "request_sequence_restore",
            wraps=manager.request_sequence_restore,
        ) as request_restore:
            output = target.schedule()
        request_restore.assert_not_called()

        decision, = target.last_materialization_decisions
        self.assertEqual(decision[0], request.seq_id)
        self.assertEqual(
            (decision[1].kind, decision[1].reason),
            (
                MaterializationKind.RECOMPUTE,
                MaterializationReason.RECOMPUTE_FASTER,
            ),
        )
        self.assertEqual(output.transfer_actions, ())
        plan, = output.batches[0].sequences
        self.assertEqual((plan.query_start, plan.query_token_count), (0, BLOCK_SIZE))
        self.assertEqual((entry.gpu_lease, entry.active_transfer_id), (None, None))
        self.assertEqual(entry.restore_waiters, {})
        self.assertEqual(manager._pending_transfers, {})
        self.assertEqual(manager.pinned_kv_pool.refs(entry.cpu_lease), (1, 0))
        self.assertIn(request.seq_id, manager._restore_recompute)
        target.rollback_batch(output.batches[0])

    def test_manager_marks_only_the_restore_that_finishes_the_prompt(self):
        cases = (
            ((10, 11, 12, 13), (10, 11, 12, 13), True, False),
            ((20, 21, 22, 23), (20, 21, 22, 23, 24), False, False),
            ((30, 31, 32), (30, 31, 32), True, False),
            ((35, 36, 37, 38), (35, 36, 37, 38), False, True),
        )
        for cached, prompt, finishes, resumed in cases:
            with self.subTest(cached=cached, prompt=prompt, resumed=resumed):
                target = policy_scheduler(blocks=1)
                cpu_entries(target, cached)
                request = sequence(prompt)
                if resumed:
                    request.append_token(99)
                cost = target.block_manager.sequence_materialization_cost(request)
                self.assertEqual(cost[1:4], (len(cached), False, finishes))
                self.assertGreater(cost[4], 0)

        target = policy_scheduler(blocks=2, slots=2)
        cpu_entries(target, tuple(range(40, 48)))
        request = sequence(tuple(range(40, 48)))
        manager = target.block_manager
        self.assertEqual(manager.sequence_materialization_cost(request)[1:4],
                         (2 * BLOCK_SIZE, False, True))
        action, is_leader = manager.request_sequence_restore(request)
        self.assertTrue(is_leader)
        complete_restore(target, action)
        self.assertEqual(manager.sequence_materialization_cost(request)[1:4],
                         (BLOCK_SIZE, False, True))

    def test_followers_join_one_restore_for_two_four_or_eight_requests(self):
        for count in (2, 4, 8):
            with self.subTest(count=count):
                target = policy_scheduler(blocks=count + 1)
                entry, = cpu_entries(target, (20, 21, 22, 23))
                requests = tuple(
                    sequence((20, 21, 22, 23, 24), seq_id=2_000 + index)
                    for index in range(count)
                )
                for request in requests:
                    target.add(request)

                output = target.schedule()
                action, = output.transfer_actions
                decisions = target.last_materialization_decisions
                self.assertEqual(len(decisions), count)
                self.assertEqual(decisions[0][1].kind, MaterializationKind.RESTORE)
                self.assertEqual(
                    decisions[0][1].recompute_us,
                    BLOCK_SIZE * count,
                )
                self.assertTrue(all(
                    decision.kind is MaterializationKind.JOIN_RESTORE
                    for _, decision in decisions[1:]
                ))
                self.assertEqual(tuple(entry.restore_waiters), tuple(
                    request.seq_id for request in requests
                ))
                self.assertTrue(all(request.block_table == [] for request in requests))

                self.assertEqual(
                    complete_restore(target, action),
                    tuple(request.seq_id for request in requests),
                )
                ready = target.schedule()
                self.assertEqual(ready.transfer_actions, ())
                self.assertEqual(target.last_materialization_decisions, ())
                target.commit_batch(ready.batches[0], runner_output(ready.batches[0]))
                self.assertTrue(target.is_finished())
                self.assertEqual(entry.restore_waiters, {})
                self.assertTrue(
                    assert_manager_invariants(target.block_manager, requests)
                )

    def test_unrelated_pending_restore_waits_then_both_requests_finish(self):
        target = policy_scheduler(blocks=4, slots=2)
        first_entry, = cpu_entries(target, (30, 31, 32, 33))
        second_entry, = cpu_entries(target, (40, 41, 42, 43))
        first = sequence((30, 31, 32, 33, 34), seq_id=3_001)
        second = sequence((40, 41, 42, 43, 44), seq_id=3_002)
        target.add(first)
        target.add(second)

        first_output = target.schedule()
        first_action, = first_output.transfer_actions
        decisions = dict(target.last_materialization_decisions)
        self.assertEqual(decisions[first.seq_id].kind, MaterializationKind.RESTORE)
        self.assertEqual(
            (
                decisions[second.seq_id].kind,
                decisions[second.seq_id].reason,
            ),
            (
                MaterializationKind.WAIT_CAPACITY,
                MaterializationReason.CAPACITY_PENDING,
            ),
        )
        self.assertNotIn(second.seq_id, second_entry.restore_waiters)
        self.assertNotIn(second.seq_id, target.block_manager._restore_recompute)

        complete_restore(target, first_action)
        second_output = target.schedule()
        second_action, = second_output.transfer_actions
        self.assertEqual(second_action.entry_id, second_entry.entry_id)
        complete_restore(target, second_action)

        ready = target.schedule()
        self.assertEqual(ready.transfer_actions, ())
        target.commit_batch(ready.batches[0], runner_output(ready.batches[0]))
        self.assertTrue(target.is_finished())
        self.assertEqual((first_entry.restore_waiters, second_entry.restore_waiters), ({}, {}))
        self.assertTrue(assert_manager_invariants(target.block_manager, (first, second)))

    def test_fresh_only_secondary_joins_only_a_compatible_active_restore(self):
        target = policy_scheduler(blocks=2, slots=2)
        target.observe_readonly_query(BLOCK_SIZE, 1_000_000)
        first_entry, = cpu_entries(target, (45, 46, 47, 48))
        second_entry, = cpu_entries(target, (55, 56, 57, 58))
        manager = target.block_manager
        leader = sequence((45, 46, 47, 48), seq_id=4_500)
        action, is_leader = manager.request_sequence_restore(leader)
        self.assertTrue(is_leader)
        manager.mark_transfer_submitted(action)

        fresh = sequence((45, 46, 47, 48), seq_id=4_501)
        resumed = sequence((55, 56, 57, 58, 59), seq_id=4_502)
        resumed.append_token(60)
        target.add(fresh)
        target.add(resumed)

        output = target.schedule()
        self.assertEqual((output.transfer_actions, output.batches), ((), ()))
        decision, = target.last_materialization_decisions
        self.assertEqual(decision[0], fresh.seq_id)
        self.assertEqual(decision[1].kind, MaterializationKind.JOIN_RESTORE)
        self.assertEqual(tuple(first_entry.restore_waiters), (leader.seq_id, fresh.seq_id))
        self.assertEqual(second_entry.restore_waiters, {})
        self.assertNotIn(resumed.seq_id, manager._restore_recompute)
        self.assertNotIn(resumed.seq_id, manager._restore_claim_entries)
        self.assertEqual(second_entry.active_transfer_id, None)

        self.assertEqual(
            manager.restore_waiters(action),
            (leader.seq_id, fresh.seq_id),
        )
        completed = manager.complete_transfer(
            KVTransferCompletion(action, False, "test_cleanup")
        )
        self.assertEqual(completed, ())
        self.assertEqual(manager._pending_transfers, {})
        self.assertEqual(manager.pinned_kv_pool.inflight_transfers, 0)

    def test_partial_restore_uses_cow_when_capacity_is_available(self):
        target = policy_scheduler(blocks=2)
        entry, = cpu_entries(target, (50, 51, 52))
        request = sequence((50, 51, 52, 53))
        target.add(request)

        action, = target.schedule().transfer_actions
        decision, = target.last_materialization_decisions
        self.assertEqual(decision[1].kind, MaterializationKind.RESTORE)
        self.assertEqual(
            (decision[1].restore_us, decision[1].recompute_us),
            (1, 3),
        )
        self.assertEqual(action.valid_tokens, 3)
        complete_restore(target, action)

        ready = target.schedule()
        cow, = ready.batches[0].cow_actions
        self.assertEqual((cow.valid_tokens, cow.source_block_id), (3, entry.gpu_lease[0]))
        self.assertNotEqual(cow.destination_block_id, cow.source_block_id)
        target.commit_batch(ready.batches[0], runner_output(ready.batches[0]))
        self.assertTrue(target.is_finished())
        self.assertTrue(assert_manager_invariants(target.block_manager, (request,)))

    def test_last_decisions_clear_at_every_schedule_entry(self):
        target = policy_scheduler(blocks=1)
        cpu_entries(target, (60, 61, 62, 63))
        request = sequence((60, 61, 62, 63), seq_id=6_001)
        target.add(request)
        output = target.schedule()
        action, = output.transfer_actions
        self.assertTrue(target.last_materialization_decisions)
        target.block_manager.abort_prepared_transfer(action)
        target.waiting.clear()

        with self.assertRaisesRegex(RuntimeError, "no request is available"):
            target.schedule()
        self.assertEqual(target.last_materialization_decisions, ())


if __name__ == "__main__":
    unittest.main()
