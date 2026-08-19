from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from nanovllm.engine.kv_materialization import (
    MaterializationKind,
    MaterializationReason,
)
from nanovllm.engine.kv_transfer import (
    KVTransferAction,
    KVTransferCompletion,
    KVTransferKind,
)
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.engine.prefix_scheduler import PrefixScheduler
from tests.kv_offload_test_support import (
    BLOCK_SIZE,
    FakeTransferRunner,
    assert_transfer_idle,
    make_engine,
    make_scheduler,
    move_entries_to_cpu,
    pinned_pool,
    publish_entry_chain,
    runner_output,
    scheduler_config,
    sequence,
)
from tests.prefix_cache_test_support import assert_manager_invariants


def materialization_engine(count=1, *, with_tail=False):
    tokens = (1, 2, 3, 4, 5) if with_tail else (1, 2, 3, 4)
    blocks_per_request = 2 if with_tail else 1
    host = pinned_pool()
    target = PrefixScheduler(
        scheduler_config(
            blocks=count * blocks_per_request,
            tokens=count * len(tokens),
            sequences=count,
        ),
        pinned_kv_pool=host,
    )
    _, entries = publish_entry_chain(target, tokens[:BLOCK_SIZE])
    move_entries_to_cpu(target.block_manager, entries)
    requests = tuple(
        sequence(tokens, seq_id=7_000 + index) for index in range(count)
    )
    for request in requests:
        target.add(request)
    runner = FakeTransferRunner(host)
    return make_engine(target, runner), runner, entries[-1], requests


def full_readonly_target(tokens=(100, 101, 102, 103), *, seq_id=9_001):
    target = make_scheduler(blocks=2 if len(tokens) % BLOCK_SIZE else 1,
                            pool=pinned_pool())
    publish_entry_chain(target, tokens)
    request = sequence(tokens, seq_id=seq_id)
    target.add(request)
    return target, request


def make_failures_recoverable(runner):
    original_poll = runner.poll_kv_transfers

    def poll(wait=False):
        return tuple(
            KVTransferCompletion(
                completion.action,
                completion.succeeded,
                completion.error_class,
                recoverable=not completion.succeeded,
            )
            for completion in original_poll(wait)
        )

    runner.poll_kv_transfers = poll


@unittest.skipUnless(torch.cuda.is_available(), "CUDA pinned memory is unavailable")
class KVMaterializationEngineTests(unittest.TestCase):
    def test_recoverable_failure_recomputes_all_single_flight_waiters(self):
        for count in (2, 4, 8):
            with self.subTest(count=count):
                engine, runner, entry, requests = materialization_engine(count)
                manager = engine.scheduler.block_manager
                runner.outcomes.append(False)
                make_failures_recoverable(runner)

                outputs, tokens = engine._prefix_step()

                self.assertEqual(tokens, count * BLOCK_SIZE)
                self.assertEqual(
                    tuple(sequence_id for sequence_id, _ in outputs),
                    tuple(request.seq_id for request in requests),
                )
                self.assertEqual(
                    sum(item[0] == "enqueue" for item in runner.log),
                    1,
                )
                self.assertEqual(
                    sum(item[0] == "run_batch" for item in runner.log),
                    1,
                )
                decisions = engine.scheduler.last_materialization_decisions
                self.assertEqual(
                    tuple(sequence_id for sequence_id, _ in decisions),
                    tuple(request.seq_id for request in requests),
                )
                self.assertTrue(all(
                    (
                        decision.kind,
                        decision.reason,
                    ) == (
                        MaterializationKind.RECOMPUTE,
                        MaterializationReason.TRANSFER_FAILURE,
                    )
                    for _, decision in decisions
                ))
                self.assertEqual(entry.restore_waiters, {})
                self.assertEqual(manager._restore_claim_entries, {})
                self.assertEqual(manager._restore_recompute, set())
                assert_transfer_idle(self, manager, runner)
                self.assertTrue(assert_manager_invariants(manager, requests))

    def test_unrecoverable_failure_raises_but_leaves_a_retryable_cpu_prefix(self):
        engine, runner, entry, requests = materialization_engine(2)
        manager = engine.scheduler.block_manager
        normal_poll = runner.poll_kv_transfers
        runtime = ModelRunner.__new__(ModelRunner)
        runtime._kv_transfer_stream = Mock()

        def event_failure_poll(wait=False):
            runner.log.append(("poll", wait))
            if not runner.pending:
                return ()
            transfer_id = next(iter(runner.pending))
            action, _ = runner.pending.pop(transfer_id)
            event = Mock()
            event.synchronize.side_effect = RuntimeError("event failed")
            completion = runtime._poll_kv_transfer(
                SimpleNamespace(action=action, completion_event=event),
                wait=True,
            )
            self.assertFalse(completion.recoverable)
            return (completion,)

        runner.poll_kv_transfers = event_failure_poll

        with self.assertRaisesRegex(RuntimeError, "H2D transfer failed"):
            engine._prefix_step()

        self.assertIsNone(entry.gpu_lease)
        self.assertIsNone(entry.active_transfer_id)
        self.assertEqual(entry.restore_waiters, {})
        self.assertEqual(manager._restore_recompute, set())
        self.assertEqual(manager._restore_claim_entries, {})
        self.assertEqual(manager.pinned_kv_pool.refs(entry.cpu_lease), (1, 0))
        self.assertTrue(all(block.ref_count == 0 for block in manager.blocks))
        assert_transfer_idle(self, manager, runner)

        runner.poll_kv_transfers = normal_poll
        outputs, _ = engine._prefix_step()
        self.assertEqual(len(outputs), len(requests))
        self.assertEqual(
            sum(item[0] == "enqueue" for item in runner.log),
            2,
        )
        self.assertTrue(assert_manager_invariants(manager, requests))

    def test_engine_observes_successful_h2d_and_written_prefill(self):
        engine, runner, _, requests = materialization_engine(1, with_tail=True)
        target = engine.scheduler
        manager = target.block_manager
        h2d = target.observe_h2d
        prefill = target.observe_prefill

        with (
            patch.object(target, "observe_h2d", wraps=h2d) as observe_h2d,
            patch.object(
                target,
                "observe_prefill",
                wraps=prefill,
            ) as observe_prefill,
            patch(
                "nanovllm.engine.llm_engine.perf_counter_ns",
                side_effect=(
                    1_000_000,
                    1_123_001,
                    2_000_000,
                    2_045_001,
                ),
            ),
        ):
            outputs, tokens = engine._prefix_step()

        self.assertEqual((len(outputs), tokens), (1, 1))
        observe_h2d.assert_called_once_with(manager.pinned_kv_pool.page_bytes, 124)
        observe_prefill.assert_called_once_with(1, 46)
        self.assertTrue(assert_manager_invariants(manager, requests))

    def test_no_tier_never_reads_the_materialization_clock(self):
        target = make_scheduler(blocks=1)
        request = sequence((80, 81, 82, 83), seq_id=8_000)
        target.add(request)
        runner = FakeTransferRunner(None)
        engine = make_engine(target, runner)

        with (
            patch("nanovllm.engine.llm_engine.perf_counter_ns",
                  side_effect=AssertionError("disabled tier read the clock")) as clock,
            patch.object(target, "observe_readonly_query") as observe_readonly,
        ):
            outputs, tokens = engine._prefix_step()

        self.assertEqual((outputs, tokens), ([(request.seq_id, [50_000])], BLOCK_SIZE))
        clock.assert_not_called()
        observe_readonly.assert_not_called()

    def test_full_readonly_query_observes_exact_duration_after_commit(self):
        for tokens, has_cow in (((100, 101, 102, 103), False),
                                ((104, 105, 106), True)):
            with self.subTest(has_cow=has_cow):
                target, request = full_readonly_target(tokens)
                runner = FakeTransferRunner(target.block_manager.pinned_kv_pool)
                engine = make_engine(target, runner)
                events = []
                times = iter((1_000_000, 1_045_001))
                commit, observe = target.commit_batch, target.observe_readonly_query

                def clock():
                    value = next(times)
                    events.append(("clock", value))
                    return value

                def run(batch):
                    events.append(("run", bool(batch.cow_actions)))
                    return runner_output(batch)

                runner.run_batch = run
                with (
                    patch("nanovllm.engine.llm_engine.perf_counter_ns", side_effect=clock),
                    patch.object(target, "commit_batch", side_effect=lambda *args: (
                        events.append("commit"), commit(*args))[1]),
                    patch.object(target, "observe_readonly_query", side_effect=lambda *args: (
                        events.append(("observe", *args)), observe(*args))[1]),
                ):
                    outputs, query_tokens = engine._prefix_step()

                self.assertEqual((outputs, query_tokens),
                                 ([(request.seq_id, [50_000])], 1))
                self.assertEqual(events, [
                    ("clock", 1_000_000), ("run", has_cow),
                    ("clock", 1_045_001), "commit", ("observe", len(tokens), 46),
                ])
                observation = target.block_manager.tier_snapshot()["observations"]
                self.assertEqual(observation["readonly_query"], {
                    "samples": 1, "context_tokens": len(tokens),
                    "duration_us": 46, "estimate_us": 12,
                })

    def test_ineligible_readonly_batches_never_publish_readonly_observation(self):
        host = pinned_pool()
        chunked = PrefixScheduler(
            scheduler_config(blocks=1, tokens=2),
            pinned_kv_pool=host,
        )
        chunked_request = sequence((90, 91, 92, 93), seq_id=9_000)
        chunked.add(chunked_request)

        mixed = make_scheduler(blocks=2, pool=pinned_pool())
        for index, tokens in enumerate(((110, 111, 112, 113), (120, 121, 122, 123))):
            publish_entry_chain(mixed, tokens)
            mixed.add(sequence(tokens, seq_id=9_100 + index))

        tail = make_scheduler(blocks=2, pool=pinned_pool())
        publish_entry_chain(tail, (130, 131, 132))
        tail_request = sequence((130, 131, 132, 133), seq_id=9_200)
        tail.add(tail_request)

        cases = (
            ("chunk", chunked, (1, False, False, True), 0),
            ("mixed", mixed, (2, True, False, False), 0),
            ("tail", tail, (1, True, True, True), 2),
        )
        for name, target, expected_batch, clock_reads in cases:
            with self.subTest(name=name):
                runner = FakeTransferRunner(target.block_manager.pinned_kv_pool)
                observed = []

                def inspect_batch(batch):
                    observed.append((
                        len(batch.sequences),
                        bool(batch.sample_targets),
                        bool(batch.cow_actions),
                        any(plan.write_kv for plan in batch.sequences),
                    ))
                    return runner_output(batch)

                runner.run_batch = inspect_batch
                engine = make_engine(target, runner)
                with (
                    patch.object(
                        target,
                        "observe_readonly_query",
                        side_effect=AssertionError("unexpected observation"),
                    ) as observe_readonly,
                    patch(
                        "nanovllm.engine.llm_engine.perf_counter_ns",
                        side_effect=(
                            (1_000_000, 1_010_001) if clock_reads else
                            AssertionError("unexpected clock read")
                        ),
                    ) as clock,
                ):
                    engine._prefix_step()

                self.assertEqual(observed, [expected_batch])
                observe_readonly.assert_not_called()
                self.assertEqual(clock.call_count, clock_reads)

    def test_readonly_run_and_commit_faults_publish_no_observation(self):
        for stage in ("run", "commit"):
            with self.subTest(stage=stage):
                target, _ = full_readonly_target(seq_id=9_300)
                runner = FakeTransferRunner(target.block_manager.pinned_kv_pool)
                engine = make_engine(target, runner)
                owner = runner if stage == "run" else target
                method = "run_batch" if stage == "run" else "commit_batch"
                before = target.block_manager.tier_snapshot()["observations"]["readonly_query"]
                with (
                    patch.object(owner, method, side_effect=RuntimeError(f"{stage} fault")),
                    patch.object(target, "observe_readonly_query") as observe,
                    patch("nanovllm.engine.llm_engine.perf_counter_ns",
                          side_effect=(1_000_000, 1_010_001)) as clock,
                    self.assertRaisesRegex(RuntimeError, f"{stage} fault"),
                ):
                    engine._prefix_step()
                observe.assert_not_called()
                self.assertEqual(clock.call_count, 1 if stage == "run" else 2)
                self.assertEqual(
                    target.block_manager.tier_snapshot()["observations"]["readonly_query"], before
                )


class KVMaterializationRuntimeTests(unittest.TestCase):
    def test_unknown_event_failure_remains_unrecoverable_after_quiescence(self):
        runner = ModelRunner.__new__(ModelRunner)
        runner._kv_transfer_stream = Mock()
        action = KVTransferAction(
            transfer_id=1,
            kind=KVTransferKind.H2D,
            entry_id=2,
            entry_epoch=3,
            gpu_lease=(0, 1),
            cpu_lease=(0, 1),
            valid_tokens=4,
        )
        completion_event = Mock()
        completion_event.synchronize.side_effect = RuntimeError("event failed")
        transfer = SimpleNamespace(
            action=action,
            completion_event=completion_event,
        )

        completion = runner._poll_kv_transfer(transfer, wait=True)

        self.assertEqual(completion.action, action)
        self.assertFalse(completion.succeeded)
        self.assertFalse(completion.recoverable)
        self.assertEqual(completion.error_class, "RuntimeError")
        runner._kv_transfer_stream.synchronize.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
