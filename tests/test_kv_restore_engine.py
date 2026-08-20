from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from nanovllm.engine.kv_transfer import KVTransferCompletion, KVTransferKind
from nanovllm.engine.model_runner import ModelRunner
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
    sequence,
)
from tests.prefix_cache_test_support import assert_manager_invariants


def restore_engine(tokens=(1, 2, 3, 4), *, blocks=1):
    host = pinned_pool()
    target = make_scheduler(blocks=blocks, pool=host)
    _, entries = publish_entry_chain(target, tokens)
    move_entries_to_cpu(target.block_manager, entries)
    request = sequence(tokens)
    target.add(request)
    runner = FakeTransferRunner(host)
    return make_engine(target, runner), runner, entries[-1], request


def assert_cpu_only(test, manager, runner, entry, request):
    test.assertIsNone(entry.gpu_lease)
    test.assertIsNotNone(entry.cpu_lease)
    test.assertIsNone(entry.active_transfer_id)
    test.assertEqual(entry.restore_waiters, {})
    test.assertEqual(manager.pinned_kv_pool.refs(entry.cpu_lease), (1, 0))
    test.assertEqual(request.block_table, [])
    assert_transfer_idle(test, manager, runner)
    test.assertTrue(assert_manager_invariants(manager, (request,)))


def assert_fake_completion(test, engine, request):
    outputs, tokens = engine._prefix_step()
    test.assertEqual(outputs, [(request.seq_id, [50_000])])
    test.assertEqual(tokens, 1)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA pinned memory is unavailable")
class KVRestoreEngineIntegrationTests(unittest.TestCase):
    def test_full_page_batch_copies_once_and_converges_after_mark_failure(self):
        for fail_second_mark in (False, True):
            with self.subTest(fail_second_mark=fail_second_mark):
                host = pinned_pool(slots=2, transfers=2)
                target = make_scheduler(blocks=3, pool=host)
                _, entries = publish_entry_chain(target, tuple(range(1, 9)))
                move_entries_to_cpu(target.block_manager, entries)
                request = sequence(tuple(range(1, 10)))
                target.add(request)
                runner = FakeTransferRunner(host)
                engine = make_engine(target, runner)
                manager = target.block_manager
                original_mark = manager.mark_transfer_submitted
                mark_count = 0

                def mark(action):
                    nonlocal mark_count
                    mark_count += 1
                    if fail_second_mark and mark_count == 2:
                        raise RuntimeError("injected second mark failure")
                    original_mark(action)

                context = (
                    patch.object(manager, "mark_transfer_submitted", side_effect=mark)
                    if fail_second_mark
                    else nullcontext()
                )
                if fail_second_mark:
                    with context, self.assertRaisesRegex(RuntimeError, "second mark"):
                        engine._prefix_step()
                    self.assertTrue(all(entry.gpu_lease is None for entry in entries))
                    self.assertEqual(manager._pending_transfers, {})
                    assert_fake_completion(self, engine, request)
                else:
                    with context:
                        assert_fake_completion(self, engine, request)

                execute_calls = [item for item in runner.log if item[0] == "execute"]
                self.assertEqual(len(execute_calls), 1)
                self.assertEqual(len(execute_calls[0][1]), 2)
                assert_transfer_idle(self, manager, runner)
                self.assertTrue(assert_manager_invariants(manager, (request,)))

    def test_full_page_batch_copy_failure_aborts_every_prepared_page(self):
        host = pinned_pool(slots=2, transfers=2)
        target = make_scheduler(blocks=3, pool=host)
        _, entries = publish_entry_chain(target, tuple(range(1, 9)))
        move_entries_to_cpu(target.block_manager, entries)
        request = sequence(tuple(range(1, 10)))
        target.add(request)
        runner = FakeTransferRunner(host)
        runner.enqueue_error = RuntimeError("injected batch copy failure")
        engine = make_engine(target, runner)

        with self.assertRaisesRegex(RuntimeError, "batch copy failure"):
            engine._prefix_step()

        self.assertTrue(all(entry.gpu_lease is None for entry in entries))
        self.assertTrue(all(entry.restore_waiters == {} for entry in entries))
        assert_transfer_idle(self, target.block_manager, runner)
        self.assertTrue(assert_manager_invariants(target.block_manager, (request,)))
        assert_fake_completion(self, engine, request)

    def test_batch_post_mutation_mark_failure_rolls_back_before_copy(self):
        host = pinned_pool(slots=2, transfers=2)
        target = make_scheduler(blocks=3, pool=host)
        _, entries = publish_entry_chain(target, tuple(range(1, 9)))
        move_entries_to_cpu(target.block_manager, entries)
        request = sequence(tuple(range(1, 10)))
        target.add(request)
        runner = FakeTransferRunner(host)
        engine = make_engine(target, runner)
        manager = target.block_manager
        original_mark = manager.mark_transfer_submitted
        mark_count = 0

        def mark_then_fail_second(action):
            nonlocal mark_count
            mark_count += 1
            original_mark(action)
            if mark_count == 2:
                raise RuntimeError("injected post-batch-mark failure")

        with (
            patch.object(
                manager,
                "mark_transfer_submitted",
                side_effect=mark_then_fail_second,
            ),
            self.assertRaisesRegex(RuntimeError, "post-batch-mark"),
        ):
            engine._prefix_step()

        self.assertTrue(all(entry.gpu_lease is None for entry in entries))
        self.assertTrue(all(entry.restore_waiters == {} for entry in entries))
        assert_transfer_idle(self, manager, runner)
        assert_fake_completion(self, engine, request)
        self.assertEqual(
            sum(item[0] == "execute" for item in runner.log),
            1,
        )

    def test_action_waits_for_completion_before_table_or_attention_visibility(self):
        engine, runner, entry, request = restore_engine()
        manager = engine.scheduler.block_manager
        observed = {}
        original_enqueue = runner.enqueue_kv_transfer

        def inspect_enqueue(action):
            self.assertEqual((request.block_table, entry.gpu_lease), ([], None))
            observed["action"] = action
            return original_enqueue(action)

        def inspect_attention(batch):
            runner.log.append(("run_batch", batch.batch_id))
            action = observed["action"]
            self.assertEqual(action.kind, KVTransferKind.H2D)
            self.assertEqual(entry.gpu_lease, action.gpu_lease)
            self.assertEqual(request.block_table, [action.gpu_lease[0]])
            observed["batch"] = batch
            return runner_output(batch)

        runner.enqueue_kv_transfer = inspect_enqueue
        runner.run_batch = inspect_attention
        assert_fake_completion(self, engine, request)

        self.assertIn("batch", observed)
        enqueue_index = next(i for i, item in enumerate(runner.log) if item[0] == "enqueue")
        wait_index = runner.log.index(("poll", True))
        run_index = next(i for i, item in enumerate(runner.log) if item[0] == "run_batch")
        self.assertLess(enqueue_index, wait_index)
        self.assertLess(wait_index, run_index)
        self.assertEqual(entry.restore_waiters, {})
        assert_transfer_idle(self, manager, runner)
        self.assertTrue(assert_manager_invariants(manager, (request,)))

    def test_reported_copy_failure_returns_cpu_only_and_retry_progresses(self):
        engine, runner, entry, request = restore_engine()
        manager = engine.scheduler.block_manager
        runner.outcomes.append(False)

        with self.assertRaisesRegex(RuntimeError, "H2D transfer failed"):
            engine._prefix_step()
        assert_cpu_only(self, manager, runner, entry, request)

        assert_fake_completion(self, engine, request)
        self.assertIsNotNone(entry.gpu_lease)
        assert_transfer_idle(self, manager, runner)

    def test_enqueue_and_pre_mutation_mark_failures_converge_and_retry(self):
        for fault_site in ("enqueue", "mark"):
            with self.subTest(fault_site=fault_site):
                engine, runner, entry, request = restore_engine()
                manager = engine.scheduler.block_manager
                if fault_site == "enqueue":
                    runner.enqueue_error = RuntimeError("injected enqueue failure")
                    fault = nullcontext()
                else:
                    fault = patch.object(
                        manager,
                        "mark_transfer_submitted",
                        side_effect=RuntimeError("injected mark failure"),
                    )

                with fault, self.assertRaisesRegex(RuntimeError, "injected"):
                    engine._prefix_step()

                assert_cpu_only(self, manager, runner, entry, request)
                assert_fake_completion(self, engine, request)
                assert_transfer_idle(self, manager, runner)

    def test_post_mutation_mark_failure_rolls_back_before_restore_copy(self):
        engine, runner, entry, request = restore_engine()
        manager = engine.scheduler.block_manager
        original_mark = manager.mark_transfer_submitted

        def mark_then_fail(action):
            original_mark(action)
            raise RuntimeError("injected post-mark failure")

        with (
            patch.object(
                manager,
                "mark_transfer_submitted",
                side_effect=mark_then_fail,
            ),
            self.assertRaisesRegex(RuntimeError, "post-mark failure"),
        ):
            engine._prefix_step()

        self.assertIsNone(entry.gpu_lease)
        self.assertNotIn(request.seq_id, entry.restore_waiters)
        self.assertEqual(request.block_table, [])
        self.assertEqual(
            sum(item[0] == "enqueue" for item in runner.log),
            0,
        )
        assert_transfer_idle(self, manager, runner)

        assert_fake_completion(self, engine, request)
        self.assertNotIn(request.seq_id, entry.restore_waiters)
        self.assertEqual(
            sum(item[0] == "enqueue" for item in runner.log),
            1,
        )

    def test_finalize_dispatch_failure_rolls_back_lost_completion(self):
        engine, runner, entry, request = restore_engine()
        manager = engine.scheduler.block_manager
        original_complete = manager.complete_transfer
        completions = []

        def fail_first_complete(completion):
            completions.append(completion)
            if len(completions) == 1:
                raise RuntimeError("injected finalize dispatch failure")
            return original_complete(completion)

        with (
            patch.object(
                manager,
                "complete_transfer",
                side_effect=fail_first_complete,
            ),
            self.assertRaisesRegex(RuntimeError, "finalize dispatch failure"),
        ):
            engine._prefix_step()

        self.assertEqual(len(completions), 2)
        self.assertTrue(completions[0].succeeded)
        self.assertFalse(completions[1].succeeded)
        assert_cpu_only(self, manager, runner, entry, request)
        assert_fake_completion(self, engine, request)

    def test_stale_entry_epoch_completion_converges_and_can_retry(self):
        engine, runner, entry, request = restore_engine()
        manager = engine.scheduler.block_manager
        original_mark = manager.mark_transfer_submitted

        def mark_then_advance_epoch(action):
            original_mark(action)
            entry.entry_epoch += 1

        with (
            patch.object(
                manager,
                "mark_transfer_submitted",
                side_effect=mark_then_advance_epoch,
            ),
            self.assertRaisesRegex(RuntimeError, "stale H2D completion"),
        ):
            engine._prefix_step()

        assert_cpu_only(self, manager, runner, entry, request)
        assert_fake_completion(self, engine, request)
        assert_transfer_idle(self, manager, runner)

    def test_real_cuda_partial_restore_preserves_tail_across_kv_and_layers(self):
        runner = ModelRunner.__new__(ModelRunner)
        runner.block_size = BLOCK_SIZE
        runner.kv_cache = torch.empty(
            2,
            3,
            2,
            BLOCK_SIZE,
            2,
            dtype=torch.bfloat16,
            device="cuda",
        )
        page = runner.kv_cache[:, :, 0]
        runner.config = SimpleNamespace(
            cpu_kv_cache_bytes=page.numel() * page.element_size(),
            cpu_kv_cache_max_inflight_transfers=1,
            cpu_kv_cache_max_inflight_bytes=None,
        )
        runner._initialize_kv_transfer_runtime()
        runner.world_size, runner.rank = 1, 0

        target = make_scheduler(blocks=2, pool=runner.pinned_kv_pool)
        _, entries = publish_entry_chain(target, (70, 71, 72))
        entry, = entries
        source_gpu = entry.gpu_lease[0]
        source = torch.arange(
            page.numel(), dtype=torch.float32, device="cuda"
        ).to(torch.bfloat16).reshape(page.shape)
        runner.kv_cache[:, :, source_gpu].copy_(source)

        manager = target.block_manager
        offload = manager.prepare_offload(entry.entry_id)
        runner.enqueue_kv_transfer(offload)
        manager.mark_transfer_submitted(offload)
        completion, = runner.drain_kv_transfers()
        self.assertTrue(manager.complete_transfer(completion))
        manager._detach_gpu_lease(entry.entry_id)

        sentinel = torch.tensor(-123, dtype=torch.bfloat16, device="cuda")
        runner.kv_cache.fill_(sentinel)
        request = sequence((70, 71, 72))
        target.add(request)
        captured = []
        original_enqueue = runner.enqueue_kv_transfer

        def capture_enqueue(action):
            captured.append(action)
            return original_enqueue(action)

        runner.enqueue_kv_transfer = capture_enqueue
        runner.run_batch = runner_output
        engine = make_engine(target, runner)
        assert_fake_completion(self, engine, request)

        action, = captured
        self.assertEqual((action.kind, action.valid_tokens), (KVTransferKind.H2D, 3))
        restored = runner.kv_cache[:, :, action.gpu_lease[0]]
        torch.testing.assert_close(restored[:, :, :3], source[:, :, :3])
        torch.testing.assert_close(
            restored[:, :, 3:],
            torch.full_like(restored[:, :, 3:], sentinel),
        )
        self.assertFalse(runner.has_pending_kv_transfers())
        self.assertTrue(assert_manager_invariants(manager, (request,)))


if __name__ == "__main__":
    unittest.main()
