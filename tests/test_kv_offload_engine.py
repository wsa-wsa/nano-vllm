from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from nanovllm.engine.kv_transfer import KVTransferKind
from nanovllm.engine.llm_engine import LLMEngine
from nanovllm.engine.model_runner import ModelRunner
from tests.kv_offload_test_support import (
    BLOCK_SIZE,
    PAGE_SHAPE,
    FakeTransferRunner,
    assert_step_progress,
    assert_transfer_idle,
    make_engine,
    make_scheduler,
    pinned_pool,
    pressure_engine,
    publish_cache_only,
    runner_output,
    sequence,
)
from tests.prefix_cache_test_support import assert_manager_invariants


@unittest.skipUnless(torch.cuda.is_available(), "CUDA pinned memory is unavailable")
class KVOffloadEngineIntegrationTests(unittest.TestCase):
    def test_constructor_shares_runner_pool_with_manager(self):
        host = pinned_pool()
        runner = FakeTransferRunner(host)
        hf_config = SimpleNamespace(max_position_embeddings=4096)
        tokenizer = SimpleNamespace(eos_token_id=-1)

        def build_runner(config, *_args):
            config.num_kvcache_blocks = 1
            return runner

        with (
            patch(
                "nanovllm.config.AutoConfig.from_pretrained",
                return_value=hf_config,
            ),
            patch(
                "nanovllm.engine.llm_engine.ModelRunner",
                side_effect=build_runner,
            ),
            patch(
                "nanovllm.engine.llm_engine.AutoTokenizer.from_pretrained",
                return_value=tokenizer,
            ),
            patch("nanovllm.engine.llm_engine.atexit.register"),
        ):
            engine = LLMEngine(
                ".",
                enable_prefix_cache=True,
                cpu_kv_cache_bytes=host.capacity_bytes,
            )

        self.assertIs(engine.model_runner.pinned_kv_pool, host)
        self.assertIs(engine.scheduler.block_manager.pinned_kv_pool, host)

    def test_action_only_order_waits_without_spinning_and_failure_retries(self):
        engine, runner, entry, request = pressure_engine()
        manager = engine.scheduler.block_manager
        gpu_lease = entry.gpu_lease
        runner.outcomes.append(False)
        original_mark = manager.mark_transfer_submitted

        def logged_mark(action):
            runner.log.append(("mark", action.transfer_id))
            return original_mark(action)

        with (
            patch.object(
                manager,
                "mark_transfer_submitted",
                side_effect=logged_mark,
            ),
            self.assertRaisesRegex(RuntimeError, "D2H transfer failed"),
        ):
            engine._prefix_step()

        enqueue = next(i for i, item in enumerate(runner.log) if item[0] == "enqueue")
        mark = next(i for i, item in enumerate(runner.log) if item[0] == "mark")
        wait = runner.log.index(("poll", True))
        self.assertLess(mark, enqueue)
        self.assertLess(enqueue, wait)
        self.assertEqual(entry.gpu_lease, gpu_lease)
        self.assertIsNone(entry.cpu_lease)
        self.assertEqual(request.block_table, [])
        self.assertEqual(manager.pinned_kv_pool.num_free_slots, 1)
        assert_transfer_idle(self, manager, runner)

        assert_step_progress(self, engine, request)
        self.assertIsNone(entry.gpu_lease)
        self.assertIsNotNone(entry.cpu_lease)
        assert_transfer_idle(self, manager, runner)
        self.assertTrue(assert_manager_invariants(manager, (request,)))

    def test_enqueue_and_mark_failures_abort_prepared_resources(self):
        for fault_site in ("enqueue", "mark"):
            with self.subTest(fault_site=fault_site):
                engine, runner, entry, request = pressure_engine()
                manager = engine.scheduler.block_manager
                gpu_lease = entry.gpu_lease
                if fault_site == "enqueue":
                    runner.enqueue_error = RuntimeError("injected enqueue failure")
                    fault = patch.object(
                        manager,
                        "mark_transfer_submitted",
                        wraps=manager.mark_transfer_submitted,
                    )
                else:
                    fault = patch.object(
                        manager,
                        "mark_transfer_submitted",
                        side_effect=RuntimeError("injected mark failure"),
                    )
                original_abort = manager.abort_prepared_transfer

                def logged_abort(action):
                    runner.log.append(("abort", action.transfer_id))
                    return original_abort(action)

                with (
                    fault,
                    patch.object(
                        manager,
                        "abort_prepared_transfer",
                        side_effect=logged_abort,
                    ),
                    self.assertRaisesRegex(RuntimeError, "injected"),
                ):
                    engine._prefix_step()

                self.assertEqual((entry.gpu_lease, entry.cpu_lease), (gpu_lease, None))
                self.assertIsNone(entry.active_transfer_id)
                self.assertEqual(request.block_table, [])
                self.assertEqual(engine.scheduler._inflight, {})
                self.assertEqual(manager.pinned_kv_pool.num_free_slots, 1)
                assert_transfer_idle(self, manager, runner)
                if fault_site == "mark":
                    abort = next(
                        i for i, item in enumerate(runner.log)
                        if item[0] == "abort"
                    )
                    self.assertEqual(abort, len(runner.log) - 1)
                    self.assertFalse(
                        any(item[0] == "enqueue" for item in runner.log)
                    )
                self.assertTrue(assert_manager_invariants(manager, (request,)))

    def test_post_mutation_mark_failure_rolls_back_before_copy(self):
        engine, runner, entry, request = pressure_engine()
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
            patch.object(
                manager,
                "abort_prepared_transfer",
                wraps=manager.abort_prepared_transfer,
            ) as abort,
            self.assertRaisesRegex(RuntimeError, "post-mark failure"),
        ):
            engine._prefix_step()

        abort.assert_not_called()
        self.assertIsNone(entry.active_transfer_id)
        self.assertIsNotNone(entry.gpu_lease)
        self.assertIsNone(entry.cpu_lease)
        self.assertEqual(request.block_table, [])
        assert_transfer_idle(self, manager, runner)
        assert_step_progress(self, engine, request)
        assert_transfer_idle(self, manager, runner)

    def test_complete_dispatch_failure_uses_quiescent_failure_cleanup(self):
        engine, runner, entry, request = pressure_engine()
        manager = engine.scheduler.block_manager
        gpu_lease = entry.gpu_lease
        original_complete = manager.complete_transfer
        completions = []

        def fail_first_complete(completion):
            completions.append(completion)
            if len(completions) == 1:
                raise RuntimeError("injected complete dispatch failure")
            return original_complete(completion)

        with (
            patch.object(
                manager,
                "complete_transfer",
                side_effect=fail_first_complete,
            ),
            self.assertRaisesRegex(RuntimeError, "complete dispatch failure"),
        ):
            engine._prefix_step()

        self.assertEqual(len(completions), 2)
        self.assertTrue(completions[0].succeeded)
        self.assertFalse(completions[1].succeeded)
        self.assertEqual(completions[1].action, completions[0].action)
        self.assertEqual((entry.gpu_lease, entry.cpu_lease), (gpu_lease, None))
        self.assertIsNone(entry.active_transfer_id)
        self.assertEqual(manager.pinned_kv_pool.num_free_slots, 1)
        assert_transfer_idle(self, manager, runner)
        assert_step_progress(self, engine, request)
        assert_transfer_idle(self, manager, runner)

    def test_forward_failure_does_not_abort_submitted_transfer(self):
        host = pinned_pool()
        target = make_scheduler(blocks=2, pool=host)
        _, entry = publish_cache_only(target)
        request = sequence((9, 10, 11, 12))
        target.add(request)
        scheduled = target.schedule()
        manager = target.block_manager
        action = manager.prepare_pressure_offload()
        runner = FakeTransferRunner(host)
        runner.enqueue_kv_transfer(action)
        manager.mark_transfer_submitted(action)
        runner.log.clear()
        runner.run_error = RuntimeError("injected forward failure")
        engine = make_engine(target, runner)

        with (
            patch.object(target, "schedule", return_value=scheduled),
            self.assertRaisesRegex(RuntimeError, "forward failure"),
        ):
            engine._prefix_step()

        self.assertIn(action.transfer_id, runner.pending)
        self.assertIn(action.transfer_id, manager._pending_transfers)
        self.assertEqual(entry.active_transfer_id, action.transfer_id)
        self.assertEqual(manager.blocks[action.gpu_lease[0]].transfer_pin_count, 1)
        self.assertEqual(request.block_table, [])
        self.assertEqual(target._inflight, {})

        runner.ready.add(action.transfer_id)
        assert_step_progress(self, engine, request)
        assert_transfer_idle(self, manager, runner)

    def test_is_finished_and_exit_drain_submitted_transfers(self):
        host = pinned_pool()
        target = make_scheduler(pool=host)
        _, entry = publish_cache_only(target)
        manager = target.block_manager
        action = manager.prepare_pressure_offload()
        runner = FakeTransferRunner(host)
        runner.enqueue_kv_transfer(action)
        manager.mark_transfer_submitted(action)
        engine = make_engine(target, runner)

        self.assertFalse(target.is_finished())
        self.assertFalse(engine.is_finished())
        engine.exit()

        assert_transfer_idle(self, manager, runner)
        self.assertTrue(target.is_finished())
        self.assertIsNone(entry.gpu_lease)
        self.assertIsNotNone(entry.cpu_lease)
        self.assertIn(("drain",), runner.log)
        self.assertIn(("exit",), runner.log)

    def test_real_cuda_pressure_copy_round_trip(self):
        runner = ModelRunner.__new__(ModelRunner)
        runner.block_size = BLOCK_SIZE
        runner.kv_cache = torch.empty(
            2, 2, 1, BLOCK_SIZE, dtype=torch.float16, device="cuda"
        )
        page_bytes = runner.kv_cache[:, :, 0].numel() * runner.kv_cache.element_size()
        runner.config = SimpleNamespace(
            cpu_kv_cache_bytes=page_bytes,
            cpu_kv_cache_max_inflight_transfers=1,
            cpu_kv_cache_max_inflight_bytes=None,
        )
        runner._initialize_kv_transfer_runtime()
        runner.world_size, runner.rank = 1, 0
        host = runner.pinned_kv_pool
        target = make_scheduler(pool=host)
        _, entry = publish_cache_only(target)
        source = torch.arange(
            torch.Size(PAGE_SHAPE).numel(),
            dtype=torch.float16,
            device="cuda",
        ).reshape(PAGE_SHAPE)
        runner.kv_cache[:, :, 0].copy_(source)
        request = sequence((90, 91, 92, 93))
        target.add(request)
        captured = []
        original_enqueue = runner.enqueue_kv_transfer

        def capture_enqueue(action):
            captured.append(action)
            return original_enqueue(action)

        runner.enqueue_kv_transfer = capture_enqueue
        runner.run_batch = runner_output
        engine = make_engine(target, runner)
        assert_step_progress(self, engine, request)

        action, = captured
        self.assertEqual(action.kind, KVTransferKind.D2H)
        self.assertIsNone(entry.gpu_lease)
        self.assertEqual(entry.cpu_lease, action.cpu_lease)
        torch.testing.assert_close(host.page(entry.cpu_lease), source.cpu())
        self.assertFalse(runner.has_pending_kv_transfers())
        self.assertTrue(assert_manager_invariants(target.block_manager, (request,)))


if __name__ == "__main__":
    unittest.main()
