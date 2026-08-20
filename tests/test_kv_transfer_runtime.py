from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from nanovllm.config import Config
from nanovllm.engine.kv_transfer import KVTransferAction, KVTransferKind
from nanovllm.engine.model_runner import (
    KVTransferQuiescenceError,
    ModelRunner,
)


LAYERS = 3
BLOCKS = 4
BLOCK_SIZE = 8
KV_HEADS = 2
HEAD_DIM = 4
PAGE_SHAPE = (2, LAYERS, BLOCK_SIZE, KV_HEADS, HEAD_DIM)


def runtime_config(capacity_bytes, *, transfers=4, transfer_bytes=None):
    return SimpleNamespace(
        cpu_kv_cache_bytes=capacity_bytes,
        cpu_kv_cache_max_inflight_transfers=transfers,
        cpu_kv_cache_max_inflight_bytes=transfer_bytes,
    )


def page_bytes(dtype=torch.bfloat16):
    return torch.empty((), dtype=dtype).element_size() * torch.Size(
        PAGE_SHAPE
    ).numel()


def transfer_action(
    transfer_id,
    kind,
    cpu_lease,
    *,
    block_id=0,
    valid_tokens=BLOCK_SIZE,
):
    return KVTransferAction(
        transfer_id=transfer_id,
        kind=kind,
        entry_id=100 + transfer_id,
        entry_epoch=3,
        gpu_lease=(block_id, 7),
        cpu_lease=cpu_lease,
        valid_tokens=valid_tokens,
    )


class KVTransferRuntimeDisabledTests(unittest.TestCase):
    def test_config_defaults_off_and_rejects_invalid_tier_limits(self):
        hf_config = SimpleNamespace(max_position_embeddings=4096)
        with patch(
            "nanovllm.config.AutoConfig.from_pretrained",
            return_value=hf_config,
        ):
            config = Config(".")
            self.assertEqual(config.cpu_kv_cache_bytes, 0)
            self.assertEqual(config.cpu_kv_cache_max_inflight_transfers, 2)
            self.assertIsNone(config.cpu_kv_cache_max_inflight_bytes)
            self.assertEqual(config.prefix_coalescing_min_saved_tokens, 1280)
            self.assertEqual(config.prefix_coalescing_max_output_tokens, 64)
            self.assertEqual(config.cpu_kv_cache_max_restore_output_tokens, 64)

            invalid = (
                (
                    dict(cpu_kv_cache_bytes=-1),
                    ValueError,
                    "non-negative",
                ),
                (
                    dict(cpu_kv_cache_max_inflight_transfers=0),
                    ValueError,
                    "positive",
                ),
                (
                    dict(cpu_kv_cache_max_inflight_bytes=0),
                    ValueError,
                    "positive",
                ),
                (
                    dict(prefix_coalescing_max_output_tokens=-1),
                    ValueError,
                    "non-negative",
                ),
                (
                    dict(cpu_kv_cache_max_restore_output_tokens=-1),
                    ValueError,
                    "non-negative",
                ),
                (
                    dict(cpu_kv_cache_bytes=1),
                    ValueError,
                    "requires enable_prefix_cache",
                ),
                (
                    dict(
                        cpu_kv_cache_bytes=1,
                        enable_prefix_cache=True,
                        tensor_parallel_size=2,
                    ),
                    NotImplementedError,
                    "tensor_parallel_size=1",
                ),
            )
            for kwargs, error, message in invalid:
                with (
                    self.subTest(kwargs=kwargs),
                    self.assertRaisesRegex(error, message),
                ):
                    Config(".", **kwargs)

    def test_default_zero_capacity_builds_no_pool_stream_or_cuda_resource(self):
        runner = ModelRunner.__new__(ModelRunner)
        runner.config = runtime_config(0)
        runner.kv_cache = torch.empty(
            2, LAYERS, BLOCKS, BLOCK_SIZE, KV_HEADS, HEAD_DIM,
            dtype=torch.bfloat16,
        )

        with (
            patch(
                "nanovllm.engine.model_runner.PinnedKVPool.from_byte_capacity"
            ) as allocate_pool,
            patch("nanovllm.engine.model_runner.torch.cuda.Stream") as stream,
        ):
            runner._initialize_kv_transfer_runtime()

        allocate_pool.assert_not_called()
        stream.assert_not_called()
        self.assertIsNone(runner.pinned_kv_pool)
        self.assertIsNone(runner._kv_transfer_stream)
        self.assertEqual(runner._pending_kv_transfers, {})
        self.assertFalse(
            runner.enqueue_kv_transfer(
                transfer_action(1, KVTransferKind.D2H, (0, 1))
            )
        )
        self.assertEqual(runner.poll_kv_transfers(), ())
        self.assertEqual(runner.drain_kv_transfers(), ())


@unittest.skipUnless(torch.cuda.is_available(), "CUDA transport is unavailable")
class KVTransferRuntimeCudaTests(unittest.TestCase):
    def make_runner(
        self,
        *,
        slots=2,
        capacity_bytes=None,
        transfers=4,
        transfer_bytes=None,
    ):
        runner = ModelRunner.__new__(ModelRunner)
        runner.block_size = BLOCK_SIZE
        runner.kv_cache = torch.empty(
            2,
            LAYERS,
            BLOCKS,
            BLOCK_SIZE,
            KV_HEADS,
            HEAD_DIM,
            dtype=torch.bfloat16,
            device="cuda",
        )
        if capacity_bytes is None:
            capacity_bytes = slots * page_bytes()
        runner.config = runtime_config(
            capacity_bytes,
            transfers=transfers,
            transfer_bytes=transfer_bytes,
        )
        runner._initialize_kv_transfer_runtime()
        return runner

    @staticmethod
    def distinctive_page(device):
        values = torch.arange(
            torch.Size(PAGE_SHAPE).numel(),
            dtype=torch.int32,
            device=device,
        ).reshape(PAGE_SHAPE)
        return ((values % 997) + 17).to(torch.bfloat16)

    def test_byte_capacity_floors_to_whole_pages_and_rejects_subpage(self):
        size = page_bytes()
        runner = self.make_runner(capacity_bytes=3 * size - 1)
        self.assertEqual(runner.pinned_kv_pool.num_slots, 2)
        self.assertEqual(runner.pinned_kv_pool.capacity_bytes, 2 * size)
        self.assertIsNotNone(runner._kv_transfer_stream)

        with self.assertRaisesRegex(ValueError, "fit one complete page"):
            self.make_runner(capacity_bytes=size - 1)
        with self.assertRaisesRegex(ValueError, "fit one KV page"):
            self.make_runner(
                capacity_bytes=size,
                transfer_bytes=size - 1,
            )

    def test_real_bfloat16_d2h_copies_all_kv_layers_and_preserves_tail(self):
        host_sentinel = torch.tensor(-321, dtype=torch.bfloat16)
        for valid_tokens in (1, BLOCK_SIZE - 1, BLOCK_SIZE):
            with self.subTest(valid_tokens=valid_tokens):
                runner = self.make_runner(slots=1)
                pool = runner.pinned_kv_pool
                lease = pool.try_reserve()
                source = self.distinctive_page("cuda")
                runner.kv_cache[:, :, 1].copy_(source)
                pool.page(lease).fill_(host_sentinel)
                action = transfer_action(
                    valid_tokens,
                    KVTransferKind.D2H,
                    lease,
                    block_id=1,
                    valid_tokens=valid_tokens,
                )

                self.assertTrue(runner.enqueue_kv_transfer(action))
                completions = runner.drain_kv_transfers()

                self.assertEqual(len(completions), 1)
                self.assertEqual(completions[0].action, action)
                self.assertTrue(completions[0].succeeded)
                host_page = pool.page(lease)
                torch.testing.assert_close(
                    host_page[:, :, :valid_tokens],
                    source[:, :, :valid_tokens].cpu(),
                )
                if valid_tokens < BLOCK_SIZE:
                    self.assertTrue(
                        torch.all(
                            host_page[:, :, valid_tokens:] == host_sentinel
                        )
                    )
                torch.testing.assert_close(runner.kv_cache[:, :, 1], source)
                pool.rollback_reservation(lease)

    def test_real_bfloat16_h2d_copies_all_kv_layers_and_preserves_tail(self):
        gpu_sentinel = torch.tensor(-777, dtype=torch.bfloat16, device="cuda")
        for valid_tokens in (1, BLOCK_SIZE - 1, BLOCK_SIZE):
            with self.subTest(valid_tokens=valid_tokens):
                runner = self.make_runner(slots=1)
                pool = runner.pinned_kv_pool
                lease = pool.try_reserve()
                source = self.distinctive_page("cpu")
                pool.page(lease).copy_(source)
                pool.commit_reservation(lease)
                self.assertTrue(pool.try_pin_for_transfer(lease))
                runner.kv_cache[:, :, 2].fill_(gpu_sentinel)
                action = transfer_action(
                    20 + valid_tokens,
                    KVTransferKind.H2D,
                    lease,
                    block_id=2,
                    valid_tokens=valid_tokens,
                )

                self.assertTrue(runner.enqueue_kv_transfer(action))
                completions = runner.drain_kv_transfers()

                self.assertEqual(len(completions), 1)
                self.assertEqual(completions[0].action, action)
                self.assertTrue(completions[0].succeeded)
                torch.testing.assert_close(
                    runner.kv_cache[:, :, 2, :valid_tokens],
                    source[:, :, :valid_tokens].cuda(),
                )
                if valid_tokens < BLOCK_SIZE:
                    self.assertTrue(
                        torch.all(
                            runner.kv_cache[:, :, 2, valid_tokens:]
                            == gpu_sentinel
                        )
                    )
                torch.testing.assert_close(pool.page(lease), source)
                pool.unpin_after_transfer(lease)
                pool.release_residency(lease)

    def test_batched_h2d_copies_two_pages_with_one_quiescent_result(self):
        runner = self.make_runner(slots=2, transfers=2)
        pool = runner.pinned_kv_pool
        leases = (pool.try_reserve(), pool.try_reserve())
        sources = tuple(self.distinctive_page("cpu") + index for index in range(2))
        actions = []
        for index, (lease, source) in enumerate(zip(leases, sources)):
            pool.page(lease).copy_(source)
            pool.commit_reservation(lease)
            self.assertTrue(pool.try_pin_for_transfer(lease))
            runner.kv_cache[:, :, index].fill_(-700 - index)
            actions.append(transfer_action(
                200 + index,
                KVTransferKind.H2D,
                lease,
                block_id=index,
            ))

        completions = runner.execute_kv_transfers(tuple(actions))
        self.assertEqual(
            tuple(item.action for item in completions),
            tuple(actions),
        )
        self.assertTrue(all(item.succeeded for item in completions))
        self.assertEqual(runner._pending_kv_transfers, {})
        for index, (lease, source) in enumerate(zip(leases, sources)):
            torch.testing.assert_close(runner.kv_cache[:, :, index], source.cuda())
            pool.unpin_after_transfer(lease)
            pool.release_residency(lease)

    @unittest.skipUnless(
        hasattr(torch.cuda, "_sleep"),
        "CUDA sleep is needed for deterministic event visibility",
    )
    def test_dedicated_stream_exposes_not_ready_event_before_waiting_poll(self):
        runner = self.make_runner(slots=1)
        pool = runner.pinned_kv_pool
        self.assertNotEqual(
            runner._kv_transfer_stream.cuda_stream,
            torch.cuda.default_stream().cuda_stream,
        )
        lease = pool.try_reserve()
        action = transfer_action(31, KVTransferKind.D2H, lease)
        source = self.distinctive_page("cuda")
        runner.kv_cache[:, :, 0].fill_(-91)
        pool.page(lease).fill_(-17)
        torch.cuda.synchronize()

        producer = torch.cuda.Stream()
        with torch.cuda.stream(producer):
            torch.cuda._sleep(100_000_000)
            runner.kv_cache[:, :, 0].copy_(source)
            self.assertTrue(runner.enqueue_kv_transfer(action))
        pending = runner._pending_kv_transfers[action.transfer_id]
        self.assertFalse(pending.completion_event.query())
        self.assertEqual(runner.poll_kv_transfers(), ())

        self.assertEqual(runner.poll_kv_transfers(wait=True)[0].action, action)
        self.assertEqual(runner._pending_kv_transfers, {})
        torch.testing.assert_close(pool.page(lease), source.cpu())
        pool.rollback_reservation(lease)

    def test_poll_and_drain_reap_multiple_actions_once_in_submission_order(self):
        runner = self.make_runner(slots=2, transfers=2)
        pool = runner.pinned_kv_pool
        leases = (pool.try_reserve(), pool.try_reserve())
        actions = tuple(
            transfer_action(
                40 + index,
                KVTransferKind.D2H,
                lease,
                block_id=index,
            )
            for index, lease in enumerate(leases)
        )
        for action in actions:
            self.assertTrue(runner.enqueue_kv_transfer(action))

        completions = (
            *runner.poll_kv_transfers(wait=True),
            *runner.drain_kv_transfers(),
        )
        self.assertEqual(
            tuple(item.action.transfer_id for item in completions),
            tuple(action.transfer_id for action in actions),
        )
        self.assertTrue(all(item.succeeded for item in completions))
        self.assertEqual(runner.poll_kv_transfers(), ())
        for lease in leases:
            pool.rollback_reservation(lease)

    def test_enqueue_copy_and_post_copy_event_faults_are_quiescent(self):
        for fault_site in ("copy", "completion_event"):
            with self.subTest(fault_site=fault_site):
                runner = self.make_runner(slots=1)
                pool = runner.pinned_kv_pool
                lease = pool.try_reserve()
                action = transfer_action(51, KVTransferKind.D2H, lease)
                source = self.distinctive_page("cuda")
                runner.kv_cache[:, :, 0].copy_(source)
                marker = torch.cuda.Event()
                original_copy = runner._copy_kv_page

                if fault_site == "copy":
                    def fail_copy(*_args):
                        marker.record(runner._kv_transfer_stream)
                        raise RuntimeError("injected pre-copy failure")

                    fault = patch.object(
                        runner,
                        "_copy_kv_page",
                        side_effect=fail_copy,
                    )
                else:
                    def copy_then_mark(*args):
                        original_copy(*args)
                        marker.record(runner._kv_transfer_stream)

                    class FailingEvent:
                        def record(self, _stream):
                            raise RuntimeError("injected event record failure")

                    fault = patch.object(
                        runner,
                        "_new_kv_transfer_event",
                        side_effect=(torch.cuda.Event(), FailingEvent()),
                    )
                    runner._copy_kv_page = copy_then_mark

                with fault, self.assertRaisesRegex(RuntimeError, "injected"):
                    runner.enqueue_kv_transfer(action)

                self.assertTrue(marker.query())
                self.assertEqual(runner._pending_kv_transfers, {})
                if fault_site == "completion_event":
                    torch.testing.assert_close(pool.page(lease), source.cpu())
                    runner._copy_kv_page = original_copy

                retry = transfer_action(52, KVTransferKind.D2H, lease)
                self.assertTrue(runner.enqueue_kv_transfer(retry))
                completion, = runner.drain_kv_transfers()
                self.assertTrue(completion.succeeded)
                pool.rollback_reservation(lease)

    def test_unconfirmed_quiescence_is_fatal_and_poll_keeps_pending(self):
        runner = self.make_runner(slots=1)
        pool = runner.pinned_kv_pool
        lease = pool.try_reserve()
        action = transfer_action(55, KVTransferKind.D2H, lease)
        runner.enqueue_kv_transfer(action)
        pending = runner._pending_kv_transfers[action.transfer_id]
        real_completion_event = pending.completion_event

        class FailingCompletionEvent:
            def synchronize(self):
                raise RuntimeError("injected completion failure")

        pending.completion_event = FailingCompletionEvent()
        with (
            patch.object(
                runner._kv_transfer_stream,
                "synchronize",
                side_effect=RuntimeError("injected quiescence failure"),
            ),
            self.assertRaisesRegex(
                KVTransferQuiescenceError,
                "quiescence could not be confirmed",
            ),
        ):
            runner.poll_kv_transfers(wait=True)

        self.assertIs(
            runner._pending_kv_transfers[action.transfer_id],
            pending,
        )
        pending.completion_event = real_completion_event
        completion, = runner.drain_kv_transfers()
        self.assertTrue(completion.succeeded)
        self.assertEqual(runner._pending_kv_transfers, {})
        pool.rollback_reservation(lease)

    def test_drain_and_exit_wait_for_every_accepted_copy(self):
        runner = self.make_runner(slots=2, transfers=2)
        pool = runner.pinned_kv_pool
        leases = (pool.try_reserve(), pool.try_reserve())
        actions = tuple(
            transfer_action(
                60 + index,
                KVTransferKind.D2H,
                lease,
                block_id=index,
            )
            for index, lease in enumerate(leases)
        )
        for action in actions:
            runner.enqueue_kv_transfer(action)
        self.assertEqual(
            tuple(item.action for item in runner.drain_kv_transfers()),
            actions,
        )
        self.assertEqual(runner._pending_kv_transfers, {})
        for lease in leases:
            pool.rollback_reservation(lease)

        exit_runner = self.make_runner(slots=1)
        exit_pool = exit_runner.pinned_kv_pool
        exit_lease = exit_pool.try_reserve()
        exit_runner.kv_cache[:, :, 0].fill_(91)
        exit_runner.enqueue_kv_transfer(
            transfer_action(70, KVTransferKind.D2H, exit_lease)
        )
        exit_runner.world_size = 1
        exit_runner.enforce_eager = True
        with patch(
            "nanovllm.engine.model_runner.dist.destroy_process_group"
        ) as destroy:
            exit_runner.exit()
        destroy.assert_called_once_with()
        self.assertEqual(exit_runner._pending_kv_transfers, {})
        self.assertTrue(torch.all(exit_pool.page(exit_lease) == 91))
        exit_pool.rollback_reservation(exit_lease)

    def test_action_bounds_kind_and_host_layout_are_validated_atomically(self):
        runner = self.make_runner(slots=1)
        pool = runner.pinned_kv_pool
        lease = pool.try_reserve()
        invalid_actions = (
            (transfer_action(81, KVTransferKind.D2H, lease, block_id=-1), IndexError),
            (
                transfer_action(82, KVTransferKind.D2H, lease, block_id=BLOCKS),
                IndexError,
            ),
            (
                transfer_action(83, KVTransferKind.D2H, lease, valid_tokens=0),
                ValueError,
            ),
            (
                transfer_action(
                    84,
                    KVTransferKind.D2H,
                    lease,
                    valid_tokens=BLOCK_SIZE + 1,
                ),
                ValueError,
            ),
            (transfer_action(85, "sideways", lease), ValueError),
        )
        for action, error in invalid_actions:
            with self.subTest(action=action), self.assertRaises(error):
                runner.enqueue_kv_transfer(action)
            self.assertEqual(runner._pending_kv_transfers, {})

        good = transfer_action(86, KVTransferKind.D2H, lease)
        incompatible_pages = (
            torch.empty(
                PAGE_SHAPE[:-1], dtype=torch.bfloat16, pin_memory=True
            ),
            torch.empty(PAGE_SHAPE, dtype=torch.float16, pin_memory=True),
            torch.empty(PAGE_SHAPE, dtype=torch.bfloat16),
            torch.empty(PAGE_SHAPE, dtype=torch.bfloat16, device="cuda"),
        )
        for incompatible_page in incompatible_pages:
            with (
                self.subTest(
                    shape=tuple(incompatible_page.shape),
                    dtype=incompatible_page.dtype,
                    device=incompatible_page.device,
                    pinned=(
                        incompatible_page.is_pinned()
                        if incompatible_page.device.type == "cpu"
                        else False
                    ),
                ),
                patch.object(pool, "page", return_value=incompatible_page),
                self.assertRaisesRegex(
                    RuntimeError,
                    "layout|dtype|CPU|pinned|pageable",
                ),
            ):
                runner.enqueue_kv_transfer(good)
            self.assertEqual(runner._pending_kv_transfers, {})

        stale = (lease[0], lease[1] + 1)
        with self.assertRaisesRegex(RuntimeError, "stale pinned KV lease"):
            runner.enqueue_kv_transfer(
                transfer_action(87, KVTransferKind.D2H, stale)
            )

        runner.enqueue_kv_transfer(good)
        original_pending = runner._pending_kv_transfers[good.transfer_id]
        original_ready = original_pending.ready_event
        original_completion = original_pending.completion_event
        forged_same_id = transfer_action(
            good.transfer_id,
            KVTransferKind.D2H,
            lease,
            block_id=2,
            valid_tokens=1,
        )
        with self.assertRaisesRegex(RuntimeError, "already pending"):
            runner.enqueue_kv_transfer(forged_same_id)
        self.assertIs(
            runner._pending_kv_transfers[good.transfer_id],
            original_pending,
        )
        self.assertIs(original_pending.ready_event, original_ready)
        self.assertIs(original_pending.completion_event, original_completion)
        self.assertEqual(
            tuple(item.action for item in runner.drain_kv_transfers()),
            (good,),
        )
        self.assertEqual(runner._pending_kv_transfers, {})
        pool.rollback_reservation(lease)


if __name__ == "__main__":
    unittest.main()
