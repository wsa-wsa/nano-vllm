import unittest
from unittest.mock import patch

import torch

from nanovllm.engine.pinned_kv_pool import PinnedKVPool


PAGE_SHAPE = (2, 3, 4)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA pinned memory is unavailable")
class PinnedKVPoolTests(unittest.TestCase):
    def pool(self, slots=2, transfers=2, transfer_bytes=None):
        return PinnedKVPool(
            slots,
            PAGE_SHAPE,
            torch.float16,
            max_inflight_transfers=transfers,
            max_inflight_bytes=transfer_bytes,
        )

    def test_storage_is_one_hard_bounded_pinned_cpu_slab(self):
        pool = self.pool(slots=3, transfers=3)
        self.assertTrue(pool.storage.is_pinned())
        self.assertEqual(pool.storage.device.type, "cpu")
        self.assertEqual(tuple(pool.storage.shape), (3, *PAGE_SHAPE))
        self.assertEqual(pool.page_bytes, 2 * 3 * 4 * 2)
        self.assertEqual(pool.capacity_bytes, 3 * pool.page_bytes)

        leases = [pool.try_reserve() for _ in range(3)]
        self.assertTrue(all(lease is not None for lease in leases))
        self.assertIsNone(pool.try_reserve())
        self.assertEqual(pool.num_slots, 3)
        self.assertEqual(pool.num_free_slots, 0)
        for lease in leases:
            pool.rollback_reservation(lease)
        self.assertEqual(pool.num_free_slots, 3)

    def test_byte_capacity_rounds_down_and_rejects_sub_page_budget(self):
        page_bytes = 2 * 3 * 4 * 2
        pool = PinnedKVPool.from_byte_capacity(
            2 * page_bytes + page_bytes - 1,
            PAGE_SHAPE,
            torch.float16,
        )
        self.assertEqual(pool.num_slots, 2)
        self.assertEqual(pool.capacity_bytes, 2 * page_bytes)
        with self.assertRaisesRegex(ValueError, "fit one complete page"):
            PinnedKVPool.from_byte_capacity(
                page_bytes - 1,
                PAGE_SHAPE,
                torch.float16,
            )

    def test_reserve_commit_page_and_release_lifecycle(self):
        pool = self.pool(slots=1)
        lease = pool.try_reserve()
        self.assertEqual(pool.refs(lease), (0, 1))
        self.assertEqual(pool.inflight_transfers, 1)
        self.assertEqual(pool.inflight_bytes, pool.page_bytes)
        page = pool.page(lease)
        page.fill_(7)

        pool.commit_reservation(lease)
        self.assertEqual(pool.refs(lease), (1, 0))
        self.assertEqual(pool.inflight_transfers, 0)
        self.assertTrue(torch.equal(pool.page(lease), torch.full_like(page, 7)))
        self.assertIsNone(pool.try_reserve())

        pool.release_residency(lease)
        self.assertEqual(pool.num_free_slots, 1)
        with self.assertRaisesRegex(RuntimeError, "stale pinned KV lease"):
            pool.page(lease)

    def test_rollback_returns_slot_and_transfer_credit(self):
        pool = self.pool(slots=1, transfers=1)
        lease = pool.try_reserve()
        pool.rollback_reservation(lease)
        self.assertEqual(pool.num_free_slots, 1)
        self.assertEqual(pool.inflight_transfers, 0)
        self.assertEqual(pool.inflight_bytes, 0)
        replacement = pool.try_reserve()
        self.assertEqual(replacement[0], lease[0])
        self.assertGreater(replacement[1], lease[1])
        pool.rollback_reservation(replacement)

    def test_generation_rejects_every_stale_lease_operation(self):
        pool = self.pool(slots=1)
        old = pool.try_reserve()
        pool.commit_reservation(old)
        pool.release_residency(old)
        current = pool.try_reserve()
        self.assertEqual(current[0], old[0])
        self.assertGreater(current[1], old[1])

        operations = (
            lambda: pool.page(old),
            lambda: pool.refs(old),
            lambda: pool.commit_reservation(old),
            lambda: pool.rollback_reservation(old),
            lambda: pool.try_pin_for_transfer(old),
            lambda: pool.unpin_after_transfer(old),
            lambda: pool.release_residency(old),
        )
        for operation in operations:
            with self.subTest(operation=operation):
                with self.assertRaisesRegex(RuntimeError, "stale pinned KV lease"):
                    operation()
        self.assertEqual(pool.refs(current), (0, 1))
        self.assertEqual(pool.inflight_transfers, 1)
        pool.rollback_reservation(current)

    def test_transfer_pin_outlives_residency_and_prevents_slot_reuse(self):
        pool = self.pool(slots=1)
        lease = pool.try_reserve()
        pool.commit_reservation(lease)
        self.assertTrue(pool.try_pin_for_transfer(lease))
        self.assertEqual(pool.refs(lease), (1, 1))

        pool.release_residency(lease)
        self.assertEqual(pool.refs(lease), (0, 1))
        self.assertEqual(pool.num_free_slots, 0)
        self.assertIsNone(pool.try_reserve())

        pool.unpin_after_transfer(lease)
        self.assertEqual(pool.num_free_slots, 1)
        replacement = pool.try_reserve()
        self.assertGreater(replacement[1], lease[1])
        pool.rollback_reservation(replacement)

    def test_operation_credit_backpressures_without_changing_refs(self):
        pool = self.pool(slots=2, transfers=1)
        first = pool.try_reserve()
        self.assertIsNone(pool.try_reserve())
        self.assertEqual(pool.num_free_slots, 1)
        self.assertEqual(pool.refs(first), (0, 1))
        self.assertEqual(pool.inflight_transfers, 1)
        pool.commit_reservation(first)

        second = pool.try_reserve()
        self.assertIsNotNone(second)
        pool.rollback_reservation(second)
        pool.release_residency(first)

    def test_byte_credit_backpressures_even_with_operation_credit(self):
        pool = self.pool(
            slots=2,
            transfers=2,
            transfer_bytes=2 * 3 * 4 * 2,
        )
        first = pool.try_reserve()
        self.assertIsNone(pool.try_reserve())
        self.assertEqual(pool.inflight_transfers, 1)
        self.assertEqual(pool.inflight_bytes, pool.page_bytes)
        pool.rollback_reservation(first)

    def test_source_transfer_credit_failure_does_not_add_a_pin(self):
        pool = self.pool(slots=2, transfers=1)
        source = pool.try_reserve()
        pool.commit_reservation(source)
        destination = pool.try_reserve()
        self.assertFalse(pool.try_pin_for_transfer(source))
        self.assertEqual(pool.refs(source), (1, 0))
        self.assertEqual(pool.refs(destination), (0, 1))
        self.assertEqual(pool.inflight_transfers, 1)
        pool.rollback_reservation(destination)
        pool.release_residency(source)

    def test_pinned_allocation_failure_has_no_pageable_fallback(self):
        original_empty = torch.empty
        pinned_attempts = 0

        def injected_empty(*args, **kwargs):
            nonlocal pinned_attempts
            if kwargs.get("pin_memory"):
                pinned_attempts += 1
                raise RuntimeError("injected pinned allocation failure")
            return original_empty(*args, **kwargs)

        with patch(
            "nanovllm.engine.pinned_kv_pool.torch.empty",
            side_effect=injected_empty,
        ):
            with self.assertRaisesRegex(RuntimeError, "pinned allocation failure"):
                self.pool()
        self.assertEqual(pinned_attempts, 1)

    def test_pageable_storage_is_rejected_instead_of_accepted(self):
        original_empty = torch.empty

        def pageable_empty(*args, **kwargs):
            if kwargs.pop("pin_memory", False):
                return original_empty(*args, **kwargs)
            return original_empty(*args, **kwargs)

        with patch(
            "nanovllm.engine.pinned_kv_pool.torch.empty",
            side_effect=pageable_empty,
        ):
            with self.assertRaisesRegex(RuntimeError, "pageable memory"):
                self.pool()


class PinnedKVPoolValidationTests(unittest.TestCase):
    def test_invalid_bounds_fail_before_pinned_storage_allocation(self):
        cases = (
            dict(num_slots=0, page_shape=PAGE_SHAPE, max_inflight_transfers=1),
            dict(num_slots=1, page_shape=(), max_inflight_transfers=1),
            dict(num_slots=1, page_shape=(2, 0), max_inflight_transfers=1),
            dict(num_slots=1, page_shape=PAGE_SHAPE, max_inflight_transfers=0),
        )
        for kwargs in cases:
            with self.subTest(kwargs=kwargs):
                with patch(
                    "nanovllm.engine.pinned_kv_pool.torch.empty",
                    wraps=torch.empty,
                ) as allocation:
                    with self.assertRaises(ValueError):
                        PinnedKVPool(dtype=torch.float16, **kwargs)
                    self.assertFalse(any(
                        call.kwargs.get("pin_memory")
                        for call in allocation.mock_calls
                    ))


if __name__ == "__main__":
    unittest.main()
