import unittest
from unittest.mock import patch

import torch

from nanovllm.engine.kv_transfer import KVTransferCompletion, KVTransferKind
from tests.kv_offload_test_support import (
    make_scheduler,
    move_entries_to_cpu,
    pinned_pool,
    publish_cache_only,
    sequence,
)
from tests.prefix_cache_test_support import assert_manager_invariants


def cache_entry(target, tokens, *, cpu_only=False):
    _, entry = publish_cache_only(target, tokens)
    if cpu_only:
        move_entries_to_cpu(target.block_manager, (entry,))
    return entry


def transfer_case(kind, tokens=(1, 2, 3)):
    target = make_scheduler(blocks=1, pool=pinned_pool())
    manager = target.block_manager
    entry = cache_entry(target, tokens, cpu_only=kind == "h2d")
    action = (
        manager.prepare_offload(entry.entry_id)
        if kind == "d2h"
        else manager.request_restore(entry.entry_id, "waiter")[0]
    )
    byte_count = (manager.pinned_kv_pool.page_bytes * len(tokens)
                  + manager.block_size - 1) // manager.block_size
    return manager, entry, action, byte_count


def settle(test, manager, entry, action, outcome):
    if outcome == "cancel":
        manager.abort_prepared_transfer(action)
        return
    manager.mark_transfer_submitted(action)
    if outcome == "stale":
        entry.entry_epoch += 1
        with test.assertRaisesRegex(RuntimeError, "stale"):
            manager.complete_transfer(KVTransferCompletion(action, True))
        return
    succeeded = outcome == "success"
    result = manager.complete_transfer(KVTransferCompletion(action, succeeded))
    test.assertEqual(result, ("waiter",) if succeeded and action.kind is KVTransferKind.H2D
                     else succeeded if action.kind is KVTransferKind.D2H else ())


def expected(outcome, byte_count):
    values = dict.fromkeys("""prepared_ops success_ops failure_ops cancel_ops
        stale_ops success_bytes failure_bytes cancel_bytes""".split(), 0)
    values["prepared_ops"] = 1
    terminal = "failure" if outcome == "stale" else outcome
    values[f"{terminal}_ops"] = 1
    values[f"{terminal}_bytes"] = byte_count
    values["stale_ops"] = outcome == "stale"
    return values


@unittest.skipUnless(torch.cuda.is_available(), "CUDA pinned memory is unavailable")
class TierCacheTransferCounterTests(unittest.TestCase):
    def test_all_transfer_terminals_and_partial_bytes_count_once(self):
        for kind in ("d2h", "h2d"):
            for outcome in ("success", "failure", "cancel", "stale"):
                with self.subTest(kind=kind, outcome=outcome):
                    manager, entry, action, byte_count = transfer_case(kind)
                    settle(self, manager, entry, action, outcome)
                    self.assertEqual(
                        manager.tier_snapshot()["transfers"][kind],
                        expected(outcome, byte_count),
                    )
                    frozen = manager.tier_snapshot()["transfers"][kind]
                    with self.assertRaisesRegex(RuntimeError, "not pending"):
                        manager.complete_transfer(KVTransferCompletion(action, True))
                    self.assertEqual(manager.tier_snapshot()["transfers"][kind], frozen)
                    self.assertEqual(byte_count, manager.pinned_kv_pool.page_bytes * 3 // 4)
                    self.assertEqual(
                        manager.tier_snapshot()["events"]["partial_transfers"],
                        1 + (kind == "h2d"),
                    )
                    self.assertTrue(assert_manager_invariants(manager))

    def test_post_mutation_transfer_fault_is_only_one_failure(self):
        for kind, method in (("d2h", "_attach_cpu_lease"),
                             ("h2d", "_attach_gpu_lease")):
            with self.subTest(kind=kind):
                manager, _, action, _ = transfer_case(kind, (10, 11, 12, 13))
                manager.mark_transfer_submitted(action)
                owner, original = manager._prefix_tree, getattr(manager._prefix_tree, method)

                def mutate_then_fail(*args):
                    original(*args)
                    raise RuntimeError("post-mutation fault")

                with patch.object(owner, method, side_effect=mutate_then_fail), \
                        self.assertRaisesRegex(RuntimeError, "post-mutation"):
                    manager.complete_transfer(KVTransferCompletion(action, True))
                counts = manager.tier_snapshot()["transfers"][kind]
                self.assertEqual(
                    (counts["prepared_ops"], counts["success_ops"], counts["failure_ops"]),
                    (1, 0, 1),
                )
                frozen = counts.copy()
                with self.assertRaisesRegex(RuntimeError, "not pending"):
                    manager.complete_transfer(KVTransferCompletion(action, True))
                self.assertEqual(manager.tier_snapshot()["transfers"][kind], frozen)

    def test_single_flight_and_recoverable_fallback_count_waiters_once(self):
        for fanout in (2, 4, 8):
            with self.subTest(fanout=fanout):
                target = make_scheduler(blocks=1, pool=pinned_pool())
                manager = target.block_manager
                entry = cache_entry(target, (20, 21, 22, 23), cpu_only=True)
                requests = tuple(
                    sequence((20, 21, 22, 23), seq_id=2_000 + index)
                    for index in range(fanout)
                )
                for request in requests:
                    target.add(request)
                action, = target.schedule().transfer_actions
                before = manager.tier_snapshot()
                self.assertEqual(
                    (before["transfers"]["h2d"]["prepared_ops"],
                     before["decisions"]["restore"],
                     before["decisions"]["join_restore"],
                     before["restore"]["waiters"],
                     before["events"]["restore_leaders"],
                     before["events"]["coalesced_waiters"]),
                    (1, 1, fanout - 1, fanout, 1, fanout - 1),
                )
                waiters = manager.restore_waiters(action)
                manager.mark_transfer_submitted(action)
                manager.complete_transfer(KVTransferCompletion(
                    action, False, "recoverable", recoverable=True
                ))
                self.assertEqual(
                    len(target.handle_recoverable_restore_failure(action, waiters)),
                    fanout,
                )
                after = manager.tier_snapshot()
                self.assertEqual(
                    (after["transfers"]["h2d"]["failure_ops"],
                     after["decisions"]["recompute"],
                     after["decision_reasons"]["transfer_failure"],
                     after["events"]["recompute_after_failure"]),
                    (1, fanout, fanout, fanout),
                )
                self.assertEqual(target.handle_recoverable_restore_failure(action, waiters), ())
                self.assertEqual(manager.tier_snapshot(), after)
                self.assertTrue(assert_manager_invariants(manager, requests))

    def test_backpressure_evictions_and_observations_are_exact(self):
        target = make_scheduler(blocks=2, pool=pinned_pool(slots=1, transfers=1))
        manager = target.block_manager
        resident = cache_entry(target, (30, 31, 32, 33), cpu_only=True)
        incoming = cache_entry(target, (34, 35, 36, 37))
        action = manager.prepare_offload(incoming.entry_id)
        manager.abort_prepared_transfer(action)
        self.assertEqual(manager.drop_pressure_gpu_cache(free_blocks=2), 1)
        blocker = sequence((40, 41, 42, 43))
        self.assertEqual(manager.try_allocate(blocker), (True, None))
        self.assertEqual(manager.drop_pressure_gpu_cache(free_blocks=2), 0)
        h2d, prefill = target.observe_h2d(800, 28), target.observe_prefill(40, 20)
        readonly = target.observe_readonly_query(4, 17)
        snapshot = manager.tier_snapshot()
        self.assertEqual(
            tuple(snapshot["events"][key] for key in (
                "host_backpressure", "cpu_evictions", "gpu_evictions", "gpu_backpressure"
            )),
            (1, 1, 1, 1),
        )
        self.assertEqual(snapshot["observations"]["h2d"], {
            "samples": 1, "bytes": 800, "duration_us": 28,
            "estimate_bytes_per_second": h2d,
        })
        self.assertEqual(snapshot["observations"]["prefill"], {
            "samples": 1, "tokens": 40, "duration_us": 20,
            "estimate_tokens_per_second": prefill,
        })
        self.assertEqual(snapshot["observations"]["readonly_query"], {
            "samples": 1, "context_tokens": 4, "duration_us": 17,
            "estimate_us": readonly,
        })
        manager.deallocate(blocker)
        self.assertIsNone(resident.cpu_lease)

    def test_post_mutation_eviction_fault_counts_removed_residency_once(self):
        cases = (("cpu", "reclaim", "_detach_cpu_lease"),
                 ("cpu", "reclaim", "_discard_empty_leaf"),
                 ("gpu", "drop", "_detach_gpu_lease"),
                 ("gpu", "drop", "_discard_empty_leaf"),
                 ("gpu", "evict", "_detach_gpu_lease"))
        for tier, operation, method in cases:
            with self.subTest(tier=tier, operation=operation, method=method):
                target = make_scheduler(blocks=1, pool=pinned_pool())
                manager = target.block_manager
                entry = cache_entry(target, (50, 51, 52, 53), cpu_only=tier == "cpu")
                if operation == "evict":
                    offload = manager.prepare_offload(entry.entry_id)
                    manager.mark_transfer_submitted(offload)
                    manager.complete_transfer(KVTransferCompletion(offload, True))
                owner = manager._prefix_tree if method == "_detach_cpu_lease" else manager
                original = getattr(owner, method)

                def mutate_then_fail(*args):
                    original(*args)
                    raise RuntimeError("eviction fault")

                call = (manager.reclaim_cpu_cache_slot if tier == "cpu" else
                        manager.drop_pressure_gpu_cache if operation == "drop" else
                        lambda: manager.evict_cached_blocks_until_free(1))
                with patch.object(owner, method, side_effect=mutate_then_fail), \
                        self.assertRaisesRegex(RuntimeError, "eviction fault"):
                    call()
                self.assertEqual(manager.tier_snapshot()["events"][f"{tier}_evictions"], 1)
                call()
                self.assertEqual(manager.tier_snapshot()["events"][f"{tier}_evictions"], 1)
                self.assertTrue(assert_manager_invariants(manager))
