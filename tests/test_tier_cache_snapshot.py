import pickle
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from nanovllm.engine.kv_materialization import (
    MaterializationDecision,
    MaterializationKind,
    MaterializationReason,
)
from nanovllm.engine.kv_transfer import KVTransferCompletion, KVTransferKind
from nanovllm.engine.llm_engine import LLMEngine
from tests.kv_offload_test_support import (
    make_scheduler,
    pinned_pool,
    publish_cache_only,
    publish_entry_chain,
    sequence,
)


SCHEMA = {
    "gpu": set("""capacity_pages used_pages free_pages resident_pages
        sequence_refs sequence_ref_pages cache_refs cache_ref_pages cow_pins
        cow_pin_pages transfer_pins transfer_pin_pages valid_payload_bytes""".split()),
    "cpu": set("""capacity_pages used_pages free_pages resident_pages
        residency_refs transfer_pins capacity_bytes used_bytes valid_payload_bytes
        inflight_transfers inflight_bytes max_inflight_transfers
        max_inflight_bytes""".split()),
    "pending": set("d2h_prepared d2h_submitted h2d_prepared h2d_submitted".split()),
    "restore": set("single_flights waiters active_waiters ready_waiters".split()),
    "transfer": set("""prepared_ops success_ops failure_ops cancel_ops stale_ops
        success_bytes failure_bytes cancel_bytes""".split()),
    "events": set("""recompute_after_failure cpu_evictions gpu_evictions
        host_backpressure gpu_backpressure restore_leaders coalesced_waiters
        partial_transfers cow_after_restore""".split()),
    "observations": set("h2d prefill readonly_query".split()),
}
LIFETIME_GROUPS = ("transfers", "decisions", "decision_reasons", "events", "observations")


def expected_gauges(manager):
    pool, blocks = manager.pinned_kv_pool, tuple(manager.blocks)
    entries = tuple(manager._prefix_tree._entries_by_id.values())
    gpu = tuple(entry for entry in entries if entry.gpu_lease is not None)
    cpu = tuple(entry for entry in entries if entry.cpu_lease is not None)

    def payload(residents):
        return sum(
            (pool.page_bytes * len(entry.block_tokens) + manager.block_size - 1)
            // manager.block_size for entry in residents
        )

    def total(name):
        return sum(getattr(block, name) for block in blocks)

    def pages(name):
        return sum(getattr(block, name) > 0 for block in blocks)

    pending = {key: 0 for key in SCHEMA["pending"]}
    active_waiters = 0
    for transaction in manager._pending_transfers.values():
        action = transaction.action
        state = "submitted" if transaction.submitted else "prepared"
        pending[f"{action.kind.value}_{state}"] += 1
        if action.kind is KVTransferKind.H2D:
            active_waiters += len(manager._prefix_tree.entry(action.entry_id).restore_waiters)
    waiters = sum(len(entry.restore_waiters) for entry in entries)
    return {
        "gpu": {
            "capacity_pages": len(blocks),
            "used_pages": len(blocks) - len(manager.free_block_ids),
            "free_pages": len(manager.free_block_ids),
            "resident_pages": len(gpu),
            "sequence_refs": total("sequence_ref_count"),
            "sequence_ref_pages": pages("sequence_ref_count"),
            "cache_refs": total("cache_ref_count"),
            "cache_ref_pages": pages("cache_ref_count"),
            "cow_pins": total("pin_ref_count"),
            "cow_pin_pages": pages("pin_ref_count"),
            "transfer_pins": total("transfer_pin_count"),
            "transfer_pin_pages": pages("transfer_pin_count"),
            "valid_payload_bytes": payload(gpu),
        },
        "cpu": {
            "capacity_pages": pool.num_slots,
            "used_pages": len(pool._used_slot_ids),
            "free_pages": pool.num_free_slots,
            "resident_pages": len(cpu),
            "residency_refs": sum(slot.residency_ref_count for slot in pool._slots),
            "transfer_pins": sum(slot.transfer_ref_count for slot in pool._slots),
            "capacity_bytes": pool.capacity_bytes,
            "used_bytes": len(pool._used_slot_ids) * pool.page_bytes,
            "valid_payload_bytes": payload(cpu),
            "inflight_transfers": pool.inflight_transfers,
            "inflight_bytes": pool.inflight_bytes,
            "max_inflight_transfers": pool.max_inflight_transfers,
            "max_inflight_bytes": pool.max_inflight_bytes,
        },
        "pending": pending,
        "restore": {
            "single_flights": pending["h2d_prepared"] + pending["h2d_submitted"],
            "waiters": waiters,
            "active_waiters": active_waiters,
            "ready_waiters": waiters - active_waiters,
        },
    }


def state_bytes(manager):
    tree, pool = manager._prefix_tree, manager.pinned_kv_pool
    return pickle.dumps((
        tree._clock, manager._cpu_clock,
        tuple((stamp, identity, entry.entry_id) for stamp, identity, entry in tree._eviction_heap),
        tuple(sorted(tree._entry_id_by_gpu_lease.items())),
        tuple(sorted(tree._entry_id_by_cpu_lease.items())),
        tuple(sorted(
            (entry.entry_id, entry.entry_epoch, entry.gpu_lease, entry.cpu_lease,
             entry.active_transfer_id, tuple(entry.restore_waiters), entry.last_access,
             entry.cpu_last_access) for entry in tree._entries_by_id.values()
        )),
        tuple(manager.free_block_ids),
        tuple((block.generation, block.sequence_ref_count, block.cache_ref_count,
               block.pin_ref_count, block.transfer_pin_count) for block in manager.blocks),
        tuple(pool._free_slot_ids), tuple(sorted(pool._used_slot_ids)),
        pool.inflight_transfers,
        tuple((slot.generation, slot.residency_ref_count, slot.transfer_ref_count)
              for slot in pool._slots),
    ), protocol=5)


def assert_gauges(test, manager):
    snapshot = manager.tier_snapshot()
    for group, expected in expected_gauges(manager).items():
        test.assertEqual(snapshot[group], expected)


class TierCacheSnapshotDisabledTests(unittest.TestCase):
    def test_disabled_snapshot_is_constant_time_and_exact(self):
        manager = make_scheduler(blocks=1).block_manager
        tree = manager._prefix_tree
        with patch.object(tree, "_entries_by_id") as entries:
            entries.values.side_effect = AssertionError("disabled snapshot scanned entries")
            self.assertEqual(manager.tier_snapshot(), {"enabled": False})

        engine = LLMEngine.__new__(LLMEngine)
        engine.config, engine.scheduler = SimpleNamespace(enable_prefix_cache=False), object()
        self.assertEqual(engine.tier_snapshot(), {"enabled": False})
        engine.config = SimpleNamespace(enable_prefix_cache=True)
        engine.scheduler = make_scheduler(blocks=1)
        self.assertEqual(engine.tier_snapshot(), {"enabled": False})


@unittest.skipUnless(torch.cuda.is_available(), "CUDA pinned memory is unavailable")
class TierCacheSnapshotTests(unittest.TestCase):
    def test_fixed_schema_and_snapshot_are_side_effect_free(self):
        target = make_scheduler(blocks=2, pool=pinned_pool(slots=2, transfers=2))
        manager = target.block_manager
        publish_cache_only(target, (1, 2, 3))
        before = state_bytes(manager)
        snapshot = manager.tier_snapshot()
        self.assertEqual(manager.tier_snapshot(), snapshot)
        self.assertEqual(state_bytes(manager), before)
        self.assertEqual(set(snapshot), {
            "enabled", "gpu", "cpu", "pending", "restore", *LIFETIME_GROUPS})
        for group in ("gpu", "cpu", "pending", "restore", "events", "observations"):
            self.assertEqual(set(snapshot[group]), SCHEMA[group])
        self.assertTrue(all(
            set(snapshot["transfers"][kind]) == SCHEMA["transfer"]
            for kind in ("d2h", "h2d")
        ))
        self.assertEqual(set(snapshot["decisions"]),
                         {kind.value for kind in MaterializationKind})
        self.assertEqual(set(snapshot["decision_reasons"]),
                         {reason.value for reason in MaterializationReason})
        self.assertNotIn("entry_id", repr(snapshot))
        self.assertNotIn("request_id", repr(snapshot))
        assert_gauges(self, manager)

    def test_gauges_and_clear_follow_real_refs_without_resetting_lifetime(self):
        target = make_scheduler(blocks=3, pool=pinned_pool(slots=2, transfers=2))
        manager = target.block_manager
        tokens = tuple(range(10, 17))
        _, entries = publish_entry_chain(target, tokens)
        child = entries[-1]
        request = sequence((*tokens, 17), seq_id=17)
        assert_gauges(self, manager)

        offload = manager.prepare_offload(child.entry_id)
        assert_gauges(self, manager)
        manager.mark_transfer_submitted(offload)
        assert_gauges(self, manager)
        manager.complete_transfer(KVTransferCompletion(offload, True))
        manager._detach_gpu_lease(child.entry_id)
        restore, _ = manager.request_restore(child.entry_id, request.seq_id)
        manager.request_restore(child.entry_id, "follower")
        manager.mark_transfer_submitted(restore)
        assert_gauges(self, manager)
        self.assertEqual(
            manager.complete_transfer(KVTransferCompletion(restore, True)),
            (request.seq_id, "follower"),
        )
        assert_gauges(self, manager)

        allocated, cow = manager.try_allocate(request)
        self.assertTrue(allocated)
        manager.rollback_cow(cow)
        manager.cancel_restore_waiter(child.entry_id, "follower")
        target.observe_h2d(800, 28)
        manager.record_materialization_decision(MaterializationDecision(
            MaterializationKind.RESTORE,
            MaterializationReason.RESTORE_FASTER,
            1,
            2,
        ))
        protected = {entry.gpu_lease for entry in entries if entry.gpu_lease}
        manager.drop_pressure_gpu_cache(protected=protected, free_blocks=3)
        before = {key: manager.tier_snapshot()[key] for key in LIFETIME_GROUPS}
        self.assertEqual(
            tuple(before["events"][key] for key in (
                "restore_leaders", "coalesced_waiters", "partial_transfers",
                "cow_after_restore",
            )),
            (1, 1, 2, 1),
        )
        self.assertEqual(manager.clear_prefix_cache(), len(entries))
        assert_gauges(self, manager)
        after = manager.tier_snapshot()
        self.assertEqual({key: after[key] for key in LIFETIME_GROUPS}, before)
        self.assertEqual((after["gpu"]["used_pages"], after["cpu"]["used_pages"]), (0, 0))
