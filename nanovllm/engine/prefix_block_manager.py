from __future__ import annotations

from collections import Counter, deque
from collections.abc import Callable, Hashable, Sequence as TokenSequence
from dataclasses import dataclass, field
import heapq
from itertools import count

from nanovllm.engine.batch import COWAction
from nanovllm.engine.kv_transfer import (
    KVTransferAction,
    KVTransferCompletion,
    KVTransferKind,
)
from nanovllm.engine.pinned_kv_pool import HostLease, PinnedKVPool
from nanovllm.engine.kv_materialization import MaterializationDecision
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.tier_stats import TierCacheStats


TokenBlock = tuple[int, ...]
PrefixEntryId = int
GpuLease = tuple[int, int]


@dataclass(slots=True)
class _COWTransaction:
    action: COWAction
    sequence: Sequence


@dataclass(slots=True)
class _TransferTransaction:
    action: KVTransferAction
    submitted: bool = False
    terminal_recorded: bool = False


@dataclass(eq=False, slots=True)
class _PrefixEntry:
    entry_id: PrefixEntryId
    entry_epoch: int
    namespace: Hashable | None
    parent: _PrefixEntry | None
    block_tokens: TokenBlock
    gpu_lease: GpuLease | None
    cpu_lease: HostLease | None = None
    active_transfer_id: int | None = None
    restore_waiters: dict[Hashable, None] = field(default_factory=dict)
    last_access: int = 0
    cpu_last_access: int = 0
    children: dict[TokenBlock, _PrefixEntry] = field(default_factory=dict)


class _BlockPrefixTree:
    """Index successfully published Prompt KV by stable entry ID.

    Physical residency is optional metadata on a logical entry. Partial pages
    remain leaves, so this is block-oriented rather than a split/merge Radix Tree.
    """

    def __init__(self, block_size: int):
        self.block_size = block_size
        self._roots: dict[Hashable | None, dict[TokenBlock, _PrefixEntry]] = {}
        self._entries_by_id: dict[PrefixEntryId, _PrefixEntry] = {}
        self._entry_id_by_gpu_lease: dict[GpuLease, PrefixEntryId] = {}
        self._entry_id_by_cpu_lease: dict[HostLease, PrefixEntryId] = {}
        self._next_entry_id = count(1)
        self._eviction_heap: list[tuple[int, PrefixEntryId, _PrefixEntry]] = []
        self._clock = 0

    def match_entries(
        self,
        token_ids: TokenSequence[int],
        namespace: Hashable | None,
        *,
        touch: bool = True,
    ) -> tuple[tuple[PrefixEntryId, ...], int]:
        matched: list[PrefixEntryId] = []
        parent: _PrefixEntry | None = None
        offset = 0
        while offset < len(token_ids):
            key = tuple(token_ids[offset:offset + self.block_size])
            children = (
                parent.children
                if parent is not None
                else self._roots.get(namespace, {})
            )
            best: tuple[_PrefixEntry, int] | None = None
            for node in children.values():
                if not self._is_indexed(node):
                    continue
                width = next(
                    (
                        index
                        for index, pair in enumerate(zip(key, node.block_tokens))
                        if pair[0] != pair[1]
                    ),
                    min(len(key), len(node.block_tokens)),
                )
                if width and (best is None or width > best[1]):
                    best = node, width
            if best is None:
                break
            node, width = best
            if touch:
                self._touch(node)
            matched.append(node.entry_id)
            offset += width
            if width < self.block_size:
                break
            parent = node
        return tuple(matched), offset

    def match(
        self,
        token_ids: TokenSequence[int],
        namespace: Hashable | None,
        generation_of: Callable[[int], int] | None = None,
        *,
        touch: bool = True,
    ) -> tuple[tuple[PrefixEntryId, ...], int]:
        """Compatibility alias; physical generation no longer affects matching."""

        return self.match_entries(token_ids, namespace, touch=touch)

    def publish(
        self,
        token_ids: TokenSequence[int],
        block_ids: TokenSequence[int],
        namespace: Hashable | None,
        generation_of: Callable[[int], int],
    ) -> tuple[PrefixEntryId, ...]:
        published_blocks = min(
            (len(token_ids) + self.block_size - 1) // self.block_size,
            len(block_ids),
        )
        parent: _PrefixEntry | None = None
        added: list[PrefixEntryId] = []
        for logical_index in range(published_blocks):
            start = logical_index * self.block_size
            key = tuple(token_ids[start:start + self.block_size])
            children = (
                parent.children
                if parent is not None
                else self._roots.setdefault(namespace, {})
            )
            node = children.get(key)
            if node is not None:
                if not self._is_indexed(node):
                    raise RuntimeError("stale logical entry in block prefix tree")
                block_id = int(block_ids[logical_index])
                gpu_lease = block_id, generation_of(block_id)
                if node.gpu_lease is None:
                    self._attach_gpu_lease(node.entry_id, gpu_lease)
                    added.append(node.entry_id)
                else:
                    current_id = self._entry_id_by_gpu_lease.get(node.gpu_lease)
                    if current_id != node.entry_id:
                        raise RuntimeError(
                            "block prefix tree GPU lease mapping is inconsistent"
                        )
                    current_block_id, generation = node.gpu_lease
                    if generation_of(current_block_id) != generation:
                        raise RuntimeError(
                            "stale physical generation in block prefix tree"
                        )
                self._touch(node)
                parent = node
                continue

            block_id = int(block_ids[logical_index])
            gpu_lease = block_id, generation_of(block_id)
            entry_id = self._entry_id_by_gpu_lease.get(gpu_lease)
            if entry_id is not None:
                node = self._entries_by_id.get(entry_id)
                if node is None or node.gpu_lease != gpu_lease:
                    raise RuntimeError(
                        "block prefix tree lease mapping is inconsistent"
                    )
                if (
                    node.namespace != namespace
                    or node.parent is not parent
                    or len(key) < len(node.block_tokens)
                    or key[:len(node.block_tokens)] != node.block_tokens
                    or node.children
                ):
                    raise RuntimeError(
                        f"GPU lease {gpu_lease} already indexes another prefix"
                    )
                if children.get(node.block_tokens) is not node:
                    raise RuntimeError(
                        "block prefix tree parent/child mapping is inconsistent"
                    )
                if node.cpu_lease is not None:
                    raise RuntimeError(
                        "cannot extend a prefix entry with CPU residency"
                    )
                if node.active_transfer_id is not None:
                    raise RuntimeError(
                        "cannot extend a prefix entry during a transfer"
                    )
                del children[node.block_tokens]
                node.block_tokens = key
                node.entry_epoch += 1
                children[key] = node
                self._touch(node)
                parent = node
                continue
            entry_id = next(self._next_entry_id)
            node = _PrefixEntry(
                entry_id=entry_id,
                entry_epoch=0,
                namespace=namespace,
                parent=parent,
                block_tokens=key,
                gpu_lease=None,
            )
            children[key] = node
            self._entries_by_id[entry_id] = node
            self._attach_gpu_lease(entry_id, gpu_lease)
            self._touch(node)
            added.append(entry_id)
            parent = node
        return tuple(added)

    def entry(self, entry_id: PrefixEntryId) -> _PrefixEntry:
        node = self._entries_by_id.get(entry_id)
        if node is None or not self._is_indexed(node):
            raise RuntimeError("prefix entry is stale or inconsistent")
        return node

    def _attach_gpu_lease(
        self,
        entry_id: PrefixEntryId,
        gpu_lease: GpuLease,
    ) -> None:
        node = self.entry(entry_id)
        if node.gpu_lease is not None:
            raise RuntimeError("prefix entry already has a GPU lease")
        owner = self._entry_id_by_gpu_lease.get(gpu_lease)
        if owner is not None:
            raise RuntimeError(f"GPU lease {gpu_lease} already indexes another prefix")
        node.gpu_lease = gpu_lease
        self._entry_id_by_gpu_lease[gpu_lease] = entry_id
        self._push_eviction_candidate(node)

    def _detach_gpu_lease(self, entry_id: PrefixEntryId) -> GpuLease:
        node = self.entry(entry_id)
        gpu_lease = node.gpu_lease
        if gpu_lease is None:
            raise RuntimeError("prefix entry has no GPU lease")
        if self._entry_id_by_gpu_lease.get(gpu_lease) != entry_id:
            raise RuntimeError("block prefix tree GPU lease mapping is inconsistent")
        del self._entry_id_by_gpu_lease[gpu_lease]
        node.gpu_lease = None
        return gpu_lease

    def _attach_cpu_lease(
        self,
        entry_id: PrefixEntryId,
        cpu_lease: HostLease,
    ) -> None:
        node = self.entry(entry_id)
        if node.cpu_lease is not None:
            raise RuntimeError("prefix entry already has a CPU lease")
        owner = self._entry_id_by_cpu_lease.get(cpu_lease)
        if owner is not None:
            raise RuntimeError(f"CPU lease {cpu_lease} already indexes another prefix")
        node.cpu_lease = cpu_lease
        self._entry_id_by_cpu_lease[cpu_lease] = entry_id

    def _detach_cpu_lease(self, entry_id: PrefixEntryId) -> HostLease:
        node = self.entry(entry_id)
        cpu_lease = node.cpu_lease
        if cpu_lease is None:
            raise RuntimeError("prefix entry has no CPU lease")
        if self._entry_id_by_cpu_lease.get(cpu_lease) != entry_id:
            raise RuntimeError("block prefix tree CPU lease mapping is inconsistent")
        del self._entry_id_by_cpu_lease[cpu_lease]
        node.cpu_lease = None
        return cpu_lease

    def _discard_entry(self, entry_id: PrefixEntryId) -> None:
        node = self.entry(entry_id)
        if node.children:
            raise RuntimeError("cannot discard a non-leaf prefix entry")
        if node.gpu_lease is not None or node.cpu_lease is not None:
            raise RuntimeError("cannot discard a resident prefix entry")
        if node.active_transfer_id is not None:
            raise RuntimeError("cannot discard a transferring prefix entry")
        if node.restore_waiters:
            raise RuntimeError("cannot discard a prefix entry with restore waiters")
        parent = node.parent
        siblings = (
            parent.children
            if parent is not None
            else self._roots[node.namespace]
        )
        if siblings.get(node.block_tokens) is not node:
            raise RuntimeError("block prefix tree parent/child mapping is inconsistent")
        del siblings[node.block_tokens]
        del self._entries_by_id[entry_id]
        if node.parent is None and not siblings:
            del self._roots[node.namespace]
        if (
            parent is not None
            and not parent.children
            and parent.gpu_lease is None
            and parent.cpu_lease is None
            and parent.active_transfer_id is None
        ):
            self._discard_entry(parent.entry_id)

    def evict_leaf(
        self,
        protected: set[GpuLease] | None = None,
    ) -> GpuLease | None:
        protected = protected or set()
        deferred: list[tuple[int, PrefixEntryId, _PrefixEntry]] = []
        while self._eviction_heap:
            entry = heapq.heappop(self._eviction_heap)
            stamp, _, node = entry
            gpu_lease = node.gpu_lease
            if (
                not self._is_indexed(node)
                or node.last_access != stamp
                or gpu_lease is None
                or node.restore_waiters
            ):
                continue
            if gpu_lease in protected:
                deferred.append(entry)
                continue
            if node.active_transfer_id is not None:
                deferred.append(entry)
                continue
            if node.children and self._has_gpu_descendant(node):
                deferred.append(entry)
                continue
            parent = node.parent
            self._detach_gpu_lease(node.entry_id)
            if (
                not node.children
                and node.cpu_lease is None
                and node.active_transfer_id is None
            ):
                self._discard_entry(node.entry_id)
            if (
                parent is not None
                and not parent.children
                and parent.gpu_lease is not None
            ):
                self._push_eviction_candidate(parent)
            for candidate in deferred:
                heapq.heappush(self._eviction_heap, candidate)
            return gpu_lease
        for candidate in deferred:
            heapq.heappush(self._eviction_heap, candidate)
        return None

    @staticmethod
    def _has_gpu_descendant(node: _PrefixEntry) -> bool:
        pending = list(node.children.values())
        while pending:
            child = pending.pop()
            if child.gpu_lease is not None:
                return True
            pending.extend(child.children.values())
        return False

    def clear(
        self,
    ) -> tuple[int, tuple[GpuLease, ...], tuple[HostLease, ...]]:
        if any(
            node.active_transfer_id is not None
            for node in self._entries_by_id.values()
        ):
            raise RuntimeError("cannot clear prefix entries with active transfers")
        removed_count = len(self._entries_by_id)
        removed_gpu = tuple(self._entry_id_by_gpu_lease)
        removed_cpu = tuple(self._entry_id_by_cpu_lease)
        self._roots.clear()
        self._entries_by_id.clear()
        self._entry_id_by_gpu_lease.clear()
        self._entry_id_by_cpu_lease.clear()
        self._eviction_heap.clear()
        return removed_count, removed_gpu, removed_cpu

    def _touch(self, node: _PrefixEntry) -> None:
        self._clock += 1
        node.last_access = self._clock
        self._push_eviction_candidate(node)

    def _is_indexed(self, node: _PrefixEntry) -> bool:
        if self._entries_by_id.get(node.entry_id) is not node:
            return False
        if (
            node.gpu_lease is not None
            and self._entry_id_by_gpu_lease.get(node.gpu_lease) != node.entry_id
        ):
            return False
        return not (
            node.cpu_lease is not None
            and self._entry_id_by_cpu_lease.get(node.cpu_lease) != node.entry_id
        )

    def _push_eviction_candidate(self, node: _PrefixEntry) -> None:
        heapq.heappush(
            self._eviction_heap,
            (node.last_access, node.entry_id, node),
        )


@dataclass(slots=True)
class CacheBlock:
    block_id: int
    generation: int = 0
    sequence_ref_count: int = 0
    cache_ref_count: int = 0
    pin_ref_count: int = 0
    transfer_pin_count: int = 0

    @property
    def ref_count(self) -> int:
        return (
            self.sequence_ref_count
            + self.cache_ref_count
            + self.pin_ref_count
            + self.transfer_pin_count
        )


class PrefixBlockManager:
    """TP=1 KV allocator with a published-Prompt Block Prefix Tree.

    ``Sequence.block_table`` remains the only request-level block table. Index
    entries own cache residency references to immutable physical generations.
    """

    def __init__(
        self,
        num_blocks: int,
        block_size: int,
        *,
        default_namespace: Hashable | None = None,
        pinned_kv_pool: PinnedKVPool | None = None,
    ):
        if num_blocks <= 0:
            raise ValueError("num_blocks must be positive")
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        self.block_size = block_size
        self.blocks = [CacheBlock(block_id) for block_id in range(num_blocks)]
        self.free_block_ids: deque[int] = deque(range(num_blocks))
        self._prefix_tree = _BlockPrefixTree(block_size)
        self.default_namespace = default_namespace
        self.pinned_kv_pool = pinned_kv_pool
        self._cow_ids = count(1)
        self._pending_cows: dict[int, _COWTransaction] = {}
        self._transfer_ids = count(1)
        self._pending_transfers: dict[int, _TransferTransaction] = {}
        self._restore_recompute: set[Hashable] = set()
        self._restore_claim_entries: dict[Hashable, set[PrefixEntryId]] = {}
        self._cpu_clock = 0
        self._tier_stats = TierCacheStats()

    def tier_snapshot(self) -> dict[str, object]:
        """Return a fixed-label, side-effect-free two-tier cache snapshot.

        Physical-page gauges and reference totals overlap and must not be added.
        """

        pool = self.pinned_kv_pool
        if pool is None:
            return {"enabled": False}

        entries = tuple(self._prefix_tree._entries_by_id.values())
        gpu_entries = tuple(e for e in entries if e.gpu_lease is not None)
        cpu_entries = tuple(e for e in entries if e.cpu_lease is not None)
        pending = dict.fromkeys((
            "d2h_prepared", "d2h_submitted",
            "h2d_prepared", "h2d_submitted",
        ), 0)
        active_restore_waiters = 0
        for transaction in self._pending_transfers.values():
            action = transaction.action
            prefix = "d2h" if action.kind is KVTransferKind.D2H else "h2d"
            state = "submitted" if transaction.submitted else "prepared"
            pending[f"{prefix}_{state}"] += 1
            if action.kind is KVTransferKind.H2D:
                entry = self._prefix_tree._entries_by_id.get(action.entry_id)
                if (
                    entry is not None
                    and entry.active_transfer_id == action.transfer_id
                ):
                    active_restore_waiters += len(entry.restore_waiters)

        bytes_per_token = pool.page_bytes // self.block_size
        def payload(residents) -> int:
            return bytes_per_token * sum(
                len(entry.block_tokens) for entry in residents
            )
        waiter_count = sum(len(entry.restore_waiters) for entry in entries)
        used_cpu_pages = pool.num_slots - pool.num_free_slots
        residency_refs, transfer_refs = pool.ref_totals()
        gpu = {
            "capacity_pages": len(self.blocks),
            "used_pages": len(self.blocks) - len(self.free_block_ids),
            "free_pages": len(self.free_block_ids),
            "resident_pages": len(gpu_entries),
            "valid_payload_bytes": payload(gpu_entries),
        }
        for total, pages, attribute in (
            ("sequence_refs", "sequence_ref_pages", "sequence_ref_count"),
            ("cache_refs", "cache_ref_pages", "cache_ref_count"),
            ("cow_pins", "cow_pin_pages", "pin_ref_count"),
            ("transfer_pins", "transfer_pin_pages", "transfer_pin_count"),
        ):
            refs = tuple(getattr(block, attribute) for block in self.blocks)
            gpu[total], gpu[pages] = sum(refs), sum(bool(ref) for ref in refs)
        return self._tier_stats.snapshot(
            gpu=gpu,
            cpu={
                "capacity_pages": pool.num_slots,
                "used_pages": used_cpu_pages,
                "free_pages": pool.num_free_slots,
                "resident_pages": len(cpu_entries),
                "residency_refs": residency_refs,
                "transfer_pins": transfer_refs,
                "capacity_bytes": pool.capacity_bytes,
                "used_bytes": used_cpu_pages * pool.page_bytes,
                "valid_payload_bytes": payload(cpu_entries),
                "inflight_transfers": pool.inflight_transfers,
                "inflight_bytes": pool.inflight_bytes,
                "max_inflight_transfers": pool.max_inflight_transfers,
                "max_inflight_bytes": pool.max_inflight_bytes,
            },
            pending=pending,
            restore={
                "single_flights": (
                    pending["h2d_prepared"] + pending["h2d_submitted"]
                ),
                "waiters": waiter_count,
                "active_waiters": active_restore_waiters,
                "ready_waiters": waiter_count - active_restore_waiters,
            },
        )

    def record_materialization_decision(
        self,
        decision: MaterializationDecision,
    ) -> None:
        if self.pinned_kv_pool is not None:
            self._tier_stats.record_decision(decision)

    def record_h2d_observation(
        self,
        byte_count: int,
        duration_us: int,
        estimate_per_second: int,
    ) -> None:
        if self.pinned_kv_pool is not None:
            self._tier_stats.record_observation(
                False,
                byte_count,
                duration_us,
                estimate_per_second,
            )

    def record_prefill_observation(
        self,
        token_count: int,
        duration_us: int,
        estimate_per_second: int,
    ) -> None:
        if self.pinned_kv_pool is not None:
            self._tier_stats.record_observation(
                True,
                token_count,
                duration_us,
                estimate_per_second,
            )

    def record_readonly_observation(
        self,
        context_tokens: int,
        duration_us: int,
        estimate_us: int,
    ) -> None:
        if self.pinned_kv_pool is not None:
            self._tier_stats.record_readonly_observation(
                context_tokens,
                duration_us,
                estimate_us,
            )

    def _transfer_payload_bytes(self, action: KVTransferAction) -> int:
        pool = self._require_pinned_pool()
        return (
            pool.page_bytes * action.valid_tokens
            + self.block_size - 1
        ) // self.block_size

    def _record_transfer_prepared(self, action: KVTransferAction) -> None:
        self._tier_stats.record_transfer_prepared(
            action.kind,
            action.valid_tokens < self.block_size,
        )

    def _record_transfer_terminal(
        self,
        transaction: _TransferTransaction,
        outcome: str,
    ) -> None:
        if transaction.terminal_recorded:
            return
        action = transaction.action
        self._tier_stats.record_transfer_terminal(
            action.kind,
            outcome,
            self._transfer_payload_bytes(action),
        )
        transaction.terminal_recorded = True

    def _generation_of(self, block_id: int) -> int:
        return self.blocks[block_id].generation

    def _attach_gpu_lease(
        self,
        entry_id: PrefixEntryId,
        gpu_lease: GpuLease,
    ) -> None:
        if self._prefix_tree.entry(entry_id).active_transfer_id is not None:
            raise RuntimeError("cannot attach a GPU lease during a transfer")
        block_id, generation = gpu_lease
        if self._generation_of(block_id) != generation:
            raise RuntimeError("cannot attach a stale GPU lease")
        self._prefix_tree._attach_gpu_lease(entry_id, gpu_lease)
        try:
            self._retain(block_id, "cache_ref_count", generation)
        except BaseException:
            self._prefix_tree._detach_gpu_lease(entry_id)
            raise

    def _detach_gpu_lease(self, entry_id: PrefixEntryId) -> GpuLease:
        entry = self._prefix_tree.entry(entry_id)
        if entry.active_transfer_id is not None:
            raise RuntimeError("cannot detach a GPU lease during a transfer")
        gpu_lease = self._resolve_gpu_lease(entry_id)
        block_id, generation = gpu_lease
        if self.blocks[block_id].cache_ref_count <= 0:
            raise RuntimeError("GPU lease has no cache residency reference")
        self._prefix_tree._detach_gpu_lease(entry_id)
        self._release(block_id, "cache_ref_count", generation)
        return gpu_lease

    def _attach_cpu_lease(
        self,
        entry_id: PrefixEntryId,
        cpu_lease: HostLease,
    ) -> None:
        if self._prefix_tree.entry(entry_id).active_transfer_id is not None:
            raise RuntimeError("cannot attach a CPU lease during a transfer")
        self._prefix_tree._attach_cpu_lease(entry_id, cpu_lease)
        self._touch_cpu_entry(self._prefix_tree.entry(entry_id))

    def _detach_cpu_lease(self, entry_id: PrefixEntryId) -> HostLease:
        entry = self._prefix_tree.entry(entry_id)
        if entry.active_transfer_id is not None:
            raise RuntimeError("cannot detach a CPU lease during a transfer")
        if entry.restore_waiters:
            raise RuntimeError("cannot detach a CPU lease with restore waiters")
        return self._prefix_tree._detach_cpu_lease(entry_id)

    def _discard_entry(self, entry_id: PrefixEntryId) -> None:
        self._prefix_tree._discard_entry(entry_id)

    def _touch_cpu_entry(self, entry: _PrefixEntry) -> None:
        if entry.cpu_lease is None:
            raise RuntimeError("cannot touch a non-resident CPU prefix entry")
        self._cpu_clock += 1
        entry.cpu_last_access = self._cpu_clock

    def _resolve_gpu_lease(self, entry_id: PrefixEntryId) -> GpuLease:
        gpu_lease = self._prefix_tree.entry(entry_id).gpu_lease
        if gpu_lease is None:
            raise RuntimeError("prefix entry is not GPU-resident")
        block_id, generation = gpu_lease
        if self._generation_of(block_id) != generation:
            raise RuntimeError("prefix entry has a stale GPU lease")
        return gpu_lease

    def prepare_offload(self, entry_id: PrefixEntryId) -> KVTransferAction | None:
        """Reserve and pin one cache-only GPU entry for a future D2H copy."""

        pool = self.pinned_kv_pool
        if pool is None:
            return None
        entry = self._prefix_tree.entry(entry_id)
        if (
            entry.gpu_lease is None
            or entry.cpu_lease is not None
            or entry.active_transfer_id is not None
            or entry.restore_waiters
        ):
            return None
        gpu_lease = self._resolve_gpu_lease(entry_id)
        block_id, generation = gpu_lease
        block = self.blocks[block_id]
        if (
            block.sequence_ref_count
            or block.pin_ref_count
            or block.transfer_pin_count
            or block.cache_ref_count != 1
        ):
            return None
        valid_tokens = len(entry.block_tokens)
        if not 0 < valid_tokens <= self.block_size:
            raise RuntimeError("prefix entry has an invalid valid-token extent")
        if valid_tokens < self.block_size and entry.children:
            raise RuntimeError("a partial prefix entry cannot have children")

        cpu_lease = pool.try_reserve()
        if cpu_lease is None:
            self._tier_stats.host_backpressure += 1
        if (
            cpu_lease is None
            and pool.num_free_slots == 0
            and pool.has_transfer_credit
            and self.reclaim_cpu_cache_slot()
        ):
            cpu_lease = pool.try_reserve()
        if cpu_lease is None:
            return None
        action = KVTransferAction(
            transfer_id=next(self._transfer_ids),
            kind=KVTransferKind.D2H,
            entry_id=entry.entry_id,
            entry_epoch=entry.entry_epoch,
            gpu_lease=gpu_lease,
            cpu_lease=cpu_lease,
            valid_tokens=valid_tokens,
        )
        try:
            self._retain(block_id, "transfer_pin_count", generation)
            entry.active_transfer_id = action.transfer_id
            self._pending_transfers[action.transfer_id] = _TransferTransaction(
                action
            )
        except BaseException:
            self._pending_transfers.pop(action.transfer_id, None)
            if entry.active_transfer_id == action.transfer_id:
                entry.active_transfer_id = None
            if block.transfer_pin_count:
                self._release(block_id, "transfer_pin_count", generation)
            if pool.refs(cpu_lease) == (0, 1):
                pool.rollback_reservation(cpu_lease)
            raise
        self._record_transfer_prepared(action)
        return action

    def has_pending_transfers(self) -> bool:
        return bool(self._pending_transfers)

    def pending_transfer_state(
        self,
        action: KVTransferAction,
    ) -> str | None:
        transaction = self._pending_transfers.get(action.transfer_id)
        if transaction is None:
            return None
        if transaction.action != action:
            raise RuntimeError("KV transfer action identity does not match")
        return "submitted" if transaction.submitted else "prepared"

    def restore_waiters(
        self,
        action: KVTransferAction,
    ) -> tuple[Hashable, ...]:
        """Snapshot waiters of one still-valid H2D transaction."""

        transaction = self._transfer_transaction(action)
        if transaction.action.kind is not KVTransferKind.H2D:
            raise ValueError("only an H2D transfer has restore waiters")
        entry = self._validate_restore(action)
        return tuple(entry.restore_waiters)

    def prepare_allocation_offload(
        self,
        seq: Sequence,
    ) -> KVTransferAction | None:
        """Prepare a cold victim without displacing this request's GPU match."""

        entry_ids, _ = self._match_sequence_gpu_prefix(
            seq,
            touch=False,
        )
        protected = {
            gpu_lease
            for entry_id in entry_ids
            if (gpu_lease := self._prefix_tree.entry(entry_id).gpu_lease)
            is not None
        }
        return self.prepare_pressure_offload(protected=protected)

    def prepare_pressure_offload(
        self,
        *,
        protected: set[GpuLease] | None = None,
    ) -> KVTransferAction | None:
        """Reserve one cold cache-only GPU page for pressure-driven D2H."""

        if self.pinned_kv_pool is None:
            return None
        entry = self._cold_gpu_cache_entry(
            require_cpu_residency=False,
            protected=protected,
        )
        return None if entry is None else self.prepare_offload(entry.entry_id)

    def reclaim_cpu_cache_slot(self) -> bool:
        """Release the coldest safe CPU-resident logical leaf."""

        pool = self.pinned_kv_pool
        if pool is None:
            return False
        entry = self._cold_cpu_cache_entry()
        if entry is None:
            return False
        cpu_lease = entry.cpu_lease
        if cpu_lease is None or pool.refs(cpu_lease) != (1, 0):
            raise RuntimeError("CPU reclamation victim is no longer exclusive")

        try:
            pool.release_residency(cpu_lease)
            self._prefix_tree._detach_cpu_lease(entry.entry_id)
        except BaseException as reclaim_error:
            try:
                self._converge_cpu_reclaim(entry, cpu_lease, pool)
            except BaseException as cleanup_error:
                self._record_cpu_eviction_if_removed(
                    entry,
                    cpu_lease,
                    pool,
                )
                raise cleanup_error from reclaim_error
            self._record_cpu_eviction_if_removed(entry, cpu_lease, pool)
            raise
        self._tier_stats.cpu_evictions += 1
        self._discard_empty_leaf(entry)
        return True

    def _record_cpu_eviction_if_removed(
        self,
        entry: _PrefixEntry,
        cpu_lease: HostLease,
        pool: PinnedKVPool,
    ) -> bool:
        if (
            entry.cpu_lease == cpu_lease
            or self._prefix_tree._entry_id_by_cpu_lease.get(cpu_lease)
            == entry.entry_id
        ):
            return False
        try:
            pool.refs(cpu_lease)
        except RuntimeError:
            self._tier_stats.cpu_evictions += 1
            return True
        return False

    def _cold_cpu_cache_entry(self) -> _PrefixEntry | None:
        pool = self._require_pinned_pool()
        coldest = None
        for entry in self._prefix_tree._entries_by_id.values():
            cpu_lease = entry.cpu_lease
            if (
                cpu_lease is None
                or entry.children
                or entry.active_transfer_id is not None
                or entry.restore_waiters
                or pool.refs(cpu_lease) != (1, 0)
            ):
                continue
            if (
                coldest is None
                or (entry.cpu_last_access, entry.entry_id)
                < (coldest.cpu_last_access, coldest.entry_id)
            ):
                coldest = entry
        return coldest

    def _converge_cpu_reclaim(
        self,
        entry: _PrefixEntry,
        cpu_lease: HostLease,
        pool: PinnedKVPool,
    ) -> None:
        try:
            refs = pool.refs(cpu_lease)
        except RuntimeError:
            refs = None
        owner = self._prefix_tree._entry_id_by_cpu_lease.get(cpu_lease)
        if entry.cpu_lease not in (None, cpu_lease):
            raise RuntimeError("CPU reclaim replaced the entry lease")
        if owner not in (None, entry.entry_id):
            raise RuntimeError("CPU reclaim replaced the lease owner")
        if refs is not None:
            if refs != (1, 0):
                raise RuntimeError("CPU reclaim left invalid host references")
            if entry.cpu_lease != cpu_lease or owner != entry.entry_id:
                raise RuntimeError("CPU reclaim detached a live host lease")
            return
        if entry.cpu_lease == cpu_lease:
            entry.cpu_lease = None
        if owner == entry.entry_id:
            del self._prefix_tree._entry_id_by_cpu_lease[cpu_lease]
        self._discard_empty_leaf(entry)

    def _discard_empty_leaf(self, entry: _PrefixEntry) -> None:
        if (
            not entry.children
            and entry.gpu_lease is None
            and entry.cpu_lease is None
            and entry.active_transfer_id is None
            and not entry.restore_waiters
            and self._prefix_tree._entries_by_id.get(entry.entry_id) is entry
        ):
            self._discard_entry(entry.entry_id)

    def drop_pressure_gpu_cache(
        self,
        *,
        protected: set[GpuLease] | None = None,
        free_blocks: int = 1,
    ) -> int:
        """Synchronously drop GPU-only cache copies until a target is free."""

        target = min(max(free_blocks, 0), len(self.blocks))
        dropped = 0
        tier_enabled = self.pinned_kv_pool is not None
        while len(self.free_block_ids) < target:
            entry = self._cold_gpu_cache_entry(
                require_cpu_residency=False,
                protected=protected,
            )
            if entry is None:
                break
            gpu_lease = entry.gpu_lease
            try:
                self._detach_gpu_lease(entry.entry_id)
            except BaseException:
                if tier_enabled:
                    self._record_gpu_eviction_if_removed(entry, gpu_lease)
                raise
            if tier_enabled:
                self._tier_stats.gpu_evictions += 1
            self._discard_empty_leaf(entry)
            dropped += 1
        if tier_enabled and len(self.free_block_ids) < target:
            self._tier_stats.gpu_backpressure += 1
        return dropped

    def drop_allocation_gpu_cache(self, seq: Sequence) -> int:
        """Drop unprotected GPU-only cache pages blocking one allocation."""

        entry_ids, matched_tokens = self._match_sequence_gpu_prefix(
            seq,
            touch=False,
        )
        full_blocks = matched_tokens // self.block_size
        protected = {
            self._resolve_gpu_lease(entry_id) for entry_id in entry_ids
        }
        return self.drop_pressure_gpu_cache(
            protected=protected,
            free_blocks=seq.num_blocks - full_blocks,
        )

    def drop_offloaded_gpu(self, action: KVTransferAction) -> bool:
        """Detach a completed dual-resident copy only when it frees the page."""

        if action.kind is not KVTransferKind.D2H:
            raise ValueError("only a completed D2H action can drop a GPU copy")
        entry = self._prefix_tree.entry(action.entry_id)
        if (
            entry.entry_epoch != action.entry_epoch
            or entry.cpu_lease != action.cpu_lease
            or entry.gpu_lease != action.gpu_lease
            or entry.active_transfer_id is not None
            or entry.restore_waiters
            or self._prefix_tree._has_gpu_descendant(entry)
        ):
            return False
        block_id, generation = entry.gpu_lease
        block = self.blocks[block_id]
        if (
            block.generation != generation
            or block.sequence_ref_count
            or block.pin_ref_count
            or block.transfer_pin_count
            or block.cache_ref_count != 1
        ):
            return False
        gpu_lease = entry.gpu_lease
        try:
            self._detach_gpu_lease(action.entry_id)
        except BaseException:
            self._record_gpu_eviction_if_removed(entry, gpu_lease)
            raise
        self._tier_stats.gpu_evictions += 1
        return True

    def _record_gpu_eviction_if_removed(
        self,
        entry: _PrefixEntry,
        gpu_lease: GpuLease,
    ) -> bool:
        block_id, generation = gpu_lease
        block = self.blocks[block_id]
        removed = (
            entry.gpu_lease != gpu_lease
            and self._prefix_tree._entry_id_by_gpu_lease.get(gpu_lease)
            != entry.entry_id
            and block.generation == generation
            and block.cache_ref_count == 0
        )
        if removed:
            self._tier_stats.gpu_evictions += 1
        return removed

    def _cold_gpu_cache_entry(
        self,
        *,
        require_cpu_residency: bool,
        protected: set[GpuLease] | None = None,
    ) -> _PrefixEntry | None:
        protected = protected or set()
        coldest: _PrefixEntry | None = None
        gpu_subtrees: set[PrefixEntryId] = set()
        pending = [
            (entry, False)
            for roots in self._prefix_tree._roots.values()
            for entry in roots.values()
        ]
        while pending:
            entry, expanded = pending.pop()
            if not expanded:
                pending.append((entry, True))
                pending.extend((child, False) for child in entry.children.values())
                continue
            has_gpu_descendant = any(
                child.entry_id in gpu_subtrees
                for child in entry.children.values()
            )
            gpu_lease = entry.gpu_lease
            if gpu_lease is not None or has_gpu_descendant:
                gpu_subtrees.add(entry.entry_id)
            if (
                gpu_lease is None
                or gpu_lease in protected
                or (entry.cpu_lease is not None) != require_cpu_residency
                or entry.active_transfer_id is not None
                or entry.restore_waiters
                or has_gpu_descendant
            ):
                continue
            block_id, generation = gpu_lease
            block = self.blocks[block_id]
            if block.generation != generation or block.cache_ref_count != 1:
                raise RuntimeError(
                    "pressure victim has stale GPU residency metadata"
                )
            cache_only = (
                not block.sequence_ref_count
                and not block.pin_ref_count
                and not block.transfer_pin_count
            )
            if cache_only and (
                coldest is None
                or (entry.last_access, entry.entry_id)
                < (coldest.last_access, coldest.entry_id)
            ):
                coldest = entry
        return coldest

    def request_restore(
        self,
        entry_id: PrefixEntryId,
        waiter_id: Hashable,
    ) -> tuple[KVTransferAction | None, bool]:
        """Join or prepare one CPU-to-GPU restore without exposing its page."""

        pool = self.pinned_kv_pool
        if pool is None:
            return None, False
        entry = self._prefix_tree.entry(entry_id)
        if entry.gpu_lease is not None:
            return None, False
        if entry.active_transfer_id is not None:
            transaction = self._pending_transfers.get(entry.active_transfer_id)
            if (
                transaction is None
                or transaction.action.kind is not KVTransferKind.H2D
                or transaction.action.entry_id != entry_id
                or transaction.action.entry_epoch != entry.entry_epoch
            ):
                return None, False
            self._touch_cpu_entry(entry)
            joined = waiter_id not in entry.restore_waiters
            self._add_restore_waiter(entry, waiter_id)
            if joined:
                self._tier_stats.coalesced_waiters += 1
            return transaction.action, False
        if entry.cpu_lease is None:
            return None, False

        cpu_lease = entry.cpu_lease
        self._touch_cpu_entry(entry)
        if not pool.try_pin_for_transfer(cpu_lease):
            self._tier_stats.host_backpressure += 1
            return None, False
        gpu_lease = self._reserve_hidden_gpu_lease()
        if gpu_lease is None:
            pool.unpin_after_transfer(cpu_lease)
            return None, False
        action = KVTransferAction(
            transfer_id=next(self._transfer_ids),
            kind=KVTransferKind.H2D,
            entry_id=entry.entry_id,
            entry_epoch=entry.entry_epoch,
            gpu_lease=gpu_lease,
            cpu_lease=cpu_lease,
            valid_tokens=len(entry.block_tokens),
        )
        try:
            entry.active_transfer_id = action.transfer_id
            self._add_restore_waiter(entry, waiter_id)
            self._pending_transfers[action.transfer_id] = _TransferTransaction(
                action
            )
        except BaseException:
            self._pending_transfers.pop(action.transfer_id, None)
            if waiter_id in entry.restore_waiters:
                self._remove_restore_waiter(entry, waiter_id)
            if entry.active_transfer_id == action.transfer_id:
                entry.active_transfer_id = None
            self._release(
                gpu_lease[0], "transfer_pin_count", gpu_lease[1]
            )
            pool.unpin_after_transfer(cpu_lease)
            raise
        self._record_transfer_prepared(action)
        self._tier_stats.restore_leaders += 1
        return action, True

    def request_sequence_restore(
        self,
        seq: Sequence,
    ) -> tuple[KVTransferAction | None, bool]:
        """Restore the first CPU-resident page beyond a Sequence's GPU frontier."""

        if self.pinned_kv_pool is None:
            return None, False
        if seq.seq_id in self._restore_recompute:
            return None, False
        candidate = self._sequence_restore_entry(seq)
        if candidate is None:
            return None, False
        entry, matched_width, _ = candidate
        if entry.active_transfer_id is not None:
            if (
                matched_width < self.block_size
                and not self._admit_partial_restore(
                    seq,
                    source_reserved=True,
                )
            ):
                self._choose_prefix_recompute(seq)
                return None, False
            return self.request_restore(entry.entry_id, seq.seq_id)
        if self.has_pending_transfers():
            return None, False
        if (
            matched_width < self.block_size
            and not self._admit_partial_restore(seq)
        ):
            self._choose_prefix_recompute(seq)
            return None, False
        return self.request_restore(entry.entry_id, seq.seq_id)

    def sequence_needs_restore(self, seq: Sequence) -> bool:
        return (
            self.pinned_kv_pool is not None
            and seq.seq_id not in self._restore_recompute
            and self._sequence_restore_entry(seq) is not None
        )

    def sequence_materialization_cost(
        self,
        seq: Sequence,
    ) -> tuple[int, int, bool, bool] | None:
        """Return H2D cost inputs and whether restore finishes the Prompt."""

        pool = self.pinned_kv_pool
        if seq.seq_id in self._restore_recompute:
            return None
        candidate = self._sequence_restore_entry(seq)
        if pool is None or candidate is None:
            return None
        entry, matched_width, finishes_prompt = candidate
        restore_bytes = (
            pool.page_bytes * len(entry.block_tokens) + self.block_size - 1
        ) // self.block_size
        transaction = self._pending_transfers.get(entry.active_transfer_id)
        active_h2d = bool(
            transaction is not None
            and transaction.action.kind is KVTransferKind.H2D
            and transaction.action.entry_id == entry.entry_id
            and transaction.action.entry_epoch == entry.entry_epoch
        )
        return restore_bytes, matched_width, active_h2d, finishes_prompt

    def cancel_sequence_restores(self, seq: Sequence) -> int:
        if self.pinned_kv_pool is None:
            return 0
        cancelled = 0
        for entry_id in tuple(
            self._restore_claim_entries.get(seq.seq_id, ())
        ):
            if self.cancel_restore_waiter(entry_id, seq.seq_id):
                cancelled += 1
        return cancelled

    def _sequence_restore_entry(
        self,
        seq: Sequence,
    ) -> tuple[_PrefixEntry, int, bool] | None:
        entry_ids, logical_tokens = self._prefix_tree.match_entries(
            seq.prompt_token_ids,
            self.default_namespace,
            touch=False,
        )
        remaining = logical_tokens
        for entry_id in entry_ids:
            entry = self._prefix_tree.entry(entry_id)
            width = min(len(entry.block_tokens), remaining)
            if width <= 0:
                break
            remaining -= width
            gpu_lease = entry.gpu_lease
            if gpu_lease is not None:
                block_id, generation = gpu_lease
                if self._generation_of(block_id) == generation:
                    continue
                return None
            if entry.cpu_lease is None:
                return None
            consumed = logical_tokens - remaining
            finishes_prompt = (
                consumed == seq.num_prompt_tokens
                and seq.num_tokens == seq.num_prompt_tokens
            )
            return entry, width, finishes_prompt
        return None

    def _admit_partial_restore(
        self,
        seq: Sequence,
        *,
        source_reserved: bool = False,
    ) -> bool:
        entry_ids, matched_tokens = self._match_gpu_prefix(
            seq.prompt_token_ids,
            self.default_namespace,
            touch=False,
        )
        full_blocks, partial_tokens = divmod(
            matched_tokens, self.block_size
        )
        if partial_tokens:
            raise RuntimeError(
                "a CPU restore cannot follow a partial GPU prefix"
            )
        required_free = (
            seq.num_blocks
            - full_blocks
            + (0 if source_reserved else 1)
        )
        protected = {
            self._resolve_gpu_lease(entry_id) for entry_id in entry_ids
        }
        self.evict_cached_blocks_until_free(
            required_free,
            protected=protected,
        )
        return len(self.free_block_ids) >= required_free

    def _choose_prefix_recompute(self, seq: Sequence) -> None:
        self.cancel_sequence_restores(seq)
        self._restore_recompute.add(seq.seq_id)

    def choose_sequence_recompute(self, seq: Sequence) -> bool:
        """Make an explicit request-local CPU-prefix fallback decision."""

        changed = seq.seq_id not in self._restore_recompute
        self._choose_prefix_recompute(seq)
        return changed

    def cancel_restore_waiter(
        self,
        entry_id: PrefixEntryId,
        waiter_id: Hashable,
    ) -> bool:
        entry = self._prefix_tree.entry(entry_id)
        if waiter_id not in entry.restore_waiters:
            return False
        self._remove_restore_waiter(entry, waiter_id)
        transfer_id = entry.active_transfer_id
        if transfer_id is None or entry.restore_waiters:
            return True
        transaction = self._pending_transfers.get(transfer_id)
        if (
            transaction is not None
            and transaction.action.kind is KVTransferKind.H2D
            and not transaction.submitted
        ):
            self.abort_prepared_transfer(transaction.action)
        return True

    def _add_restore_waiter(
        self,
        entry: _PrefixEntry,
        waiter_id: Hashable,
    ) -> None:
        if waiter_id in entry.restore_waiters:
            claims = self._restore_claim_entries.get(waiter_id)
            if claims is None or entry.entry_id not in claims:
                raise RuntimeError("restore waiter index is inconsistent")
            return
        try:
            entry.restore_waiters[waiter_id] = None
            claims = self._restore_claim_entries.setdefault(
                waiter_id, set()
            )
            claims.add(entry.entry_id)
        except BaseException:
            entry.restore_waiters.pop(waiter_id, None)
            claims = self._restore_claim_entries.get(waiter_id)
            if claims is not None:
                claims.discard(entry.entry_id)
                if not claims:
                    self._restore_claim_entries.pop(waiter_id, None)
            raise

    def _remove_restore_waiter(
        self,
        entry: _PrefixEntry,
        waiter_id: Hashable,
    ) -> None:
        claims = self._restore_claim_entries.get(waiter_id)
        if claims is None or entry.entry_id not in claims:
            raise RuntimeError("restore waiter index is inconsistent")
        del entry.restore_waiters[waiter_id]
        claims.remove(entry.entry_id)
        if not claims:
            del self._restore_claim_entries[waiter_id]

    def _clear_restore_waiters(self, entry: _PrefixEntry) -> None:
        for waiter_id in tuple(entry.restore_waiters):
            self._remove_restore_waiter(entry, waiter_id)

    def _reserve_hidden_gpu_lease(self) -> GpuLease | None:
        self.evict_cached_blocks_until_free(1)
        if not self.free_block_ids:
            return None
        block_id = self.free_block_ids.popleft()
        block = self.blocks[block_id]
        if block.ref_count:
            raise RuntimeError("free GPU KV block still has references")
        self._detach_gpu_residency_if_indexed((block_id, block.generation))
        block.generation += 1
        block.transfer_pin_count = 1
        return block_id, block.generation

    def mark_transfer_submitted(self, action: KVTransferAction) -> None:
        transaction = self._transfer_transaction(action)
        if transaction.submitted:
            raise RuntimeError("KV transfer was already submitted")
        self._validate_transfer(action)
        transaction.submitted = True

    def abort_prepared_transfer(self, action: KVTransferAction) -> None:
        transaction = self._transfer_transaction(action)
        if transaction.submitted:
            raise RuntimeError("cannot abort an already-submitted KV transfer")
        self._validate_transfer(action)
        try:
            if action.kind is KVTransferKind.D2H:
                self._rollback_offload(transaction)
            else:
                self._rollback_restore(transaction)
        except BaseException:
            if action.transfer_id not in self._pending_transfers:
                self._record_transfer_terminal(
                    transaction,
                    "cancel",
                )
            raise
        self._record_transfer_terminal(
            transaction,
            "cancel",
        )

    def complete_transfer(
        self,
        completion: KVTransferCompletion,
    ) -> bool | tuple[Hashable, ...]:
        """Commit a quiescent tier transfer or restore its source residency."""

        action = completion.action
        transaction = self._transfer_transaction(action)
        if not transaction.submitted:
            raise RuntimeError("cannot complete an unsubmitted KV transfer")
        try:
            if action.kind is KVTransferKind.H2D:
                result = self._complete_restore(transaction, completion)
            else:
                result = self._complete_offload(transaction, completion)
        except BaseException:
            if action.transfer_id not in self._pending_transfers:
                self._record_transfer_terminal(
                    transaction,
                    "failure",
                )
            raise
        self._record_transfer_terminal(
            transaction,
            (
                "success"
                if completion.succeeded
                else "failure"
            ),
        )
        return result

    def _complete_offload(
        self,
        transaction: _TransferTransaction,
        completion: KVTransferCompletion,
    ) -> bool:
        action = transaction.action
        try:
            entry = self._validate_offload(action)
        except BaseException as stale_error:
            self._cleanup_stale_offload(transaction)
            self._record_transfer_terminal(
                transaction,
                "stale",
            )
            raise RuntimeError("stale D2H completion was rejected") from stale_error

        if not completion.succeeded:
            self._rollback_offload(transaction)
            return False

        pool = self._require_pinned_pool()
        try:
            pool.commit_reservation(action.cpu_lease)
            self._prefix_tree._attach_cpu_lease(
                action.entry_id, action.cpu_lease
            )
            self._release(
                action.gpu_lease[0],
                "transfer_pin_count",
                action.gpu_lease[1],
            )
            entry.active_transfer_id = None
            del self._pending_transfers[action.transfer_id]
        except BaseException:
            self._converge_offload_commit(transaction, entry)
            raise
        self._touch_cpu_entry(entry)
        return True

    def _converge_offload_commit(
        self,
        transaction: _TransferTransaction,
        entry: _PrefixEntry,
    ) -> None:
        """Settle a partially applied D2H commit from observable ownership."""

        action = transaction.action
        pool = self._require_pinned_pool()
        refs = pool.refs(action.cpu_lease)
        cpu_owner = self._prefix_tree._entry_id_by_cpu_lease.get(
            action.cpu_lease
        )
        if entry.cpu_lease not in (None, action.cpu_lease):
            raise RuntimeError("failed D2H commit replaced the entry CPU lease")
        if cpu_owner not in (None, action.entry_id):
            raise RuntimeError("failed D2H commit replaced the CPU lease owner")
        cpu_attached = (
            entry.cpu_lease == action.cpu_lease
            and cpu_owner == action.entry_id
        )
        if cpu_attached and refs == (1, 0):
            self._settle_offload_gpu_pin(action)
        else:
            if entry.cpu_lease == action.cpu_lease:
                entry.cpu_lease = None
            if cpu_owner == action.entry_id:
                del self._prefix_tree._entry_id_by_cpu_lease[action.cpu_lease]
            if refs == (0, 1):
                pool.rollback_reservation(action.cpu_lease)
            elif refs == (1, 0):
                pool.release_residency(action.cpu_lease)
            else:
                raise RuntimeError(
                    "failed D2H commit left invalid host references"
                )
            self._settle_offload_gpu_pin(action)
        if entry.active_transfer_id == action.transfer_id:
            entry.active_transfer_id = None
        elif entry.active_transfer_id is not None:
            raise RuntimeError("failed D2H commit replaced the active transfer")
        self._pending_transfers.pop(action.transfer_id, None)
        if (
            entry.cpu_lease == action.cpu_lease
            and self._prefix_tree._entry_id_by_cpu_lease.get(
                action.cpu_lease
            ) == action.entry_id
        ):
            self._touch_cpu_entry(entry)

    def _settle_offload_gpu_pin(self, action: KVTransferAction) -> None:
        block_id, generation = action.gpu_lease
        block = self.blocks[block_id]
        if (
            block.generation != generation
            or block.transfer_pin_count not in (0, 1)
        ):
            raise RuntimeError("failed D2H commit left invalid GPU references")
        if block.transfer_pin_count:
            block.transfer_pin_count = 0
            self._release_if_unreferenced(block)

    def _transfer_transaction(
        self,
        action: KVTransferAction,
    ) -> _TransferTransaction:
        transaction = self._pending_transfers.get(action.transfer_id)
        if transaction is None:
            raise RuntimeError("KV transfer transaction is not pending")
        if transaction.action != action:
            raise RuntimeError("KV transfer action identity does not match")
        return transaction

    def _validate_transfer(self, action: KVTransferAction) -> _PrefixEntry:
        if action.kind is KVTransferKind.D2H:
            return self._validate_offload(action)
        if action.kind is KVTransferKind.H2D:
            return self._validate_restore(action)
        raise RuntimeError("unknown KV transfer kind")

    def _validate_offload(self, action: KVTransferAction) -> _PrefixEntry:
        pool = self._require_pinned_pool()
        entry = self._prefix_tree.entry(action.entry_id)
        if (
            entry.entry_epoch != action.entry_epoch
            or entry.gpu_lease != action.gpu_lease
            or entry.cpu_lease is not None
            or entry.active_transfer_id != action.transfer_id
            or len(entry.block_tokens) != action.valid_tokens
        ):
            raise RuntimeError("D2H entry identity changed")
        block_id, generation = action.gpu_lease
        block = self.blocks[block_id]
        if block.generation != generation or block.transfer_pin_count <= 0:
            raise RuntimeError("D2H GPU lease or transfer pin is stale")
        if pool.refs(action.cpu_lease) != (0, 1):
            raise RuntimeError("D2H CPU reservation is stale")
        return entry

    def _rollback_offload(self, transaction: _TransferTransaction) -> None:
        action = transaction.action
        entry = self._validate_offload(action)
        pool = self._require_pinned_pool()
        pool.rollback_reservation(action.cpu_lease)
        self._release(
            action.gpu_lease[0],
            "transfer_pin_count",
            action.gpu_lease[1],
        )
        entry.active_transfer_id = None
        del self._pending_transfers[action.transfer_id]

    def _cleanup_stale_offload(
        self,
        transaction: _TransferTransaction,
    ) -> None:
        """Release only resources still owned by a completed stale action."""

        action = transaction.action
        pool = self._require_pinned_pool()
        try:
            if pool.refs(action.cpu_lease) == (0, 1):
                pool.rollback_reservation(action.cpu_lease)
        except (IndexError, RuntimeError):
            pass
        block_id, generation = action.gpu_lease
        if 0 <= block_id < len(self.blocks):
            block = self.blocks[block_id]
            if block.generation == generation and block.transfer_pin_count > 0:
                self._release(block_id, "transfer_pin_count", generation)
        entry = self._prefix_tree._entries_by_id.get(action.entry_id)
        if entry is not None and entry.active_transfer_id == action.transfer_id:
            entry.active_transfer_id = None
        del self._pending_transfers[action.transfer_id]

    def _complete_restore(
        self,
        transaction: _TransferTransaction,
        completion: KVTransferCompletion,
    ) -> tuple[Hashable, ...]:
        action = transaction.action
        try:
            entry = self._validate_restore(action)
        except BaseException as stale_error:
            self._cleanup_stale_restore(transaction)
            self._record_transfer_terminal(
                transaction,
                "stale",
            )
            raise RuntimeError("stale H2D completion was rejected") from stale_error
        waiters = tuple(entry.restore_waiters)
        if not completion.succeeded:
            self._rollback_restore(transaction)
            return ()

        try:
            block_id, generation = action.gpu_lease
            self._retain(block_id, "cache_ref_count", generation)
            self._release(
                block_id,
                "transfer_pin_count",
                generation,
            )
            self._require_pinned_pool().unpin_after_transfer(
                action.cpu_lease
            )
            self._prefix_tree._attach_gpu_lease(
                action.entry_id, action.gpu_lease
            )
        except BaseException:
            self._rollback_restore_commit(transaction, entry)
            raise
        entry.active_transfer_id = None
        del self._pending_transfers[action.transfer_id]
        return waiters

    def _rollback_restore_commit(
        self,
        transaction: _TransferTransaction,
        entry: _PrefixEntry,
    ) -> None:
        """Converge any partially applied H2D publication to CPU-only."""

        action = transaction.action
        tree = self._prefix_tree
        mapped_entry_id = tree._entry_id_by_gpu_lease.get(action.gpu_lease)
        if mapped_entry_id not in (None, action.entry_id):
            raise RuntimeError("failed H2D commit aliased its GPU lease")
        if entry.gpu_lease not in (None, action.gpu_lease):
            raise RuntimeError("failed H2D commit replaced the entry GPU lease")
        if mapped_entry_id == action.entry_id:
            del tree._entry_id_by_gpu_lease[action.gpu_lease]
        if entry.gpu_lease == action.gpu_lease:
            entry.gpu_lease = None
        block_id, generation = action.gpu_lease
        block = self.blocks[block_id]
        if block.generation != generation:
            raise RuntimeError("failed H2D commit changed GPU generation")
        if block.cache_ref_count > 1 or block.transfer_pin_count > 1:
            raise RuntimeError("failed H2D commit left aliased GPU references")
        block.cache_ref_count = 0
        block.transfer_pin_count = 0
        self._release_if_unreferenced(block)

        pool = self._require_pinned_pool()
        refs = pool.refs(action.cpu_lease)
        if refs == (1, 1):
            pool.unpin_after_transfer(action.cpu_lease)
        elif refs != (1, 0):
            raise RuntimeError("failed H2D commit left invalid host references")
        entry.active_transfer_id = None
        self._clear_restore_waiters(entry)
        del self._pending_transfers[action.transfer_id]

    def _validate_restore(self, action: KVTransferAction) -> _PrefixEntry:
        pool = self._require_pinned_pool()
        entry = self._prefix_tree.entry(action.entry_id)
        if (
            entry.entry_epoch != action.entry_epoch
            or entry.gpu_lease is not None
            or entry.cpu_lease != action.cpu_lease
            or entry.active_transfer_id != action.transfer_id
            or len(entry.block_tokens) != action.valid_tokens
        ):
            raise RuntimeError("H2D entry identity changed")
        if pool.refs(action.cpu_lease) != (1, 1):
            raise RuntimeError("H2D CPU lease or transfer pin is stale")
        block_id, generation = action.gpu_lease
        if not 0 <= block_id < len(self.blocks):
            raise RuntimeError("H2D destination is outside the GPU cache")
        block = self.blocks[block_id]
        if (
            block.generation != generation
            or block.transfer_pin_count != 1
            or block.sequence_ref_count
            or block.cache_ref_count
            or block.pin_ref_count
            or action.gpu_lease in self._prefix_tree._entry_id_by_gpu_lease
        ):
            raise RuntimeError("H2D hidden GPU destination is stale or visible")
        return entry

    def _rollback_restore(self, transaction: _TransferTransaction) -> None:
        action = transaction.action
        entry = self._validate_restore(action)
        self._require_pinned_pool().unpin_after_transfer(action.cpu_lease)
        self._release(
            action.gpu_lease[0],
            "transfer_pin_count",
            action.gpu_lease[1],
        )
        entry.active_transfer_id = None
        self._clear_restore_waiters(entry)
        del self._pending_transfers[action.transfer_id]

    def _cleanup_stale_restore(
        self,
        transaction: _TransferTransaction,
    ) -> None:
        action = transaction.action
        pool = self._require_pinned_pool()
        try:
            if pool.refs(action.cpu_lease) == (1, 1):
                pool.unpin_after_transfer(action.cpu_lease)
        except (IndexError, RuntimeError):
            pass
        block_id, generation = action.gpu_lease
        if 0 <= block_id < len(self.blocks):
            block = self.blocks[block_id]
            if block.generation == generation and block.transfer_pin_count > 0:
                self._release(block_id, "transfer_pin_count", generation)
        entry = self._prefix_tree._entries_by_id.get(action.entry_id)
        if entry is not None and entry.active_transfer_id == action.transfer_id:
            entry.active_transfer_id = None
            self._clear_restore_waiters(entry)
        del self._pending_transfers[action.transfer_id]

    def _require_pinned_pool(self) -> PinnedKVPool:
        pool = self.pinned_kv_pool
        if pool is None:
            raise RuntimeError("a pinned KV pool is required for this transfer")
        return pool

    def _match_gpu_prefix(
        self,
        token_ids: TokenSequence[int],
        namespace: Hashable | None,
        *,
        touch: bool,
    ) -> tuple[tuple[PrefixEntryId, ...], int]:
        """Return only the contiguous GPU-ready part of a logical match."""

        entry_ids, logical_tokens = self._prefix_tree.match(
            token_ids,
            namespace,
            touch=touch,
        )
        ready: list[PrefixEntryId] = []
        ready_tokens = 0
        remaining = logical_tokens
        for entry_id in entry_ids:
            entry = self._prefix_tree.entry(entry_id)
            width = min(len(entry.block_tokens), remaining)
            if width <= 0:
                break
            gpu_lease = entry.gpu_lease
            if gpu_lease is None:
                break
            block_id, generation = gpu_lease
            if self._generation_of(block_id) != generation:
                break
            ready.append(entry_id)
            ready_tokens += width
            remaining -= width
        return tuple(ready), ready_tokens

    def _match_sequence_gpu_prefix(
        self,
        seq: Sequence,
        *,
        touch: bool,
    ) -> tuple[tuple[PrefixEntryId, ...], int]:
        entry_ids, matched_tokens = self._match_gpu_prefix(
            seq.prompt_token_ids,
            self.default_namespace,
            touch=touch,
        )
        if seq.seq_id in self._restore_recompute:
            full_blocks, partial_tokens = divmod(
                matched_tokens,
                self.block_size,
            )
            if partial_tokens:
                entry_ids = entry_ids[:full_blocks]
                matched_tokens = full_blocks * self.block_size
        return entry_ids, matched_tokens

    def _detach_gpu_residency_if_indexed(self, gpu_lease: GpuLease) -> None:
        entry_id = self._prefix_tree._entry_id_by_gpu_lease.get(gpu_lease)
        if entry_id is None:
            return
        entry = self._prefix_tree.entry(entry_id)
        self._prefix_tree._detach_gpu_lease(entry_id)
        if (
            not entry.children
            and entry.cpu_lease is None
            and entry.active_transfer_id is None
        ):
            self._prefix_tree._discard_entry(entry_id)

    def _allocate_block(self) -> int:
        if not self.free_block_ids:
            self.evict_cached_blocks_until_free(1)
        if not self.free_block_ids:
            raise RuntimeError("no free KV cache blocks available")
        block_id = self.free_block_ids.popleft()
        block = self.blocks[block_id]
        assert block.ref_count == 0
        old_gpu_lease = block_id, block.generation
        self._detach_gpu_residency_if_indexed(old_gpu_lease)
        block.generation += 1
        block.sequence_ref_count = 1
        return block_id

    def _retain(
        self,
        block_id: int,
        ref_name: str,
        generation: int | None = None,
    ) -> None:
        block = self.blocks[block_id]
        if generation is not None and block.generation != generation:
            raise RuntimeError("cannot retain a stale physical generation")
        if block.ref_count == 0:
            self.free_block_ids.remove(block_id)
        setattr(block, ref_name, getattr(block, ref_name) + 1)

    def _release(
        self,
        block_id: int,
        ref_name: str,
        generation: int | None = None,
    ) -> None:
        block = self.blocks[block_id]
        if generation is not None and block.generation != generation:
            raise RuntimeError("cannot release a stale physical generation")
        count = getattr(block, ref_name)
        if count <= 0:
            raise RuntimeError(f"block {block_id} has no {ref_name} reference")
        setattr(block, ref_name, count - 1)
        self._release_if_unreferenced(block)

    def _release_if_unreferenced(self, block: CacheBlock) -> None:
        if block.ref_count:
            return
        gpu_lease = block.block_id, block.generation
        self._detach_gpu_residency_if_indexed(gpu_lease)
        self.free_block_ids.append(block.block_id)

    def try_allocate(self, seq: Sequence) -> tuple[bool, COWAction | None]:
        """Match and allocate atomically; return ``(False, None)`` on pressure."""

        if seq.block_table or seq.num_cached_tokens:
            raise RuntimeError("Sequence already owns KV cache state")
        if seq.seq_id in self._pending_cows:
            raise RuntimeError("Sequence already has a pending COW transaction")
        entry_ids, matched_tokens = self._match_sequence_gpu_prefix(
            seq,
            touch=True,
        )
        gpu_leases = tuple(self._resolve_gpu_lease(entry_id) for entry_id in entry_ids)
        full_blocks, partial_tokens = divmod(matched_tokens, self.block_size)
        direct_leases = gpu_leases[:full_blocks]
        direct_blocks = [gpu_lease[0] for gpu_lease in direct_leases]
        partial_lease = (
            gpu_leases[full_blocks]
            if partial_tokens
            else None
        )
        new_count = seq.num_blocks - full_blocks
        if new_count < 0:
            raise RuntimeError("matched prefix exceeds the request block count")
        self.evict_cached_blocks_until_free(new_count, protected=set(gpu_leases))
        if len(self.free_block_ids) < new_count:
            return False, None

        acquired_cached: list[int] = []
        allocated: list[int] = []
        source_pinned = False
        try:
            for block_id in direct_blocks:
                self._retain(block_id, "sequence_ref_count")
                acquired_cached.append(block_id)
            if partial_lease is not None:
                self._retain(
                    partial_lease[0], "pin_ref_count", partial_lease[1]
                )
                source_pinned = True
            for _ in range(new_count):
                allocated.append(self._allocate_block())
        except BaseException:
            for block_id in reversed(allocated):
                self._release(block_id, "sequence_ref_count")
            if source_pinned:
                self._release(
                    partial_lease[0], "pin_ref_count", partial_lease[1]
                )
            for block_id in reversed(acquired_cached):
                self._release(block_id, "sequence_ref_count")
            raise

        cached_before = full_blocks * self.block_size
        seq.block_table.extend([*direct_blocks, *allocated])
        seq.num_cached_tokens = cached_before
        if partial_lease is None:
            if self.pinned_kv_pool is not None:
                self._consume_sequence_restore_claims(seq)
            return True, None

        destination_block_id = seq.block_table[full_blocks]
        destination = self.blocks[destination_block_id]
        action = COWAction(
            transaction_id=next(self._cow_ids),
            sequence_id=seq.seq_id,
            logical_block_index=full_blocks,
            source_block_id=partial_lease[0],
            destination_block_id=destination_block_id,
            valid_tokens=partial_tokens,
            source_generation=partial_lease[1],
            destination_generation=destination.generation,
        )
        transaction = _COWTransaction(action, seq)
        self._pending_cows[seq.seq_id] = transaction
        if self.pinned_kv_pool is not None:
            claims = self._restore_claim_entries.get(seq.seq_id, ())
            if any(
                self._prefix_tree.entry(entry_id).gpu_lease == partial_lease
                for entry_id in claims
            ):
                self._tier_stats.cow_after_restore += 1
            self._consume_sequence_restore_claims(seq)
        return True, action

    def _consume_sequence_restore_claims(self, seq: Sequence) -> None:
        self.cancel_sequence_restores(seq)

    def pending_cow(self, seq: Sequence) -> COWAction | None:
        transaction = self._pending_cows.get(seq.seq_id)
        if transaction is None:
            return None
        if transaction.sequence is not seq:
            raise RuntimeError("COW Sequence identity does not match its transaction")
        return transaction.action

    def _cow_transaction(self, action: COWAction) -> _COWTransaction:
        transaction = self._pending_cows.get(action.sequence_id)
        if transaction is None or transaction.action != action:
            raise RuntimeError("COW transaction is not pending")
        return transaction

    def validate_cow(self, action: COWAction) -> bool:
        transaction = self._cow_transaction(action)
        seq = transaction.sequence
        if seq.seq_id != action.sequence_id:
            raise RuntimeError("COW action belongs to another Sequence")
        if len(seq.block_table) != seq.num_blocks:
            raise RuntimeError("provisional COW block table changed")
        if (
            action.logical_block_index >= len(seq.block_table)
            or seq.block_table[action.logical_block_index]
            != action.destination_block_id
        ):
            raise RuntimeError("provisional COW destination mapping changed")
        source = self.blocks[action.source_block_id]
        destination = self.blocks[action.destination_block_id]
        if source.generation != action.source_generation:
            raise RuntimeError("COW source generation is stale")
        if destination.generation != action.destination_generation:
            raise RuntimeError("COW destination generation is stale")
        if source.pin_ref_count <= 0:
            raise RuntimeError("COW source is no longer pinned")
        if destination.sequence_ref_count <= 0:
            raise RuntimeError("COW destination is no longer Sequence-owned")
        cached_before = action.logical_block_index * self.block_size
        if seq.num_cached_tokens != cached_before:
            raise RuntimeError("COW visible frontier changed before commit")
        return True

    def commit_cow(self, action: COWAction) -> None:
        transaction = self._cow_transaction(action)
        self.validate_cow(action)
        self._release(
            action.source_block_id,
            "pin_ref_count",
            action.source_generation,
        )
        transaction.sequence.num_cached_tokens = (
            action.logical_block_index * self.block_size + action.valid_tokens
        )
        del self._pending_cows[action.sequence_id]

    def rollback_cow(self, action: COWAction) -> None:
        transaction = self._cow_transaction(action)
        self.validate_cow(action)
        seq = transaction.sequence
        self._release_sequence_blocks(seq)
        seq.num_cached_tokens = 0
        self._release(
            action.source_block_id,
            "pin_ref_count",
            action.source_generation,
        )
        del self._pending_cows[action.sequence_id]

    def deallocate(self, seq: Sequence) -> None:
        if self.pinned_kv_pool is not None:
            self.cancel_sequence_restores(seq)
        action = self.pending_cow(seq)
        if action is not None:
            self.rollback_cow(action)
        else:
            self._release_sequence_blocks(seq)
            seq.num_cached_tokens = 0
        if seq.is_finished:
            self._restore_recompute.discard(seq.seq_id)

    def _release_sequence_blocks(self, seq: Sequence) -> None:
        required = Counter(seq.block_table)
        for block_id, count in required.items():
            if self.blocks[block_id].sequence_ref_count < count:
                raise RuntimeError("Sequence block table has an invalid reference")
        block_ids = tuple(seq.block_table)
        seq.block_table.clear()
        for block_id in reversed(block_ids):
            self._release(block_id, "sequence_ref_count")

    def try_append(self, seq: Sequence) -> bool:
        needs_block = len(seq) % self.block_size == 1
        if needs_block:
            self.evict_cached_blocks_until_free(1)
            if not self.free_block_ids:
                return False
            seq.block_table.append(self._allocate_block())
        return True

    def publish_computed_prefix(
        self,
        seq: Sequence,
        completed_tokens: int,
    ) -> None:
        """Publish computed Prompt rows, including a partial immutable tail."""

        if self.pending_cow(seq) is not None:
            raise RuntimeError("cannot publish a provisional COW destination")
        computed_frontier = min(
            seq.num_prompt_tokens,
            seq.num_cached_tokens + seq.num_scheduled_tokens,
        )
        if completed_tokens < 0 or completed_tokens > computed_frontier:
            raise ValueError("published prefix exceeds the computed Prompt frontier")
        if completed_tokens == 0:
            return
        added_entry_ids = self._prefix_tree.publish(
            seq.prompt_token_ids[:completed_tokens],
            seq.block_table,
            self.default_namespace,
            self._generation_of,
        )
        for entry_id in added_entry_ids:
            block_id, generation = self._resolve_gpu_lease(entry_id)
            self._retain(block_id, "cache_ref_count", generation)

    def cached_prefix_tokens(
        self,
        token_ids: TokenSequence[int],
        namespace: Hashable | None = None,
        *,
        touch: bool = False,
    ) -> int:
        if namespace is None:
            namespace = self.default_namespace
        _, matched_tokens = self._match_gpu_prefix(
            token_ids,
            namespace,
            touch=touch,
        )
        return matched_tokens

    def clear_prefix_cache(self) -> int:
        if self._pending_transfers:
            raise RuntimeError("cannot clear prefix entries with active transfers")
        cpu_leases = tuple(self._prefix_tree._entry_id_by_cpu_lease)
        if cpu_leases:
            pool = self._require_pinned_pool()
            for cpu_lease in cpu_leases:
                if pool.refs(cpu_lease) != (1, 0):
                    raise RuntimeError(
                        "cannot clear a pinned KV lease with transfer references"
                    )
        removed_count, removed_gpu, removed_cpu = self._prefix_tree.clear()
        self._restore_claim_entries.clear()
        for block_id, generation in removed_gpu:
            self._release(block_id, "cache_ref_count", generation)
        if removed_cpu:
            pool = self._require_pinned_pool()
            for cpu_lease in removed_cpu:
                pool.release_residency(cpu_lease)
        return removed_count

    def evict_cached_blocks_until_free(
        self,
        free_blocks: int,
        *,
        protected: set[GpuLease] | None = None,
    ) -> int:
        target = min(max(free_blocks, 0), len(self.blocks))
        evicted = 0
        while len(self.free_block_ids) < target:
            if self.pinned_kv_pool is None:
                gpu_lease = self._prefix_tree.evict_leaf(protected)
                if gpu_lease is None:
                    break
                block_id, generation = gpu_lease
                self._release(block_id, "cache_ref_count", generation)
            else:
                entry = self._cold_gpu_cache_entry(
                    require_cpu_residency=True,
                    protected=protected,
                )
                if entry is None:
                    break
                gpu_lease = entry.gpu_lease
                try:
                    self._detach_gpu_lease(entry.entry_id)
                except BaseException:
                    self._record_gpu_eviction_if_removed(entry, gpu_lease)
                    raise
                self._tier_stats.gpu_evictions += 1
            evicted += 1
        if self.pinned_kv_pool is not None:
            if len(self.free_block_ids) < target:
                self._tier_stats.gpu_backpressure += 1
        return evicted
