from __future__ import annotations

from collections import Counter, deque
from collections.abc import Callable, Hashable, Sequence as TokenSequence
from dataclasses import dataclass, field
import heapq
from itertools import count

from nanovllm.engine.batch import COWAction
from nanovllm.engine.sequence import Sequence


TokenBlock = tuple[int, ...]
PrefixEntryId = int
GpuLease = tuple[int, int]


@dataclass(slots=True)
class _COWTransaction:
    action: COWAction
    sequence: Sequence


@dataclass(eq=False, slots=True)
class _PrefixEntry:
    entry_id: PrefixEntryId
    entry_epoch: int
    namespace: Hashable | None
    parent: _PrefixEntry | None
    block_tokens: TokenBlock
    gpu_lease: GpuLease
    last_access: int = 0
    children: dict[TokenBlock, _PrefixEntry] = field(default_factory=dict)


class _BlockPrefixTree:
    """Index successfully published Prompt KV by stable entry ID.

    Phase 1 keeps every entry on one GPU lease. Partial pages remain leaves,
    so this is a block-oriented prefix tree rather than a split/merge Radix Tree.
    """

    def __init__(self, block_size: int):
        self.block_size = block_size
        self._roots: dict[Hashable | None, dict[TokenBlock, _PrefixEntry]] = {}
        self._entries_by_id: dict[PrefixEntryId, _PrefixEntry] = {}
        self._entry_id_by_gpu_lease: dict[GpuLease, PrefixEntryId] = {}
        self._next_entry_id = count(1)
        self._eviction_heap: list[tuple[int, PrefixEntryId, _PrefixEntry]] = []
        self._clock = 0

    def match(
        self,
        token_ids: TokenSequence[int],
        namespace: Hashable | None,
        generation_of: Callable[[int], int],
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
                block_id, generation = node.gpu_lease
                if (
                    generation_of(block_id) != generation
                    or not self._is_indexed(node)
                ):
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
                block_id, generation = node.gpu_lease
                if (
                    generation_of(block_id) != generation
                    or not self._is_indexed(node)
                ):
                    raise RuntimeError("stale physical generation in block prefix tree")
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
                gpu_lease=gpu_lease,
            )
            children[key] = node
            self._entries_by_id[entry_id] = node
            self._entry_id_by_gpu_lease[gpu_lease] = entry_id
            self._touch(node)
            added.append(entry_id)
            parent = node
        return tuple(added)

    def entry(self, entry_id: PrefixEntryId) -> _PrefixEntry:
        node = self._entries_by_id.get(entry_id)
        if node is None or not self._is_indexed(node):
            raise RuntimeError("prefix entry is stale or inconsistent")
        return node

    def discard_gpu_lease(self, gpu_lease: GpuLease) -> None:
        entry_id = self._entry_id_by_gpu_lease.get(gpu_lease)
        if entry_id is None:
            return
        node = self._entries_by_id.get(entry_id)
        if node is None or node.gpu_lease != gpu_lease:
            raise RuntimeError("block prefix tree lease mapping is inconsistent")
        if node.children:
            raise RuntimeError("cannot discard a non-leaf prefix node")
        siblings = (
            node.parent.children
            if node.parent is not None
            else self._roots[node.namespace]
        )
        if siblings.get(node.block_tokens) is not node:
            raise RuntimeError("block prefix tree parent/child mapping is inconsistent")
        del siblings[node.block_tokens]
        del self._entries_by_id[entry_id]
        del self._entry_id_by_gpu_lease[gpu_lease]
        if node.parent is None and not siblings:
            del self._roots[node.namespace]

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
                or node.children
            ):
                continue
            if gpu_lease in protected:
                deferred.append(entry)
                continue
            parent = node.parent
            self.discard_gpu_lease(gpu_lease)
            if parent is not None and not parent.children:
                self._push_eviction_candidate(parent)
            for candidate in deferred:
                heapq.heappush(self._eviction_heap, candidate)
            return gpu_lease
        for candidate in deferred:
            heapq.heappush(self._eviction_heap, candidate)
        return None

    def clear(self) -> tuple[GpuLease, ...]:
        removed = tuple(self._entry_id_by_gpu_lease)
        self._roots.clear()
        self._entries_by_id.clear()
        self._entry_id_by_gpu_lease.clear()
        self._eviction_heap.clear()
        return removed

    def _touch(self, node: _PrefixEntry) -> None:
        self._clock += 1
        node.last_access = self._clock
        self._push_eviction_candidate(node)

    def _is_indexed(self, node: _PrefixEntry) -> bool:
        return (
            self._entries_by_id.get(node.entry_id) is node
            and self._entry_id_by_gpu_lease.get(node.gpu_lease) == node.entry_id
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

    @property
    def ref_count(self) -> int:
        return (
            self.sequence_ref_count
            + self.cache_ref_count
            + self.pin_ref_count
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
        self._cow_ids = count(1)
        self._pending_cows: dict[int, _COWTransaction] = {}

    def _generation_of(self, block_id: int) -> int:
        return self.blocks[block_id].generation

    def _resolve_gpu_lease(self, entry_id: PrefixEntryId) -> GpuLease:
        gpu_lease = self._prefix_tree.entry(entry_id).gpu_lease
        block_id, generation = gpu_lease
        if self._generation_of(block_id) != generation:
            raise RuntimeError("prefix entry has a stale GPU lease")
        return gpu_lease

    def _allocate_block(self) -> int:
        if not self.free_block_ids:
            self.evict_cached_blocks_until_free(1)
        if not self.free_block_ids:
            raise RuntimeError("no free KV cache blocks available")
        block_id = self.free_block_ids.popleft()
        block = self.blocks[block_id]
        assert block.ref_count == 0
        old_gpu_lease = block_id, block.generation
        self._prefix_tree.discard_gpu_lease(old_gpu_lease)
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
        self._prefix_tree.discard_gpu_lease(gpu_lease)
        self.free_block_ids.append(block.block_id)

    def try_allocate(self, seq: Sequence) -> tuple[bool, COWAction | None]:
        """Match and allocate atomically; return ``(False, None)`` on pressure."""

        if seq.block_table or seq.num_cached_tokens:
            raise RuntimeError("Sequence already owns KV cache state")
        if seq.seq_id in self._pending_cows:
            raise RuntimeError("Sequence already has a pending COW transaction")
        entry_ids, matched_tokens = self._prefix_tree.match(
            seq.prompt_token_ids,
            self.default_namespace,
            self._generation_of,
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
        return True, action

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
        action = self.pending_cow(seq)
        if action is not None:
            self.rollback_cow(action)
            return
        self._release_sequence_blocks(seq)
        seq.num_cached_tokens = 0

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
        _, matched_tokens = self._prefix_tree.match(
            token_ids,
            namespace,
            self._generation_of,
            touch=touch,
        )
        return matched_tokens

    def clear_prefix_cache(self) -> int:
        removed = self._prefix_tree.clear()
        for block_id, generation in removed:
            self._release(block_id, "cache_ref_count", generation)
        return len(removed)

    def evict_cached_blocks_until_free(
        self,
        free_blocks: int,
        *,
        protected: set[GpuLease] | None = None,
    ) -> int:
        target = min(max(free_blocks, 0), len(self.blocks))
        evicted = 0
        while len(self.free_block_ids) < target:
            gpu_lease = self._prefix_tree.evict_leaf(protected)
            if gpu_lease is None:
                break
            block_id, generation = gpu_lease
            self._release(block_id, "cache_ref_count", generation)
            evicted += 1
        return evicted
