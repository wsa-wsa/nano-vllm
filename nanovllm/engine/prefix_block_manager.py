from __future__ import annotations

from collections import Counter, deque
from collections.abc import Callable, Sequence as TokenSequence
from dataclasses import dataclass, field
import heapq
from itertools import count

from nanovllm.engine.batch import BlockCopy
from nanovllm.engine.sequence import Sequence


BlockTokens = tuple[int, ...]
BlockIdentity = tuple[int, int]


@dataclass(slots=True)
class _CopyTransaction:
    action: BlockCopy
    sequence: Sequence


@dataclass(eq=False, slots=True)
class _TreeNode:
    parent: _TreeNode | None
    block_tokens: BlockTokens
    block_id: int
    block_generation: int
    last_access: int = 0
    children: dict[BlockTokens, _TreeNode] = field(default_factory=dict)

    @property
    def identity(self) -> BlockIdentity:
        return self.block_id, self.block_generation


class _PrefixTree:
    """Index successfully published Prompt KV by physical cache page.

    Each entry owns one physical generation. Partial pages remain leaves, so
    this is a block-oriented prefix tree rather than a split/merge Radix Tree.
    """

    def __init__(self, block_size: int):
        self.block_size = block_size
        self._roots: dict[BlockTokens, _TreeNode] = {}
        self._nodes: dict[BlockIdentity, _TreeNode] = {}
        self._lru_heap: list[tuple[int, BlockIdentity, _TreeNode]] = []
        self._clock = 0

    def match(
        self,
        token_ids: TokenSequence[int],
        get_block_generation: Callable[[int], int],
        *,
        touch: bool = True,
    ) -> tuple[tuple[BlockIdentity, ...], int]:
        matched: list[BlockIdentity] = []
        parent: _TreeNode | None = None
        offset = 0
        while offset < len(token_ids):
            key = tuple(token_ids[offset:offset + self.block_size])
            children = parent.children if parent is not None else self._roots
            best: tuple[_TreeNode, int] | None = None
            for node in children.values():
                if not self._is_live(node, get_block_generation):
                    continue
                width = self._match_length(key, node.block_tokens)
                if width and (best is None or width > best[1]):
                    best = node, width
            if best is None:
                break
            node, width = best
            if touch:
                self._touch(node)
            matched.append(node.identity)
            offset += width
            if width < self.block_size:
                break
            parent = node
        return tuple(matched), offset

    def publish(
        self,
        token_ids: TokenSequence[int],
        block_ids: TokenSequence[int],
        get_block_generation: Callable[[int], int],
    ) -> tuple[BlockIdentity, ...]:
        published_blocks = min(
            (len(token_ids) + self.block_size - 1) // self.block_size,
            len(block_ids),
        )
        parent: _TreeNode | None = None
        added: list[BlockIdentity] = []
        for logical_index in range(published_blocks):
            start = logical_index * self.block_size
            key = tuple(token_ids[start:start + self.block_size])
            children = parent.children if parent is not None else self._roots
            node = children.get(key)
            if node is not None:
                if not self._is_live(node, get_block_generation):
                    raise RuntimeError("stale physical generation in block prefix tree")
                self._touch(node)
                parent = node
                continue

            block_id = int(block_ids[logical_index])
            identity = block_id, get_block_generation(block_id)
            node = self._nodes.get(identity)
            if node is not None:
                wrong_parent = node.parent is not parent
                shorter_key = len(key) < len(node.block_tokens)
                changed_prefix = key[:len(node.block_tokens)] != node.block_tokens
                if wrong_parent or shorter_key or changed_prefix or node.children:
                    raise RuntimeError(
                        f"physical block generation {identity} already indexes another prefix"
                    )
                if children.get(node.block_tokens) is not node:
                    raise RuntimeError("block prefix tree parent/child mapping is inconsistent")
                del children[node.block_tokens]
                node.block_tokens = key
                children[key] = node
                self._touch(node)
                parent = node
                continue
            node = _TreeNode(
                parent=parent,
                block_tokens=key,
                block_id=block_id,
                block_generation=identity[1],
            )
            children[key] = node
            self._nodes[identity] = node
            self._touch(node)
            added.append(identity)
            parent = node
        return tuple(added)

    def remove(self, identity: BlockIdentity) -> None:
        node = self._nodes.get(identity)
        if node is None:
            return
        if node.children:
            raise RuntimeError("cannot discard a non-leaf prefix node")
        siblings = node.parent.children if node.parent is not None else self._roots
        if siblings.get(node.block_tokens) is not node:
            raise RuntimeError("block prefix tree parent/child mapping is inconsistent")
        del siblings[node.block_tokens]
        del self._nodes[identity]

    def evict(self, protected: set[BlockIdentity] | None = None) -> BlockIdentity:
        protected = protected or set()
        deferred: list[tuple[int, BlockIdentity, _TreeNode]] = []
        while self._lru_heap:
            entry = heapq.heappop(self._lru_heap)
            stamp, _, node = entry
            identity = node.identity
            if self._nodes.get(identity) is not node:
                continue
            if node.last_access != stamp or node.children:
                continue
            if identity in protected:
                deferred.append(entry)
                continue
            parent = node.parent
            self.remove(identity)
            if parent is not None and not parent.children:
                self._push_lru(parent)
            for candidate in deferred:
                heapq.heappush(self._lru_heap, candidate)
            return identity
        for candidate in deferred:
            heapq.heappush(self._lru_heap, candidate)
        raise RuntimeError("block prefix tree has no evictable leaf")

    def clear(self) -> tuple[BlockIdentity, ...]:
        removed = tuple(self._nodes)
        self._roots.clear()
        self._nodes.clear()
        self._lru_heap.clear()
        return removed

    def _touch(self, node: _TreeNode) -> None:
        self._clock += 1
        node.last_access = self._clock
        if not node.children:
            self._push_lru(node)

    def _push_lru(self, node: _TreeNode) -> None:
        heapq.heappush(self._lru_heap, (node.last_access, node.identity, node))
        if len(self._lru_heap) > 2 * len(self._nodes):
            self._lru_heap = [
                (item.last_access, item.identity, item)
                for item in self._nodes.values()
                if not item.children
            ]
            heapq.heapify(self._lru_heap)

    def _is_live(
        self,
        node: _TreeNode,
        get_block_generation: Callable[[int], int],
    ) -> bool:
        current_generation = get_block_generation(node.block_id)
        if current_generation != node.block_generation:
            return False
        return self._nodes.get(node.identity) is node

    @staticmethod
    def _match_length(left: BlockTokens, right: BlockTokens) -> int:
        for index, pair in enumerate(zip(left, right)):
            if pair[0] != pair[1]:
                return index
        return min(len(left), len(right))


@dataclass(slots=True)
class CacheBlock:
    block_id: int
    generation: int = 0
    sequence_ref_count: int = 0
    cache_ref_count: int = 0
    copy_ref_count: int = 0

    @property
    def total_ref_count(self) -> int:
        return self.sequence_ref_count + self.cache_ref_count + self.copy_ref_count


class PrefixBlockManager:
    """TP=1 KV allocator with a published-Prompt Block Prefix Tree.

    ``Sequence.block_table`` remains the only request-level block table. Index
    entries own cache residency references to immutable physical generations.
    """

    def __init__(self, num_blocks: int, block_size: int):
        if num_blocks <= 0:
            raise ValueError("num_blocks must be positive")
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        self.block_size = block_size
        self.blocks = [CacheBlock(block_id) for block_id in range(num_blocks)]
        self.free_block_ids: deque[int] = deque(range(num_blocks))
        self._prefix_tree = _PrefixTree(block_size)
        self._copy_ids = count(1)
        self._pending_copies: dict[int, _CopyTransaction] = {}

    def _get_block_generation(self, block_id: int) -> int:
        return self.blocks[block_id].generation

    def _allocate_block(self) -> int:
        if not self.free_block_ids:
            self.evict_cached_blocks(1)
        if not self.free_block_ids:
            raise RuntimeError("no free KV cache blocks available")
        block_id = self.free_block_ids.popleft()
        block = self.blocks[block_id]
        assert block.total_ref_count == 0
        old_identity = block_id, block.generation
        self._prefix_tree.remove(old_identity)
        block.generation += 1
        block.sequence_ref_count = 1
        return block_id

    def _retain(self, block_id: int, ref_name: str, generation: int | None = None) -> None:
        block = self.blocks[block_id]
        if generation is not None and block.generation != generation:
            raise RuntimeError("cannot retain a stale physical generation")
        if block.total_ref_count == 0:
            self.free_block_ids.remove(block_id)
        setattr(block, ref_name, getattr(block, ref_name) + 1)

    def _release(self, block_id: int, ref_name: str, generation: int | None = None) -> None:
        block = self.blocks[block_id]
        if generation is not None and block.generation != generation:
            raise RuntimeError("cannot release a stale physical generation")
        count = getattr(block, ref_name)
        if count <= 0:
            raise RuntimeError(f"block {block_id} has no {ref_name} reference")
        setattr(block, ref_name, count - 1)
        self._free_if_unused(block)

    def _free_if_unused(self, block: CacheBlock) -> None:
        if block.total_ref_count:
            return
        identity = block.block_id, block.generation
        self._prefix_tree.remove(identity)
        self.free_block_ids.append(block.block_id)

    def try_allocate(self, seq: Sequence) -> tuple[bool, BlockCopy | None]:
        """Match and allocate atomically; return ``(False, None)`` on pressure."""

        if seq.block_table or seq.num_cached_tokens:
            raise RuntimeError("Sequence already owns KV cache state")
        if seq.seq_id in self._pending_copies:
            raise RuntimeError("Sequence already has a pending COW transaction")
        identities, matched_tokens = self._prefix_tree.match(seq.prompt_token_ids, self._get_block_generation)
        full_blocks, partial_tokens = divmod(matched_tokens, self.block_size)
        direct_identities = identities[:full_blocks]
        direct_blocks = [identity[0] for identity in direct_identities]
        partial_identity = identities[full_blocks] if partial_tokens else None
        new_count = seq.num_blocks - full_blocks
        if new_count < 0:
            raise RuntimeError("matched prefix exceeds the request block count")
        self.evict_cached_blocks(new_count, protected=set(identities))
        if len(self.free_block_ids) < new_count:
            return False, None

        acquired_cached: list[int] = []
        allocated: list[int] = []
        source_pinned = False
        try:
            for block_id in direct_blocks:
                self._retain(block_id, "sequence_ref_count")
                acquired_cached.append(block_id)
            if partial_identity is not None:
                self._retain(partial_identity[0], "copy_ref_count", partial_identity[1])
                source_pinned = True
            for _ in range(new_count):
                allocated.append(self._allocate_block())
        except BaseException:
            for block_id in reversed(allocated):
                self._release(block_id, "sequence_ref_count")
            if source_pinned:
                self._release(partial_identity[0], "copy_ref_count", partial_identity[1])
            for block_id in reversed(acquired_cached):
                self._release(block_id, "sequence_ref_count")
            raise

        cached_before = full_blocks * self.block_size
        seq.block_table.extend([*direct_blocks, *allocated])
        seq.num_cached_tokens = cached_before
        if partial_identity is None:
            return True, None

        destination = seq.block_table[full_blocks]
        destination_block = self.blocks[destination]
        action = BlockCopy(
            copy_id=next(self._copy_ids),
            seq_id=seq.seq_id,
            block_index=full_blocks,
            source_block_id=partial_identity[0],
            destination_block_id=destination,
            num_tokens=partial_tokens,
            source_generation=partial_identity[1],
            destination_generation=destination_block.generation,
        )
        transaction = _CopyTransaction(action, seq)
        self._pending_copies[seq.seq_id] = transaction
        return True, action

    def pending_copy(self, seq: Sequence) -> BlockCopy | None:
        transaction = self._pending_copies.get(seq.seq_id)
        if transaction is None:
            return None
        if transaction.sequence is not seq:
            raise RuntimeError("COW Sequence identity does not match its transaction")
        return transaction.action

    def _copy_transaction(self, action: BlockCopy) -> _CopyTransaction:
        transaction = self._pending_copies.get(action.seq_id)
        if transaction is None or transaction.action != action:
            raise RuntimeError("COW transaction is not pending")
        return transaction

    def validate_copy(self, action: BlockCopy) -> None:
        transaction = self._copy_transaction(action)
        seq = transaction.sequence
        if seq.seq_id != action.seq_id:
            raise RuntimeError("COW action belongs to another Sequence")
        if len(seq.block_table) != seq.num_blocks:
            raise RuntimeError("provisional COW block table changed")
        if action.block_index >= len(seq.block_table):
            raise RuntimeError("provisional COW destination mapping changed")
        if seq.block_table[action.block_index] != action.destination_block_id:
            raise RuntimeError("provisional COW destination mapping changed")
        source = self.blocks[action.source_block_id]
        destination = self.blocks[action.destination_block_id]
        if source.generation != action.source_generation:
            raise RuntimeError("COW source generation is stale")
        if destination.generation != action.destination_generation:
            raise RuntimeError("COW destination generation is stale")
        if source.copy_ref_count <= 0:
            raise RuntimeError("COW source is no longer pinned")
        if destination.sequence_ref_count <= 0:
            raise RuntimeError("COW destination is no longer Sequence-owned")
        cached_before = action.block_index * self.block_size
        if seq.num_cached_tokens != cached_before:
            raise RuntimeError("COW visible frontier changed before commit")

    def commit_copy(self, action: BlockCopy) -> None:
        transaction = self._copy_transaction(action)
        self.validate_copy(action)
        self._release(action.source_block_id, "copy_ref_count", action.source_generation)
        transaction.sequence.num_cached_tokens = action.block_index * self.block_size + action.num_tokens
        del self._pending_copies[action.seq_id]

    def rollback_copy(self, action: BlockCopy) -> None:
        transaction = self._copy_transaction(action)
        self.validate_copy(action)
        seq = transaction.sequence
        self._release_sequence_blocks(seq)
        seq.num_cached_tokens = 0
        self._release(action.source_block_id, "copy_ref_count", action.source_generation)
        del self._pending_copies[action.seq_id]

    def deallocate(self, seq: Sequence) -> None:
        action = self.pending_copy(seq)
        if action is not None:
            self.rollback_copy(action)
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
            self.evict_cached_blocks(1)
            if not self.free_block_ids:
                return False
            seq.block_table.append(self._allocate_block())
        return True

    def publish_computed_prefix(self, seq: Sequence, num_tokens: int) -> None:
        """Publish computed Prompt rows, including a partial immutable tail."""

        if self.pending_copy(seq) is not None:
            raise RuntimeError("cannot publish a provisional COW destination")
        computed_frontier = min(
            seq.num_prompt_tokens,
            seq.num_cached_tokens + seq.num_scheduled_tokens,
        )
        if num_tokens < 0 or num_tokens > computed_frontier:
            raise ValueError("published prefix exceeds the computed Prompt frontier")
        if num_tokens == 0:
            return
        added = self._prefix_tree.publish(
            seq.prompt_token_ids[:num_tokens],
            seq.block_table,
            self._get_block_generation,
        )
        for block_id, generation in added:
            self._retain(block_id, "cache_ref_count", generation)

    def match_prefix(self, token_ids: TokenSequence[int], *, touch: bool = False) -> int:
        _, matched_tokens = self._prefix_tree.match(token_ids, self._get_block_generation, touch=touch)
        return matched_tokens

    def clear_prefix_cache(self) -> int:
        removed = self._prefix_tree.clear()
        for block_id, generation in removed:
            self._release(block_id, "cache_ref_count", generation)
        return len(removed)

    def evict_cached_blocks(self, target_free_blocks: int, *, protected: set[BlockIdentity] | None = None) -> int:
        target = min(max(target_free_blocks, 0), len(self.blocks))
        evicted = 0
        while len(self.free_block_ids) < target:
            try:
                block_id, generation = self._prefix_tree.evict(protected)
            except RuntimeError:
                break
            self._release(block_id, "cache_ref_count", generation)
            evicted += 1
        return evicted
