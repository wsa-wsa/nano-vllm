from __future__ import annotations

from collections import Counter, deque
from collections.abc import Callable, Hashable, Iterable, Sequence as TokenSequence
from dataclasses import dataclass, field
import heapq

from nanovllm.engine.sequence import Sequence


TokenBlock = tuple[int, ...]
BlockIdentity = tuple[int, int]


@dataclass(eq=False, slots=True)
class PrefixNode:
    namespace: Hashable | None
    parent: PrefixNode | None
    block_tokens: TokenBlock
    block_id: int
    block_generation: int
    last_access: int = 0
    children: dict[TokenBlock, PrefixNode] = field(default_factory=dict)

    @property
    def identity(self) -> BlockIdentity:
        return self.block_id, self.block_generation


class CompletedPrefixTree:
    """A block-oriented prefix tree for immutable, completed Prompt KV."""

    def __init__(self, block_size: int):
        self.block_size = block_size
        self._roots: dict[Hashable | None, dict[TokenBlock, PrefixNode]] = {}
        self._nodes_by_identity: dict[BlockIdentity, PrefixNode] = {}
        self._eviction_heap: list[
            tuple[int, int, int, int, PrefixNode]
        ] = []
        self._clock = 0
        self._heap_serial = 0

    def match(
        self,
        token_ids: TokenSequence[int],
        namespace: Hashable | None,
        generation_of: Callable[[int], int],
        *,
        touch: bool = True,
    ) -> tuple[list[int], int]:
        matched: list[int] = []
        parent: PrefixNode | None = None
        full_blocks = len(token_ids) // self.block_size
        for logical_index in range(full_blocks):
            start = logical_index * self.block_size
            key = tuple(token_ids[start:start + self.block_size])
            children = (
                parent.children
                if parent is not None
                else self._roots.get(namespace, {})
            )
            node = children.get(key)
            if (
                node is None
                or generation_of(node.block_id) != node.block_generation
                or self._nodes_by_identity.get(node.identity) is not node
            ):
                break
            if touch:
                self._touch(node)
            matched.append(node.block_id)
            parent = node
        return matched, len(matched) * self.block_size

    def publish(
        self,
        token_ids: TokenSequence[int],
        block_ids: TokenSequence[int],
        namespace: Hashable | None,
        generation_of: Callable[[int], int],
    ) -> tuple[BlockIdentity, ...]:
        full_blocks = min(
            len(token_ids) // self.block_size,
            len(block_ids),
        )
        parent: PrefixNode | None = None
        added: list[BlockIdentity] = []
        for logical_index in range(full_blocks):
            start = logical_index * self.block_size
            key = tuple(token_ids[start:start + self.block_size])
            children = (
                parent.children
                if parent is not None
                else self._roots.setdefault(namespace, {})
            )
            node = children.get(key)
            if node is not None:
                if (
                    generation_of(node.block_id) != node.block_generation
                    or self._nodes_by_identity.get(node.identity) is not node
                ):
                    raise RuntimeError("stale physical generation in prefix tree")
                self._touch(node)
                parent = node
                continue

            block_id = int(block_ids[logical_index])
            identity = block_id, generation_of(block_id)
            if identity in self._nodes_by_identity:
                raise RuntimeError(
                    f"physical block generation {identity} already indexes another prefix"
                )
            node = PrefixNode(
                namespace=namespace,
                parent=parent,
                block_tokens=key,
                block_id=block_id,
                block_generation=identity[1],
            )
            children[key] = node
            self._nodes_by_identity[identity] = node
            self._touch(node)
            added.append(identity)
            parent = node
        return tuple(added)

    def discard_identity(self, identity: BlockIdentity) -> bool:
        node = self._nodes_by_identity.get(identity)
        if node is None:
            return False
        if node.children:
            raise RuntimeError("cannot discard a non-leaf prefix node")
        siblings = (
            node.parent.children
            if node.parent is not None
            else self._roots[node.namespace]
        )
        if siblings.get(node.block_tokens) is not node:
            raise RuntimeError("prefix tree parent/child index is inconsistent")
        del siblings[node.block_tokens]
        del self._nodes_by_identity[identity]
        if node.parent is None and not siblings:
            del self._roots[node.namespace]
        return True

    def evict_leaf(
        self,
        protected: set[BlockIdentity] | None = None,
    ) -> BlockIdentity:
        protected = protected or set()
        deferred: list[tuple[int, int, int, int, PrefixNode]] = []
        while self._eviction_heap:
            entry = heapq.heappop(self._eviction_heap)
            stamp, _, block_id, generation, node = entry
            identity = block_id, generation
            if (
                self._nodes_by_identity.get(identity) is not node
                or node.last_access != stamp
                or node.children
            ):
                continue
            if identity in protected:
                deferred.append(entry)
                continue
            parent = node.parent
            self.discard_identity(identity)
            if parent is not None and not parent.children:
                self._push_eviction_candidate(parent)
            for candidate in deferred:
                heapq.heappush(self._eviction_heap, candidate)
            return identity
        for candidate in deferred:
            heapq.heappush(self._eviction_heap, candidate)
        raise RuntimeError("prefix tree has no evictable leaf")

    def clear(self) -> tuple[BlockIdentity, ...]:
        removed: list[BlockIdentity] = []

        def visit(node: PrefixNode) -> None:
            for child in tuple(node.children.values()):
                visit(child)
            removed.append(node.identity)

        for roots in tuple(self._roots.values()):
            for root in tuple(roots.values()):
                visit(root)
        self._roots.clear()
        self._nodes_by_identity.clear()
        self._eviction_heap.clear()
        return tuple(removed)

    @property
    def entries(self) -> tuple[PrefixNode, ...]:
        return tuple(self._nodes_by_identity.values())

    def contains_identity(self, identity: BlockIdentity) -> bool:
        return identity in self._nodes_by_identity

    @property
    def evictable_entries(self) -> tuple[PrefixNode, ...]:
        return tuple(sorted(
            (node for node in self._nodes_by_identity.values() if not node.children),
            key=lambda node: (
                node.last_access,
                node.block_id,
                node.block_generation,
            ),
        ))

    def _touch(self, node: PrefixNode) -> None:
        self._clock += 1
        node.last_access = self._clock
        self._push_eviction_candidate(node)

    def _push_eviction_candidate(self, node: PrefixNode) -> None:
        self._heap_serial += 1
        heapq.heappush(
            self._eviction_heap,
            (
                node.last_access,
                self._heap_serial,
                node.block_id,
                node.block_generation,
                node,
            ),
        )

    def check_invariants(self, generation_of: Callable[[int], int]) -> bool:
        visited: dict[BlockIdentity, PrefixNode] = {}

        def visit(
            node: PrefixNode,
            namespace: Hashable | None,
            parent: PrefixNode | None,
        ) -> None:
            assert node.namespace == namespace
            assert node.parent is parent
            assert len(node.block_tokens) == self.block_size
            assert generation_of(node.block_id) == node.block_generation
            assert node.last_access > 0
            assert node.identity not in visited
            assert self._nodes_by_identity.get(node.identity) is node
            visited[node.identity] = node
            for key, child in node.children.items():
                assert key == child.block_tokens
                visit(child, namespace, node)

        for namespace, roots in self._roots.items():
            assert roots
            for key, root in roots.items():
                assert key == root.block_tokens
                visit(root, namespace, None)
        assert visited == self._nodes_by_identity
        return True


class PrefixBlock:
    __slots__ = (
        "block_id",
        "generation",
        "sequence_ref_count",
        "cache_ref_count",
        "pin_ref_count",
    )

    def __init__(self, block_id: int):
        self.block_id = block_id
        self.generation = 0
        self.sequence_ref_count = 0
        self.cache_ref_count = 0
        self.pin_ref_count = 0

    @property
    def ref_count(self) -> int:
        return (
            self.sequence_ref_count
            + self.cache_ref_count
            + self.pin_ref_count
        )


class PrefixBlockManager:
    """TP=1 KV allocator with a completed-Prompt prefix tree.

    ``Sequence.block_table`` remains the only request-level block table. Tree
    nodes own cache residency references to immutable physical generations.
    """

    def __init__(
        self,
        num_blocks: int,
        block_size: int,
        *,
        default_namespace: Hashable | None = None,
        namespace_getter: Callable[[Sequence], Hashable | None] | None = None,
    ):
        if num_blocks <= 0:
            raise ValueError("num_blocks must be positive")
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        self.block_size = block_size
        self.blocks = [PrefixBlock(block_id) for block_id in range(num_blocks)]
        self.free_block_ids: deque[int] = deque(range(num_blocks))
        self.used_block_ids: set[int] = set()
        self.prefix_tree = CompletedPrefixTree(block_size)
        self.default_namespace = default_namespace
        self.namespace_getter = namespace_getter

    def _namespace(self, seq: Sequence) -> Hashable | None:
        if self.namespace_getter is not None:
            return self.namespace_getter(seq)
        return self.default_namespace

    def _generation_of(self, block_id: int) -> int:
        return self.blocks[block_id].generation

    def _allocate_block(self) -> int:
        if not self.free_block_ids:
            self.evict_cached_blocks_until_free(1)
        if not self.free_block_ids:
            raise RuntimeError("no free KV cache blocks available")
        block_id = self.free_block_ids.popleft()
        block = self.blocks[block_id]
        assert block.ref_count == 0
        old_identity = block_id, block.generation
        if self.prefix_tree.contains_identity(old_identity):
            self.prefix_tree.discard_identity(old_identity)
        block.generation += 1
        block.sequence_ref_count = 1
        self.used_block_ids.add(block_id)
        return block_id

    def _add_sequence_ref(self, block_id: int) -> None:
        block = self.blocks[block_id]
        if block.ref_count == 0:
            self.free_block_ids.remove(block_id)
            self.used_block_ids.add(block_id)
        block.sequence_ref_count += 1

    def _add_cache_ref(self, block_id: int, generation: int) -> None:
        block = self.blocks[block_id]
        if block.generation != generation:
            raise RuntimeError("cannot pin a stale physical generation")
        if block.ref_count == 0:
            self.free_block_ids.remove(block_id)
            self.used_block_ids.add(block_id)
        block.cache_ref_count += 1

    def _release_sequence_ref(self, block_id: int) -> None:
        block = self.blocks[block_id]
        if block.sequence_ref_count <= 0:
            raise RuntimeError(f"block {block_id} has no Sequence reference")
        block.sequence_ref_count -= 1
        self._release_if_unreferenced(block)

    def _release_cache_ref(self, block_id: int, generation: int) -> None:
        block = self.blocks[block_id]
        if block.generation != generation or block.cache_ref_count <= 0:
            raise RuntimeError("invalid cache residency release")
        block.cache_ref_count -= 1
        self._release_if_unreferenced(block)

    def _release_if_unreferenced(self, block: PrefixBlock) -> None:
        if block.ref_count:
            return
        identity = block.block_id, block.generation
        if self.prefix_tree.contains_identity(identity):
            self.prefix_tree.discard_identity(identity)
        self.used_block_ids.remove(block.block_id)
        self.free_block_ids.append(block.block_id)

    def _match(self, seq: Sequence) -> tuple[list[int], int]:
        return self.prefix_tree.match(
            seq.prompt_token_ids,
            self._namespace(seq),
            self._generation_of,
        )

    def can_allocate(self, seq: Sequence) -> int:
        matched_blocks, _ = self._match(seq)
        new_blocks = seq.num_blocks - len(matched_blocks)
        if new_blocks < 0:
            raise RuntimeError("matched prefix exceeds the request block count")
        protected = {
            (block_id, self.blocks[block_id].generation)
            for block_id in matched_blocks
        }
        self.evict_cached_blocks_until_free(new_blocks, protected=protected)
        if len(self.free_block_ids) < new_blocks:
            return -1
        return len(matched_blocks)

    def allocate(self, seq: Sequence, num_cached_blocks: int) -> None:
        if seq.block_table:
            raise RuntimeError("Sequence already owns a block table")
        matched_blocks, matched_tokens = self._match(seq)
        if len(matched_blocks) != num_cached_blocks:
            raise RuntimeError("prefix match changed between can_allocate and allocate")
        new_count = seq.num_blocks - len(matched_blocks)
        protected = {
            (block_id, self.blocks[block_id].generation)
            for block_id in matched_blocks
        }
        self.evict_cached_blocks_until_free(new_count, protected=protected)
        if len(self.free_block_ids) < new_count:
            raise RuntimeError("no free KV cache blocks available")

        acquired_cached: list[int] = []
        allocated: list[int] = []
        try:
            for block_id in matched_blocks:
                self._add_sequence_ref(block_id)
                acquired_cached.append(block_id)
            for _ in range(new_count):
                allocated.append(self._allocate_block())
        except BaseException:
            for block_id in reversed(allocated):
                self._release_sequence_ref(block_id)
            for block_id in reversed(acquired_cached):
                self._release_sequence_ref(block_id)
            raise

        seq.block_table.extend([*matched_blocks, *allocated])
        seq.num_cached_tokens = matched_tokens

    def deallocate(self, seq: Sequence) -> None:
        required = Counter(seq.block_table)
        for block_id, count in required.items():
            if self.blocks[block_id].sequence_ref_count < count:
                raise RuntimeError("Sequence block table has an invalid reference")
        for block_id in reversed(seq.block_table):
            self._release_sequence_ref(block_id)
        seq.num_cached_tokens = 0
        seq.block_table.clear()

    def can_append(self, seq: Sequence) -> bool:
        needs_block = len(seq) % self.block_size == 1
        if needs_block:
            self.evict_cached_blocks_until_free(1)
        return not needs_block or bool(self.free_block_ids)

    def may_append(self, seq: Sequence) -> None:
        if len(seq) % self.block_size == 1:
            block_id = self._allocate_block()
            seq.block_table.append(block_id)

    def hash_blocks(self, seq: Sequence) -> None:
        computed_prompt_tokens = min(
            seq.num_prompt_tokens,
            seq.num_cached_tokens + seq.num_scheduled_tokens,
        )
        full_blocks = computed_prompt_tokens // self.block_size
        if full_blocks <= 0:
            return
        added = self.prefix_tree.publish(
            seq.prompt_token_ids[:full_blocks * self.block_size],
            seq.block_table[:full_blocks],
            self._namespace(seq),
            self._generation_of,
        )
        for block_id, generation in added:
            self._add_cache_ref(block_id, generation)

    def cached_prefix_tokens(
        self,
        token_ids: TokenSequence[int],
        namespace: Hashable | None = None,
        *,
        touch: bool = False,
    ) -> int:
        if namespace is None:
            namespace = self.default_namespace
        _, matched_tokens = self.prefix_tree.match(
            token_ids,
            namespace,
            self._generation_of,
            touch=touch,
        )
        return matched_tokens

    @property
    def prefix_entries(self) -> tuple[PrefixNode, ...]:
        return self.prefix_tree.entries

    @property
    def evictable_prefix_entries(self) -> tuple[PrefixNode, ...]:
        return self.prefix_tree.evictable_entries

    def block_state(self, block_id: int) -> dict[str, int]:
        block = self.blocks[block_id]
        return {
            "generation": block.generation,
            "sequence_refs": block.sequence_ref_count,
            "cache_refs": block.cache_ref_count,
            "pin_refs": block.pin_ref_count,
            "ref_count": block.ref_count,
        }

    def clear_prefix_cache(self) -> int:
        removed = self.prefix_tree.clear()
        for block_id, generation in removed:
            self._release_cache_ref(block_id, generation)
        return len(removed)

    def evict_cached_blocks_until_free(
        self,
        free_blocks: int,
        *,
        protected: set[BlockIdentity] | None = None,
    ) -> int:
        target = min(max(free_blocks, 0), len(self.blocks))
        evicted = 0
        while len(self.free_block_ids) < target and self.prefix_tree.entries:
            try:
                block_id, generation = self.prefix_tree.evict_leaf(protected)
            except RuntimeError:
                break
            self._release_cache_ref(block_id, generation)
            evicted += 1
        return evicted

    def check_invariants(self, seqs: Iterable[Sequence] = ()) -> bool:
        free_list = list(self.free_block_ids)
        free = set(free_list)
        all_ids = set(range(len(self.blocks)))
        assert len(free_list) == len(free)
        assert free.isdisjoint(self.used_block_ids)
        assert free | self.used_block_ids == all_ids

        tree_cache_refs = Counter(
            node.block_id for node in self.prefix_tree.entries
        )
        for block in self.blocks:
            assert block.sequence_ref_count >= 0
            assert block.cache_ref_count >= 0
            assert block.pin_ref_count >= 0
            assert block.cache_ref_count == tree_cache_refs[block.block_id]
            if block.block_id in free:
                assert block.ref_count == 0
            else:
                assert block.ref_count > 0

        seqs = tuple(seqs)
        if seqs:
            sequence_refs = Counter(
                block_id
                for seq in seqs
                for block_id in seq.block_table
            )
            for block in self.blocks:
                assert block.sequence_ref_count >= sequence_refs[block.block_id]
            for seq in seqs:
                for block_id in seq.block_table:
                    assert block_id in self.used_block_ids

        self.prefix_tree.check_invariants(self._generation_of)
        return True
