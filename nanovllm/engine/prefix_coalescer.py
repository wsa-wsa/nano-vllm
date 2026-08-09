"""Pure scheduling policy for coalescing unpublished Prompt prefixes.

The coalescer never allocates blocks, publishes KV, or blocks a thread.  A
caller presents immutable views of ready and active Prefill requests, keeps
``AdmissionPlan.remaining`` in its retryable waiting queue, and explicitly
reports successful post-forward publication through :meth:`mark_published`.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PrefixRequest:
    """The request state needed for a pure coalescing decision."""

    request_id: Hashable
    namespace: Hashable
    prompt_token_ids: tuple[int, ...]
    computed_tokens: int = 0
    cached_tokens: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "prompt_token_ids", tuple(self.prompt_token_ids))
        hash(self.request_id)
        hash(self.namespace)
        if self.computed_tokens < 0 or self.cached_tokens < 0:
            raise ValueError("token frontiers must be non-negative")
        if self.computed_tokens > len(self.prompt_token_ids):
            raise ValueError("computed frontier exceeds the Prompt")
        if self.cached_tokens > len(self.prompt_token_ids):
            raise ValueError("cached frontier exceeds the Prompt")


@dataclass(frozen=True, slots=True)
class FollowerDeferral:
    """A retryable follower and the actual unpublished prefix it awaits."""

    follower_id: Hashable
    producer_id: Hashable
    namespace: Hashable
    shared_prefix: tuple[int, ...]

    @property
    def target_tokens(self) -> int:
        return len(self.shared_prefix)


@dataclass(frozen=True, slots=True)
class AdmissionPlan:
    """Ready requests admitted now and requests retained in original order."""

    admitted: tuple[PrefixRequest, ...]
    remaining: tuple[PrefixRequest, ...]
    deferrals: tuple[FollowerDeferral, ...]

    @property
    def deferred_ids(self) -> frozenset[Hashable]:
        return frozenset(item.follower_id for item in self.deferrals)


class PrefixCoalescer:
    """Delay redundant Prefill while one producer computes a shared prefix.

    ``min_prefix_tokens`` forms a cheap namespace-local candidate bucket.  A
    follower is deferred only after comparing the real token prefixes, and its
    priority target is that real common-prefix length.  Unrelated candidates
    continue to be scanned, so a follower at the waiting-queue head cannot
    consume an admission slot or cause head-of-line blocking.
    """

    def __init__(
        self,
        min_prefix_tokens: int,
        *,
        min_saved_tokens: int = 0,
    ) -> None:
        if min_prefix_tokens < 0:
            raise ValueError("min_prefix_tokens must be non-negative")
        if min_saved_tokens < 0:
            raise ValueError("min_saved_tokens must be non-negative")
        self.min_prefix_tokens = min_prefix_tokens
        self.min_saved_tokens = min_saved_tokens
        self._deferrals: dict[Hashable, FollowerDeferral] = {}
        self._published_tokens: dict[Hashable, int] = {}

    @property
    def enabled(self) -> bool:
        return self.min_prefix_tokens > 0

    def reset(self) -> None:
        self._deferrals.clear()
        self._published_tokens.clear()

    def discard(self, request_id: Hashable) -> None:
        """Clear terminal follower/producer metadata on finish or failure."""

        self._deferrals.pop(request_id, None)
        stale_followers = [
            follower_id
            for follower_id, item in self._deferrals.items()
            if item.producer_id == request_id
        ]
        for follower_id in stale_followers:
            del self._deferrals[follower_id]
        self._published_tokens.pop(request_id, None)

    def plan_admissions(
        self,
        ready: Sequence[PrefixRequest],
        active_prefills: Iterable[PrefixRequest],
        max_admissions: int,
    ) -> AdmissionPlan:
        """Scan all ready requests, deferring followers without using slots.

        ``cached_tokens`` must come from the completed Prefix Tree and is the
        only cache state consulted.  Active requests must be live Prefill
        producers; completed or failed requests should be omitted.
        """

        if max_admissions < 0:
            raise ValueError("max_admissions must be non-negative")
        ready = tuple(ready)
        active = tuple(active_prefills)
        self._validate_unique(ready, active)
        self._drop_inactive_producers(
            frozenset(item.request_id for item in active)
        )

        if not self.enabled or max_admissions == 0:
            admitted = ready[:max_admissions]
            for item in admitted:
                self._deferrals.pop(item.request_id, None)
            return AdmissionPlan(admitted, ready[max_admissions:], ())

        producers: dict[
            tuple[Hashable, tuple[int, ...]], list[PrefixRequest]
        ] = {}
        for item in active:
            key = self._bucket_key(item)
            if key is not None:
                producers.setdefault(key, []).append(item)

        admitted: list[PrefixRequest] = []
        remaining: list[PrefixRequest] = []
        decisions: list[FollowerDeferral] = []
        for item in ready:
            if len(admitted) >= max_admissions:
                remaining.append(item)
                continue

            key = self._bucket_key(item)
            matches = producers.get(key, []) if key is not None else []
            producer, common_tokens = self._best_producer(item, matches)
            if producer is None or common_tokens <= item.cached_tokens:
                admitted.append(item)
                self._deferrals.pop(item.request_id, None)
                if key is not None:
                    producers.setdefault(key, []).append(item)
                continue

            deferral = FollowerDeferral(
                follower_id=item.request_id,
                producer_id=producer.request_id,
                namespace=item.namespace,
                shared_prefix=item.prompt_token_ids[:common_tokens],
            )
            self._deferrals[item.request_id] = deferral
            decisions.append(deferral)
            remaining.append(item)

        if self.min_saved_tokens and decisions:
            return self._apply_saved_work_floor(
                ready,
                admitted,
                decisions,
                max_admissions,
            )
        return AdmissionPlan(tuple(admitted), tuple(remaining), tuple(decisions))

    def order_prefills(
        self, candidates: Iterable[PrefixRequest]
    ) -> tuple[PrefixRequest, ...]:
        """Stable-partition active producers ahead of ordinary Prefill work."""

        candidates = tuple(candidates)
        targets = self.producer_targets
        ordered = sorted(
            enumerate(candidates),
            key=lambda pair: (
                0 if pair[1].request_id in targets else 1,
                pair[0],
            ),
        )
        return tuple(item for _, item in ordered)

    def chunk_limit(
        self,
        request_id: Hashable,
        computed_tokens: int,
        default_limit: int,
    ) -> int:
        """Let a producer reach its furthest follower target in one chunk."""

        if computed_tokens < 0:
            raise ValueError("computed_tokens must be non-negative")
        if default_limit <= 0:
            raise ValueError("default_limit must be positive")
        target = self.producer_targets.get(request_id, 0)
        return max(default_limit, target - computed_tokens)

    def mark_published(self, producer_id: Hashable, published_tokens: int) -> None:
        """Record a successful post-forward publication and release waiters.

        The caller must invoke this only after KV computation and stream/event
        ordering have succeeded.  The monotonic check catches early or stale
        scheduler bookkeeping; this method does not publish cache entries.
        """

        if published_tokens < 0:
            raise ValueError("published_tokens must be non-negative")
        previous = self._published_tokens.get(producer_id, 0)
        if published_tokens < previous:
            raise ValueError("a producer publication frontier cannot move backward")
        self._published_tokens[producer_id] = published_tokens
        released = [
            follower_id
            for follower_id, item in self._deferrals.items()
            if item.producer_id == producer_id
            and item.target_tokens <= published_tokens
        ]
        for follower_id in released:
            del self._deferrals[follower_id]

    @property
    def producer_targets(self) -> dict[Hashable, int]:
        """Return the furthest real common prefix awaited per producer."""

        targets: dict[Hashable, int] = {}
        for item in self._deferrals.values():
            targets[item.producer_id] = max(
                targets.get(item.producer_id, 0),
                item.target_tokens,
            )
        return targets

    @property
    def deferrals(self) -> tuple[FollowerDeferral, ...]:
        return tuple(self._deferrals.values())

    def _bucket_key(
        self, item: PrefixRequest
    ) -> tuple[Hashable, tuple[int, ...]] | None:
        if len(item.prompt_token_ids) < self.min_prefix_tokens:
            return None
        return (
            item.namespace,
            item.prompt_token_ids[: self.min_prefix_tokens],
        )

    @staticmethod
    def _best_producer(
        follower: PrefixRequest,
        producers: Sequence[PrefixRequest],
    ) -> tuple[PrefixRequest | None, int]:
        best: PrefixRequest | None = None
        best_common = 0
        for producer in producers:
            common = PrefixCoalescer._common_prefix_tokens(
                follower.prompt_token_ids,
                producer.prompt_token_ids,
            )
            if common > best_common:
                best = producer
                best_common = common
        return best, best_common

    @staticmethod
    def _common_prefix_tokens(first: Sequence[int], second: Sequence[int]) -> int:
        for index, (left, right) in enumerate(zip(first, second)):
            if left != right:
                return index
        return min(len(first), len(second))

    def _drop_inactive_producers(
        self, active_producer_ids: frozenset[Hashable]
    ) -> None:
        stale = [
            follower_id
            for follower_id, item in self._deferrals.items()
            if item.producer_id not in active_producer_ids
        ]
        for follower_id in stale:
            del self._deferrals[follower_id]

    def _apply_saved_work_floor(
        self,
        ready: Sequence[PrefixRequest],
        admitted: Sequence[PrefixRequest],
        decisions: Sequence[FollowerDeferral],
        max_admissions: int,
    ) -> AdmissionPlan:
        """Keep only cohorts whose aggregate avoided Query work is material.

        Coalescing introduces a second model traversal for the followers.  A
        minimum common-prefix length alone can therefore regress latency on
        small/fast models even when it removes a large percentage of tokens.
        Aggregate avoided Query tokens are a deterministic, hardware-neutral
        lower-bound cost signal.  ``0`` retains the original always-coalesce
        behavior for validation or explicitly aggressive deployments.
        """

        ready_by_id = {item.request_id: item for item in ready}
        saved_by_producer: dict[Hashable, int] = {}
        for decision in decisions:
            follower = ready_by_id[decision.follower_id]
            avoided = max(0, decision.target_tokens - follower.cached_tokens)
            saved_by_producer[decision.producer_id] = (
                saved_by_producer.get(decision.producer_id, 0) + avoided
            )
        profitable_producers = {
            producer_id
            for producer_id, saved_tokens in saved_by_producer.items()
            if saved_tokens >= self.min_saved_tokens
        }
        kept_decisions = tuple(
            decision
            for decision in decisions
            if decision.producer_id in profitable_producers
        )
        kept_by_follower = {
            decision.follower_id: decision for decision in kept_decisions
        }
        raw_deferred_ids = {
            decision.follower_id for decision in decisions
        }
        rebuilt_admitted = list(admitted)
        admitted_ids = {item.request_id for item in rebuilt_admitted}
        for item in ready:
            if item.request_id not in kept_by_follower:
                self._deferrals.pop(item.request_id, None)
            if (
                item.request_id in raw_deferred_ids
                and item.request_id not in kept_by_follower
                and len(rebuilt_admitted) < max_admissions
            ):
                rebuilt_admitted.append(item)
                admitted_ids.add(item.request_id)
        rebuilt_remaining = [
            item for item in ready if item.request_id not in admitted_ids
        ]
        return AdmissionPlan(
            tuple(rebuilt_admitted),
            tuple(rebuilt_remaining),
            kept_decisions,
        )

    @staticmethod
    def _validate_unique(
        ready: Sequence[PrefixRequest], active: Sequence[PrefixRequest]
    ) -> None:
        ready_ids = [item.request_id for item in ready]
        active_ids = [item.request_id for item in active]
        if len(set(ready_ids)) != len(ready_ids):
            raise ValueError("ready request IDs must be unique")
        if len(set(active_ids)) != len(active_ids):
            raise ValueError("active Prefill request IDs must be unique")
        if set(ready_ids).intersection(active_ids):
            raise ValueError("a request cannot be both waiting and active")
