"""Admission policy that lets one live Prefill publish KV for its followers."""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PrefixRequest:
    request_id: Hashable
    namespace: Hashable
    prompt_token_ids: tuple[int, ...]
    computed_tokens: int = 0
    cached_tokens: int = 0


@dataclass(frozen=True, slots=True)
class FollowerDeferral:
    follower_id: Hashable
    producer_id: Hashable
    namespace: Hashable
    shared_prefix: tuple[int, ...]

    @property
    def target_tokens(self) -> int:
        return len(self.shared_prefix)


@dataclass(frozen=True, slots=True)
class AdmissionPlan:
    admitted: tuple[PrefixRequest, ...]
    remaining: tuple[PrefixRequest, ...]
    deferrals: tuple[FollowerDeferral, ...]

    @property
    def deferred_ids(self) -> frozenset[Hashable]:
        return frozenset(item.follower_id for item in self.deferrals)


class PrefixCoalescer:
    """Pure queue policy; KV publication and allocation stay in the scheduler."""

    def __init__(self, min_prefix_tokens: int, *, min_saved_tokens: int = 0):
        if min_prefix_tokens < 0 or min_saved_tokens < 0:
            raise ValueError("prefix thresholds must be non-negative")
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
        self._deferrals.pop(request_id, None)
        for follower_id, item in tuple(self._deferrals.items()):
            if item.producer_id == request_id:
                del self._deferrals[follower_id]
        self._published_tokens.pop(request_id, None)

    def plan_admissions(
        self,
        ready: Sequence[PrefixRequest],
        active_prefills: Iterable[PrefixRequest],
        max_admissions: int,
    ) -> AdmissionPlan:
        ready, active = tuple(ready), tuple(active_prefills)
        active_ids = {item.request_id for item in active}
        for follower_id, item in tuple(self._deferrals.items()):
            if item.producer_id not in active_ids:
                del self._deferrals[follower_id]

        if not self.enabled or max_admissions <= 0:
            admitted = ready[:max(0, max_admissions)]
            for item in admitted:
                self._deferrals.pop(item.request_id, None)
            return AdmissionPlan(admitted, ready[len(admitted):], ())

        producers: dict[tuple[Hashable, tuple[int, ...]], list[PrefixRequest]] = {}
        for item in active:
            key = self._bucket(item)
            if key is not None:
                producers.setdefault(key, []).append(item)

        admitted: list[PrefixRequest] = []
        remaining: list[PrefixRequest] = []
        decisions: list[FollowerDeferral] = []
        for item in ready:
            if len(admitted) >= max_admissions:
                remaining.append(item)
                continue
            key = self._bucket(item)
            producer, common = self._best(item, producers.get(key, ()))
            if producer is None or common <= item.cached_tokens:
                admitted.append(item)
                self._deferrals.pop(item.request_id, None)
                if key is not None:
                    producers.setdefault(key, []).append(item)
                continue
            decision = FollowerDeferral(
                item.request_id,
                producer.request_id,
                item.namespace,
                item.prompt_token_ids[:common],
            )
            self._deferrals[item.request_id] = decision
            decisions.append(decision)
            remaining.append(item)

        if self.min_saved_tokens and decisions:
            return self._apply_saved_work_floor(
                ready, admitted, decisions, max_admissions
            )
        return AdmissionPlan(tuple(admitted), tuple(remaining), tuple(decisions))

    def order_prefills(
        self, candidates: Iterable[PrefixRequest]
    ) -> tuple[PrefixRequest, ...]:
        candidates = tuple(candidates)
        targets = self.producer_targets
        return tuple(item for item in candidates if item.request_id in targets) + tuple(
            item for item in candidates if item.request_id not in targets
        )

    def chunk_limit(
        self, request_id: Hashable, computed_tokens: int, default_limit: int
    ) -> int:
        target = self.producer_targets.get(request_id, 0)
        return max(default_limit, target - computed_tokens)

    def mark_published(self, producer_id: Hashable, published_tokens: int) -> None:
        previous = self._published_tokens.get(producer_id, 0)
        if published_tokens < previous:
            raise ValueError("a producer publication frontier cannot move backward")
        self._published_tokens[producer_id] = published_tokens
        for follower_id, item in tuple(self._deferrals.items()):
            if (
                item.producer_id == producer_id
                and item.target_tokens <= published_tokens
            ):
                del self._deferrals[follower_id]

    @property
    def producer_targets(self) -> dict[Hashable, int]:
        targets: dict[Hashable, int] = {}
        for item in self._deferrals.values():
            targets[item.producer_id] = max(
                targets.get(item.producer_id, 0), item.target_tokens
            )
        return targets

    @property
    def deferrals(self) -> tuple[FollowerDeferral, ...]:
        return tuple(self._deferrals.values())

    def _bucket(
        self, item: PrefixRequest
    ) -> tuple[Hashable, tuple[int, ...]] | None:
        if len(item.prompt_token_ids) < self.min_prefix_tokens:
            return None
        return item.namespace, item.prompt_token_ids[:self.min_prefix_tokens]

    @staticmethod
    def _common(first: Sequence[int], second: Sequence[int]) -> int:
        for index, (left, right) in enumerate(zip(first, second)):
            if left != right:
                return index
        return min(len(first), len(second))

    @classmethod
    def _best(
        cls,
        follower: PrefixRequest,
        producers: Iterable[PrefixRequest],
    ) -> tuple[PrefixRequest | None, int]:
        best, best_common = None, 0
        for producer in producers:
            common = cls._common(follower.prompt_token_ids, producer.prompt_token_ids)
            if common > best_common:
                best, best_common = producer, common
        return best, best_common

    def _apply_saved_work_floor(
        self,
        ready: tuple[PrefixRequest, ...],
        admitted: list[PrefixRequest],
        decisions: list[FollowerDeferral],
        max_admissions: int,
    ) -> AdmissionPlan:
        ready_by_id = {item.request_id: item for item in ready}
        saved: dict[Hashable, int] = {}
        for item in decisions:
            follower = ready_by_id[item.follower_id]
            saved[item.producer_id] = saved.get(item.producer_id, 0) + max(
                0, item.target_tokens - follower.cached_tokens
            )
        kept = tuple(
            item
            for item in decisions
            if saved[item.producer_id] >= self.min_saved_tokens
        )
        kept_followers = {item.follower_id for item in kept}
        raw_followers = {item.follower_id for item in decisions}
        admitted_ids = {item.request_id for item in admitted}
        for item in ready:
            if item.request_id not in kept_followers:
                self._deferrals.pop(item.request_id, None)
            if (
                item.request_id in raw_followers
                and item.request_id not in kept_followers
                and len(admitted) < max_admissions
            ):
                admitted.append(item)
                admitted_ids.add(item.request_id)
        remaining = tuple(item for item in ready if item.request_id not in admitted_ids)
        return AdmissionPlan(tuple(admitted), remaining, kept)
