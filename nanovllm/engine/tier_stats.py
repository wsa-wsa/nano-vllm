from __future__ import annotations

from dataclasses import dataclass, field

from nanovllm.engine.kv_materialization import (
    MaterializationDecision,
    MaterializationKind,
    MaterializationReason,
)
from nanovllm.engine.kv_transfer import KVTransferKind


_TRANSFER_KEYS = (
    "prepared_ops", "success_ops", "failure_ops", "cancel_ops", "stale_ops",
    "success_bytes", "failure_bytes", "cancel_bytes",
)
_EVENT_KEYS = (
    "recompute_after_failure", "cpu_evictions", "gpu_evictions",
    "host_backpressure", "gpu_backpressure", "restore_leaders",
    "coalesced_waiters", "partial_transfers", "cow_after_restore",
)


@dataclass(slots=True)
class TierCacheStats:
    """Fixed-label lifetime aggregates for one PrefixBlockManager."""

    d2h: list[int] = field(default_factory=lambda: [0] * len(_TRANSFER_KEYS))
    h2d: list[int] = field(default_factory=lambda: [0] * len(_TRANSFER_KEYS))
    decisions: dict[MaterializationKind, int] = field(
        default_factory=lambda: {kind: 0 for kind in MaterializationKind}
    )
    reasons: dict[MaterializationReason, int] = field(
        default_factory=lambda: {reason: 0 for reason in MaterializationReason}
    )
    h2d_observation: list[int] = field(default_factory=lambda: [0] * 4)
    prefill_observation: list[int] = field(default_factory=lambda: [0] * 4)
    readonly_observation: list[int] = field(default_factory=lambda: [0] * 4)
    recompute_after_failure: int = 0
    cpu_evictions: int = 0
    gpu_evictions: int = 0
    host_backpressure: int = 0
    gpu_backpressure: int = 0
    restore_leaders: int = 0
    coalesced_waiters: int = 0
    partial_transfers: int = 0
    cow_after_restore: int = 0

    def record_transfer_prepared(
        self,
        kind: KVTransferKind,
        partial: bool,
    ) -> None:
        self._transfer(kind)[0] += 1
        if partial:
            self.partial_transfers += 1

    def record_transfer_terminal(
        self,
        kind: KVTransferKind,
        outcome: str,
        byte_count: int,
    ) -> None:
        stats = self._transfer(kind)
        if outcome == "success":
            stats[1] += 1
            stats[5] += byte_count
        elif outcome in ("failure", "stale"):
            stats[2] += 1
            stats[6] += byte_count
            if outcome == "stale":
                stats[4] += 1
        elif outcome == "cancel":
            stats[3] += 1
            stats[7] += byte_count
        else:
            raise ValueError("unknown tier transfer outcome")

    def record_decision(self, decision: MaterializationDecision) -> None:
        self.decisions[decision.kind] += 1
        self.reasons[decision.reason] += 1
        if decision.reason is MaterializationReason.TRANSFER_FAILURE:
            self.recompute_after_failure += 1

    def record_observation(
        self,
        prefill: bool,
        amount: int,
        duration_us: int,
        estimate: int,
    ) -> None:
        if amount <= 0 or duration_us <= 0 or estimate <= 0:
            raise ValueError("tier observations must be positive")
        stats = self.prefill_observation if prefill else self.h2d_observation
        stats[0] += 1
        stats[1] += amount
        stats[2] += duration_us
        stats[3] = estimate

    def record_readonly_observation(
        self,
        context_tokens: int,
        duration_us: int,
        estimate_us: int,
    ) -> None:
        if context_tokens <= 0 or duration_us <= 0 or estimate_us <= 0:
            raise ValueError("tier observations must be positive")
        self.readonly_observation[0] += 1
        self.readonly_observation[1] += context_tokens
        self.readonly_observation[2] += duration_us
        self.readonly_observation[3] = estimate_us

    def snapshot(self, **gauges) -> dict[str, object]:
        return {
            "enabled": True,
            **gauges,
            "transfers": {
                "d2h": dict(zip(_TRANSFER_KEYS, self.d2h)),
                "h2d": dict(zip(_TRANSFER_KEYS, self.h2d)),
            },
            "decisions": {kind.value: n for kind, n in self.decisions.items()},
            "decision_reasons": {
                reason.value: n for reason, n in self.reasons.items()
            },
            "events": {name: getattr(self, name) for name in _EVENT_KEYS},
            "observations": {
                "h2d": self._observation(False),
                "prefill": self._observation(True),
                "readonly_query": {
                    "samples": self.readonly_observation[0],
                    "context_tokens": self.readonly_observation[1],
                    "duration_us": self.readonly_observation[2],
                    "estimate_us": self.readonly_observation[3],
                },
            },
        }

    def _transfer(self, kind: KVTransferKind) -> list[int]:
        return self.d2h if kind is KVTransferKind.D2H else self.h2d

    def _observation(self, prefill: bool) -> dict[str, int]:
        stats = self.prefill_observation if prefill else self.h2d_observation
        return {
            "samples": stats[0],
            "tokens" if prefill else "bytes": stats[1],
            "duration_us": stats[2],
            (
                "estimate_tokens_per_second"
                if prefill else "estimate_bytes_per_second"
            ): stats[3],
        }
