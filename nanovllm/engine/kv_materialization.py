from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class MaterializationKind(str, Enum):
    JOIN_RESTORE = "join_restore"
    RESTORE = "restore"
    RECOMPUTE = "recompute"
    WAIT_CAPACITY = "wait_capacity"


class MaterializationReason(str, Enum):
    COMPATIBLE_INFLIGHT = "compatible_inflight"
    RESTORE_FASTER = "restore_faster"
    RECOMPUTE_FASTER = "recompute_faster"
    CAPACITY_PENDING = "capacity_pending"
    CAPACITY_UNAVAILABLE = "capacity_unavailable"
    TRANSFER_FAILURE = "transfer_failure"
    DECODE_LOAD = "decode_load"


@dataclass(frozen=True, slots=True)
class MaterializationSnapshot:
    restore_bytes: int
    recompute_tokens: int
    join_admissible: bool = False
    restore_admissible: bool = True
    capacity_wait: bool = False
    needs_readonly_query: bool = False
    reuse_count: int = 1
    output_tokens: int = 0

    def __post_init__(self) -> None:
        if self.restore_bytes <= 0:
            raise ValueError("restore_bytes must be positive")
        if self.recompute_tokens <= 0:
            raise ValueError("recompute_tokens must be positive")
        if self.reuse_count <= 0:
            raise ValueError("reuse_count must be positive")
        if self.output_tokens < 0:
            raise ValueError("output_tokens must be non-negative")


@dataclass(frozen=True, slots=True)
class MaterializationDecision:
    kind: MaterializationKind
    reason: MaterializationReason
    restore_us: int
    recompute_us: int


@dataclass(slots=True)
class BoundedEWMA:
    value: int
    minimum: int
    maximum: int
    sample_weight: int = 1
    weight_scale: int = 4

    def __post_init__(self) -> None:
        if self.minimum <= 0 or self.maximum < self.minimum:
            raise ValueError("EWMA bounds must be positive and ordered")
        if not self.minimum <= self.value <= self.maximum:
            raise ValueError("initial EWMA value is outside its bounds")
        if not 0 < self.sample_weight <= self.weight_scale:
            raise ValueError("EWMA sample weight is invalid")

    def observe(self, sample: int) -> int:
        if sample <= 0:
            raise ValueError("EWMA samples must be positive")
        bounded = min(max(sample, self.minimum), self.maximum)
        previous_weight = self.weight_scale - self.sample_weight
        numerator = (
            self.value * previous_weight
            + bounded * self.sample_weight
        )
        self.value = min(
            max(
                (numerator + self.weight_scale // 2)
                // self.weight_scale,
                self.minimum,
            ),
            self.maximum,
        )
        return self.value


class KVMaterializationPolicy:
    """Compare one CPU page restore with recomputing the same tokens."""

    def __init__(
        self,
        *,
        h2d_bytes_per_second: int = 12_000_000_000,
        prefill_tokens_per_second: int = 20_000,
        h2d_fixed_overhead_us: int = 20,
        readonly_query_us: int = 1,
        max_restore_output_tokens: int = 64,
        restore_hysteresis_percent: int = 10,
        ewma_sample_weight: int = 1,
        ewma_weight_scale: int = 4,
    ) -> None:
        if h2d_fixed_overhead_us < 0:
            raise ValueError("H2D fixed overhead must be non-negative")
        if max_restore_output_tokens < 0:
            raise ValueError("max restore output tokens must be non-negative")
        if not 0 <= restore_hysteresis_percent < 100:
            raise ValueError("restore hysteresis must be in [0, 100)")
        self.h2d_bandwidth = BoundedEWMA(
            h2d_bytes_per_second,
            1,
            1_000_000_000_000_000,
            ewma_sample_weight,
            ewma_weight_scale,
        )
        self.prefill_throughput = BoundedEWMA(
            prefill_tokens_per_second,
            1,
            1_000_000_000,
            ewma_sample_weight,
            ewma_weight_scale,
        )
        self.readonly_query_latency = BoundedEWMA(
            readonly_query_us,
            1,
            10_000_000,
            ewma_sample_weight,
            ewma_weight_scale,
        )
        self.h2d_fixed_overhead_us = h2d_fixed_overhead_us
        self.max_restore_output_tokens = max_restore_output_tokens
        self.restore_hysteresis_percent = restore_hysteresis_percent

    @staticmethod
    def _ceil_div(numerator: int, denominator: int) -> int:
        return (numerator + denominator - 1) // denominator

    def choose(
        self,
        snapshot: MaterializationSnapshot,
    ) -> MaterializationDecision:
        restore_us, recompute_us = self.estimate(snapshot)
        if snapshot.join_admissible:
            kind = MaterializationKind.JOIN_RESTORE
            reason = MaterializationReason.COMPATIBLE_INFLIGHT
        elif not snapshot.restore_admissible:
            if snapshot.capacity_wait:
                kind = MaterializationKind.WAIT_CAPACITY
                reason = MaterializationReason.CAPACITY_PENDING
            else:
                kind = MaterializationKind.RECOMPUTE
                reason = MaterializationReason.CAPACITY_UNAVAILABLE
        elif (
            self.max_restore_output_tokens
            and snapshot.output_tokens > self.max_restore_output_tokens
        ):
            kind = MaterializationKind.RECOMPUTE
            reason = MaterializationReason.DECODE_LOAD
        elif restore_us * 100 <= (
            recompute_us * (100 - self.restore_hysteresis_percent)
        ):
            kind = MaterializationKind.RESTORE
            reason = MaterializationReason.RESTORE_FASTER
        else:
            kind = MaterializationKind.RECOMPUTE
            reason = MaterializationReason.RECOMPUTE_FASTER
        return MaterializationDecision(
            kind,
            reason,
            restore_us,
            recompute_us,
        )

    def estimate(
        self,
        snapshot: MaterializationSnapshot,
    ) -> tuple[int, int]:
        restore_us = self.h2d_fixed_overhead_us + self._ceil_div(
            snapshot.restore_bytes * 1_000_000,
            self.h2d_bandwidth.value,
        )
        if snapshot.needs_readonly_query:
            restore_us += (
                self.readonly_query_latency.value * snapshot.reuse_count
            )
        recompute_us = snapshot.reuse_count * self._ceil_div(
            snapshot.recompute_tokens * 1_000_000,
            self.prefill_throughput.value,
        )
        return restore_us, recompute_us

    def observe_h2d(self, byte_count: int, duration_us: int) -> int:
        if byte_count <= 0 or duration_us <= 0:
            raise ValueError("H2D observation must be positive")
        copy_us = max(1, duration_us - self.h2d_fixed_overhead_us)
        measured = max(1, byte_count * 1_000_000 // copy_us)
        return self.h2d_bandwidth.observe(measured)

    def observe_prefill(self, token_count: int, duration_us: int) -> int:
        if token_count <= 0 or duration_us <= 0:
            raise ValueError("Prefill observation must be positive")
        measured = max(1, token_count * 1_000_000 // duration_us)
        return self.prefill_throughput.observe(measured)

    def observe_readonly_query(self, duration_us: int) -> int:
        return self.readonly_query_latency.observe(duration_us)
