from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from nanovllm.engine.pinned_kv_pool import HostLease


GpuLease = tuple[int, int]


class KVTransferKind(str, Enum):
    D2H = "d2h"
    H2D = "h2d"


@dataclass(frozen=True, slots=True)
class KVTransferAction:
    """Immutable physical identity for one asynchronous page transfer."""

    transfer_id: int
    kind: KVTransferKind
    entry_id: int
    entry_epoch: int
    gpu_lease: GpuLease
    cpu_lease: HostLease
    valid_tokens: int


@dataclass(frozen=True, slots=True)
class KVTransferCompletion:
    """A quiescent transfer outcome returned by the device runtime."""

    action: KVTransferAction
    succeeded: bool
    error_class: str | None = None
    recoverable: bool = False
