from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import prod

import torch


HostLease = tuple[int, int]


@dataclass(slots=True)
class _HostSlot:
    generation: int = 0
    residency_ref_count: int = 0
    transfer_ref_count: int = 0

    @property
    def ref_count(self) -> int:
        return self.residency_ref_count + self.transfer_ref_count


class PinnedKVPool:
    """A fixed-size pinned host slab split into generation-checked KV pages."""

    def __init__(
        self,
        num_slots: int,
        page_shape: tuple[int, ...],
        dtype: torch.dtype,
        *,
        max_inflight_transfers: int = 2,
        max_inflight_bytes: int | None = None,
    ):
        if num_slots <= 0:
            raise ValueError("a pinned KV pool needs at least one slot")
        if not page_shape or any(width <= 0 for width in page_shape):
            raise ValueError("pinned KV page dimensions must be positive")
        if max_inflight_transfers <= 0:
            raise ValueError("max_inflight_transfers must be positive")

        element_size = torch.empty((), dtype=dtype, device="cpu").element_size()
        self.page_shape = tuple(page_shape)
        self.page_bytes = prod(page_shape) * element_size
        if max_inflight_bytes is None:
            max_inflight_bytes = max_inflight_transfers * self.page_bytes
        if max_inflight_bytes < self.page_bytes:
            raise ValueError("max_inflight_bytes must fit one KV page")

        self.max_inflight_transfers = max_inflight_transfers
        self.max_inflight_bytes = max_inflight_bytes
        self.storage = torch.empty(
            (num_slots, *page_shape),
            dtype=dtype,
            device="cpu",
            pin_memory=True,
        )
        if not self.storage.is_pinned():
            raise RuntimeError("CUDA returned pageable memory for the pinned KV pool")

        self._slots = [_HostSlot() for _ in range(num_slots)]
        self._free_slot_ids = deque(range(num_slots))
        self._used_slot_ids: set[int] = set()
        self._inflight_transfers = 0

    @classmethod
    def from_byte_capacity(
        cls,
        capacity_bytes: int,
        page_shape: tuple[int, ...],
        dtype: torch.dtype,
        **kwargs,
    ) -> PinnedKVPool:
        if capacity_bytes <= 0:
            raise ValueError("pinned KV capacity must be positive")
        page_bytes = prod(page_shape) * torch.empty(
            (), dtype=dtype, device="cpu"
        ).element_size()
        num_slots = capacity_bytes // page_bytes
        if num_slots == 0:
            raise ValueError("pinned KV capacity must fit one complete page")
        return cls(num_slots, page_shape, dtype, **kwargs)

    @property
    def num_slots(self) -> int:
        return len(self._slots)

    @property
    def capacity_bytes(self) -> int:
        return self.num_slots * self.page_bytes

    @property
    def num_free_slots(self) -> int:
        return len(self._free_slot_ids)

    def ref_totals(self) -> tuple[int, int]:
        return (
            sum(slot.residency_ref_count for slot in self._slots),
            sum(slot.transfer_ref_count for slot in self._slots),
        )

    @property
    def inflight_transfers(self) -> int:
        return self._inflight_transfers

    @property
    def inflight_bytes(self) -> int:
        return self._inflight_transfers * self.page_bytes

    @property
    def has_transfer_credit(self) -> bool:
        return (
            self._inflight_transfers < self.max_inflight_transfers
            and self.inflight_bytes + self.page_bytes
            <= self.max_inflight_bytes
        )

    def try_reserve(self) -> HostLease | None:
        if not self._free_slot_ids or not self._try_acquire_transfer_credit():
            return None
        slot_id = self._free_slot_ids.popleft()
        slot = self._slots[slot_id]
        if slot.ref_count:
            self._release_transfer_credit()
            raise RuntimeError("free pinned KV slot still has references")
        slot.generation += 1
        slot.transfer_ref_count = 1
        self._used_slot_ids.add(slot_id)
        return slot_id, slot.generation

    def commit_reservation(self, lease: HostLease) -> None:
        slot = self._slot(lease)
        if slot.residency_ref_count or slot.transfer_ref_count != 1:
            raise RuntimeError("pinned KV reservation is not exclusively transferable")
        slot.residency_ref_count = 1
        slot.transfer_ref_count = 0
        self._release_transfer_credit()

    def rollback_reservation(self, lease: HostLease) -> None:
        slot = self._slot(lease)
        if slot.residency_ref_count or slot.transfer_ref_count != 1:
            raise RuntimeError("pinned KV reservation cannot be rolled back")
        slot.transfer_ref_count = 0
        self._release_transfer_credit()
        self._free(lease[0])

    def try_pin_for_transfer(self, lease: HostLease) -> bool:
        slot = self._slot(lease)
        if not slot.residency_ref_count or not self._try_acquire_transfer_credit():
            return False
        slot.transfer_ref_count += 1
        return True

    def unpin_after_transfer(self, lease: HostLease) -> None:
        slot = self._slot(lease)
        if slot.transfer_ref_count <= 0:
            raise RuntimeError("pinned KV slot has no transfer pin")
        slot.transfer_ref_count -= 1
        self._release_transfer_credit()
        if slot.ref_count == 0:
            self._free(lease[0])

    def release_residency(self, lease: HostLease) -> None:
        slot = self._slot(lease)
        if slot.residency_ref_count != 1:
            raise RuntimeError("pinned KV slot has no exclusive residency")
        slot.residency_ref_count = 0
        if slot.ref_count == 0:
            self._free(lease[0])

    def page(self, lease: HostLease) -> torch.Tensor:
        self._slot(lease)
        return self.storage[lease[0]]

    def refs(self, lease: HostLease) -> tuple[int, int]:
        slot = self._slot(lease)
        return slot.residency_ref_count, slot.transfer_ref_count

    def _slot(self, lease: HostLease) -> _HostSlot:
        slot_id, generation = lease
        if not 0 <= slot_id < self.num_slots:
            raise IndexError("pinned KV slot ID is outside the pool")
        slot = self._slots[slot_id]
        if slot.generation != generation or slot_id not in self._used_slot_ids:
            raise RuntimeError("stale pinned KV lease")
        return slot

    def _try_acquire_transfer_credit(self) -> bool:
        if not self.has_transfer_credit:
            return False
        self._inflight_transfers += 1
        return True

    def _release_transfer_credit(self) -> None:
        if self._inflight_transfers <= 0:
            raise RuntimeError("pinned KV transfer accounting underflow")
        self._inflight_transfers -= 1

    def _free(self, slot_id: int) -> None:
        slot = self._slots[slot_id]
        if slot.ref_count:
            raise RuntimeError("cannot free a referenced pinned KV slot")
        self._used_slot_ids.remove(slot_id)
        self._free_slot_ids.append(slot_id)
