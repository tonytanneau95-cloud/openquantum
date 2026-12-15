"""Baseline Magnitude-style MoE cache policy (FIFO eviction, no prefetch, no CPU cold compute)."""

from __future__ import annotations


class MoECachePolicy:
    """Naive baseline expert cache policy without inter-layer prefetching."""

    def __init__(self) -> None:
        self.access_order: dict[tuple[int, int], int] = {}

    def on_access(self, layer: int, expert_id: int, step: int) -> None:
        key = (layer, expert_id)
        if key not in self.access_order:
            self.access_order[key] = step

    def choose_evict(
        self, tier: str, resident_keys: list[tuple[int, int]]
    ) -> tuple[int, int]:
        del tier
        return min(resident_keys, key=lambda k: self.access_order.get(k, 0))

    def predict_prefetch(
        self, layer: int, active_experts: list[int], num_layers: int
    ) -> list[tuple[int, int]]:
        del layer, active_experts, num_layers
        return []

    def should_compute_on_cpu(self, layer: int, expert_id: int) -> bool:
        del layer, expert_id
        return False
