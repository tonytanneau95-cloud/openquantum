"""Improved MoE cache policy: LRU+LFU hybrid eviction, co-activation prefetch, CPU cold compute."""

from __future__ import annotations

from collections import defaultdict


class MoECachePolicy:
    """LRU+LFU hybrid eviction with co-activation prefetch and CPU cold compute."""

    def __init__(self) -> None:
        self.last_access: dict[tuple[int, int], int] = {}
        self.freq: dict[tuple[int, int], int] = defaultdict(int)
        # co-activation: (layer, expert) -> {next_expert: count}
        self.coact: dict[tuple[int, int], dict[int, int]] = defaultdict(
            lambda: defaultdict(int)
        )
        self._last_active: dict[int, list[int]] = {}
        self._seen: set[tuple[int, int]] = set()

    def on_access(self, layer: int, expert_id: int, step: int) -> None:
        key = (layer, expert_id)
        self.last_access[key] = step
        self.freq[key] += 1

    def _record_coactivation(self, layer: int, active_experts: list[int]) -> None:
        prev = self._last_active.get(layer - 1)
        if prev:
            for e in active_experts:
                for p in prev:
                    self.coact[(layer - 1, p)][e] += 1
        self._last_active[layer] = list(active_experts)

    def choose_evict(
        self, tier: str, resident_keys: list[tuple[int, int]]
    ) -> tuple[int, int]:
        del tier
        # Evict lowest (freq, recency) — protects hot experts
        return min(
            resident_keys,
            key=lambda k: (self.freq.get(k, 0), self.last_access.get(k, 0)),
        )

    def predict_prefetch(
        self, layer: int, active_experts: list[int], num_layers: int
    ) -> list[tuple[int, int]]:
        self._record_coactivation(layer, active_experts)
        if layer + 1 >= num_layers:
            return []
        # Predict next-layer experts from co-activation history
        scores: dict[int, int] = defaultdict(int)
        for e in active_experts:
            for nxt, c in self.coact.get((layer, e), {}).items():
                scores[nxt] += c
        # Fallback: same experts tend to recur across layers
        for e in active_experts:
            scores[e] += 1
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        return [(layer + 1, e) for e, _ in ranked[: len(active_experts)]]

    def should_compute_on_cpu(self, layer: int, expert_id: int) -> bool:
        key = (layer, expert_id)
        # Cold, rarely-used experts: CPU compute beats blocking transfer
        return self.freq.get(key, 0) <= 1
