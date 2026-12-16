"""Hardware-calibrated MoE inference simulator for 8 GB VRAM / 16 GB RAM / NVMe laptops."""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol


@dataclass(frozen=True)
class HardwareProfile:
    """Physical memory budgets and bandwidths for target local PC hardware."""

    name: str
    vram_budget_gb: float
    ram_budget_gb: float
    ssd_budget_gb: float
    vram_bw_gbps: float
    pcie_bw_gbps: float
    ram_bw_gbps: float
    nvme_bw_gbps: float
    nvme_latency_ms: float = 0.08
    thermal_cpu_factor: float = 0.85

    @classmethod
    def laptop_8gb_16gb_nvme(cls) -> HardwareProfile:
        """Laptop with 8 GB VRAM (e.g. RTX 4060 Laptop), 16 GB RAM, 500 GB NVMe SSD."""
        return cls(
            name="laptop_8gb_16gb_nvme",
            vram_budget_gb=7.2,
            ram_budget_gb=9.2,
            ssd_budget_gb=120.0,
            vram_bw_gbps=256.0,
            pcie_bw_gbps=11.0,
            ram_bw_gbps=48.0,
            nvme_bw_gbps=3.2,
            nvme_latency_ms=0.08,
            thermal_cpu_factor=0.85,
        )

    @classmethod
    def desktop_8gb_32gb_nvme(cls) -> HardwareProfile:
        """Desktop with 8 GB VRAM, 32 GB RAM, NVMe SSD."""
        return cls(
            name="desktop_8gb_32gb_nvme",
            vram_budget_gb=7.4,
            ram_budget_gb=24.0,
            ssd_budget_gb=200.0,
            vram_bw_gbps=288.0,
            pcie_bw_gbps=14.0,
            ram_bw_gbps=64.0,
            nvme_bw_gbps=5.0,
            nvme_latency_ms=0.05,
            thermal_cpu_factor=1.0,
        )

    @classmethod
    def desktop_12gb_32gb_nvme(cls) -> HardwareProfile:
        """Desktop with 12 GB VRAM (e.g. RTX 3060 12 GB), 32 GB RAM, NVMe SSD."""
        return cls(
            name="desktop_12gb_32gb_nvme",
            vram_budget_gb=11.2,
            ram_budget_gb=26.0,
            ssd_budget_gb=250.0,
            vram_bw_gbps=360.0,
            pcie_bw_gbps=16.0,
            ram_bw_gbps=64.0,
            nvme_bw_gbps=5.0,
            nvme_latency_ms=0.05,
            thermal_cpu_factor=1.0,
        )

    @classmethod
    def from_preset(cls, name: str) -> HardwareProfile:
        """Resolve a CLI/Harness hardware preset name into a `HardwareProfile`."""
        presets = {
            "laptop8": cls.laptop_8gb_16gb_nvme,
            "desktop8": cls.desktop_8gb_32gb_nvme,
            "desktop12": cls.desktop_12gb_32gb_nvme,
        }
        factory = presets.get(name)
        if factory is None:
            raise ValueError(f"Unknown hardware preset {name!r}; expected one of {sorted(presets)}")
        return factory()


@dataclass(frozen=True)
class Qwen4MoEModelSpec:
    """Model dimensions calibrated to `Qwen4-35B-A3B` (abliterated / LookAtMyQuant)."""

    name: str = "Qwen4-35B-A3B"
    num_layers: int = 40
    experts_per_layer: int = 128
    top_k: int = 8
    dense_and_head_gb: float = 0.75
    kv_cache_8bit_gb: float = 0.85
    kv_cache_fp16_gb: float = 1.55
    mtp_head_gb: float = 0.37
    mtp_accept_tokens: float = 2.89
    ngram_ssd_gb: float = 6.88
    base_expert_mb_4bit: float = 2.75

    @property
    def total_experts(self) -> int:
        return self.num_layers * self.experts_per_layer


@dataclass(frozen=True)
class BenchMetrics:
    """Measured simulator metrics returned by `BenchmarkVerifier`."""

    ok: bool
    target: str
    score: float
    tok_s: float
    vram_gb: float
    ram_gb: float
    ssd_gb: float
    kl_nats: float | None = None
    vram_hit_rate: float | None = None
    prefetch_hit_rate: float | None = None
    ram_hit_rate: float | None = None
    ssd_miss_rate: float | None = None
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MoECachePolicyProtocol(Protocol):
    """Interface implemented by candidate `magnitude`-style MoE cache/prefetch policies."""

    def on_access(self, layer: int, expert_id: int, step: int) -> None: ...

    def choose_evict(
        self, tier: str, resident_keys: list[tuple[int, int]]
    ) -> tuple[int, int]: ...

    def predict_prefetch(
        self, layer: int, active_experts: list[int], num_layers: int
    ) -> list[tuple[int, int]]: ...

    def should_compute_on_cpu(self, layer: int, expert_id: int) -> bool: ...


def generate_moe_trace(
    spec: Qwen4MoEModelSpec,
    *,
    num_tokens: int = 40,
    seed: int = 42,
) -> list[list[list[int]]]:
    """Generate realistic MoE routing traces with Zipf popularity, topic bursts, and L->L+1 correlation."""
    rng = random.Random(seed)
    n_exp = spec.experts_per_layer

    # Build Zipf weights per layer.
    zipf_weights = [1.0 / ((rank + 1) ** 0.92) for rank in range(n_exp)]
    layer_perms: list[list[int]] = []
    for _ in range(spec.num_layers):
        perm = list(range(n_exp))
        rng.shuffle(perm)
        layer_perms.append(perm)

    # Deterministic inter-layer partner mapping (L, e) -> [(L+1, e1), (L+1, e2)]
    partners: dict[tuple[int, int], list[int]] = {}
    for layer in range(spec.num_layers - 1):
        for e in range(n_exp):
            p1 = (e * 7 + layer * 13 + 3) % n_exp
            p2 = (e * 11 + layer * 5 + 17) % n_exp
            partners[(layer, e)] = [p1, p2]

    trace: list[list[list[int]]] = []
    topic_anchor = rng.randrange(n_exp)

    for tok_idx in range(num_tokens):
        if tok_idx % 8 == 0:
            topic_anchor = rng.randrange(n_exp)

        token_layers: list[list[int]] = []
        prev_chosen: list[int] = []

        for layer in range(spec.num_layers):
            chosen: list[int] = []
            seen: set[int] = set()

            # Strong inter-layer co-activation from L-1
            if layer > 0 and prev_chosen:
                for pe in prev_chosen[:3]:
                    cand = partners[(layer - 1, pe)][0]
                    if cand not in seen and rng.random() < 0.78:
                        chosen.append(cand)
                        seen.add(cand)
                        if len(chosen) >= spec.top_k:
                            break

            # Topic burst affinity
            if len(chosen) < spec.top_k:
                burst_e = (topic_anchor + layer * 3) % n_exp
                if burst_e not in seen and rng.random() < 0.70:
                    chosen.append(burst_e)
                    seen.add(burst_e)

            # Fill remaining slots from Zipf popularity
            while len(chosen) < spec.top_k:
                rank = rng.choices(range(n_exp), weights=zipf_weights, k=1)[0]
                eid = layer_perms[layer][rank]
                if eid not in seen:
                    chosen.append(eid)
                    seen.add(eid)

            token_layers.append(chosen)
            prev_chosen = chosen
        trace.append(token_layers)

    return trace


def load_moe_trace(path: Path) -> list[list[list[int]]]:
    """Load real MoE routing traces saved as JSONL (`{\"layers\": [[...], ...]}`)."""
    trace: list[list[list[int]]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            trace.append([[int(e) for e in layer] for layer in row["layers"]])
    return trace


def evaluate_allocator_plan(
    plan: dict[str, Any],
    profile: HardwareProfile,
    spec: Qwen4MoEModelSpec,
) -> BenchMetrics:
    """Evaluate a `lookatmyquant`-style 3-tier bit-allocation plan on target laptop hardware."""
    required = (
        "hot_fraction",
        "warm_fraction",
        "hot_bpw",
        "warm_bpw",
        "cold_bpw",
        "use_mtp",
        "use_cpu_cold_compute",
        "kv_8bit",
    )
    for key in required:
        if key not in plan:
            return BenchMetrics(
                ok=False,
                target="allocator",
                score=0.0,
                tok_s=0.0,
                vram_gb=0.0,
                ram_gb=0.0,
                ssd_gb=0.0,
                error=f"Missing plan key '{key}'",
            )

    hot_frac = float(plan["hot_fraction"])
    warm_frac = float(plan["warm_fraction"])
    cold_frac = 1.0 - hot_frac - warm_frac
    hot_bpw = float(plan["hot_bpw"])
    warm_bpw = float(plan["warm_bpw"])
    cold_bpw = float(plan["cold_bpw"])
    use_mtp = bool(plan["use_mtp"])
    use_cpu_cold = bool(plan["use_cpu_cold_compute"])
    kv_8bit = bool(plan["kv_8bit"])

    if not (0.0 <= hot_frac <= 1.0 and 0.0 <= warm_frac <= 1.0 and cold_frac >= -1e-6):
        return BenchMetrics(
            ok=False,
            target="allocator",
            score=0.0,
            tok_s=0.0,
            vram_gb=0.0,
            ram_gb=0.0,
            ssd_gb=0.0,
            error=f"Invalid split fractions: hot={hot_frac}, warm={warm_frac}, cold={cold_frac}",
        )
    cold_frac = max(0.0, cold_frac)

    for lbl, bpw in (("hot_bpw", hot_bpw), ("warm_bpw", warm_bpw), ("cold_bpw", cold_bpw)):
        if not (1.5 <= bpw <= 8.0):
            return BenchMetrics(
                ok=False,
                target="allocator",
                score=0.0,
                tok_s=0.0,
                vram_gb=0.0,
                ram_gb=0.0,
                ssd_gb=0.0,
                error=f"{lbl}={bpw} out of supported range [1.5, 8.0]",
            )

    # Compute exact footprints in GB
    expert_gb_at_4bit = (spec.total_experts * spec.base_expert_mb_4bit) / 1024.0
    hot_gb = expert_gb_at_4bit * hot_frac * (hot_bpw / 4.0)
    warm_gb = expert_gb_at_4bit * warm_frac * (warm_bpw / 4.0)
    cold_gb = expert_gb_at_4bit * cold_frac * (cold_bpw / 4.0)

    kv_gb = spec.kv_cache_8bit_gb if kv_8bit else spec.kv_cache_fp16_gb
    mtp_gb = spec.mtp_head_gb if use_mtp else 0.0
    vram_gb = round(spec.dense_and_head_gb + kv_gb + mtp_gb + hot_gb, 3)
    ram_gb = round(warm_gb + (0.35 if use_cpu_cold else 0.15), 3)
    ssd_gb = round(cold_gb + spec.ngram_ssd_gb, 3)

    if vram_gb > profile.vram_budget_gb:
        return BenchMetrics(
            ok=False,
            target="allocator",
            score=0.0,
            tok_s=0.0,
            vram_gb=vram_gb,
            ram_gb=ram_gb,
            ssd_gb=ssd_gb,
            error=f"VRAM overflow: {vram_gb:.2f} GB > {profile.vram_budget_gb:.2f} GB laptop budget",
        )
    if ram_gb > profile.ram_budget_gb:
        return BenchMetrics(
            ok=False,
            target="allocator",
            score=0.0,
            tok_s=0.0,
            vram_gb=vram_gb,
            ram_gb=ram_gb,
            ssd_gb=ssd_gb,
            error=f"RAM overflow: {ram_gb:.2f} GB > {profile.ram_budget_gb:.2f} GB laptop budget",
        )

    # Zipf capture curve: top f fraction of experts captures ~f^0.58 of routing mass.
    hot_mass = hot_frac ** 0.58 if hot_frac > 0 else 0.0
    warm_and_hot_mass = min(1.0, (hot_frac + warm_frac) ** 0.58)
    warm_mass = max(0.0, warm_and_hot_mass - hot_mass)
    cold_mass = max(0.0, 1.0 - warm_and_hot_mass)

    # Calibrated trellis KL proxy (lower is better; matches LookAtMyQuant scaling).
    def _kl_term(bpw: float) -> float:
        return 0.018 * math.exp(-1.25 * (bpw - 2.0))

    kl_nats = round(
        hot_mass * _kl_term(hot_bpw)
        + warm_mass * _kl_term(warm_bpw) * 1.1
        + cold_mass * _kl_term(cold_bpw) * 1.25
        + (0.004 if kv_8bit else 0.0),
        5,
    )

    # Per-step active bytes: 8 experts per layer * 40 layers = 320 expert invocations
    active_invocations = spec.num_layers * spec.top_k
    hot_inv = active_invocations * hot_mass
    warm_inv = active_invocations * warm_mass
    cold_inv = active_invocations * cold_mass

    hot_mb = spec.base_expert_mb_4bit * (hot_bpw / 4.0)
    warm_mb = spec.base_expert_mb_4bit * (warm_bpw / 4.0)
    cold_mb = spec.base_expert_mb_4bit * (cold_bpw / 4.0)

    # GPU dense + VRAM resident expert read time (ms)
    base_gpu_ms = (spec.dense_and_head_gb * 1024.0 + hot_inv * hot_mb) / profile.vram_bw_gbps
    # Warm RAM experts: either PCIe transfer or CPU cold compute overlap
    if use_cpu_cold:
        warm_ms = (warm_inv * warm_mb) / (profile.ram_bw_gbps * profile.thermal_cpu_factor)
        cold_ms = cold_inv * (
            profile.nvme_latency_ms
            + cold_mb / profile.nvme_bw_gbps
            + cold_mb / (profile.ram_bw_gbps * profile.thermal_cpu_factor)
        )
    else:
        warm_ms = (warm_inv * warm_mb) / profile.pcie_bw_gbps
        cold_ms = cold_inv * (profile.nvme_latency_ms + cold_mb / profile.nvme_bw_gbps + cold_mb / profile.pcie_bw_gbps)

    # Layer-1 n-gram lookup on NVMe (~8 KB read per token)
    ngram_ms = profile.nvme_latency_ms + 0.008 / profile.nvme_bw_gbps
    step_ms = base_gpu_ms + warm_ms + cold_ms + ngram_ms

    # MTP 3-bit speculative decoding amortizes streaming over ~1.55x net tokens/step
    if use_mtp:
        step_ms = (step_ms + 2.5) / 1.65

    tok_s = round(1000.0 / max(step_ms, 0.1), 2)
    score = round(tok_s / (1.0 + 4.0 * kl_nats), 4)

    return BenchMetrics(
        ok=True,
        target="allocator",
        score=score,
        tok_s=tok_s,
        vram_gb=vram_gb,
        ram_gb=ram_gb,
        ssd_gb=ssd_gb,
        kl_nats=kl_nats,
        vram_hit_rate=round(hot_mass, 4),
        ram_hit_rate=round(warm_mass, 4),
        ssd_miss_rate=round(cold_mass, 4),
    )


def evaluate_cache_policy(
    policy: MoECachePolicyProtocol,
    profile: HardwareProfile,
    spec: Qwen4MoEModelSpec,
    trace: list[list[list[int]]] | None = None,
) -> BenchMetrics:
    """Evaluate a `magnitude`-style MoE cache + prefetching policy on laptop hardware."""
    if trace is None:
        trace = generate_moe_trace(spec, num_tokens=36, seed=42)

    expert_mb = spec.base_expert_mb_4bit * (3.2 / 4.0)  # ~2.2 MB average compressed expert
    resident_overhead_gb = spec.dense_and_head_gb + spec.kv_cache_8bit_gb + spec.mtp_head_gb
    usable_vram_gb = max(0.5, profile.vram_budget_gb - resident_overhead_gb)

    # Cap resident slots proportionally so a 36-token trace meaningfully exercises eviction & prefetching.
    vram_cap = min(int(usable_vram_gb * 1024.0 / expert_mb), int(spec.total_experts * 0.36))
    ram_cap = min(int(profile.ram_budget_gb * 1024.0 / expert_mb), int(spec.total_experts * 0.44))

    vram_set: set[tuple[int, int]] = set()
    ram_set: set[tuple[int, int]] = set()
    prefetched_vram: set[tuple[int, int]] = set()

    vram_hits = 0
    prefetch_hits = 0
    ram_hits = 0
    cpu_cold_hits = 0
    ssd_misses = 0
    total_accesses = 0
    total_ms = 0.0
    step = 0

    def _insert_vram(key: tuple[int, int]) -> None:
        if key in vram_set:
            return
        if len(vram_set) >= vram_cap:
            ev = policy.choose_evict("vram", list(vram_set))
            if ev not in vram_set:
                raise ValueError(f"choose_evict('vram', ...) returned non-resident key {ev}")
            vram_set.remove(ev)
            prefetched_vram.discard(ev)
            _insert_ram(ev)
        vram_set.add(key)

    def _insert_ram(key: tuple[int, int]) -> None:
        if key in ram_set or key in vram_set:
            return
        if len(ram_set) >= ram_cap:
            ev = policy.choose_evict("ram", list(ram_set))
            if ev not in ram_set:
                raise ValueError(f"choose_evict('ram', ...) returned non-resident key {ev}")
            ram_set.remove(ev)
        ram_set.add(key)

    for token_layers in trace:
        prefetched_vram.clear()
        token_ms = (spec.dense_and_head_gb * 1024.0) / profile.vram_bw_gbps
        token_ms += profile.nvme_latency_ms + 0.008 / profile.nvme_bw_gbps

        for layer, experts in enumerate(token_layers):
            for eid in experts:
                key = (layer, eid)
                total_accesses += 1
                policy.on_access(layer, eid, step)
                step += 1

                if key in vram_set:
                    if key in prefetched_vram:
                        prefetch_hits += 1
                        prefetched_vram.discard(key)
                        # Overlapped prefetch paid only residual PCIe overhead
                        token_ms += 0.25 * (expert_mb / profile.pcie_bw_gbps)
                    else:
                        vram_hits += 1
                    token_ms += expert_mb / profile.vram_bw_gbps
                elif key in ram_set:
                    ram_hits += 1
                    if policy.should_compute_on_cpu(layer, eid):
                        cpu_cold_hits += 1
                        token_ms += expert_mb / (profile.ram_bw_gbps * profile.thermal_cpu_factor)
                    else:
                        token_ms += expert_mb / profile.pcie_bw_gbps
                        ram_set.remove(key)
                        _insert_vram(key)
                else:
                    ssd_misses += 1
                    if policy.should_compute_on_cpu(layer, eid):
                        cpu_cold_hits += 1
                        token_ms += profile.nvme_latency_ms + expert_mb / profile.nvme_bw_gbps + (
                            expert_mb / (profile.ram_bw_gbps * profile.thermal_cpu_factor)
                        )
                        _insert_ram(key)
                    else:
                        token_ms += (
                            profile.nvme_latency_ms
                            + expert_mb / profile.nvme_bw_gbps
                            + expert_mb / profile.pcie_bw_gbps
                        )
                        _insert_vram(key)

            # Asynchronous prefetching for next layer(s) from RAM -> VRAM (max 6 per layer)
            preds = policy.predict_prefetch(layer, experts, spec.num_layers)[:6]
            for pl, pe in preds:
                if not (0 <= pl < spec.num_layers and 0 <= pe < spec.experts_per_layer):
                    continue
                pkey = (pl, pe)
                if pkey in ram_set and pkey not in vram_set:
                    ram_set.remove(pkey)
                    _insert_vram(pkey)
                    prefetched_vram.add(pkey)

        # MTP 3-bit speculative verification amortization
        total_ms += (token_ms + 2.0) / 1.55

    tok_s = round((len(trace) * 1000.0) / max(total_ms, 0.1), 2)
    vram_gb = round(resident_overhead_gb + (len(vram_set) * expert_mb) / 1024.0, 3)
    ram_gb = round((len(ram_set) * expert_mb) / 1024.0 + 0.25, 3)
    ssd_gb = round(spec.ngram_ssd_gb + (spec.total_experts * expert_mb) / 1024.0, 3)

    return BenchMetrics(
        ok=True,
        target="prefetch",
        score=tok_s,
        tok_s=tok_s,
        vram_gb=vram_gb,
        ram_gb=ram_gb,
        ssd_gb=ssd_gb,
        vram_hit_rate=round(vram_hits / max(total_accesses, 1), 4),
        prefetch_hit_rate=round(prefetch_hits / max(total_accesses, 1), 4),
        ram_hit_rate=round(ram_hits / max(total_accesses, 1), 4),
        ssd_miss_rate=round(ssd_misses / max(total_accesses, 1), 4),
    )
