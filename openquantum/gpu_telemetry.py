"""Real-GPU telemetry and benchmark miner for LookAtMyQuant and Magnitude runs."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_LANDING_RE = re.compile(
    r"demand\s+(\d+):\s+read\s+[0-9.]+\s+ms.*?;\s+hinted\s+(\d+):"
)
_PREFETCH_RE = re.compile(
    r"evicted=(\d+)\s+unused=\d+\s+evicted_reread=(\d+)\s+evicted_reread_bytes=(\d+)"
)
_DMA_RE = re.compile(
    r"b_wait_ms=([0-9.]+)\s+b_issue_ms=([0-9.]+)"
)
_TIMELINE_RE = re.compile(
    r"ce_tail_file_ms=([0-9.]+)\s+ce_tail_ram_ms=([0-9.]+).*?"
    r"reactor_file=(\d+)\s+reactor_ram=(\d+)"
)


@dataclass(frozen=True)
class MagnitudeLogMetrics:
    """Aggregated low-level MoE streaming metrics parsed from Magnitude engine logs."""

    demand_landings: int
    hinted_landings: int
    evicted: int
    evicted_reread: int
    evicted_reread_bytes: int
    b_wait_ms_mean: float
    b_issue_ms_mean: float
    ce_tail_file_ms_mean: float
    ce_tail_ram_ms_mean: float
    reactor_file_total: int
    reactor_ram_total: int
    log_lines_matched: int


@dataclass(frozen=True)
class MagnitudeBenchSummary:
    """Summary of real-GPU Magnitude benchmarks under laptop vs 48 GB reference budgets."""

    model: str
    engine: str
    laptop8_cold_tok_s: float
    laptop8_warm_tok_s: float
    laptop8_peak_vram_gb: float
    laptop8_vram_ok: bool
    reference_tok_s: float
    laptop8_vs_ref_ratio: float
    laptop8_steady_tok_s: float = 0.0
    log_metrics: MagnitudeLogMetrics | None = None


@dataclass(frozen=True)
class LamqBenchSummary:
    """Summary of real-GPU LookAtMyQuant ablation benchmarks under 8 GB VRAM budget."""

    gpu: str
    baseline_cold_tok_s: float
    best_exact_tok_s: float
    best_exact_name: str
    best_overall_tok_s: float
    best_overall_name: str
    best_peak_vram_gb: float
    best_gpu_hit_rate: float
    best_prefetch_hit_rate: float
    ssd_io_reduction_x: float
    bit_exact_failures: int


@dataclass(frozen=True)
class GpuWeaknessReport:
    """Combined real-GPU weakness report feeding Harness² Propose-Probe-Compose."""

    benchmarks_scanned: int
    logs_scanned: int
    vram_budget_gb: float
    lamq: LamqBenchSummary | None
    magnitude: MagnitudeBenchSummary | None
    bottlenecks: list[str]
    recommended_mutations: list[str]

    def to_dict(self) -> dict[str, Any]:
        """Convert report into a JSON-serializable dictionary."""
        return asdict(self)

    def render_markdown(self) -> str:
        """Render a concise Markdown telemetry summary for LLM proposers and CLI output."""
        lines = [
            f"# Real-GPU Telemetry Report (VRAM budget <= {self.vram_budget_gb:.2f} GB)",
            f"- Benchmarks scanned: {self.benchmarks_scanned}",
            f"- Engine logs scanned: {self.logs_scanned}",
        ]
        if self.lamq is not None:
            l = self.lamq
            lines.extend(
                [
                    "",
                    f"## LookAtMyQuant ({l.gpu})",
                    f"- Baseline cold_ssd: {l.baseline_cold_tok_s:.2f} tok/s",
                    f"- Best bit-exact: {l.best_exact_tok_s:.2f} tok/s ({l.best_exact_name})",
                    f"- Best overall: {l.best_overall_tok_s:.2f} tok/s ({l.best_overall_name}, VRAM={l.best_peak_vram_gb:.3f} GB)",
                    f"- Hit rates: GPU={l.best_gpu_hit_rate:.1%}, Prefetch={l.best_prefetch_hit_rate:.1%}, SSD I/O cut={l.ssd_io_reduction_x:.1f}x",
                    f"- Bit-exact failures (stock-router configs): {l.bit_exact_failures}",
                ]
            )
        if self.magnitude is not None:
            m = self.magnitude
            lines.extend(
                [
                    "",
                    f"## Magnitude ({m.engine})",
                    f"- Model: {m.model}",
                    (
                        f"- Laptop 8GB cold_ssd: {m.laptop8_cold_tok_s:.2f} tok/s | "
                        f"warm_ram: {m.laptop8_warm_tok_s:.2f} tok/s"
                        + (f" (steady: {m.laptop8_steady_tok_s:.2f} tok/s)" if m.laptop8_steady_tok_s > 0 else "")
                    ),
                    f"- Laptop peak VRAM: {m.laptop8_peak_vram_gb:.3f} GB (ok={m.laptop8_vram_ok})",
                    f"- Unconstrained 48 GB reference: {m.reference_tok_s:.2f} tok/s ({m.laptop8_vs_ref_ratio:.1%} retained under 8 GB cap)",
                ]
            )
            if m.log_metrics is not None:
                lm = m.log_metrics
                lines.append(
                    f"- Logs: demand={lm.demand_landings}, hinted={lm.hinted_landings}, "
                    f"evicted_reread={lm.evicted_reread} ({lm.evicted_reread_bytes / 1e6:.2f} MB), "
                    f"b_wait={lm.b_wait_ms_mean:.2f} ms, ce_tail_file={lm.ce_tail_file_ms_mean:.2f} ms"
                )
        if self.bottlenecks:
            lines.extend(["", "## Detected Bottlenecks"] + [f"- {b}" for b in self.bottlenecks])
        if self.recommended_mutations:
            lines.extend(
                ["", "## Recommended Harness² Mutations"]
                + [f"- {r}" for r in self.recommended_mutations]
            )
        return "\n".join(lines) + "\n"


def _mean(vals: list[float]) -> float:
    return round(sum(vals) / len(vals), 3) if vals else 0.0


def parse_magnitude_logs(log_paths: list[Path]) -> MagnitudeLogMetrics:
    """Parse Magnitude engine log lines into aggregated expert streaming telemetry."""
    demand = 0
    hinted = 0
    evicted = 0
    evicted_reread = 0
    evicted_reread_bytes = 0
    reactor_file = 0
    reactor_ram = 0
    matched = 0
    b_waits: list[float] = []
    b_issues: list[float] = []
    ce_files: list[float] = []
    ce_rams: list[float] = []

    for path in log_paths:
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            hit = False
            m_land = _LANDING_RE.search(line)
            if m_land:
                demand += int(m_land.group(1))
                hinted += int(m_land.group(2))
                hit = True
            m_pref = _PREFETCH_RE.search(line)
            if m_pref:
                evicted += int(m_pref.group(1))
                evicted_reread += int(m_pref.group(2))
                evicted_reread_bytes += int(m_pref.group(3))
                hit = True
            m_dma = _DMA_RE.search(line)
            if m_dma:
                b_waits.append(float(m_dma.group(1)))
                b_issues.append(float(m_dma.group(2)))
                hit = True
            m_time = _TIMELINE_RE.search(line)
            if m_time:
                ce_files.append(float(m_time.group(1)))
                ce_rams.append(float(m_time.group(2)))
                reactor_file += int(m_time.group(3))
                reactor_ram += int(m_time.group(4))
                hit = True
            if hit:
                matched += 1

    return MagnitudeLogMetrics(
        demand_landings=demand,
        hinted_landings=hinted,
        evicted=evicted,
        evicted_reread=evicted_reread,
        evicted_reread_bytes=evicted_reread_bytes,
        b_wait_ms_mean=_mean(b_waits),
        b_issue_ms_mean=_mean(b_issues),
        ce_tail_file_ms_mean=_mean(ce_files),
        ce_tail_ram_ms_mean=_mean(ce_rams),
        reactor_file_total=reactor_file,
        reactor_ram_total=reactor_ram,
        log_lines_matched=matched,
    )


def _lamq_gpu_hit_rate(row: dict[str, Any]) -> float:
    gpu_d = row.get("gpu_cache_delta") or {}
    gh = int(gpu_d.get("gpu_hits", 0))
    gm = int(gpu_d.get("gpu_misses", 0))
    return (gh / (gh + gm)) if (gh + gm) > 0 else 0.0


def _lamq_prefetch_hit_rate(row: dict[str, Any]) -> float:
    cold_d = row.get("cold_store_delta") or {}
    ph = int(cold_d.get("prefetch_hits", 0))
    ps = int(cold_d.get("prefetch_submitted", 0))
    return (ph / ps) if ps > 0 else 0.0


def parse_lamq_benchmark(json_path: Path, vram_budget_gb: float = 7.2) -> LamqBenchSummary:
    """Summarize a LookAtMyQuant RunPod/laptop ablation JSON artifact."""
    raw = json.loads(Path(json_path).read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = raw.get("results") or []
    gpu = str(raw.get("gpu") or "unknown")

    base_rows = [
        r
        for r in rows
        if r.get("name") == "baseline_stock_256mb" and r.get("os_cache_mode") == "cold_ssd"
    ]
    baseline = base_rows[0] if base_rows else (rows[0] if rows else {})
    base_tok = float(baseline.get("overall_decode_tok_s") or 0.0)
    base_bytes = int((baseline.get("cold_store_delta") or {}).get("bytes_read") or 0)

    within_vram = [
        r for r in rows if float(r.get("peak_vram_allocated_gb") or 999.0) <= vram_budget_gb
    ]
    pool = within_vram or rows

    exact_pool = [
        r
        for r in pool
        if not r.get("use_mtp")
        and (r.get("load_kwargs") or {}).get("router_mode") in (None, "stock")
    ]
    bit_exact_failures = sum(1 for r in exact_pool if not r.get("bit_exact_vs_baseline", True))

    best_exact = (
        max(exact_pool, key=lambda r: float(r.get("overall_decode_tok_s") or 0.0))
        if exact_pool
        else baseline
    )
    best_overall = (
        max(pool, key=lambda r: float(r.get("overall_decode_tok_s") or 0.0))
        if pool
        else baseline
    )

    best_bytes = int((best_overall.get("cold_store_delta") or {}).get("bytes_read") or 0)
    ssd_cut = (base_bytes / best_bytes) if (base_bytes > 0 and best_bytes > 0) else 1.0

    max_gpu_hit = max((_lamq_gpu_hit_rate(r) for r in pool), default=0.0)
    max_pref_hit = max((_lamq_prefetch_hit_rate(r) for r in pool), default=0.0)

    return LamqBenchSummary(
        gpu=gpu,
        baseline_cold_tok_s=round(base_tok, 3),
        best_exact_tok_s=round(float(best_exact.get("overall_decode_tok_s") or 0.0), 3),
        best_exact_name=str(best_exact.get("name") or ""),
        best_overall_tok_s=round(float(best_overall.get("overall_decode_tok_s") or 0.0), 3),
        best_overall_name=str(best_overall.get("name") or ""),
        best_peak_vram_gb=round(float(best_overall.get("peak_vram_allocated_gb") or 0.0), 3),
        best_gpu_hit_rate=round(max_gpu_hit, 4),
        best_prefetch_hit_rate=round(max_pref_hit, 4),
        ssd_io_reduction_x=round(ssd_cut, 2),
        bit_exact_failures=bit_exact_failures,
    )


def parse_magnitude_benchmark(
    json_path: Path,
    vram_budget_gb: float = 7.2,
    log_metrics: MagnitudeLogMetrics | None = None,
) -> MagnitudeBenchSummary:
    """Summarize a Magnitude RunPod/laptop benchmark JSON artifact."""
    raw = json.loads(Path(json_path).read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = raw.get("results") or []
    by_name = {str(r.get("name")): r for r in rows}

    cold = by_name.get("laptop8_plain_cold_ssd") or by_name.get("laptop8_cold_ssd") or (rows[0] if rows else {})
    warm = by_name.get("laptop8_plain_warm_ram") or by_name.get("laptop8_warm_ram") or cold
    ref = by_name.get("a6000_reference_48gb") or by_name.get("a40_dflash2_reference_48gb") or {}

    cold_tok = float(cold.get("overall_decode_tok_s") or 0.0)
    warm_tok = float(warm.get("overall_decode_tok_s") or 0.0)
    steady_tok = float(warm.get("steady_decode_tok_s") or 0.0)
    ref_tok = float(ref.get("overall_decode_tok_s") or 0.0)
    peak_vram = max(
        float(cold.get("peak_vram_gb") or 0.0),
        float(warm.get("peak_vram_gb") or 0.0),
    )
    ratio = (warm_tok / ref_tok) if ref_tok > 0 else 0.0

    return MagnitudeBenchSummary(
        model=str(raw.get("model") or ""),
        engine=str(raw.get("engine") or ""),
        laptop8_cold_tok_s=round(cold_tok, 3),
        laptop8_warm_tok_s=round(warm_tok, 3),
        laptop8_peak_vram_gb=round(peak_vram, 3),
        laptop8_vram_ok=peak_vram <= vram_budget_gb,
        reference_tok_s=round(ref_tok, 3),
        laptop8_vs_ref_ratio=round(ratio, 4),
        laptop8_steady_tok_s=round(steady_tok, 3),
        log_metrics=log_metrics if (log_metrics and log_metrics.log_lines_matched > 0) else None,
    )


def _derive_gpu_diagnostics(
    lamq: LamqBenchSummary | None,
    magnitude: MagnitudeBenchSummary | None,
    vram_budget_gb: float,
) -> tuple[list[str], list[str]]:
    bottlenecks: list[str] = []
    mutations: list[str] = []

    if lamq is not None:
        if lamq.best_gpu_hit_rate >= 0.70 and lamq.best_overall_tok_s < 10.0:
            bottlenecks.append(
                f"LookAtMyQuant: high GPU expert cache hit ({lamq.best_gpu_hit_rate:.1%}) and "
                f"{lamq.ssd_io_reduction_x:.1f}x SSD I/O cut, yet decode stays at "
                f"{lamq.best_overall_tok_s:.2f} tok/s due to ~320 Python per-expert launches/token."
            )
            mutations.append(
                "Fuse GPUColdExpertCache-resident experts into MoESideGEMV single-launch kernels "
                "while preserving 100% bit-exact greedy token IDs."
            )
        if lamq.bit_exact_failures > 0:
            bottlenecks.append(
                f"LookAtMyQuant: {lamq.bit_exact_failures} stock-router configuration(s) broke bit-exact parity."
            )
            mutations.append(
                "Keep _routed BF16 index_add_ reduction order deterministic and disable pin_memory() per-tensor stalls."
            )
        else:
            mutations.append(
                "Avoid calling torch .pin_memory() per cold expert (cuMemHostAlloc stall); keep LFU+LRU O(1) buckets."
            )

    if magnitude is not None:
        if magnitude.reference_tok_s > 0 and magnitude.laptop8_vs_ref_ratio < 0.25:
            bottlenecks.append(
                f"Magnitude: 8 GB laptop cap retains only {magnitude.laptop8_vs_ref_ratio:.1%} "
                f"of 48 GB speed ({magnitude.laptop8_warm_tok_s:.2f} vs {magnitude.reference_tok_s:.2f} tok/s) "
                "due to expert bank misses and PCIe/NVMe streaming latency."
            )
            mutations.append(
                "Attach a speculative drafter compatible with qwen4exp within <= 7.2 GB VRAM and tune "
                "Magnitude experts/reuse + experts/watcher/prefetch.rs for small 26-49 slot VRAM banks."
            )
        if not magnitude.laptop8_vram_ok:
            bottlenecks.append(
                f"Magnitude: peak VRAM {magnitude.laptop8_peak_vram_gb:.3f} GB exceeds {vram_budget_gb:.2f} GB laptop budget."
            )
            mutations.append(
                "Lower HardwareMemoryLimits vram.maxBytes below 6.60 GB so CUDA driver overhead stays <= 7.20 GB."
            )
        if magnitude.log_metrics is not None:
            lm = magnitude.log_metrics
            if lm.evicted_reread > 0:
                bottlenecks.append(
                    f"Magnitude logs: {lm.evicted_reread} evicted_reread misses "
                    f"({lm.evicted_reread_bytes / 1e6:.2f} MB re-read from storage)."
                )
                mutations.append(
                    "Increase reuse protection in experts/bank/cache.rs and experts/reuse/ to cut evicted_reread."
                )
            if lm.demand_landings > 0 and lm.hinted_landings == 0:
                bottlenecks.append(
                    f"Magnitude logs: {lm.demand_landings} demand landings with 0 hinted lookahead landings."
                )
                mutations.append(
                    "Increase proactive lookahead hints in experts/watcher/prefetch.rs to overlap NVMe reads with compute."
                )

    return bottlenecks, mutations


def mine_gpu_telemetry(
    benchmarks_dir: Path,
    logs_dir: Path | None = None,
    vram_budget_gb: float = 7.2,
) -> GpuWeaknessReport:
    """Scan real-GPU benchmark JSONs and optional Magnitude logs to build a GpuWeaknessReport."""
    bench_root = Path(benchmarks_dir)
    json_files = sorted(bench_root.glob("*.json")) if bench_root.exists() else []
    log_files = sorted(Path(logs_dir).glob("*.log")) if (logs_dir and Path(logs_dir).exists()) else []

    log_metrics = parse_magnitude_logs(log_files) if log_files else None
    lamq: LamqBenchSummary | None = None
    mag_summaries: list[MagnitudeBenchSummary] = []

    for jf in json_files:
        payload = json.loads(jf.read_text(encoding="utf-8"))
        if "benchmark_type" in payload:
            continue
        engine_l = str(payload.get("engine", "")).lower()
        if "engine" in payload and ("magnitude" in engine_l or "openquantum" in engine_l):
            mag_summaries.append(
                parse_magnitude_benchmark(
                    jf, vram_budget_gb=vram_budget_gb, log_metrics=log_metrics
                )
            )
        elif "gpu" in payload and "results" in payload and (
            "cold_store_delta" in json.dumps((payload.get("results") or [{}])[0])
            or "lamq" in jf.name.lower()
            or "lookatmyquant" in engine_l
        ):
            lamq = parse_lamq_benchmark(jf, vram_budget_gb=vram_budget_gb)

    magnitude: MagnitudeBenchSummary | None = None
    if mag_summaries:
        valid_mag = [m for m in mag_summaries if m.laptop8_vram_ok] or mag_summaries
        best_mag = max(valid_mag, key=lambda m: (m.laptop8_warm_tok_s, m.laptop8_steady_tok_s))
        max_ref = max((m.reference_tok_s for m in mag_summaries), default=0.0)
        ratio = round(best_mag.laptop8_warm_tok_s / max_ref, 4) if max_ref > 0 else 0.0
        magnitude = MagnitudeBenchSummary(
            model=best_mag.model,
            engine=best_mag.engine,
            laptop8_cold_tok_s=best_mag.laptop8_cold_tok_s,
            laptop8_warm_tok_s=best_mag.laptop8_warm_tok_s,
            laptop8_peak_vram_gb=best_mag.laptop8_peak_vram_gb,
            laptop8_vram_ok=best_mag.laptop8_vram_ok,
            reference_tok_s=round(max_ref, 3),
            laptop8_vs_ref_ratio=ratio,
            laptop8_steady_tok_s=best_mag.laptop8_steady_tok_s,
            log_metrics=best_mag.log_metrics,
        )

    bottlenecks, mutations = _derive_gpu_diagnostics(lamq, magnitude, vram_budget_gb)
    return GpuWeaknessReport(
        benchmarks_scanned=len(json_files),
        logs_scanned=len(log_files),
        vram_budget_gb=vram_budget_gb,
        lamq=lamq,
        magnitude=magnitude,
        bottlenecks=bottlenecks,
        recommended_mutations=mutations,
    )
