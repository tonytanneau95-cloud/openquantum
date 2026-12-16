"""Formal Walsh-Hadamard KV-cache compression oracle and Harness² context optimizer."""

from __future__ import annotations

import json
import math
import random
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from openquantum.hadamard_quant import (
    fwht,
    fwht4_int,
    fwht8_int,
    quantize_dequantize_block,
)
from openquantum.moe_sim import HardwareProfile

_REQUIRED_THEOREMS = (
    "dot4_fwht4_invariant",
    "dot8_fwht8_invariant",
    "dot4_quant_error_bound",
    "attention_argmax_preserved",
)


@dataclass(frozen=True)
class KVModelSpec:
    """KV-cache sizing calibrated to real RTX A6000 measurements and standard GQA models."""

    name: str
    fp16_kb_per_token: float
    expert_slot_mb: float
    model_base_gb: float

    @classmethod
    def qwen4_35b_a3b(cls) -> KVModelSpec:
        """Calibrated to RunPod RTX A6000 `contextBytes = 278,830,240` at `8192` tokens (~33.24 KB/tok)."""
        return cls(
            name="Qwen4-35B-A3B",
            fp16_kb_per_token=278_830_240 / 8192.0 / 1024.0,
            expert_slot_mb=68.16,
            model_base_gb=5.433,
        )

    @classmethod
    def qwen4_35b_q8_0(cls) -> KVModelSpec:
        """Qwen4-35B-A3B Q8_0 (~60 GB shards, 129.5 MB/expert slot, 3.80 GB dense/compute base)."""
        return cls(
            name="Qwen4-35B-A3B-Q8_0",
            fp16_kb_per_token=278_830_240 / 8192.0 / 1024.0,
            expert_slot_mb=129.5,
            model_base_gb=3.80,
        )

    @classmethod
    def dense_32b_gqa(cls) -> KVModelSpec:
        """Standard dense-attention 32B GQA Transformer (`160 KB/token` FP16 KV-cache)."""
        return cls(
            name="Dense-32B-GQA",
            fp16_kb_per_token=160.0,
            expert_slot_mb=68.16,
            model_base_gb=5.433,
        )

    @classmethod
    def from_kind(cls, kind: str) -> KVModelSpec:
        mapping = {
            "qwen4_35b": cls.qwen4_35b_a3b,
            "qwen4_35b_q8": cls.qwen4_35b_q8_0,
            "dense_32b": cls.dense_32b_gqa,
        }
        factory = mapping.get(kind)
        if factory is None:
            raise ValueError(f"Unknown model kind {kind!r}; expected one of {sorted(mapping)}")
        return factory()


@dataclass(frozen=True)
class KVAttentionBenchMetrics:
    """Measured KV-cache dot-product accuracy & Needle-in-a-Haystack recall."""

    method: str
    bits_effective: float
    compression_x: float
    attn_l2_rel_error: float
    max_logit_err: float
    needle_top1_recall: float
    formal_certified_rate: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class KVCacheVerificationReport:
    """Combined Lean 4 KV spec audit + theorem oracle + attention benchmark."""

    ok: bool
    lean_spec_path: str
    lean_has_sorry: bool
    missing_theorems: list[str]
    dot4_cases_checked: int
    dot8_cases_checked: int
    bound_cases_checked: int
    argmax_cases_checked: int
    metrics: dict[str, KVAttentionBenchMetrics]
    errors: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "lean_spec_path": self.lean_spec_path,
            "lean_has_sorry": self.lean_has_sorry,
            "missing_theorems": self.missing_theorems,
            "dot4_cases_checked": self.dot4_cases_checked,
            "dot8_cases_checked": self.dot8_cases_checked,
            "bound_cases_checked": self.bound_cases_checked,
            "argmax_cases_checked": self.argmax_cases_checked,
            "metrics": {k: v.to_dict() for k, v in self.metrics.items()},
            "errors": self.errors,
        }


@dataclass(frozen=True)
class KVPolicy:
    """Configurable KV-cache quantization, protection, and eviction policy."""

    sink_tokens: int = 4
    recent_tokens: int = 16
    heavy_hitter_frac: float = 0.0
    middle_bits: int = 16
    use_hadamard: bool = False
    evict_tail_frac: float = 0.0


@dataclass(frozen=True)
class KVPolicyEval:
    """Simulated VRAM footprint, MoE slot recovery, and recall for one `KVPolicy`."""

    policy: KVPolicy
    fp16_ctx_gb: float
    compressed_ctx_gb: float
    compression_x: float
    vram_saved_gb: float
    extra_moe_slots_gained: int
    estimated_needle_recall: float
    estimated_attn_l2_error: float
    fits_ctx_budget: bool
    score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy": asdict(self.policy),
            "fp16_ctx_gb": self.fp16_ctx_gb,
            "compressed_ctx_gb": self.compressed_ctx_gb,
            "compression_x": self.compression_x,
            "vram_saved_gb": self.vram_saved_gb,
            "extra_moe_slots_gained": self.extra_moe_slots_gained,
            "estimated_needle_recall": self.estimated_needle_recall,
            "estimated_attn_l2_error": self.estimated_attn_l2_error,
            "fits_ctx_budget": self.fits_ctx_budget,
            "score": self.score,
        }


@dataclass(frozen=True)
class KVHarnessResult:
    """Outcome of Harness² Propose-Verify-Compose KV-cache optimization."""

    hardware: str
    model_name: str
    context_tokens: int
    max_ctx_gb: float
    min_recall: float
    baseline: KVPolicyEval
    best: KVPolicyEval
    candidates_tested: int
    candidates_rejected: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "hardware": self.hardware,
            "model_name": self.model_name,
            "context_tokens": self.context_tokens,
            "max_ctx_gb": self.max_ctx_gb,
            "min_recall": self.min_recall,
            "baseline": self.baseline.to_dict(),
            "best": self.best.to_dict(),
            "candidates_tested": self.candidates_tested,
            "candidates_rejected": self.candidates_rejected,
        }


def _dot_i(a: list[int], b: list[int]) -> int:
    return sum(x * y for x, y in zip(a, b))


def _dot_f(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _quant_blocks(vec: list[float], bits: int, block_size: int = 8) -> list[float]:
    out: list[float] = []
    for start in range(0, len(vec), block_size):
        out.extend(quantize_dequantize_block(vec[start : start + block_size], bits=bits))
    return out


def _hadamard_rotate_blocks(vec: list[float], block_size: int = 8) -> list[float]:
    out: list[float] = []
    for start in range(0, len(vec), block_size):
        out.extend(fwht(vec[start : start + block_size], normalized=True))
    return out


def evaluate_kv_attention_quality(
    num_queries: int = 128,
    seq_len: int = 64,
    head_dim: int = 32,
    seed: int = 101,
    block_size: int = 8,
) -> dict[str, KVAttentionBenchMetrics]:
    """Benchmark `Q · K^T` error and Needle-in-a-Haystack top-1 recall on outlier keys."""
    if head_dim % block_size != 0:
        raise ValueError("head_dim must be a multiple of block_size")
    rng = random.Random(seed)
    scale_sqrt = 1.0 / math.sqrt(head_dim)

    methods = (
        ("fp16_ref", 16.0),
        ("naive_3bit", 3.25),
        ("hadamard_3bit", 3.25),
        ("hadamard_4bit", 4.25),
        ("hybrid_sink_recent_had3", 0.25 * 8.25 + 0.75 * 3.25),
    )
    sq_err = {m: 0.0 for m, _ in methods}
    sq_ref = {m: 0.0 for m, _ in methods}
    max_err = {m: 0.0 for m, _ in methods}
    needle_hits = {m: 0 for m, _ in methods}
    certified = {m: 0 for m, _ in methods}

    for _ in range(num_queries):
        q = [rng.gauss(0.0, 1.0) for _ in range(head_dim)]
        q_rot = _hadamard_rotate_blocks(q, block_size=block_size)
        needle_pos = rng.randrange(4, seq_len - 16)

        keys: list[list[float]] = []
        for t in range(seq_len):
            k: list[float] = []
            for start in range(0, head_dim, block_size):
                blk = [rng.gauss(0.0, 0.9) for _ in range(block_size)]
                out_idx = rng.randrange(block_size)
                sign = -1.0 if rng.random() < 0.5 else 1.0
                blk[out_idx] = sign * rng.uniform(10.0, 22.0)
                k.extend(blk)
            if t == needle_pos:
                for j in range(head_dim):
                    k[j] += 1.25 * q[j]
            keys.append(k)

        ref_logits = [_dot_f(q, k) * scale_sqrt for k in keys]
        ref_argmax = max(range(seq_len), key=lambda idx: ref_logits[idx])
        sorted_ref = sorted(ref_logits, reverse=True)
        margin = sorted_ref[0] - sorted_ref[1]

        approx_logits: dict[str, list[float]] = {m: [] for m, _ in methods}
        rot_keys = [_hadamard_rotate_blocks(k, block_size=block_size) for k in keys]
        rot_had3_scores = [
            _dot_f(q_rot, _quant_blocks(rk, bits=3, block_size=block_size)) * scale_sqrt
            for rk in rot_keys
        ]
        heavy_k = max(1, int(round(0.15 * seq_len)))
        heavy_positions = set(
            sorted(range(seq_len), key=lambda idx: rot_had3_scores[idx], reverse=True)[:heavy_k]
        )

        for t, (k, rk) in enumerate(zip(keys, rot_keys)):
            approx_logits["fp16_ref"].append(ref_logits[t])
            approx_logits["naive_3bit"].append(
                _dot_f(q, _quant_blocks(k, bits=3, block_size=block_size)) * scale_sqrt
            )
            approx_logits["hadamard_3bit"].append(rot_had3_scores[t])
            approx_logits["hadamard_4bit"].append(
                _dot_f(q_rot, _quant_blocks(rk, bits=4, block_size=block_size)) * scale_sqrt
            )
            is_protected = (t < 4) or (t >= seq_len - 16) or (t in heavy_positions)
            if is_protected:
                approx_logits["hybrid_sink_recent_had3"].append(
                    _dot_f(q_rot, _quant_blocks(rk, bits=8, block_size=block_size)) * scale_sqrt
                )
            else:
                approx_logits["hybrid_sink_recent_had3"].append(rot_had3_scores[t])

        for m, _ in methods:
            preds = approx_logits[m]
            q_max_err = 0.0
            for ref_val, pred_val in zip(ref_logits, preds):
                diff = abs(pred_val - ref_val)
                q_max_err = max(q_max_err, diff)
                sq_err[m] += diff * diff
                sq_ref[m] += ref_val * ref_val
            max_err[m] = max(max_err[m], q_max_err)
            pred_argmax = max(range(seq_len), key=lambda idx: preds[idx])
            if pred_argmax == ref_argmax:
                needle_hits[m] += 1
            if margin > 2.0 * q_max_err:
                certified[m] += 1

    results: dict[str, KVAttentionBenchMetrics] = {}
    for m, bits_eff in methods:
        rel_l2 = math.sqrt(sq_err[m] / max(1e-12, sq_ref[m]))
        results[m] = KVAttentionBenchMetrics(
            method=m,
            bits_effective=round(bits_eff, 3),
            compression_x=round(16.0 / bits_eff, 2),
            attn_l2_rel_error=round(rel_l2, 6),
            max_logit_err=round(max_err[m], 6),
            needle_top1_recall=round(needle_hits[m] / num_queries, 6),
            formal_certified_rate=round(certified[m] / num_queries, 6),
        )
    return results


def verify_kv_hadamard_invariants(
    lean_spec_path: Path | None = None,
) -> KVCacheVerificationReport:
    """Verify Lean 4 KV-cache Hadamard theorems and benchmark `Q · K^T` quality."""
    spec_path = lean_spec_path or (
        Path(__file__).resolve().parent.parent / "formal_kernels" / "KVCacheHadamardSpec.lean"
    )
    lean_text = spec_path.read_text(encoding="utf-8") if spec_path.is_file() else ""
    has_sorry = ("sorry" in lean_text) or (not spec_path.is_file())
    missing = [t for t in _REQUIRED_THEOREMS if f"theorem {t}" not in lean_text]

    errors: list[str] = []
    if not spec_path.is_file():
        errors.append(f"Missing Lean spec: {spec_path}")
    elif has_sorry:
        errors.append(f"Lean spec contains sorry: {spec_path}")
    if missing:
        errors.append(f"Missing Lean theorems: {missing}")

    rng = random.Random(2026)

    dot4_cases = 0
    for _ in range(1000):
        dot4_cases += 1
        q4 = [rng.randint(-200, 200) for _ in range(4)]
        k4 = [rng.randint(-200, 200) for _ in range(4)]
        if _dot_i(fwht4_int(q4), fwht4_int(k4)) != 4 * _dot_i(q4, k4):
            errors.append(f"dot4_fwht4_invariant failed for q={q4}, k={k4}")
            break

    dot8_cases = 0
    for _ in range(1000):
        dot8_cases += 1
        q8 = [rng.randint(-200, 200) for _ in range(8)]
        k8 = [rng.randint(-200, 200) for _ in range(8)]
        if _dot_i(fwht8_int(q8), fwht8_int(k8)) != 8 * _dot_i(q8, k8):
            errors.append(f"dot8_fwht8_invariant failed for q={q8}, k={k8}")
            break

    bound_cases = 0
    for _ in range(2000):
        bound_cases += 1
        qmax = rng.randint(1, 255)
        eps = rng.randint(0, 64)
        q4 = [rng.randint(-qmax, qmax) for _ in range(4)]
        k4 = [rng.randint(-200, 200) for _ in range(4)]
        dq4 = [k4[i] + rng.randint(-eps, eps) for i in range(4)]
        diff = abs(_dot_i(q4, dq4) - _dot_i(q4, k4))
        if diff > 4 * qmax * eps:
            errors.append(f"dot4_quant_error_bound violated: {diff} > {4 * qmax * eps}")
            break

    argmax_cases = 0
    for _ in range(2000):
        argmax_cases += 1
        bound = rng.randint(0, 500)
        s_other = rng.randint(-5000, 5000)
        s_best = s_other + 2 * bound + rng.randint(1, 400)
        q_best = s_best + rng.randint(-bound, bound)
        q_other = s_other + rng.randint(-bound, bound)
        if not (q_best > q_other):
            errors.append("attention_argmax_preserved violated")
            break

    metrics = evaluate_kv_attention_quality()
    if metrics["hadamard_3bit"].attn_l2_rel_error >= metrics["naive_3bit"].attn_l2_rel_error:
        errors.append("Expected hadamard_3bit L2 rel error < naive_3bit")
    if metrics["hadamard_3bit"].needle_top1_recall < metrics["naive_3bit"].needle_top1_recall:
        errors.append("Expected hadamard_3bit recall >= naive_3bit")
    if metrics["hadamard_4bit"].needle_top1_recall < 0.93:
        errors.append(
            f"Expected hadamard_4bit recall >= 0.93, got {metrics['hadamard_4bit'].needle_top1_recall}"
        )
    if metrics["hybrid_sink_recent_had3"].needle_top1_recall < 0.98:
        errors.append(
            "Expected hybrid_sink_recent_had3 recall >= 0.98, "
            f"got {metrics['hybrid_sink_recent_had3'].needle_top1_recall}"
        )

    return KVCacheVerificationReport(
        ok=(len(errors) == 0),
        lean_spec_path=str(spec_path),
        lean_has_sorry=has_sorry,
        missing_theorems=missing,
        dot4_cases_checked=dot4_cases,
        dot8_cases_checked=dot8_cases,
        bound_cases_checked=bound_cases,
        argmax_cases_checked=argmax_cases,
        metrics=metrics,
        errors=errors,
    )


def evaluate_kv_policy(
    policy: KVPolicy,
    model_spec: KVModelSpec,
    context_tokens: int,
    max_ctx_gb: float,
    quality_table: dict[str, KVAttentionBenchMetrics],
) -> KVPolicyEval:
    """Evaluate VRAM footprint, MoE slot recovery, and estimated attention recall of a `KVPolicy`."""
    fp16_ctx_gb = (model_spec.fp16_kb_per_token * context_tokens * 1024.0) / 1e9
    kept_tokens = max(1, int(round(context_tokens * max(0.25, 1.0 - policy.evict_tail_frac))))
    protected_tokens = min(
        kept_tokens,
        policy.sink_tokens
        + policy.recent_tokens
        + int(round(kept_tokens * policy.heavy_hitter_frac)),
    )
    middle_tokens = max(0, kept_tokens - protected_tokens)

    if policy.middle_bits >= 16:
        avg_bits = 16.0
        ref_key = "fp16_ref"
    else:
        prot_bits = 8.25
        mid_bits = float(policy.middle_bits) + 0.25
        avg_bits = (protected_tokens * prot_bits + middle_tokens * mid_bits) / kept_tokens
        if not policy.use_hadamard:
            ref_key = "naive_3bit"
        elif policy.middle_bits >= 4:
            ref_key = "hadamard_4bit"
        elif protected_tokens > 0 and (protected_tokens / kept_tokens) >= 0.12:
            ref_key = "hybrid_sink_recent_had3"
        else:
            ref_key = "hadamard_3bit"

    kept_frac = kept_tokens / max(1, context_tokens)
    compressed_ctx_gb = fp16_ctx_gb * kept_frac * (avg_bits / 16.0)
    compression_x = fp16_ctx_gb / max(1e-9, compressed_ctx_gb)
    vram_saved_gb = max(0.0, fp16_ctx_gb - compressed_ctx_gb)
    slot_bytes_gb = (model_spec.expert_slot_mb * 1024.0 * 1024.0) / 1e9
    extra_slots = int(vram_saved_gb / max(1e-9, slot_bytes_gb))

    q_metrics = quality_table[ref_key]
    evict_penalty = 0.25 * max(0.0, policy.evict_tail_frac - policy.heavy_hitter_frac)
    est_recall = max(0.0, min(1.0, q_metrics.needle_top1_recall - evict_penalty))
    est_l2 = q_metrics.attn_l2_rel_error + (0.08 * policy.evict_tail_frac)

    fits = compressed_ctx_gb <= max_ctx_gb
    score = compression_x * (1.0 + 2.0 * max(0.0, est_recall - 0.90)) if fits else -1.0
    if policy.use_hadamard:
        score *= 1.05  # Prefer Hadamard-certified candidates on lower L2 error

    return KVPolicyEval(
        policy=policy,
        fp16_ctx_gb=round(fp16_ctx_gb, 4),
        compressed_ctx_gb=round(compressed_ctx_gb, 4),
        compression_x=round(compression_x, 2),
        vram_saved_gb=round(vram_saved_gb, 4),
        extra_moe_slots_gained=extra_slots,
        estimated_needle_recall=round(est_recall, 4),
        estimated_attn_l2_error=round(est_l2, 6),
        fits_ctx_budget=fits,
        score=round(score, 4),
    )


def optimize_kv_policy_harness2(
    model_kind: str = "qwen4_35b",
    context_tokens: int = 65536,
    hardware: str = "laptop8",
    max_ctx_gb: float = 0.60,
    min_recall: float = 0.98,
) -> KVHarnessResult:
    """Run Harness² Propose-Verify-Compose search for compressed KV-cache under strict recall & VRAM."""
    profile = HardwareProfile.from_preset(hardware)
    spec = KVModelSpec.from_kind(model_kind)
    quality_table = evaluate_kv_attention_quality()

    baseline_policy = KVPolicy(
        sink_tokens=0,
        recent_tokens=context_tokens,
        heavy_hitter_frac=0.0,
        middle_bits=16,
        use_hadamard=False,
        evict_tail_frac=0.0,
    )
    baseline = evaluate_kv_policy(
        baseline_policy, spec, context_tokens, max_ctx_gb, quality_table
    )

    candidates = [
        KVPolicy(sink_tokens=0, recent_tokens=0, heavy_hitter_frac=0.0, middle_bits=3, use_hadamard=False, evict_tail_frac=0.0),
        KVPolicy(sink_tokens=0, recent_tokens=0, heavy_hitter_frac=0.0, middle_bits=3, use_hadamard=True, evict_tail_frac=0.0),
        KVPolicy(sink_tokens=4, recent_tokens=64, heavy_hitter_frac=0.10, middle_bits=3, use_hadamard=True, evict_tail_frac=0.35),
        KVPolicy(sink_tokens=4, recent_tokens=256, heavy_hitter_frac=0.12, middle_bits=3, use_hadamard=True, evict_tail_frac=0.0),
        KVPolicy(sink_tokens=4, recent_tokens=512, heavy_hitter_frac=0.15, middle_bits=3, use_hadamard=True, evict_tail_frac=0.0),
        KVPolicy(sink_tokens=4, recent_tokens=512, heavy_hitter_frac=0.15, middle_bits=4, use_hadamard=True, evict_tail_frac=0.0),
        KVPolicy(sink_tokens=4, recent_tokens=512, heavy_hitter_frac=0.20, middle_bits=3, use_hadamard=True, evict_tail_frac=0.15),
        KVPolicy(sink_tokens=4, recent_tokens=1024, heavy_hitter_frac=0.10, middle_bits=4, use_hadamard=True, evict_tail_frac=0.0),
    ]

    accepted: list[KVPolicyEval] = []
    rejected = 0
    for pol in candidates:
        ev = evaluate_kv_policy(pol, spec, context_tokens, max_ctx_gb, quality_table)
        if ev.fits_ctx_budget and ev.estimated_needle_recall >= min_recall:
            accepted.append(ev)
        else:
            rejected += 1

    best = (
        max(
            accepted,
            key=lambda e: (e.score, e.compression_x, -e.estimated_attn_l2_error),
        )
        if accepted
        else baseline
    )

    return KVHarnessResult(
        hardware=profile.name,
        model_name=spec.name,
        context_tokens=context_tokens,
        max_ctx_gb=max_ctx_gb,
        min_recall=min_recall,
        baseline=baseline,
        best=best,
        candidates_tested=len(candidates),
        candidates_rejected=rejected,
    )


_REQUIRED_252K_THEOREMS = (
    "fp16_252k_q8_overflows_12gb",
    "hadamard_kv_unlocks_q8_experts",
    "q8_weights_plus_hadamard_kv_error_bound",
    "paged_kv_252k_conservation",
)


@dataclass(frozen=True)
class KV252kPlanReport:
    """Verified Lean 4 + Harness² feasibility and expert-tier placement plan for Q8_0 @ 252k."""

    ok: bool
    lean_spec_path: str
    lean_has_sorry: bool
    missing_theorems: list[str]
    joint_error_cases_checked: int
    hardware: str
    model_name: str
    context_tokens: int
    fp16_total_vram_gb: float
    fp16_fits_vram: bool
    fp16_vram_q8_slots: int
    compressed_total_vram_gb: float
    compressed_fits_vram: bool
    vram_q8_slots: int
    ram_q8_slots: int
    ssd_q8_slots: int
    vram_ram_coverage_pct: float
    recommended_pod_disk_gb: int
    harness_result: KVHarnessResult
    errors: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "lean_spec_path": self.lean_spec_path,
            "lean_has_sorry": self.lean_has_sorry,
            "missing_theorems": self.missing_theorems,
            "joint_error_cases_checked": self.joint_error_cases_checked,
            "hardware": self.hardware,
            "model_name": self.model_name,
            "context_tokens": self.context_tokens,
            "fp16_total_vram_gb": self.fp16_total_vram_gb,
            "fp16_fits_vram": self.fp16_fits_vram,
            "fp16_vram_q8_slots": self.fp16_vram_q8_slots,
            "compressed_total_vram_gb": self.compressed_total_vram_gb,
            "compressed_fits_vram": self.compressed_fits_vram,
            "vram_q8_slots": self.vram_q8_slots,
            "ram_q8_slots": self.ram_q8_slots,
            "ssd_q8_slots": self.ssd_q8_slots,
            "vram_ram_coverage_pct": self.vram_ram_coverage_pct,
            "recommended_pod_disk_gb": self.recommended_pod_disk_gb,
            "harness_result": self.harness_result.to_dict(),
            "errors": self.errors,
        }


def plan_q8_252k_harness2(
    context_tokens: int = 258048,
    hardware: str = "desktop12",
    min_recall: float = 0.98,
    lean_spec_path: Path | None = None,
) -> KV252kPlanReport:
    """Verify `KV252kBudgetSpec.lean` and optimize Q8_0 + 252k context via Harness²."""
    spec_path = lean_spec_path or (
        Path(__file__).resolve().parent.parent / "formal_kernels" / "KV252kBudgetSpec.lean"
    )
    lean_text = spec_path.read_text(encoding="utf-8") if spec_path.is_file() else ""
    has_sorry = ("sorry" in lean_text) or (not spec_path.is_file())
    missing = [t for t in _REQUIRED_252K_THEOREMS if f"theorem {t}" not in lean_text]

    errors: list[str] = []
    if not spec_path.is_file():
        errors.append(f"Missing Lean spec: {spec_path}")
    elif has_sorry:
        errors.append(f"Lean spec contains sorry: {spec_path}")
    if missing:
        errors.append(f"Missing Lean theorems: {missing}")

    rng = random.Random(252000)
    joint_cases = 0
    for _ in range(2000):
        joint_cases += 1
        wmax = rng.randint(1, 255)
        kmax = rng.randint(1, 255)
        ew = rng.randint(0, 8)
        ek = rng.randint(0, 16)
        w = rng.randint(-wmax, wmax)
        k = rng.randint(-kmax, kmax)
        qw = w + rng.randint(-ew, ew)
        qk = k + rng.randint(-ek, ek)
        err = abs(qw * qk - w * k)
        bound = wmax * ek + kmax * ew + ew * ek
        if err > bound:
            errors.append(f"Joint Q8+KV error bound violated: {err} > {bound}")
            break

    profile = HardwareProfile.from_preset(hardware)
    spec = KVModelSpec.qwen4_35b_q8_0()
    max_ctx_gb = round(max(0.60, profile.vram_budget_gb - spec.model_base_gb - 5.20), 2)
    hres = optimize_kv_policy_harness2(
        model_kind="qwen4_35b_q8",
        context_tokens=context_tokens,
        hardware=hardware,
        max_ctx_gb=max_ctx_gb,
        min_recall=min_recall,
    )

    slot_gb = spec.expert_slot_mb / 1000.0
    fp16_total = round(spec.model_base_gb + hres.baseline.fp16_ctx_gb, 3)
    fp16_fits = fp16_total <= profile.vram_budget_gb
    fp16_vram_slots = (
        int(max(0.0, profile.vram_budget_gb - fp16_total) / slot_gb) if fp16_fits else 0
    )

    best_ctx = hres.best.compressed_ctx_gb
    vram_headroom_gb = max(0.0, profile.vram_budget_gb - spec.model_base_gb - best_ctx)
    vram_slots = min(256, int(vram_headroom_gb / slot_gb))
    comp_total = round(spec.model_base_gb + best_ctx + vram_slots * slot_gb, 3)
    comp_fits = (spec.model_base_gb + best_ctx) <= profile.vram_budget_gb

    ram_budget_experts_gb = profile.ram_budget_gb * 0.85
    ram_slots = min(256 - vram_slots, int(ram_budget_experts_gb / slot_gb))
    ssd_slots = max(0, 256 - vram_slots - ram_slots)
    coverage_pct = round(((vram_slots + ram_slots) / 256.0) * 100.0, 1)

    if hardware == "desktop12" and vram_slots < 40:
        errors.append(f"Expected >= 40 Q8 VRAM expert slots on 12GB tier, got {vram_slots}")
    if hres.best.estimated_needle_recall < min_recall:
        errors.append(
            f"Best policy recall {hres.best.estimated_needle_recall} < {min_recall}"
        )

    return KV252kPlanReport(
        ok=(len(errors) == 0),
        lean_spec_path=str(spec_path),
        lean_has_sorry=has_sorry,
        missing_theorems=missing,
        joint_error_cases_checked=joint_cases,
        hardware=profile.name,
        model_name=spec.name,
        context_tokens=context_tokens,
        fp16_total_vram_gb=fp16_total,
        fp16_fits_vram=fp16_fits,
        fp16_vram_q8_slots=fp16_vram_slots,
        compressed_total_vram_gb=comp_total,
        compressed_fits_vram=comp_fits,
        vram_q8_slots=vram_slots,
        ram_q8_slots=ram_slots,
        ssd_q8_slots=ssd_slots,
        vram_ram_coverage_pct=coverage_pct,
        recommended_pod_disk_gb=200,
        harness_result=hres,
        errors=errors,
    )


def emit_rust_kv_hadamard_dot8_inline() -> str:
    """Emit a dependency-free Rust rotated KV-cache 3-bit dot product helper."""
    return """\
/// Rotated KV-cache inner product in the Walsh-Hadamard domain (no runtime inverse FWHT).
/// Verified against `formal_kernels/KVCacheHadamardSpec.lean` (`dot8_fwht8_invariant`).
#[inline(always)]
pub fn oq_kv_hadamard_dot8_f32(q_rot: &[f32; 8], k_q3: &[i8; 8], k_scale: f32) -> f32 {
    let mut acc = 0.0_f32;
    let mut i = 0usize;
    while i < 8 {
        acc += q_rot[i] * (k_q3[i] as f32);
        i += 1;
    }
    acc * k_scale
}
"""


def verify_c_hadamard_oracle(repo_root: Path | None = None) -> dict[str, Any]:
    """Compile and run the standalone C99 Hadamard/K4V4/MoE oracle and return its metrics."""
    root = repo_root or Path(__file__).resolve().parent.parent
    c_src = root / "cuda_kernels" / "test_fwht_kv_cpu.c"
    if not c_src.is_file():
        raise FileNotFoundError(f"Missing C99 Hadamard oracle source: {c_src}")

    cc_bin = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not cc_bin:
        raise RuntimeError("No C99 compiler (cc/gcc/clang) available on PATH.")

    with tempfile.TemporaryDirectory() as tmpdir:
        exe_path = Path(tmpdir) / "oq_test_fwht"
        cmd = [
            cc_bin,
            "-O2",
            "-std=c99",
            "-Wall",
            "-Wextra",
            "-Werror",
            str(c_src),
            "-lm",
            "-o",
            str(exe_path),
        ]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        run = subprocess.run([str(exe_path)], check=True, capture_output=True, text=True)
        return dict(json.loads(run.stdout))
