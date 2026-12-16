"""Clifford orthogonal rotation simulator (D1*H256*D2*H256) and 2-bit Group-64 KV verifier."""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from openquantum.kv_cache_opt import KVModelSpec

_CLIFFORD_THEOREMS = (
    "dot4_fwht4_invariant",
    "dot8_fwht8_invariant",
    "dot4_quant_error_bound",
    "attention_argmax_preserved",
    "dot4_signDiag4_invariant",
    "dot4_double_clifford_invariant",
    "clifford_k2v4_bytes_strictly_smaller",
    "clifford_k2_256k_fits_l2_32mb",
    "clifford_k2_256k_two_kv_heads_exceeds_l2_32mb",
)

_MASK64 = 0xFFFFFFFFFFFFFFFF


def oq_splitmix64(x: int) -> int:
    """Bit-exact SplitMix64 hash matching `rht.cuh` and `fwht_kv_hadamard.cuh`."""
    x = (x + 0x9E3779B97F4A7C15) & _MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (x ^ (x >> 31)) & _MASK64


def oq_block_hash_prefix(seed: int, layer: int, role_id: int, block_idx: int) -> int:
    """Bit-exact block hash prefix matching `rht::block_hash_prefix`."""
    h0 = oq_splitmix64(seed & _MASK64)
    w1 = (
        (layer & 0xFFFFFFFF)
        | ((role_id & 0xFF) << 32)
        | ((block_idx & 0x00FFFFFF) << 40)
    )
    return oq_splitmix64(h0 ^ w1)


def oq_lane_sign(h1: int, block_idx: int, lane_idx: int) -> float:
    """Bit-exact Rademacher `±1.0` lane sign matching `rht::lane_sign`."""
    w2 = ((block_idx >> 24) & 0xFF) | ((lane_idx & 0xFF) << 8)
    h2 = oq_splitmix64(h1 ^ w2)
    return 1.0 if (h2 & 1) == 0 else -1.0


def fwht_pow2(vec: list[float], normalized: bool = True) -> list[float]:
    """Iterative Sylvester Walsh-Hadamard transform for power-of-two lengths."""
    n = len(vec)
    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Expected power-of-two length, got {n}")
    out = list(vec)
    step = 1
    while step < n:
        span = step << 1
        for base in range(0, n, span):
            for j in range(step):
                a = out[base + j]
                b = out[base + j + step]
                out[base + j] = a + b
                out[base + j + step] = a - b
        step <<= 1
    if normalized:
        inv_sqrt = 1.0 / math.sqrt(n)
        out = [v * inv_sqrt for v in out]
    return out


def rht_forward(
    vec: list[float],
    seed: int,
    layer: int = 0,
    role_id: int = 0,
    block_idx: int = 0,
) -> list[float]:
    """Single-stage Randomized Hadamard Transform `x' = ((x * D) @ H_N) / sqrt(N)`."""
    h1 = oq_block_hash_prefix(seed, layer, role_id, block_idx)
    signed = [val * oq_lane_sign(h1, block_idx, idx) for idx, val in enumerate(vec)]
    return fwht_pow2(signed, normalized=True)


def double_clifford_forward(
    vec: list[float],
    seed1: int = 42,
    seed2: int = 1337,
    layer1: int = 0,
    layer2: int = 1,
) -> list[float]:
    """Two-stage Clifford orthogonal rotation `D2 * H * D1 * H` (eliminates Walsh spikes)."""
    stage1 = rht_forward(vec, seed=seed1, layer=layer1, role_id=0, block_idx=0)
    return rht_forward(stage1, seed=seed2, layer=layer2, role_id=0, block_idx=0)


def quantize_dequantize_affine(vec: list[float], bits: int, group_size: int = 64) -> list[float]:
    """Uniform asymmetric affine group quantization (`min/max`, `(2^bits - 1)` levels)."""
    levels = (1 << bits) - 1
    out: list[float] = []
    for start in range(0, len(vec), group_size):
        grp = vec[start : start + group_size]
        lo = min(grp)
        hi = max(grp)
        scale = (hi - lo) / levels
        if scale <= 0.0:
            out.extend([lo] * len(grp))
        else:
            inv = 1.0 / scale
            for x in grp:
                q = round((x - lo) * inv)
                if q < 0:
                    q = 0
                elif q > levels:
                    q = levels
                out.append(lo + q * scale)
    return out


def _coherence(vec: list[float]) -> float:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        return 0.0
    return max(abs(v) for v in vec) / norm


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


@dataclass(frozen=True)
class CliffordMethodMetrics:
    """Accuracy and coherence metrics for one KV rotation/quantization scheme."""

    method: str
    bits_key: int
    group_size: int
    key_bytes_per_head: int
    mean_coherence: float
    attn_l2_rel_error: float
    max_logit_err: float
    needle_top1_recall: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CliffordSeedCalibration:
    """Output of the Clifford rotation simulator comparing 2-bit K2 schemes."""

    head_dim: int
    best_seed1: int
    best_seed2: int
    candidates_evaluated: int
    metrics: dict[str, CliffordMethodMetrics]

    def to_dict(self) -> dict[str, Any]:
        return {
            "head_dim": self.head_dim,
            "best_seed1": self.best_seed1,
            "best_seed2": self.best_seed2,
            "candidates_evaluated": self.candidates_evaluated,
            "metrics": {k: v.to_dict() for k, v in self.metrics.items()},
        }


def _evaluate_sequence_batch(
    queries: list[list[float]],
    keys_per_q: list[list[list[float]]],
    needle_positions: list[int],
    head_dim: int,
    seed1: int,
    seed2: int,
) -> dict[str, CliffordMethodMetrics]:
    scale = 1.0 / math.sqrt(head_dim)
    specs = (
        ("naive_2bit_g64", 2, 64, 80),
        ("single_hadamard_2bit_g64", 2, 64, 80),
        ("double_clifford_2bit_g64", 2, 64, 80),
        ("double_clifford_4bit_g64", 4, 64, 144),
    )
    coh_sum = {m: 0.0 for m, *_ in specs}
    coh_count = 0
    sq_err = {m: 0.0 for m, *_ in specs}
    sq_ref = {m: 0.0 for m, *_ in specs}
    max_err = {m: 0.0 for m, *_ in specs}
    hits = {m: 0 for m, *_ in specs}

    for q, keys, _npos in zip(queries, keys_per_q, needle_positions):
        q_s = rht_forward(q, seed=seed1, layer=0, role_id=0, block_idx=0)
        q_d = double_clifford_forward(q, seed1=seed1, seed2=seed2)

        ref_logits = [_dot(q, k) * scale for k in keys]
        ref_best = max(range(len(keys)), key=lambda i: ref_logits[i])

        preds: dict[str, list[float]] = {m: [] for m, *_ in specs}
        for k, ref_s in zip(keys, ref_logits):
            k_s = rht_forward(k, seed=seed1, layer=0, role_id=0, block_idx=0)
            k_d = double_clifford_forward(k, seed1=seed1, seed2=seed2)

            coh_sum["naive_2bit_g64"] += _coherence(k)
            coh_sum["single_hadamard_2bit_g64"] += _coherence(k_s)
            coh_sum["double_clifford_2bit_g64"] += _coherence(k_d)
            coh_sum["double_clifford_4bit_g64"] += _coherence(k_d)
            coh_count += 1

            p_naive = _dot(q, quantize_dequantize_affine(k, bits=2, group_size=64)) * scale
            p_single = _dot(q_s, quantize_dequantize_affine(k_s, bits=2, group_size=64)) * scale
            p_double2 = _dot(q_d, quantize_dequantize_affine(k_d, bits=2, group_size=64)) * scale
            p_double4 = _dot(q_d, quantize_dequantize_affine(k_d, bits=4, group_size=64)) * scale

            preds["naive_2bit_g64"].append(p_naive)
            preds["single_hadamard_2bit_g64"].append(p_single)
            preds["double_clifford_2bit_g64"].append(p_double2)
            preds["double_clifford_4bit_g64"].append(p_double4)

            for m, p_val in (
                ("naive_2bit_g64", p_naive),
                ("single_hadamard_2bit_g64", p_single),
                ("double_clifford_2bit_g64", p_double2),
                ("double_clifford_4bit_g64", p_double4),
            ):
                diff = abs(p_val - ref_s)
                sq_err[m] += diff * diff
                sq_ref[m] += ref_s * ref_s
                if diff > max_err[m]:
                    max_err[m] = diff

        for m, *_ in specs:
            pred_best = max(range(len(keys)), key=lambda i: preds[m][i])
            if pred_best == ref_best:
                hits[m] += 1

    out: dict[str, CliffordMethodMetrics] = {}
    n_q = max(1, len(queries))
    for m, bits_k, gsz, kbytes in specs:
        out[m] = CliffordMethodMetrics(
            method=m,
            bits_key=bits_k,
            group_size=gsz,
            key_bytes_per_head=kbytes,
            mean_coherence=round(coh_sum[m] / max(1, coh_count), 5),
            attn_l2_rel_error=round(math.sqrt(sq_err[m] / max(1e-12, sq_ref[m])), 6),
            max_logit_err=round(max_err[m], 6),
            needle_top1_recall=round(hits[m] / n_q, 6),
        )
    return out


def calibrate_clifford_seeds(
    head_dim: int = 256,
    num_candidates: int = 12,
    seq_len: int = 64,
    num_queries: int = 12,
    seed: int = 2026,
) -> CliffordSeedCalibration:
    """Simulate Double-Hadamard Clifford seeds against outlier + Walsh-aligned spikes."""
    rng = random.Random(seed)
    queries: list[list[float]] = []
    keys_per_q: list[list[list[float]]] = []
    needle_positions: list[int] = []

    for qi in range(num_queries):
        q = [rng.gauss(0.0, 1.0) for _ in range(head_dim)]
        npos = (qi * 11 + 5) % max(8, seq_len - 4)
        keys: list[list[float]] = []
        for t in range(seq_len):
            k = [rng.gauss(0.0, 0.45) for _ in range(head_dim)]
            # Persistent channel outliers + periodic RoPE-aligned Walsh pattern
            k[0] = 18.0 if (t & 1) else -18.0
            k[128] = -16.0 if (t & 2) else 16.0
            sign_w = 1.0 if ((t >> 2) & 1) == 0 else -1.0
            for idx in range(0, head_dim, 16):
                k[idx] += sign_w * 4.0
            if t == npos:
                for d in range(head_dim):
                    k[d] += 1.20 * q[d]
            keys.append(k)
        queries.append(q)
        keys_per_q.append(keys)
        needle_positions.append(npos)

    seed_pairs: list[tuple[int, int]] = [(42, 1337)]
    for i in range(max(0, num_candidates - 1)):
        seed_pairs.append((42 + i * 17, 1009 + i * 97))

    best_pair = seed_pairs[0]
    best_metrics: dict[str, CliffordMethodMetrics] | None = None
    best_score = (1.0, -1e9, -1e9)
    for s1, s2 in seed_pairs:
        res = _evaluate_sequence_batch(
            queries[:6], keys_per_q[:6], needle_positions[:6], head_dim, s1, s2
        )
        m2 = res["double_clifford_2bit_g64"]
        # Favor CUDA fixed pair (42, 1337) on ties; minimize L2 rel error and coherence.
        cand_key = (
            1.0 if m2.needle_top1_recall >= 0.99 else m2.needle_top1_recall,
            -m2.attn_l2_rel_error,
            -m2.mean_coherence,
        )
        if cand_key > best_score:
            best_score = cand_key
            best_pair = (s1, s2)

    best_metrics = _evaluate_sequence_batch(
        queries, keys_per_q, needle_positions, head_dim, best_pair[0], best_pair[1]
    )
    return CliffordSeedCalibration(
        head_dim=head_dim,
        best_seed1=best_pair[0],
        best_seed2=best_pair[1],
        candidates_evaluated=len(seed_pairs),
        metrics=best_metrics,
    )


@dataclass(frozen=True)
class Hybrid256kL2Plan:
    """Memory & L2 residency analysis for two-stage randomized Hadamard K2/V4 up to 256k.

    Note: `cold_key_l2_footprint_mb` and `fits_32mb_l2_cache` apply strictly to a
    **single KV head of a single attention layer** (`80 B/tok/head`). Even 2 KV heads
    of 1 layer (`per_layer_2_kv_heads_mb`) and the full model (`full_model_keys_2bit_mb`)
    exceed a 32 MB L2 cache (`full_model_keys_fit_32mb_l2 == False`).
    """

    context_tokens: int
    sink_tokens: int
    recent_tokens: int
    cold_tokens: int
    l2_cache_bytes: int
    key_only_2bit_bytes_per_head: int
    kv_k2v4_bytes_per_tok_head: int
    kv_k2v2_bytes_per_tok_head: int
    cold_key_l2_footprint_mb: float
    fits_32mb_l2_cache: bool
    per_layer_2_kv_heads_mb: float
    full_model_keys_2bit_mb: float
    full_model_keys_fit_32mb_l2: bool
    fp16_model_ctx_gb: float
    k8v4_model_ctx_gb: float
    clifford_k2v4_model_ctx_gb: float
    clifford_k2v2_model_ctx_gb: float
    compression_k2v4_vs_fp16: float
    compression_k2v2_vs_fp16: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_hybrid_256k_l2_plan(
    context_tokens: int = 262144,
    l2_bytes: int = 33_554_432,
    sink_tokens: int = 64,
    recent_tokens: int = 2048,
) -> Hybrid256kL2Plan:
    """Compute per-head vs full-model KV footprint for Qwen4-35B at up to 256k tokens."""
    protected = min(context_tokens, sink_tokens + recent_tokens)
    cold = max(0, context_tokens - protected)

    # Group-64, 256-dim per KV head:
    # - 2-bit K: 16 u32 (64B) + 4*(scale,zero) f16 (16B) = 80 B/head
    # - 4-bit V: 32 u32 (128B) + 4*(scale,zero) f16 (16B) = 144 B/head -> K2V4 = 224 B/head
    # - 2-bit V: 80 B/head -> K2V2 = 160 B/head
    k2_head_b = 80
    k2v4_head_b = 224
    k2v2_head_b = 160
    k4v4_head_b = 320

    cold_key_bytes = context_tokens * k2_head_b
    cold_key_mb = cold_key_bytes / (1024.0 * 1024.0)
    per_layer_2_heads_mb = (cold_key_bytes * 2) / (1024.0 * 1024.0)

    spec = KVModelSpec.qwen4_35b_a3b()
    fp16_bytes_total = spec.fp16_kb_per_token * context_tokens * 1024.0
    fp16_gb = fp16_bytes_total / 1e9
    k8v4_gb = fp16_gb * (480.0 / 1024.0)
    k2v4_gb = fp16_gb * ((protected * k4v4_head_b + cold * k2v4_head_b) / (max(1, context_tokens) * 1024.0))
    k2v2_gb = fp16_gb * ((protected * k4v4_head_b + cold * k2v2_head_b) / (max(1, context_tokens) * 1024.0))
    full_model_keys_bytes = fp16_bytes_total * (k2_head_b / 1024.0)
    full_model_keys_mb = full_model_keys_bytes / (1024.0 * 1024.0)

    return Hybrid256kL2Plan(
        context_tokens=context_tokens,
        sink_tokens=sink_tokens,
        recent_tokens=recent_tokens,
        cold_tokens=cold,
        l2_cache_bytes=l2_bytes,
        key_only_2bit_bytes_per_head=k2_head_b,
        kv_k2v4_bytes_per_tok_head=k2v4_head_b,
        kv_k2v2_bytes_per_tok_head=k2v2_head_b,
        cold_key_l2_footprint_mb=round(cold_key_mb, 3),
        fits_32mb_l2_cache=(cold_key_bytes <= l2_bytes),
        per_layer_2_kv_heads_mb=round(per_layer_2_heads_mb, 3),
        full_model_keys_2bit_mb=round(full_model_keys_mb, 3),
        full_model_keys_fit_32mb_l2=(full_model_keys_bytes <= l2_bytes),
        fp16_model_ctx_gb=round(fp16_gb, 4),
        k8v4_model_ctx_gb=round(k8v4_gb, 4),
        clifford_k2v4_model_ctx_gb=round(k2v4_gb, 4),
        clifford_k2v2_model_ctx_gb=round(k2v2_gb, 4),
        compression_k2v4_vs_fp16=round(fp16_gb / max(1e-9, k2v4_gb), 2),
        compression_k2v2_vs_fp16=round(fp16_gb / max(1e-9, k2v2_gb), 2),
    )


@dataclass(frozen=True)
class CliffordVerificationReport:
    """Combined Lean 4 audit + integer oracle + Clifford simulator + 256k L2 plan."""

    ok: bool
    lean_spec_path: str
    lean_has_sorry: bool
    missing_theorems: list[str]
    double_clifford_oracle_cases: int
    calibration: CliffordSeedCalibration
    plan_256k: Hybrid256kL2Plan
    errors: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "lean_spec_path": self.lean_spec_path,
            "lean_has_sorry": self.lean_has_sorry,
            "missing_theorems": self.missing_theorems,
            "double_clifford_oracle_cases": self.double_clifford_oracle_cases,
            "calibration": self.calibration.to_dict(),
            "plan_256k": self.plan_256k.to_dict(),
            "errors": self.errors,
        }


def _fwht4_int(x: list[int]) -> list[int]:
    return [
        x[0] + x[1] + x[2] + x[3],
        x[0] - x[1] + x[2] - x[3],
        x[0] + x[1] - x[2] - x[3],
        x[0] - x[1] - x[2] + x[3],
    ]


def verify_clifford_k2_invariants(
    lean_spec_path: Path | None = None,
    context_tokens: int = 262144,
    num_candidates: int = 12,
) -> CliffordVerificationReport:
    """Audit Lean 4 Double-Clifford theorems, test 1000 integer cases, and run 2-bit sim."""
    spec_path = lean_spec_path or (
        Path(__file__).resolve().parent.parent / "formal_kernels" / "KVCacheHadamardSpec.lean"
    )
    lean_text = spec_path.read_text(encoding="utf-8") if spec_path.is_file() else ""
    has_sorry = ("sorry" in lean_text) or (not spec_path.is_file())
    missing = [t for t in _CLIFFORD_THEOREMS if f"theorem {t}" not in lean_text]

    errors: list[str] = []
    if not spec_path.is_file():
        errors.append(f"Missing Lean spec: {spec_path}")
    elif has_sorry:
        errors.append(f"Lean spec contains sorry: {spec_path}")
    if missing:
        errors.append(f"Missing Lean theorems: {missing}")

    rng = random.Random(202612)
    cases = 0
    for _ in range(1000):
        cases += 1
        s1 = [rng.choice((-1, 1)) for _ in range(4)]
        s2 = [rng.choice((-1, 1)) for _ in range(4)]
        q = [rng.randint(-150, 150) for _ in range(4)]
        k = [rng.randint(-150, 150) for _ in range(4)]

        def _dcliff(v: list[int]) -> list[int]:
            t1 = _fwht4_int([s1[i] * v[i] for i in range(4)])
            return _fwht4_int([s2[i] * t1[i] for i in range(4)])

        dq = _dcliff(q)
        dk = _dcliff(k)
        lhs = sum(dq[i] * dk[i] for i in range(4))
        rhs = 16 * sum(q[i] * k[i] for i in range(4))
        if lhs != rhs:
            errors.append(f"dot4_double_clifford_invariant failed: {lhs} != {rhs}")
            break

    cal = calibrate_clifford_seeds(head_dim=256, num_candidates=num_candidates)
    naive = cal.metrics["naive_2bit_g64"]
    dc2 = cal.metrics["double_clifford_2bit_g64"]
    if dc2.mean_coherence >= naive.mean_coherence:
        errors.append(
            f"Expected double_clifford_2bit coherence < naive_2bit ({dc2.mean_coherence} vs {naive.mean_coherence})"
        )
    if dc2.attn_l2_rel_error >= naive.attn_l2_rel_error:
        errors.append(
            f"Expected double_clifford_2bit L2 error < naive_2bit ({dc2.attn_l2_rel_error} vs {naive.attn_l2_rel_error})"
        )
    if dc2.needle_top1_recall < 0.95:
        errors.append(
            f"Expected double_clifford_2bit needle_top1_recall >= 0.95, got {dc2.needle_top1_recall}"
        )

    plan = evaluate_hybrid_256k_l2_plan(context_tokens=context_tokens)
    if context_tokens <= 262144 and not plan.fits_32mb_l2_cache:
        errors.append(
            f"Expected {context_tokens} tokens @ 80B/head to fit 32MB L2 ({plan.cold_key_l2_footprint_mb} MB)"
        )

    return CliffordVerificationReport(
        ok=(len(errors) == 0),
        lean_spec_path=str(spec_path),
        lean_has_sorry=has_sorry,
        missing_theorems=missing,
        double_clifford_oracle_cases=cases,
        calibration=cal,
        plan_256k=plan,
        errors=errors,
    )
