#!/usr/bin/env python3
"""Reproducible KV-cache quantization ablation across two regimes:
  1. Realistic LLM channel outliers + Attention Sink tokens
  2. Adversarial Walsh-resonant keys (designed to defeat 1-stage Hadamard)

Compares uniform affine quantization (Stock/Hadamard1/Clifford2) against
Gaussian Lloyd-Max (2-bit / 3-bit, 1 RMS scale per Group-64) + unbiased 1-bit QJL
residual correction (TurboQuant-style) + lossless FP16 Attention Sinks.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from openquantum.clifford_sim import (  # noqa: E402
    double_clifford_forward,
    fwht_pow2,
    oq_block_hash_prefix,
    oq_lane_sign,
    quantize_dequantize_affine,
    rht_forward,
)

# Optimal N(0, 1) Lloyd-Max centroids & decision thresholds (Max 1960 / TurboQuant)
LM2_C = (-1.5104176, -0.4527800, 0.4527800, 1.5104176)
LM2_T = (-0.9815988, 0.0, 0.9815988)

LM3_C = (
    -2.1519457,
    -1.3439093,
    -0.7560053,
    -0.2450942,
    0.2450942,
    0.7560053,
    1.3439093,
    2.1519457,
)
LM3_T = (
    -1.7479275,
    -1.0499573,
    -0.5005497,
    0.0,
    0.5005497,
    1.0499573,
    1.7479275,
)


def quant_lloyd_max(
    vec: list[float],
    centroids: tuple[float, ...],
    thresholds: tuple[float, ...],
    group_size: int = 64,
) -> list[float]:
    out: list[float] = []
    for start in range(0, len(vec), group_size):
        grp = vec[start : start + group_size]
        rms = math.sqrt(sum(x * x for x in grp) / len(grp))
        if rms <= 1e-12:
            out.extend([0.0] * len(grp))
            continue
        inv = 1.0 / rms
        for x in grp:
            z = x * inv
            idx = 0
            while idx < len(thresholds) and z >= thresholds[idx]:
                idx += 1
            out.append(centroids[idx] * rms)
    return out


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _softmax(xs: list[float]) -> list[float]:
    m = max(xs)
    es = [math.exp(x - m) for x in xs]
    s = sum(es)
    return [e / s for e in es]


def eval_regime(
    name: str,
    *,
    walsh_adversarial: bool,
    head_dim: int = 256,
    num_queries: int = 32,
    seq_len: int = 128,
    seed: int = 2026,
) -> dict[str, Any]:
    rng = random.Random(seed)
    scale = 1.0 / math.sqrt(head_dim)
    methods = [
        ("naive_2bit_g64", 80),
        ("h1_affine_2bit_g64", 80),
        ("h1_lloyd2_g64", 72),
        ("c2_affine_2bit_g64", 80),
        ("c2_lloyd2_g64", 72),
        ("sink4_c2_lloyd2_g64", 72),
        ("h1_lloyd2_qjl1_g64", 106),
        ("c2_lloyd2_qjl1_g64", 106),
        ("sink4_c2_lloyd2_qjl1_g64", 106),
        ("h1_lloyd3_g64", 104),
        ("c2_lloyd3_g64", 104),
        ("sink4_c2_lloyd3_g64", 104),
        ("h1_affine_4bit_g64", 144),
        ("c2_affine_4bit_g64", 144),
    ]
    sq_e = {m: 0.0 for m, _ in methods}
    sq_r = {m: 0.0 for m, _ in methods}
    max_e = {m: 0.0 for m, _ in methods}
    kl_s = {m: 0.0 for m, _ in methods}
    hits = {m: 0 for m, _ in methods}
    h1_prefix = oq_block_hash_prefix(42, 0, 0, 0)

    for qi in range(num_queries):
        q = [rng.gauss(0.0, 1.0) for _ in range(head_dim)]
        q1 = rht_forward(q, 42, 0, 0, 0)
        q2 = double_clifford_forward(q, 42, 1337)
        q1_qjl = rht_forward(q1, 9001, 2, 0, 0)
        q2_qjl = rht_forward(q2, 9001, 2, 0, 0)
        npos = 8 + (qi * 9) % (seq_len - 12)
        keys: list[list[float]] = []

        for t in range(seq_len):
            k = [rng.gauss(0.0, 0.45) for _ in range(head_dim)]
            if walsh_adversarial:
                spike = [0.0] * head_dim
                spike[t % head_dim] = 20.0
                inv_h = fwht_pow2(spike, normalized=True)
                for i in range(head_dim):
                    k[i] += inv_h[i] * oq_lane_sign(h1_prefix, 0, i)
            else:
                k[0] = 18.0 if (t & 1) else -18.0
                k[128] = -16.0 if (t & 2) else 16.0
                if t < 4:
                    k[1] += 35.0
                    k[2] -= 30.0
                    k[3] += 25.0
            if t == npos:
                for d in range(head_dim):
                    k[d] += 1.15 * q[d]
            keys.append(k)

        ref = [_dot(q, k) * scale for k in keys]
        ref_p = _softmax(ref)
        ref_best = max(range(4, seq_len), key=lambda i: ref[i])
        preds = {m: [] for m, _ in methods}

        for t, k in enumerate(keys):
            k1 = rht_forward(k, 42, 0, 0, 0)
            k2 = double_clifford_forward(k, 42, 1337)
            k1_lm2 = quant_lloyd_max(k1, LM2_C, LM2_T, 64)
            k2_lm2 = quant_lloyd_max(k2, LM2_C, LM2_T, 64)
            k1_lm3 = quant_lloyd_max(k1, LM3_C, LM3_T, 64)
            k2_lm3 = quant_lloyd_max(k2, LM3_C, LM3_T, 64)

            r1 = [a - b for a, b in zip(k1, k1_lm2)]
            r2 = [a - b for a, b in zip(k2, k2_lm2)]
            c1 = (
                math.sqrt(math.pi / 2.0)
                * math.sqrt(sum(x * x for x in r1))
                / math.sqrt(head_dim)
                * _dot(q1_qjl, [1.0 if x >= 0.0 else -1.0 for x in rht_forward(r1, 9001, 2, 0, 0)])
            )
            c2 = (
                math.sqrt(math.pi / 2.0)
                * math.sqrt(sum(x * x for x in r2))
                / math.sqrt(head_dim)
                * _dot(q2_qjl, [1.0 if x >= 0.0 else -1.0 for x in rht_forward(r2, 9001, 2, 0, 0)])
            )

            p_c2_lm2 = _dot(q2, k2_lm2) * scale
            p_c2_qjl = (_dot(q2, k2_lm2) + c2) * scale
            p_c2_lm3 = _dot(q2, k2_lm3) * scale

            vals = {
                "naive_2bit_g64": _dot(q, quantize_dequantize_affine(k, 2, 64)) * scale,
                "h1_affine_2bit_g64": _dot(q1, quantize_dequantize_affine(k1, 2, 64)) * scale,
                "h1_lloyd2_g64": _dot(q1, k1_lm2) * scale,
                "c2_affine_2bit_g64": _dot(q2, quantize_dequantize_affine(k2, 2, 64)) * scale,
                "c2_lloyd2_g64": p_c2_lm2,
                "sink4_c2_lloyd2_g64": ref[t] if t < 4 else p_c2_lm2,
                "h1_lloyd2_qjl1_g64": (_dot(q1, k1_lm2) + c1) * scale,
                "c2_lloyd2_qjl1_g64": p_c2_qjl,
                "sink4_c2_lloyd2_qjl1_g64": ref[t] if t < 4 else p_c2_qjl,
                "h1_lloyd3_g64": _dot(q1, k1_lm3) * scale,
                "c2_lloyd3_g64": p_c2_lm3,
                "sink4_c2_lloyd3_g64": ref[t] if t < 4 else p_c2_lm3,
                "h1_affine_4bit_g64": _dot(q1, quantize_dequantize_affine(k1, 4, 64)) * scale,
                "c2_affine_4bit_g64": _dot(q2, quantize_dequantize_affine(k2, 4, 64)) * scale,
            }
            for m, _ in methods:
                pv = vals[m]
                preds[m].append(pv)
                diff = pv - ref[t]
                sq_e[m] += diff * diff
                sq_r[m] += ref[t] * ref[t]
                if abs(diff) > max_e[m]:
                    max_e[m] = abs(diff)

        for m, _ in methods:
            pr = _softmax(preds[m])
            kl_s[m] += sum(p * math.log((p + 1e-12) / (q_ + 1e-12)) for p, q_ in zip(ref_p, pr))
            if max(range(4, seq_len), key=lambda i: preds[m][i]) == ref_best:
                hits[m] += 1

    rows = []
    for m, b_hd in methods:
        rows.append(
            {
                "method": m,
                "key_bytes_per_head": b_hd,
                "l2_rel_error": round(math.sqrt(sq_e[m] / max(1e-12, sq_r[m])), 6),
                "max_logit_err": round(max_e[m], 5),
                "mean_attn_kl": round(kl_s[m] / num_queries, 6),
                "needle_top1_recall": round(hits[m] / num_queries, 4),
            }
        )
    return {
        "regime": name,
        "walsh_adversarial": walsh_adversarial,
        "head_dim": head_dim,
        "num_queries": num_queries,
        "seq_len": seq_len,
        "results": rows,
    }


def main() -> int:
    p = argparse.ArgumentParser(description="TurboQuant Lloyd-Max + QJL + Sink KV ablation.")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    regimes = [
        eval_regime("llm_channel_outliers_and_sinks", walsh_adversarial=False),
        eval_regime("adversarial_walsh_resonant", walsh_adversarial=True),
    ]
    payload = {
        "benchmark_type": "synthetic_kv_quant_ablation_sim",
        "note": "Controlled Python simulator (not real LLM perplexity); validates Gaussian Lloyd-Max + QJL + FP16 Sink vs uniform affine across sparse-outlier and Walsh-resonant regimes.",
        "regimes": regimes,
    }
    for reg in regimes:
        print(f"\n=== {reg['regime']} ===")
        for r in reg["results"]:
            print(
                f"  {r['method']:26s} | {r['key_bytes_per_head']:3d} B/hd | "
                f"L2={r['l2_rel_error']:.5f} | MaxErr={r['max_logit_err']:.4f} | "
                f"KL={r['mean_attn_kl']:.5f} | Needle@1={r['needle_top1_recall']:.3f}"
            )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
