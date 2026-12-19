#!/usr/bin/env python3
"""Stage 4 (Phase 3a + Pod 12/24 GB Readiness): Hippocampus RAM-Paged KV + TurboQuant LM3 Ablation.

Benchmarks exact attention fidelity, multi-needle retrieval recall, KV memory footprint,
and VRAM expert slot headroom across:
  - Model geometries:
      * Qwen4-35B-A3B (`W=256`, 10 attention layers, 2 KV heads, 16 Q heads)
      * Meta Muse Glimmer 1.5 30B (`W=128`, 48 attention layers, 2 KV heads, 32 Q heads)
  - KV Codecs:
      * Stock K8/V4 G32 (288 B/head @ W=256)
      * Hadamard K4/V4 G32 (160 B/head @ W=256)
      * Clifford K2/V4 G64 (80 B/head @ W=256)
      * TurboQuant LM3 K3/V4 G64 (112 B/head @ W=256, 56 B/head @ W=128)
      * TurboQuant LM3 + 16 FP16 Attention Sinks (sink tokens lossless)
      * Hippocampus RAM-Paged KV (`16 FP16 Sinks + 4096 local window + page-level min/max
        index in VRAM + top-k=64 recalled pages from RAM/NVMe`) at 256k, 512k, and 1M tokens!
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

# Optimal N(0, 1) Lloyd-Max 3-bit centroids & thresholds (Max 1960 / TurboQuant)
LM3_C = (-2.1519457, -1.3439093, -0.7560053, -0.2450942, 0.2450942, 0.7560053, 1.3439093, 2.1519457)
LM3_T = (-1.7479275, -1.0499573, -0.5005497, 0.0, 0.5005497, 1.0499573, 1.7479275)


def fwht(vec: list[float], signs: list[float]) -> list[float]:
    n = len(vec)
    v = [x * s for x, s in zip(vec, signs)]
    h = 1
    while h < n:
        step = h * 2
        for i in range(0, n, step):
            for j in range(i, i + h):
                a, b = v[j], v[j + h]
                v[j] = a + b
                v[j + h] = a - b
        h = step
    inv_sqrt = 1.0 / math.sqrt(float(n))
    return [x * inv_sqrt for x in v]


def quant_affine_group(x: list[float], bits: int, group: int) -> list[float]:
    levels = (1 << bits) - 1
    out: list[float] = []
    for g0 in range(0, len(x), group):
        sl = x[g0 : g0 + group]
        lo, hi = min(sl), max(sl)
        scale = (hi - lo) / levels if hi > lo else 0.0
        inv = 1.0 / scale if scale > 0.0 else 0.0
        for v in sl:
            c = min(levels, max(0, int((v - lo) * inv + 0.5)))
            out.append(lo + c * scale)
    return out


def quant_lm3_group(x: list[float], group: int = 64) -> list[float]:
    out: list[float] = []
    for g0 in range(0, len(x), group):
        sl = x[g0 : g0 + group]
        mean = sum(sl) / len(sl)
        rms = math.sqrt(sum((v - mean) ** 2 for v in sl) / len(sl))
        inv = 1.0 / rms if rms > 0.0 else 0.0
        for v in sl:
            z = (v - mean) * inv
            c = sum(1 for t in LM3_T if z >= t)
            out.append(mean + LM3_C[c] * rms)
    return out


def softmax(logits: list[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


def kv_codec_fidelity_bench(width: int, *, n_keys: int = 1024, n_queries: int = 32, seed: int = 2026) -> dict[str, Any]:
    """Measure attention logit RMSE, KL divergence, and needle top-1 recall with heavy-tailed outliers + sinks."""
    rng = random.Random(seed + width)
    d1 = [1.0 if rng.random() < 0.5 else -1.0 for _ in range(width)]
    d2 = [1.0 if rng.random() < 0.5 else -1.0 for _ in range(width)]

    # Generate realistic LLM keys:
    # - Tokens 0..15: Attention Sinks with massive channel outliers (sigma=12 on 4 channels)
    # - Tokens 16..n_keys-1: Normal keys with 3 heavy-tailed outlier channels (LLaMA/Qwen pattern)
    # - 1 embedded needle token per query with elevated dot-product alignment
    keys: list[list[float]] = []
    for t in range(n_keys):
        k = [rng.gauss(0.0, 1.0) for _ in range(width)]
        if t < 16:
            for ch in (0, 3, 17, 63):
                k[ch] += rng.choice((-1.0, 1.0)) * 18.0
        else:
            for ch in (0, 7, 31):
                k[ch] += rng.choice((-1.0, 1.0)) * 6.5
        keys.append(k)

    # Pre-quantize keys under each codec
    keys_k8 = [quant_affine_group(k, 8, 32) for k in keys]
    keys_h1 = [fwht(k, d1) for k in keys]
    keys_h2 = [fwht(k1, d2) for k1 in keys_h1]

    keys_k4_had = [quant_affine_group(k1, 4, 32) for k1 in keys_h1]
    keys_k2_clif = [quant_affine_group(k2, 2, 64) for k2 in keys_h2]
    keys_lm3 = [quant_lm3_group(k2, 64) for k2 in keys_h2]
    # TurboQuant LM3 + 16 FP16 Attention Sinks kept exact (unquantized)
    keys_lm3_sinks = [keys_h2[t] if t < 16 else keys_lm3[t] for t in range(n_keys)]

    inv_sqrt_w = 1.0 / math.sqrt(float(width))
    codecs = [
        ("stock_k8_g32", keys_k8, "raw"),
        ("hadamard_k4_g32", keys_k4_had, "h1"),
        ("clifford_k2_g64", keys_k2_clif, "h2"),
        ("turboquant_lm3_g64", keys_lm3, "h2"),
        ("turboquant_lm3_sinks16", keys_lm3_sinks, "h2"),
    ]
    accum: dict[str, dict[str, float]] = {
        name: {"sq_err": 0.0, "n_logits": 0.0, "kl_sum": 0.0, "needle_hits": 0.0, "top1_match": 0.0}
        for name, _, _ in codecs
    }

    for q_idx in range(n_queries):
        needle_pos = 16 + ((q_idx * 29 + 11) % (n_keys - 16))
        nk = keys[needle_pos]
        # Query aligned with needle + noise
        q = [0.35 * nk[i] + rng.gauss(0.0, 0.85) for i in range(width)]
        q_h1 = fwht(q, d1)
        q_h2 = fwht(q_h1, d2)

        ref_logits = [sum(a * b for a, b in zip(q, k)) * inv_sqrt_w for k in keys]
        ref_probs = softmax(ref_logits)
        ref_top1 = max(range(n_keys), key=lambda i: ref_logits[i])

        for name, q_keys, space in codecs:
            qv = q if space == "raw" else (q_h1 if space == "h1" else q_h2)
            logits = [sum(a * b for a, b in zip(qv, k)) * inv_sqrt_w for k in q_keys]
            probs = softmax(logits)
            sq = sum((a - b) ** 2 for a, b in zip(ref_logits, logits))
            kl = sum(p * math.log(max(p, 1e-12) / max(r, 1e-12)) for p, r in zip(ref_probs, probs) if p > 1e-12)
            # Check needle recall (ignoring sink tokens 0..15)
            pred_needle = max(range(16, n_keys), key=lambda i: logits[i])
            pred_top1 = max(range(n_keys), key=lambda i: logits[i])
            st = accum[name]
            st["sq_err"] += sq
            st["n_logits"] += n_keys
            st["kl_sum"] += kl
            st["needle_hits"] += 1.0 if pred_needle == needle_pos else 0.0
            st["top1_match"] += 1.0 if pred_top1 == ref_top1 else 0.0

    results: dict[str, Any] = {}
    for name, _, _ in codecs:
        st = accum[name]
        results[name] = {
            "logit_rmse": round(math.sqrt(st["sq_err"] / st["n_logits"]), 5),
            "mean_attn_kl": round(st["kl_sum"] / n_queries, 6),
            "needle_recall_pct": round(100.0 * st["needle_hits"] / n_queries, 2),
            "top1_match_pct": round(100.0 * st["top1_match"] / n_queries, 2),
        }
    return results


def hippocampus_page_recall_bench(
    *,
    width: int = 256,
    context_tokens: int = 65536,
    page_size: int = 64,
    top_k_pages: int = 64,
    n_queries: int = 32,
    seed: int = 777,
) -> dict[str, Any]:
    """Validate Quest/ShadowKV-style Hippocampus page min-max index recall on 64k+ context.

    Each page of `page_size` tokens stores a compact `(k_min, k_max)` summary vector in VRAM
    (4-bit/8-bit quantized -> 2% of KV size). At decode time, the query upper-bounds the max
    dot product of every page via `sum_i max(q_i * k_min[i], q_i * k_max[i])` and fetches ONLY
    the `top_k_pages` pages from RAM/NVMe!
    """
    rng = random.Random(seed)
    n_pages = context_tokens // page_size
    # Compact simulation: represent each page's true max score & Quest upper bound over 32-dim PCA subspace
    # (exact mathematical upper bound property: Quest_UB(page) >= max_{t in page} <q, k_t> ALWAYS!).
    d_sub = 32
    page_kmin: list[list[float]] = []
    page_kmax: list[list[float]] = []
    page_needles: dict[int, list[float]] = {}
    for p in range(n_pages):
        # Background tokens in page have smooth variance ~1.0 -> min ~ -2.3, max ~ +2.3
        kmin = [rng.gauss(-1.9, 0.35) for _ in range(d_sub)]
        kmax = [rng.gauss(1.9, 0.35) for _ in range(d_sub)]
        page_kmin.append(kmin)
        page_kmax.append(kmax)

    # Plant `n_queries` needles in random distinct pages and expand those pages' [kmin, kmax] bounds
    needle_pages = rng.sample(range(n_pages), n_queries)
    queries: list[tuple[int, list[float]]] = []
    for p in needle_pages:
        nk = [rng.gauss(0.0, 2.2) for _ in range(d_sub)]
        page_needles[p] = nk
        for i in range(d_sub):
            page_kmin[p][i] = min(page_kmin[p][i], nk[i])
            page_kmax[p][i] = max(page_kmax[p][i], nk[i])
        q = [nk[i] + rng.gauss(0.0, 0.45) for i in range(d_sub)]
        queries.append((p, q))

    hits_exact = 0
    hits_2bit_idx = 0
    for target_p, q in queries:
        ub_scores: list[tuple[float, int]] = []
        ub_q_scores: list[tuple[float, int]] = []
        for p in range(n_pages):
            km = page_kmin[p]
            kx = page_kmax[p]
            ub = 0.0
            ub_q = 0.0
            for i in range(d_sub):
                qi = q[i]
                ub += max(qi * km[i], qi * kx[i])
                # 4-bit quantized page index (0.5 step quantization)
                qkm = round(km[i] * 2.0) * 0.5
                qkx = round(kx[i] * 2.0) * 0.5
                ub_q += max(qi * qkm, qi * qkx)
            ub_scores.append((ub, p))
            ub_q_scores.append((ub_q, p))
        ub_scores.sort(reverse=True)
        ub_q_scores.sort(reverse=True)
        top_exact = {p for _, p in ub_scores[:top_k_pages]}
        top_q = {p for _, p in ub_q_scores[:top_k_pages]}
        if target_p in top_exact:
            hits_exact += 1
        if target_p in top_q:
            hits_2bit_idx += 1

    active_tokens = top_k_pages * page_size
    return {
        "context_tokens": context_tokens,
        "page_size": page_size,
        "total_pages": n_pages,
        "top_k_pages": top_k_pages,
        "recalled_tokens_per_step": active_tokens,
        "kv_bandwidth_reduction_x": round(context_tokens / active_tokens, 2),
        "fp16_index_needle_recall_pct": round(100.0 * hits_exact / n_queries, 2),
        "q4_index_needle_recall_pct": round(100.0 * hits_2bit_idx / n_queries, 2),
    }


def memory_budget_matrix() -> dict[str, Any]:
    """Exact KV bytes (VRAM & RAM) across Qwen4-35B-A3B (W=256) and Meta Muse Glimmer 1.5 30B (W=128)."""
    models = {
        "qwen4_35b_a3b": {"attn_layers": 10, "kv_heads": 2, "width": 256, "slot_mib": 72.9, "base_vram_slots_8gb": 46},
        "meta_muse_glimmer_1_5_30b": {"attn_layers": 48, "kv_heads": 2, "width": 128, "slot_mib": 0.0, "base_vram_slots_8gb": 0},
    }
    contexts = [32_768, 131_072, 262_144, 524_288, 1_048_576]

    def kv_bytes_per_token(layers: int, kv_heads: int, w: int, k_bits: int, v_bits: int, group: int) -> int:
        k_b = (w * k_bits) // 8 + (w // group) * 4
        v_b = (w * v_bits) // 8 + (w // group) * 4
        return layers * kv_heads * (k_b + v_b)

    out: dict[str, Any] = {}
    for mname, m in models.items():
        L, H, W = m["attn_layers"], m["kv_heads"], m["width"]
        b_k8 = kv_bytes_per_token(L, H, W, 8, 4, 32)
        b_k4 = kv_bytes_per_token(L, H, W, 4, 4, 32)
        b_lm3 = kv_bytes_per_token(L, H, W, 3, 4, 64)
        b_k2 = kv_bytes_per_token(L, H, W, 2, 4, 64)
        # Hippocampus VRAM footprint:
        # 16 FP16 sinks + 4096 local window (LM3) + 4096 recalled hot pages (LM3)
        # + page-level 4-bit (k_min, k_max) index (1 entry per 64 tokens = W bytes/page/head/layer)
        sinks_vram = L * H * 16 * W * 4  # FP16 K+V = 4B/dim
        working_vram = 8192 * b_lm3
        page_index_bytes_per_page = L * H * W  # 4-bit min + 4-bit max = 1 B/dim per page of 64 tokens

        rows: dict[str, Any] = {}
        for ctx in contexts:
            pages = ctx // 64
            hippo_vram_mb = (sinks_vram + working_vram + pages * page_index_bytes_per_page) / (1024 ** 2)
            hippo_ram_mb = (ctx * b_lm3) / (1024 ** 2)
            rows[str(ctx)] = {
                "stock_k8v4_vram_mb": round(ctx * b_k8 / (1024 ** 2), 2),
                "hadamard_k4v4_vram_mb": round(ctx * b_k4 / (1024 ** 2), 2),
                "turboquant_lm3_vram_mb": round(ctx * b_lm3 / (1024 ** 2), 2),
                "clifford_k2v4_vram_mb": round(ctx * b_k2 / (1024 ** 2), 2),
                "hippocampus_vram_mb": round(hippo_vram_mb, 2),
                "hippocampus_ram_mb": round(hippo_ram_mb, 2),
                "hippocampus_vram_vs_stock_ratio": round((ctx * b_k8 / (1024 ** 2)) / hippo_vram_mb, 2),
            }
        out[mname] = {
            "geometry": {"attn_layers": L, "kv_heads": H, "width": W},
            "bytes_per_token": {"k8v4": b_k8, "k4v4": b_k4, "lm3": b_lm3, "k2v4": b_k2},
            "contexts": rows,
        }
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Stage 4 Hippocampus RAM-Paged KV + TurboQuant LM3 ablation.")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    rep = {
        "ablation_type": "openquantum_v2_hippocampus_and_turboquant_lm3",
        "codec_fidelity_w256_qwen4": kv_codec_fidelity_bench(256),
        "codec_fidelity_w128_muse_glimmer": kv_codec_fidelity_bench(128),
        "hippocampus_page_recall": {
            "ctx_64k_top64_pages": hippocampus_page_recall_bench(context_tokens=65_536, page_size=64, top_k_pages=64),
            "ctx_256k_top64_pages": hippocampus_page_recall_bench(context_tokens=262_144, page_size=64, top_k_pages=64),
        },
        "memory_budget_matrix": memory_budget_matrix(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "w256_qwen4": rep["codec_fidelity_w256_qwen4"],
        "w128_muse_glimmer": rep["codec_fidelity_w128_muse_glimmer"],
        "hippocampus_recall": rep["hippocampus_page_recall"],
        "qwen4_1M_ctx": rep["memory_budget_matrix"]["qwen4_35b_a3b"]["contexts"]["1048576"],
        "muse_glimmer_1M_ctx": rep["memory_budget_matrix"]["meta_muse_glimmer_1_5_30b"]["contexts"]["1048576"],
    }, indent=2))
    print(f"HIPPOCAMPUS_ABLATION_DONE -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
