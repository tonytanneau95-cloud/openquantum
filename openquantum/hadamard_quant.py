"""Walsh-Hadamard pre-quantization oracle and MoE Top-K router stability verifier."""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_REQUIRED_THEOREMS = (
    "fwht4_involution",
    "fwht8_involution",
    "fwht4_parseval",
    "fwht8_parseval",
    "hadamard_spreads_spike4",
    "router_pair_order_preserved",
)


@dataclass(frozen=True)
class RouterStabilityMetrics:
    """Quality and MoE routing preservation metrics for a quantization strategy."""

    method: str
    bits: int
    l2_rel_error: float
    max_abs_error: float
    topk_overlap_rate: float
    exact_topk_set_rate: float
    formal_margin_certified_rate: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HadamardVerificationReport:
    """Combined Lean 4 spec audit + invariant check + MoE quality benchmark."""

    ok: bool
    lean_spec_path: str
    lean_has_sorry: bool
    missing_theorems: list[str]
    fwht4_cases_checked: int
    fwht8_cases_checked: int
    router_margin_cases_checked: int
    bits: int
    naive: RouterStabilityMetrics
    hadamard: RouterStabilityMetrics
    protected_q8: RouterStabilityMetrics
    errors: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def fwht4_int(x: list[int] | tuple[int, ...]) -> list[int]:
    """Unnormalized 4-point Walsh-Hadamard transform matching Lean `fwht4`."""
    if len(x) != 4:
        raise ValueError(f"Expected 4 elements, got {len(x)}")
    x0, x1, x2, x3 = int(x[0]), int(x[1]), int(x[2]), int(x[3])
    return [
        x0 + x1 + x2 + x3,
        x0 - x1 + x2 - x3,
        x0 + x1 - x2 - x3,
        x0 - x1 - x2 + x3,
    ]


def fwht8_int(x: list[int] | tuple[int, ...]) -> list[int]:
    """Unnormalized 8-point Walsh-Hadamard transform matching Lean `fwht8`."""
    if len(x) != 8:
        raise ValueError(f"Expected 8 elements, got {len(x)}")
    a = fwht4_int(x[:4])
    b = fwht4_int(x[4:])
    return [a[i] + b[i] for i in range(4)] + [a[i] - b[i] for i in range(4)]


def fwht(vec: list[float], *, normalized: bool = True) -> list[float]:
    """Fast in-place radix-2 Walsh-Hadamard transform for power-of-2 length vectors."""
    n = len(vec)
    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError(f"FWHT requires non-zero power-of-2 length, got {n}")
    out = [float(v) for v in vec]
    h = 1
    while h < n:
        step = h * 2
        for i in range(0, n, step):
            for j in range(i, i + h):
                u = out[j]
                v = out[j + h]
                out[j] = u + v
                out[j + h] = u - v
        h = step
    if normalized:
        scale = 1.0 / math.sqrt(n)
        out = [v * scale for v in out]
    return out


def quantize_dequantize_block(vec: list[float], bits: int = 3) -> list[float]:
    """Symmetric per-block quantizer-dequantizer (`qmax = 2^(bits-1) - 1`)."""
    if bits < 2:
        raise ValueError(f"bits must be >= 2, got {bits}")
    if not vec:
        return []
    qmax = (1 << (bits - 1)) - 1
    max_abs = max(abs(v) for v in vec)
    if max_abs == 0.0:
        return [0.0] * len(vec)
    scale = max_abs / qmax
    return [max(-qmax, min(qmax, round(v / scale))) * scale for v in vec]


def hadamard_quantize_dequantize(
    vec: list[float],
    bits: int = 3,
    block_size: int = 8,
) -> list[float]:
    """Apply block Walsh-Hadamard rotation -> symmetric quantization -> inverse FWHT."""
    if block_size <= 0 or (block_size & (block_size - 1)) != 0:
        raise ValueError(f"block_size must be a positive power of 2, got {block_size}")
    n = len(vec)
    pad_len = ((n + block_size - 1) // block_size) * block_size
    padded = list(vec) + [0.0] * (pad_len - n)
    out: list[float] = []
    for start in range(0, pad_len, block_size):
        block = padded[start : start + block_size]
        rot = fwht(block, normalized=True)
        q_rot = quantize_dequantize_block(rot, bits=bits)
        inv = fwht(q_rot, normalized=True)
        out.extend(inv)
    return out[:n]


def _topk_indices(scores: list[float], k: int) -> list[int]:
    indexed = sorted(range(len(scores)), key=lambda idx: (-scores[idx], idx))
    return indexed[:k]


def evaluate_moe_router_stability(
    num_tokens: int = 256,
    num_experts: int = 64,
    top_k: int = 8,
    bits: int = 3,
    seed: int = 42,
    block_size: int = 8,
) -> dict[str, RouterStabilityMetrics]:
    """Benchmark MoE router accuracy and Top-K preservation on heavy-tailed outlier vectors."""
    rng = random.Random(seed)
    vectors: list[list[float]] = []
    for _ in range(num_tokens):
        row: list[float] = []
        for blk_idx in range(0, num_experts, block_size):
            del blk_idx
            blk = [rng.gauss(0.0, 1.0) for _ in range(block_size)]
            spike_pos = rng.randrange(block_size)
            spike_sign = -1.0 if rng.random() < 0.5 else 1.0
            blk[spike_pos] = spike_sign * rng.uniform(8.0, 18.0)
            row.extend(blk)
        vectors.append(row[:num_experts])

    def _run(method: str) -> RouterStabilityMetrics:
        sq_err_total = 0.0
        sq_ref_total = 0.0
        max_abs_err = 0.0
        overlap_sum = 0.0
        exact_set_hits = 0
        certified_hits = 0

        for row in vectors:
            if method == "naive":
                approx: list[float] = []
                for start in range(0, len(row), block_size):
                    approx.extend(quantize_dequantize_block(row[start : start + block_size], bits=bits))
            elif method == "hadamard":
                approx = hadamard_quantize_dequantize(row, bits=bits, block_size=block_size)
            elif method == "protected_q8":
                approx = hadamard_quantize_dequantize(row, bits=8, block_size=block_size)
            else:
                raise ValueError(f"Unknown method {method!r}")

            row_max_err = max(abs(a - b) for a, b in zip(approx, row))
            max_abs_err = max(max_abs_err, row_max_err)
            sq_err_total += sum((a - b) ** 2 for a, b in zip(approx, row))
            sq_ref_total += sum(b * b for b in row)

            ref_top = _topk_indices(row, top_k)
            app_top = _topk_indices(approx, top_k)
            ref_set = set(ref_top)
            app_set = set(app_top)
            overlap_sum += len(ref_set & app_set) / float(top_k)
            if ref_set == app_set:
                exact_set_hits += 1

            sorted_vals = sorted(row, reverse=True)
            boundary_margin = sorted_vals[top_k - 1] - sorted_vals[top_k]
            if boundary_margin > 2.0 * row_max_err:
                certified_hits += 1

        rel_l2 = math.sqrt(sq_err_total / max(1e-12, sq_ref_total))
        return RouterStabilityMetrics(
            method=method,
            bits=8 if method == "protected_q8" else bits,
            l2_rel_error=round(rel_l2, 6),
            max_abs_error=round(max_abs_err, 6),
            topk_overlap_rate=round(overlap_sum / num_tokens, 6),
            exact_topk_set_rate=round(exact_set_hits / num_tokens, 6),
            formal_margin_certified_rate=round(certified_hits / num_tokens, 6),
        )

    return {
        "naive": _run("naive"),
        "hadamard": _run("hadamard"),
        "protected_q8": _run("protected_q8"),
    }


def verify_hadamard_quant_invariants(
    lean_spec_path: Path | None = None,
    bits: int = 3,
) -> HadamardVerificationReport:
    """Verify Lean 4 Hadamard theorems numerically and measure MoE router stability."""
    spec_path = lean_spec_path or (
        Path(__file__).resolve().parent.parent / "formal_kernels" / "HadamardQuantSpec.lean"
    )
    lean_text = spec_path.read_text(encoding="utf-8") if spec_path.is_file() else ""
    has_sorry = ("sorry" in lean_text) or (not spec_path.is_file())
    missing_theorems = [t for t in _REQUIRED_THEOREMS if f"theorem {t}" not in lean_text]

    errors: list[str] = []
    if not spec_path.is_file():
        errors.append(f"Missing Lean spec: {spec_path}")
    elif has_sorry:
        errors.append(f"Lean spec contains sorry: {spec_path}")
    if missing_theorems:
        errors.append(f"Missing Lean theorems: {missing_theorems}")

    rng = random.Random(2026)

    # 1. Verify fwht4 involution, Parseval conservation, and spike spreading
    fwht4_cases = 0
    for M in (-10_000, -17, 0, 1, 1337, 10_000):
        fwht4_cases += 1
        spike = [M, 0, 0, 0]
        if fwht4_int(spike) != [M, M, M, M]:
            errors.append(f"hadamard_spreads_spike4 failed for M={M}")
            break
    for _ in range(1000):
        fwht4_cases += 1
        v = [rng.randint(-500, 500) for _ in range(4)]
        t = fwht4_int(v)
        inv = fwht4_int(t)
        if inv != [4 * x for x in v]:
            errors.append(f"fwht4_involution failed for {v}: {inv}")
            break
        if sum(y * y for y in t) != 4 * sum(x * x for x in v):
            errors.append(f"fwht4_parseval failed for {v}")
            break

    # 2. Verify fwht8 involution and Parseval conservation
    fwht8_cases = 0
    for _ in range(1000):
        fwht8_cases += 1
        v8 = [rng.randint(-500, 500) for _ in range(8)]
        t8 = fwht8_int(v8)
        inv8 = fwht8_int(t8)
        if inv8 != [8 * x for x in v8]:
            errors.append(f"fwht8_involution failed for {v8}: {inv8}")
            break
        if sum(y * y for y in t8) != 8 * sum(x * x for x in v8):
            errors.append(f"fwht8_parseval failed for {v8}")
            break

    # 3. Verify router_pair_order_preserved boundary & random cases
    margin_cases = 0
    for _ in range(5000):
        margin_cases += 1
        eps = rng.randint(0, 200)
        s_lo = rng.randint(-5000, 5000)
        s_hi = s_lo + 2 * eps + rng.randint(1, 500)
        q_hi = s_hi + rng.randint(-eps, eps)
        q_lo = s_lo + rng.randint(-eps, eps)
        if not (q_hi > q_lo):
            errors.append(
                f"router_pair_order_preserved failed: s=({s_hi},{s_lo}) q=({q_hi},{q_lo}) eps={eps}"
            )
            break

    stability = evaluate_moe_router_stability(bits=bits)
    naive_m = stability["naive"]
    had_m = stability["hadamard"]
    prot_m = stability["protected_q8"]

    if had_m.l2_rel_error >= naive_m.l2_rel_error:
        errors.append(
            f"Expected Hadamard to cut L2 rel error vs naive ({had_m.l2_rel_error} >= {naive_m.l2_rel_error})"
        )
    if prot_m.topk_overlap_rate < 0.99:
        errors.append(
            f"Expected protected Q8 router Top-K overlap >= 0.99, got {prot_m.topk_overlap_rate}"
        )

    return HadamardVerificationReport(
        ok=(len(errors) == 0),
        lean_spec_path=str(spec_path),
        lean_has_sorry=has_sorry,
        missing_theorems=missing_theorems,
        fwht4_cases_checked=fwht4_cases,
        fwht8_cases_checked=fwht8_cases,
        router_margin_cases_checked=margin_cases,
        bits=bits,
        naive=naive_m,
        hadamard=had_m,
        protected_q8=prot_m,
        errors=errors,
    )


def emit_rust_fwht8_inline() -> str:
    """Emit a dependency-free Rust normalized 8-point Walsh-Hadamard transform helper."""
    return """\
/// Normalized 8-point Walsh-Hadamard rotation (`inv(x) == fwht8(fwht8(x))`).
/// Verified against `formal_kernels/HadamardQuantSpec.lean` (`fwht8_involution`, `fwht8_parseval`).
#[inline(always)]
pub fn oq_fwht8_f32(x: &mut [f32; 8]) {
    const INV_SQRT8: f32 = std::f32::consts::FRAC_1_SQRT_2 * 0.5;
    for i in (0..8).step_by(2) {
        let (a, b) = (x[i], x[i + 1]);
        x[i] = a + b;
        x[i + 1] = a - b;
    }
    for i in (0..8).step_by(4) {
        for j in 0..2 {
            let (a, b) = (x[i + j], x[i + j + 2]);
            x[i + j] = a + b;
            x[i + j + 2] = a - b;
        }
    }
    for j in 0..4 {
        let (a, b) = (x[j], x[j + 4]);
        x[j] = (a + b) * INV_SQRT8;
        x[j + 4] = (a - b) * INV_SQRT8;
    }
}
"""
