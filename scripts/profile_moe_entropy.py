#!/usr/bin/env python3
"""Phase 2a-audit: Real GGUF Shannon Entropy & Lossless Compressibility Profiler for MoE Experts.

Parses real GGUF shard headers (zero full-model RAM load), locates MoE expert tensors
(`blk.*.ffn_{gate,up,down}_exps.weight`), samples real byte blocks across early/mid/late
layers, and measures:
  - Raw order-0 Shannon entropy (bits/byte) & theoretical lossless savings
  - Stream-separated entropy (scales/headers vs quantized nibble/code payloads)
  - Real `zlib` (deflate), `lzma`, and simulated 32-stream byte-level rANS (order-0
    with 12-bit quantized CDF table overhead) compressed sizes
  - Clear Go/No-Go verdict against the >= 12% lossless GPU-rANS threshold.
"""

from __future__ import annotations

import argparse
import json
import lzma
import math
import struct
import zlib
from collections import Counter
from pathlib import Path
from typing import Any

# GGML quantization type specs: (name, block_elements, block_bytes, payload_slice_info)
# payload_slice_info describes (header_bytes, payload_bytes) inside each super-block.
GGML_TYPES: dict[int, tuple[str, int, int, tuple[int, int] | None]] = {
    0: ("F32", 1, 4, None),
    1: ("F16", 1, 2, None),
    2: ("Q4_0", 32, 18, (2, 16)),
    3: ("Q4_1", 32, 20, (4, 16)),
    6: ("Q5_0", 32, 22, (6, 16)),
    7: ("Q5_1", 32, 24, (8, 16)),
    8: ("Q8_0", 32, 34, (2, 32)),
    10: ("Q2_K", 256, 84, (20, 64)),
    11: ("Q3_K", 256, 110, (46, 64)),
    12: ("Q4_K", 256, 144, (16, 128)),
    13: ("Q5_K", 256, 176, (48, 128)),
    14: ("Q6_K", 256, 210, (18, 192)),
    16: ("IQ2_XXS", 256, 66, (2, 64)),
    17: ("IQ2_XS", 256, 74, (10, 64)),
    18: ("IQ3_XXS", 256, 98, (2, 96)),
    19: ("IQ1_S", 256, 50, (18, 32)),
    20: ("IQ4_NL", 32, 18, (2, 16)),
    21: ("IQ3_S", 256, 110, (14, 96)),
    22: ("IQ2_S", 256, 82, (18, 64)),
    23: ("IQ4_XS", 256, 136, (8, 128)),  # d(2B) + scales_h(2B) + scales_l(4B) + qs(128B)
    29: ("IQ1_M", 256, 56, (24, 32)),
    30: ("BF16", 1, 2, None),
}

GGUF_VAL_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def _skip_gguf_value(f: Any, vtype: int) -> None:
    if vtype in GGUF_VAL_SIZES:
        f.seek(GGUF_VAL_SIZES[vtype], 1)
    elif vtype == 8:  # STRING
        slen = struct.unpack("<Q", f.read(8))[0]
        f.seek(slen, 1)
    elif vtype == 9:  # ARRAY
        elem_type, count = struct.unpack("<IQ", f.read(12))
        if elem_type in GGUF_VAL_SIZES:
            f.seek(GGUF_VAL_SIZES[elem_type] * count, 1)
        else:
            for _ in range(count):
                _skip_gguf_value(f, elem_type)
    else:
        raise ValueError(f"Unknown GGUF value type {vtype}")


def parse_gguf_tensors(path: Path) -> tuple[int, list[dict[str, Any]]]:
    """Read GGUF tensor directory (name, dims, ggml_type, byte_offset, byte_size)."""
    with path.open("rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"{path} is not a GGUF file (magic={magic!r})")
        version, tensor_count, kv_count = struct.unpack("<IQQ", f.read(20))
        alignment = 32
        for _ in range(kv_count):
            klen = struct.unpack("<Q", f.read(8))[0]
            key = f.read(klen).decode("utf-8", errors="replace")
            vtype = struct.unpack("<I", f.read(4))[0]
            if key == "general.alignment" and vtype == 4:
                alignment = struct.unpack("<I", f.read(4))[0]
            else:
                _skip_gguf_value(f, vtype)

        tensors: list[dict[str, Any]] = []
        for _ in range(tensor_count):
            nlen = struct.unpack("<Q", f.read(8))[0]
            name = f.read(nlen).decode("utf-8", errors="replace")
            n_dims = struct.unpack("<I", f.read(4))[0]
            dims = list(struct.unpack(f"<{n_dims}Q", f.read(8 * n_dims)))
            qtype, offset = struct.unpack("<IQ", f.read(12))
            numel = 1
            for d in dims:
                numel *= d
            tinfo = GGML_TYPES.get(qtype)
            if tinfo is not None:
                tname, blk_el, blk_b, _ = tinfo
                nbytes = (numel // blk_el) * blk_b
            else:
                tname, nbytes = f"TYPE_{qtype}", 0
            tensors.append(
                {
                    "file": str(path),
                    "name": name,
                    "dims": dims,
                    "qtype": qtype,
                    "qtype_name": tname,
                    "offset": offset,
                    "nbytes": nbytes,
                }
            )
        pos = f.tell()
        data_start = ((pos + alignment - 1) // alignment) * alignment
        for t in tensors:
            t["abs_offset"] = data_start + t["offset"]
        return version, tensors


def shannon_entropy_bytes(data: bytes) -> float:
    """Order-0 Shannon entropy in bits/byte (max 8.0)."""
    if not data:
        return 0.0
    n = len(data)
    counts = Counter(data)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def shannon_entropy_nibbles(data: bytes) -> float:
    """Order-0 Shannon entropy of 4-bit nibbles (bits per 4-bit symbol, max 4.0)."""
    if not data:
        return 0.0
    counts = [0] * 16
    for b in data:
        counts[b & 0x0F] += 1
        counts[(b >> 4) & 0x0F] += 1
    total = 2 * len(data)
    return -sum((c / total) * math.log2(c / total) for c in counts if c > 0)


def simulated_rans_ratio(data: bytes, *, streams: int = 32, table_bytes: int = 512) -> float:
    """Estimate realistic GPU 32-stream byte-rANS compressed ratio (incl. CDF table & state flush).

    Uses 12-bit quantized symbol frequencies (prob_bits=12, scale=4096) — the exact precision
    used in fast shared-memory GPU rANS decoders — plus 4 bytes/stream state flush overhead.
    """
    if not data:
        return 1.0
    n = len(data)
    counts = Counter(data)
    scale = 4096
    # Quantize probabilities with minimum 1 for every present symbol
    present = list(counts.keys())
    freqs: dict[int, int] = {}
    rem = scale - len(present)
    for sym in present:
        freqs[sym] = 1 + int((counts[sym] / n) * rem)
    diff = scale - sum(freqs.values())
    if diff != 0:
        top = max(present, key=lambda s: counts[s])
        freqs[top] = max(1, freqs[top] + diff)
    bits = sum(counts[s] * math.log2(scale / freqs[s]) for s in present)
    comp_bytes = math.ceil(bits / 8.0) + table_bytes + (4 * streams)
    return comp_bytes / n


def split_superblock_streams(data: bytes, qtype: int) -> dict[str, bytes]:
    """Split GGML super-blocks into (headers/scales) vs (quantized codes) streams."""
    tinfo = GGML_TYPES.get(qtype)
    if tinfo is None or tinfo[3] is None:
        return {"raw": data}
    _, _, blk_b, (hdr_b, pay_b) = tinfo
    if hdr_b + pay_b != blk_b or len(data) < blk_b:
        return {"raw": data}
    n_blk = len(data) // blk_b
    hdrs = bytearray(n_blk * hdr_b)
    pays = bytearray(n_blk * pay_b)
    mv = memoryview(data)
    for i in range(n_blk):
        base = i * blk_b
        hdrs[i * hdr_b : (i + 1) * hdr_b] = mv[base : base + hdr_b]
        pays[i * pay_b : (i + 1) * pay_b] = mv[base + hdr_b : base + blk_b]
    return {"headers_scales": bytes(hdrs), "quant_payload": bytes(pays)}


def analyze_model_dir(
    model_dir: Path,
    *,
    sample_mb_per_tensor: float = 2.0,
    max_tensors: int = 12,
    go_threshold_pct: float = 12.0,
) -> dict[str, Any]:
    gguf_files = sorted(model_dir.glob("*.gguf"))
    if not gguf_files:
        raise FileNotFoundError(f"No .gguf files in {model_dir}")

    all_tensors: list[dict[str, Any]] = []
    for gf in gguf_files:
        _, ts = parse_gguf_tensors(gf)
        all_tensors.extend(ts)

    exps = [t for t in all_tensors if "_exps." in t["name"] or "exp" in t["name"] and len(t["dims"]) == 3]
    total_model_bytes = sum(t["nbytes"] for t in all_tensors)
    total_exp_bytes = sum(t["nbytes"] for t in exps)
    qtype_breakdown: dict[str, int] = {}
    for t in exps:
        qtype_breakdown[t["qtype_name"]] = qtype_breakdown.get(t["qtype_name"], 0) + t["nbytes"]

    # Stratify evenly across early / middle / late MoE expert tensors
    if len(exps) > max_tensors:
        step = len(exps) / max_tensors
        chosen = [exps[int(i * step)] for i in range(max_tensors)]
    else:
        chosen = exps

    sample_cap = int(sample_mb_per_tensor * 1024 * 1024)
    samples_report: list[dict[str, Any]] = []
    agg_raw_bytes = 0
    agg_rans_raw_bytes = 0.0
    agg_rans_split_bytes = 0.0
    agg_zlib_bytes = 0
    agg_lzma_bytes = 0
    agg_nib_ent_weighted = 0.0
    agg_pay_bytes = 0

    for t in chosen:
        tinfo = GGML_TYPES.get(t["qtype"])
        blk_b = tinfo[2] if tinfo else 1
        read_len = min(t["nbytes"], sample_cap)
        read_len = (read_len // blk_b) * blk_b
        if read_len == 0:
            continue
        with Path(t["file"]).open("rb") as f:
            f.seek(t["abs_offset"])
            buf = f.read(read_len)

        h_raw = shannon_entropy_bytes(buf)
        r_rans_raw = simulated_rans_ratio(buf)
        z_len = len(zlib.compress(buf, level=6))
        l_len = len(lzma.compress(buf, preset=3))

        streams = split_superblock_streams(buf, t["qtype"])
        stream_stats: dict[str, Any] = {}
        split_comp_bytes = 0.0
        for sname, sbytes in streams.items():
            sh = shannon_entropy_bytes(sbytes)
            sr = simulated_rans_ratio(sbytes)
            split_comp_bytes += sr * len(sbytes)
            st_entry: dict[str, Any] = {
                "bytes": len(sbytes),
                "entropy_bits_per_byte": round(sh, 4),
                "theoretical_savings_pct": round(100.0 * (1.0 - sh / 8.0), 2),
                "rans32_savings_pct": round(100.0 * (1.0 - sr), 2),
            }
            if sname == "quant_payload":
                nh = shannon_entropy_nibbles(sbytes)
                st_entry["nibble_entropy_bits_per_4b"] = round(nh, 4)
                st_entry["nibble_theoretical_savings_pct"] = round(100.0 * (1.0 - nh / 4.0), 2)
                agg_nib_ent_weighted += nh * len(sbytes)
                agg_pay_bytes += len(sbytes)
            stream_stats[sname] = st_entry

        split_ratio = split_comp_bytes / len(buf)
        agg_raw_bytes += len(buf)
        agg_rans_raw_bytes += r_rans_raw * len(buf)
        agg_rans_split_bytes += split_comp_bytes
        agg_zlib_bytes += z_len
        agg_lzma_bytes += l_len

        samples_report.append(
            {
                "name": t["name"],
                "qtype": t["qtype_name"],
                "dims": t["dims"],
                "tensor_mb": round(t["nbytes"] / (1024 * 1024), 2),
                "sampled_bytes": len(buf),
                "raw_entropy_bits_per_byte": round(h_raw, 4),
                "raw_theoretical_savings_pct": round(100.0 * (1.0 - h_raw / 8.0), 2),
                "rans32_raw_savings_pct": round(100.0 * (1.0 - r_rans_raw), 2),
                "rans32_split_stream_savings_pct": round(100.0 * (1.0 - split_ratio), 2),
                "zlib_savings_pct": round(100.0 * (1.0 - z_len / len(buf)), 2),
                "lzma_savings_pct": round(100.0 * (1.0 - l_len / len(buf)), 2),
                "streams": stream_stats,
            }
        )

    mean_rans_raw_sav = 100.0 * (1.0 - agg_rans_raw_bytes / agg_raw_bytes) if agg_raw_bytes else 0.0
    mean_rans_split_sav = 100.0 * (1.0 - agg_rans_split_bytes / agg_raw_bytes) if agg_raw_bytes else 0.0
    mean_zlib_sav = 100.0 * (1.0 - agg_zlib_bytes / agg_raw_bytes) if agg_raw_bytes else 0.0
    mean_lzma_sav = 100.0 * (1.0 - agg_lzma_bytes / agg_raw_bytes) if agg_raw_bytes else 0.0
    mean_nib_ent = (agg_nib_ent_weighted / agg_pay_bytes) if agg_pay_bytes else 4.0
    best_lossless_pct = max(mean_rans_raw_sav, mean_rans_split_sav)
    verdict = "GO_GPU_RANS" if best_lossless_pct >= go_threshold_pct else "NO_GO_RAW_IQ4XS_SKIP_TO_MYELIN_2B_AND_VQ"

    return {
        "audit_type": "phase2a_moe_entropy_audit",
        "model_dir": str(model_dir),
        "gguf_shards": [g.name for g in gguf_files],
        "total_tensors": len(all_tensors),
        "moe_expert_tensors": len(exps),
        "total_model_gb": round(total_model_bytes / (1024**3), 3),
        "total_moe_experts_gb": round(total_exp_bytes / (1024**3), 3),
        "moe_share_of_model_pct": round(100.0 * total_exp_bytes / max(1, total_model_bytes), 2),
        "moe_qtype_gb": {k: round(v / (1024**3), 3) for k, v in sorted(qtype_breakdown.items())},
        "sampled_tensors": len(samples_report),
        "sampled_total_mb": round(agg_raw_bytes / (1024 * 1024), 2),
        "summary": {
            "rans32_raw_savings_pct": round(mean_rans_raw_sav, 2),
            "rans32_split_stream_savings_pct": round(mean_rans_split_sav, 2),
            "zlib_savings_pct": round(mean_zlib_sav, 2),
            "lzma_savings_pct": round(mean_lzma_sav, 2),
            "payload_nibble_entropy_bits_per_4b": round(mean_nib_ent, 4),
            "payload_nibble_theoretical_savings_pct": round(100.0 * (1.0 - mean_nib_ent / 4.0), 2),
            "projected_moe_gb_after_rans_split": round(
                (total_exp_bytes * (1.0 - mean_rans_split_sav / 100.0)) / (1024**3), 3
            ),
            "go_threshold_pct": go_threshold_pct,
            "verdict": verdict,
        },
        "samples": samples_report,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Profile real GGUF MoE expert entropy & rANS compressibility.")
    p.add_argument("--model-dir", type=Path, required=True, help="Directory containing .gguf shards.")
    p.add_argument("--sample-mb", type=float, default=2.0, help="MB sampled per expert tensor.")
    p.add_argument("--max-tensors", type=int, default=12, help="Stratified expert tensors to sample.")
    p.add_argument("--go-threshold-pct", type=float, default=12.0, help="Go/No-Go lossless savings %.")
    p.add_argument("--out", type=Path, default=None, help="Optional JSON output path.")
    args = p.parse_args(argv)

    rep = analyze_model_dir(
        args.model_dir,
        sample_mb_per_tensor=args.sample_mb,
        max_tensors=args.max_tensors,
        go_threshold_pct=args.go_threshold_pct,
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in rep.items() if k != "samples"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
