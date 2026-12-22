#!/usr/bin/env python3
"""Jalon 6 (OpenQuantum v2 Biomimetic Myelinization): Real Mixed-Precision GGUF Builder.

Builds a real, Magnitude-native, layer-asymmetric biomimetic GGUF from an existing
Qwen4-35B-A3B GGUF using `llama-quantize` + Unsloth's FP16 `imatrix_unsloth.gguf`:
  - Preserves 100% of sensitive tensors byte-for-byte untouched by explicitly pinning
    every non-targeted tensor to its exact original GGML type:
      * token_embd, output.weight, all attention / DeltaNet SSM / hyper-connections /
        indexer / shared experts (`shexp`) / routers (`ffn_gate_inp`)
      * Boundary MoE layers (`blk.0..4` and `blk.36..40` by default)
  - Compresses ONLY cold interior MoE experts (`blk.5..35`) and optionally the 10.73 GiB
    `per_layer_token_embd.weight` table (`Q2_0`, group-64, natively supported by
    Magnitude's `q2g64@rows16` Seismic path).

Profiles:
  - `myelin_v1b`: mid `gate/up` -> `iq2_xxs`, mid `down` -> `iq3_xxs`, PLE -> `q2_0`
                  (~18.7 GiB / ~20.1 GB, -37% vs 32.04 GB, ~70-77 VRAM slots on 8 GB)
  - `myelin_v1_safe`: mid `gate/up` -> `iq2_xs`, ALL `down` preserved, PLE -> `q2_0`
                  (~20.5 GiB / ~22.0 GB, -31% vs 32.04 GB, higher math/code margin)
  - `myelin_v1b_ple_keep`: same MoE compression as `myelin_v1b`, PLE left `iq4_nl`
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import profile_moe_entropy as pme  # noqa: E402

# Extend GGML type map with Q2_0 (GGML_TYPE_Q2_0 = 42, group 64, 18 bytes)
GGML_TYPES: dict[int, tuple[str, int, int, tuple[int, int] | None]] = dict(pme.GGML_TYPES)
GGML_TYPES[42] = ("Q2_0", 64, 18, (2, 16))
GGML_TYPES[41] = ("Q1_0", 128, 18, (2, 16))
GGML_TYPES[39] = ("MXFP4", 32, 17, (1, 16))

# Map GGUF type names from header -> llama-quantize CLI type string
LLAMA_TYPE_ALIAS: dict[str, str] = {
    "F32": "f32",
    "F16": "f16",
    "BF16": "bf16",
    "Q4_0": "q4_0",
    "Q4_1": "q4_1",
    "Q5_0": "q5_0",
    "Q5_1": "q5_1",
    "Q8_0": "q8_0",
    "Q2_K": "q2_k",
    "Q3_K": "q3_k",
    "Q4_K": "q4_k",
    "Q5_K": "q5_k",
    "Q6_K": "q6_k",
    "IQ2_XXS": "iq2_xxs",
    "IQ2_XS": "iq2_xs",
    "IQ2_S": "iq2_s",
    "IQ3_XXS": "iq3_xxs",
    "IQ3_S": "iq3_s",
    "IQ4_NL": "iq4_nl",
    "IQ4_XS": "iq4_xs",
    "IQ1_S": "iq1_s",
    "IQ1_M": "iq1_m",
    "Q2_0": "q2_0",
    "MXFP4": "mxfp4",
}

PROFILES: dict[str, dict[str, Any]] = {
    "myelin_v1b": {
        "description": "Biomimetic Myelin v1b: core + blk.0..4 + blk.36..40 untouched; blk.5..35 gate/up=iq2_xxs, down=iq3_xxs; PLE=q2_0",
        "cold_layer_start": 5,
        "cold_layer_end": 35,  # inclusive
        "mid_gate": "iq2_xxs",
        "mid_up": "iq2_xxs",
        "mid_down": "iq3_xxs",
        "ple": "q2_0",
    },
    "myelin_v1_safe": {
        "description": "Biomimetic Myelin v1 safe: core + blk.0..4 + blk.36..40 + all ffn_down untouched; blk.5..35 gate/up=iq2_xs; PLE=q2_0",
        "cold_layer_start": 5,
        "cold_layer_end": 35,
        "mid_gate": "iq2_xs",
        "mid_up": "iq2_xs",
        "mid_down": None,  # keep original
        "ple": "q2_0",
    },
    "myelin_v1b_ple_keep": {
        "description": "Biomimetic Myelin v1b (MoE only): core + blk.0..4 + blk.36..40 + PLE untouched; blk.5..35 gate/up=iq2_xxs, down=iq3_xxs",
        "cold_layer_start": 5,
        "cold_layer_end": 35,
        "mid_gate": "iq2_xxs",
        "mid_up": "iq2_xxs",
        "mid_down": "iq3_xxs",
        "ple": None,
    },
}

BLK_EXP_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")


def collect_shards(model_dir: Path) -> list[Path]:
    shards = sorted(model_dir.glob("*.gguf"))
    if not shards:
        raise FileNotFoundError(f"No .gguf shards found in {model_dir}")
    return shards


def collect_all_tensors(model_dir: Path) -> list[dict[str, Any]]:
    tensors: list[dict[str, Any]] = []
    for shard in collect_shards(model_dir):
        _, ts = pme.parse_gguf_tensors(shard)
        for t in ts:
            qinfo = GGML_TYPES.get(int(t["qtype"]))
            if qinfo is not None:
                tname, blk_el, blk_b, _ = qinfo
                numel = 1
                for d in t["dims"]:
                    numel *= int(d)
                t["qtype_name"] = tname
                t["nbytes"] = (numel // blk_el) * blk_b
            tensors.append(t)
    return tensors


def build_tensor_type_rules(
    tensors: list[dict[str, Any]],
    profile_name: str,
) -> tuple[list[str], dict[str, Any]]:
    """Build exact anchored `--tensor-type-file` rules pinning every untouched tensor."""
    spec = PROFILES[profile_name]
    lo = int(spec["cold_layer_start"])
    hi = int(spec["cold_layer_end"])

    rules: list[str] = []
    summary = {
        "profile": profile_name,
        "description": spec["description"],
        "total_tensors": len(tensors),
        "recompressed_tensors": 0,
        "preserved_tensors": 0,
        "recompressed_by_target": {},
        "original_bytes": 0,
        "projected_bytes": 0,
    }

    name_to_qinfo = {v[0].lower(): v for v in GGML_TYPES.values()}

    for t in tensors:
        name = t["name"]
        orig_name = t["qtype_name"]
        orig_cli = LLAMA_TYPE_ALIAS.get(orig_name)
        orig_bytes = int(t["nbytes"])
        summary["original_bytes"] += orig_bytes

        target_cli: str | None = None
        m = BLK_EXP_RE.match(name)
        if m:
            layer = int(m.group(1))
            kind = m.group(2)
            if lo <= layer <= hi:
                target_cli = spec.get(f"mid_{kind}")
        elif name == "per_layer_token_embd.weight":
            target_cli = spec.get("ple")

        # Never pin 1D tensors or f32/f16/bf16 scalars/norms unless needed; pin ALL 2D/3D quantized or bf16 tensors
        n_dims = len(t["dims"])
        escaped = "^" + re.escape(name) + "$"

        if target_cli is not None and target_cli != orig_cli:
            rules.append(f"{escaped}={target_cli}")
            summary["recompressed_tensors"] += 1
            summary["recompressed_by_target"][target_cli] = (
                summary["recompressed_by_target"].get(target_cli, 0) + 1
            )
            qinfo = name_to_qinfo[target_cli]
            numel = 1
            for d in t["dims"]:
                numel *= int(d)
            summary["projected_bytes"] += (numel // qinfo[1]) * qinfo[2]
        else:
            summary["preserved_tensors"] += 1
            summary["projected_bytes"] += orig_bytes
            # Explicitly pin every multi-dimensional tensor (except f32/f16 1D norms/conv) to its original type
            if orig_cli is not None and n_dims >= 2 and orig_cli not in ("f32",):
                rules.append(f"{escaped}={orig_cli}")

    summary["original_gib"] = round(summary["original_bytes"] / (1024**3), 3)
    summary["projected_gib"] = round(summary["projected_bytes"] / (1024**3), 3)
    summary["savings_pct"] = round(
        (1.0 - summary["projected_bytes"] / max(summary["original_bytes"], 1)) * 100.0, 2
    )
    return rules, summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Build real Biomimetic Myelin GGUF via llama-quantize")
    ap.add_argument(
        "--src-dir",
        type=Path,
        default=REPO_ROOT / "work_win64" / "models" / "qwen4-heretic-v3-iq4xs",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "work_win64" / "models" / "qwen4-heretic-v3-myelin-v1b",
    )
    ap.add_argument("--profile", choices=sorted(PROFILES.keys()), default="myelin_v1b")
    ap.add_argument(
        "--llama-quantize",
        type=Path,
        default=Path(r"C:\Users\tonyt\llama.cpp\llama-quantize.exe"),
    )
    ap.add_argument(
        "--imatrix",
        type=Path,
        default=REPO_ROOT / "work_win64" / "imatrix" / "imatrix_unsloth.gguf",
    )
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--max-buffer-mib", type=int, default=2048)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report-out", type=Path, default=None)
    args = ap.parse_args()

    shards = collect_shards(args.src_dir)
    first_shard = shards[0]
    tensors = collect_all_tensors(args.src_dir)
    rules, summary = build_tensor_type_rules(tensors, args.profile)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rules_path = args.out_dir / f"{args.profile}_tensor_types.txt"
    rules_path.write_text("\n".join(rules) + "\n", encoding="utf-8")

    # Output path (llama-quantize appends -00001-of-00002.gguf automatically when --keep-split is set)
    out_base = args.out_dir / f"Qwen4-35B-A3B-Uncensored-Heretic-v3-{args.profile}.gguf"

    cmd = [
        str(args.llama_quantize),
        "--allow-requantize",
        "--leave-output-tensor",
        "--keep-split",
        "--max-buffer-size",
        str(args.max_buffer_mib),
        "--tensor-type-file",
        str(rules_path),
    ]
    if args.imatrix and args.imatrix.exists():
        cmd += ["--imatrix", str(args.imatrix)]
    if args.dry_run:
        cmd.append("--dry-run")
        cmd += [str(first_shard), "IQ4_XS"]
    else:
        cmd += [str(first_shard), str(out_base), "IQ4_XS", str(args.threads)]

    print(json.dumps(summary, indent=2))
    print(f"[build_myelin_gguf] rules={len(rules)} written to {rules_path}")
    print("[build_myelin_gguf] cmd:", " ".join(cmd))

    t0 = time.time()
    log_path = args.out_dir / f"{args.profile}_quantize.log"
    lines_buf: list[str] = []
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            lf.write(line)
            lines_buf.append(line.rstrip("\r\n"))
            # Print compact progress every 25 tensors or on key lines
            s = line.strip()
            if (
                s.startswith("[") and ("-> " in s or "/ 912]" in s and (int(s.split("[")[1].split("/")[0].strip()) % 50 == 0))
            ) or any(k in s for k in ("load_imatrix", "model size", "quant size", "WARNING", "ERROR", "error", "quantize time")):
                print(s, flush=True)
        proc.wait()
    wall_s = round(time.time() - t0, 2)
    combined = "\n".join(lines_buf)
    # Audit unintended changes (any arrow `->` for tensors NOT in our recompressed set)
    recomp_names = set()
    spec = PROFILES[args.profile]
    for t in tensors:
        m = BLK_EXP_RE.match(t["name"])
        if m and spec["cold_layer_start"] <= int(m.group(1)) <= spec["cold_layer_end"]:
            if spec.get(f"mid_{m.group(2)}") is not None:
                recomp_names.add(t["name"])
        elif t["name"] == "per_layer_token_embd.weight" and spec.get("ple") is not None:
            recomp_names.add(t["name"])

    unintended = []
    recompressed_lines = []
    tail_lines = []
    for line in combined.splitlines():
        if "->" in line and line.strip().startswith("["):
            parts = line.split("]", 1)[1].strip().split()
            tname = parts[0] if parts else ""
            if tname not in recomp_names:
                unintended.append(line)
            else:
                recompressed_lines.append(line)
        if any(k in line for k in ("model size", "quant size", "WARNING", "error", "ERROR", "imatrix", "quantize time")):
            tail_lines.append(line)

    print("\n--- Key llama-quantize output ---")
    for l in tail_lines[-30:]:
        print(l)
    print(f"\n[audit] recompressed_matched={len(recompressed_lines)} unintended_changes={len(unintended)} rc={proc.returncode} wall_s={wall_s}")
    if unintended:
        print("[audit] UNINTENDED CHANGES (first 20):")
        for l in unintended[:20]:
            print(" ", l)

    if args.report_out:
        out_shards = sorted(args.out_dir.glob("*.gguf"))
        actual_bytes = sum(p.stat().st_size for p in out_shards)
        report = {
            **summary,
            "dry_run": args.dry_run,
            "returncode": proc.returncode,
            "wall_s": wall_s,
            "imatrix_used": str(args.imatrix) if args.imatrix and args.imatrix.exists() else None,
            "recompressed_matched": len(recompressed_lines),
            "unintended_changes_count": len(unintended),
            "unintended_sample": unintended[:20],
            "output_shards": [{"name": p.name, "bytes": p.stat().st_size} for p in out_shards],
            "actual_total_bytes": actual_bytes,
            "actual_total_gib": round(actual_bytes / (1024**3), 3),
        }
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[build_myelin_gguf] report saved -> {args.report_out}")

    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
