#!/usr/bin/env python3
"""Side-by-side Windows vs Linux real 8 GB VRAM + Needle-in-a-Haystack comparator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BENCH_DIR = REPO_ROOT / "benchmarks"


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return dict(json.loads(path.read_text(encoding="utf-8")))


def _index_by_name(payload: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    if not payload:
        return {}
    return {str(row.get("name")): row for row in (payload.get("results") or [])}


def _fmt_num(value: Any, fmt: str = ".2f", suffix: str = "") -> str:
    if value is None:
        return "—"
    return f"{float(value):{fmt}}{suffix}"


def _fmt_delta(win_val: Any, lin_val: Any) -> str:
    if win_val is None or lin_val is None or float(lin_val) == 0.0:
        return "pending"
    pct = (float(win_val) - float(lin_val)) / float(lin_val) * 100.0
    sign = "+" if pct >= 0.0 else ""
    return f"{sign}{pct:.1f}%"


def build_comparison_markdown(bench_dir: Path) -> str:
    """Build a crisp Markdown comparison table from Linux and optional Windows 8 GB JSONs."""
    lin_speed = _load_json(bench_dir / "vastai_rtx4060ti_8gb_real_magnitude.json")
    lin_needle = _load_json(bench_dir / "vastai_rtx4060ti_8gb_needle_kv.json")
    win_speed = _load_json(bench_dir / "windows_rtx_8gb_real_magnitude.json")
    win_needle = _load_json(bench_dir / "windows_rtx_8gb_needle_kv.json")

    lin_s = _index_by_name(lin_speed)
    win_s = _index_by_name(win_speed)
    lin_n = _index_by_name(lin_needle)
    win_n = _index_by_name(win_needle)

    lines = [
        "# OpenQuantum Real 8 GB VRAM Benchmark: Linux vs Windows",
        "",
        f"- **Linux baseline GPU:** {(lin_speed or {}).get('gpu', 'missing')}",
        f"- **Windows GPU:** {(win_speed or {}).get('gpu', 'pending (run windows_openquantum_magnitude.ps1)')}",
        "",
        "## 1. Speed Profiles (Qwen4-35B UD-IQ4_XS, 8192 ctx)",
        "",
        "| Profile | Linux tok/s (VRAM) | Windows tok/s (VRAM) | Delta |",
        "|---|---:|---:|---:|",
    ]
    for prof in ("laptop8_plain_cold_ssd", "laptop8_plain_warm_ram", "real8gb_native_uncapped_warm"):
        lr = lin_s.get(prof, {})
        wr = win_s.get(prof, {})
        l_tok = lr.get("overall_decode_tok_s")
        w_tok = wr.get("overall_decode_tok_s")
        l_cell = (
            f"{_fmt_num(l_tok)} ({_fmt_num(lr.get('peak_vram_gb'), '.3f', ' GB')})"
            if lr
            else "—"
        )
        w_cell = (
            f"{_fmt_num(w_tok)} ({_fmt_num(wr.get('peak_vram_gb'), '.3f', ' GB')})"
            if wr
            else "pending"
        )
        lines.append(f"| `{prof}` | {l_cell} | {w_cell} | {_fmt_delta(w_tok, l_tok)} |")

    lines.extend(
        [
            "",
            "## 2. Filled-Context Needle-in-a-Haystack (4k -> 128k)",
            "",
            "| Tier | Context | Linux decode (recall) | Windows decode (recall) | Delta |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    needle_tiers = (
        ("needle_4k_in_8k", 8192),
        ("needle_12k_in_16k", 16384),
        ("needle_24k_in_32k", 32768),
        ("needle_48k_in_64k", 65536),
        ("needle_96k_in_128k", 131072),
    )
    for tier, ctx in needle_tiers:
        lr = lin_n.get(tier, {})
        wr = win_n.get(tier, {})
        l_dec = lr.get("predicted_per_second")
        w_dec = wr.get("predicted_per_second")
        l_cell = (
            f"{_fmt_num(l_dec)} ({'PASS' if lr.get('needle_found') else 'FAIL'})"
            if lr
            else "—"
        )
        w_cell = (
            f"{_fmt_num(w_dec)} ({'PASS' if wr.get('needle_found') else 'FAIL'})"
            if wr
            else "pending"
        )
        lines.append(f"| `{tier}` | {ctx} | {l_cell} | {w_cell} | {_fmt_delta(w_dec, l_dec)} |")

    if not win_speed or not win_needle:
        lines.extend(
            [
                "",
                "Run on your Windows NVIDIA 8 GB PC to populate the Windows column:",
                "```powershell",
                r"powershell -ExecutionPolicy Bypass -File .\scripts\windows_openquantum_magnitude.ps1 -Mode quick -PatchedZip .\openquantum-magnitude-win64-patched.zip",
                "```",
            ]
        )

    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description="Compare Linux vs Windows real 8 GB Magnitude benchmarks.")
    p.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_BENCH_DIR)
    p.add_argument("--out", type=Path, default=None, help="Optional Markdown file output path.")
    args = p.parse_args()

    md = build_comparison_markdown(args.benchmarks_dir)
    if args.out is not None:
        args.out.write_text(md, encoding="utf-8")
    print(md, end="")


if __name__ == "__main__":
    main()
