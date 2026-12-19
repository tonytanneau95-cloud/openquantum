#!/usr/bin/env python3
"""Run LIVE official Google `vendor/harness2` A/B against local Magnitude binaries on Windows/Linux.

Reuses the battle-tested `_start_server_and_load` / `_stop_server` lifecycle from
`scripts/run_ab_agentic_quality.py`, then drives official `google-research/harness2`
(`mode=both`: parallel + sequential with real ExperienceLibrary accumulation) against each
Magnitude binary sequentially (strict single-GPU discipline).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from openquantum.real_harness2_adapter import (  # noqa: E402
    OpenAIChatTarget,
    run_local_harness2_workspace,
)
from run_ab_agentic_quality import (  # noqa: E402
    _start_server_and_load,
    _stop_server,
    _sync_installation,
)


def run_arm(
    *,
    label: str,
    bin_path: Path,
    inst_path: Path,
    model_dir: Path,
    store_dir: Path,
    cache_dir: Path,
    work_dir: Path,
    vram_max_bytes: int,
    host_max_bytes: int,
    context_tokens: int,
    k: int,
    mode: str,
    max_tokens: int,
) -> dict[str, Any]:
    slug = "".join(c if c.isalnum() else "_" for c in label.lower()).strip("_")
    arm_out = work_dir / slug
    arm_out.mkdir(parents=True, exist_ok=True)
    log_path = work_dir / f"{slug}_server.log"

    native_build = _sync_installation(bin_path, inst_path)
    print(f"\n=== [LIVE Harness2] Starting {label} ({native_build}) ===", flush=True)
    proc = None
    log_fh = None
    vmon = None
    try:
        proc, log_fh, base_url, model_id, _chat_props, load_s, vmon = _start_server_and_load(
            mag_bin=bin_path,
            mag_inst=inst_path,
            model_dir=model_dir,
            mag_store=store_dir,
            mag_cache=cache_dir,
            log_path=log_path,
            context_tokens=context_tokens,
            vram_max_bytes=vram_max_bytes,
            host_max_bytes=host_max_bytes,
        )
        print(f"  Loaded model_id={model_id} in {load_s:.1f}s at {base_url}", flush=True)
        extra: list[tuple[str, Any]] = []
        if "reasoning_effort" in _chat_props:
            extra.append(("reasoning_effort", "none"))
        elif "reasoning" in _chat_props:
            extra.append(("reasoning", {"effort": "none"}))
        t_run = time.time()
        target = OpenAIChatTarget(
            base_url=base_url,
            model=model_id,
            temperature=0.0,
            max_tokens=max_tokens,
            timeout_s=600.0,
            extra_body=tuple(extra),
        )
        res = run_local_harness2_workspace(
            output_dir=arm_out,
            k=k,
            mode=mode,
            dry_run=False,
            target=target,
        )
        run_s = round(time.time() - t_run, 2)
        peak_mib = int(vmon.peak_mib)
        print(
            f"  DONE {label}: done={res.get('done')}/{res.get('n_tasks')} "
            f"failed={res.get('failed')} execs={res.get('execution_count')} "
            f"editor_calls={res.get('editor_calls')} run_s={run_s}s peak_vram={peak_mib} MiB",
            flush=True,
        )
        return {
            "label": label,
            "native_build": native_build,
            "model_id": model_id,
            "load_s": round(float(load_s), 2),
            "run_s": run_s,
            "peak_vram_mib": peak_mib,
            "k": k,
            "mode": mode,
            "harness2_result": res,
        }
    finally:
        if proc is not None and log_fh is not None and vmon is not None:
            _stop_server(proc, log_fh, vmon)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run LIVE Google vendor/harness2 A/B against local Magnitude binaries.")
    p.add_argument("--arm", action="append", required=True, help="Arm spec: label|bin|inst")
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--store", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--vram-max-bytes", type=int, default=6_600_000_000)
    p.add_argument("--host-max-bytes", type=int, default=6_500_000_000)
    p.add_argument("--context-tokens", type=int, default=16384)
    p.add_argument("--k", type=int, default=1)
    p.add_argument("--mode", choices=("parallel", "sequential", "both"), default="both")
    p.add_argument("--max-tokens", type=int, default=1024)
    args = p.parse_args(argv)

    args.work_dir.mkdir(parents=True, exist_ok=True)
    arms_out: list[dict[str, Any]] = []
    for spec in args.arm:
        parts = spec.split("|")
        if len(parts) != 3:
            raise ValueError(f"Expected label|bin|inst, got: {spec}")
        label, bin_s, inst_s = parts
        arms_out.append(
            run_arm(
                label=label,
                bin_path=Path(bin_s),
                inst_path=Path(inst_s),
                model_dir=args.model_dir,
                store_dir=args.store,
                cache_dir=args.cache,
                work_dir=args.work_dir,
                vram_max_bytes=args.vram_max_bytes,
                host_max_bytes=args.host_max_bytes,
                context_tokens=args.context_tokens,
                k=args.k,
                mode=args.mode,
                max_tokens=args.max_tokens,
            )
        )

    report = {
        "benchmark_type": "live_google_harness2_windows_ab",
        "model_dir": str(args.model_dir),
        "vram_max_bytes": args.vram_max_bytes,
        "host_max_bytes": args.host_max_bytes,
        "context_tokens": args.context_tokens,
        "k": args.k,
        "mode": args.mode,
        "arms": arms_out,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nLIVE_HARNESS2_AB_DONE -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
