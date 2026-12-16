#!/usr/bin/env python3
"""Phase D pod runner & dry-run planner: Qwen4-35B-A3B Q8_0 @ 252k context on 12GB VRAM / 32GB RAM."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from openquantum.kv_cache_opt import plan_q8_252k_harness2  # noqa: E402

Q8_MODEL_DIR = Path("/root/work/models/qwen4-heretic-v3-q8_0")
Q8_MODEL_ID = "local:qwen4-35b-a3b-q8_0:heretic-v3"


def _free_disk_gb(path: Path) -> float:
    target = path if path.exists() else Path("/")
    usage = shutil.disk_usage(target)
    return usage.free / 1e9


def run_live_q8_252k(args: argparse.Namespace) -> int:
    """Launch patched Magnitude on a >= 180-200 GB disk pod with 12GB VRAM / 32GB RAM limits."""
    scripts_dir = REPO_ROOT / "scripts"
    sys.path.insert(0, str(scripts_dir))
    from bench_phase_b_magnitude import VramMonitor, free_tcp_port, http_json  # noqa: E402

    free_gb = _free_disk_gb(Q8_MODEL_DIR)
    if not Q8_MODEL_DIR.exists() and free_gb < args.min_free_gb:
        raise RuntimeError(
            f"Insufficient disk space ({free_gb:.1f} GB free < {args.min_free_gb} GB needed for 60 GB Q8_0 shards + build). "
            "Provision a RunPod pod with >= 180-200 GB container disk."
        )

    profiles = [
        ("desktop12_q8_8k", 8192),
        ("desktop12_q8_64k", 65536),
        ("desktop12_q8_252k", args.context_tokens),
    ]
    selected = set(args.profiles or [p[0] for p in profiles])
    plan = plan_q8_252k_harness2(context_tokens=args.context_tokens, hardware="desktop12")

    out_rows: list[dict[str, Any]] = []
    args.log_dir.mkdir(parents=True, exist_ok=True)
    for name, ctx_tokens in profiles:
        if name not in selected:
            continue
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            local_cfg = tmp_dir / "local_models.json"
            local_cfg.write_text(
                json.dumps(
                    {
                        "roots": [{"kind": "Folder", "path": str(Q8_MODEL_DIR), "enabled": True}],
                        "added": [],
                        "hidden": [],
                        "drafters": [{"modelId": Q8_MODEL_ID, "drafter": {"_tag": "None"}}],
                        "contexts": [],
                    }
                )
            )
            mem_cfg = tmp_dir / "mem_limits.json"
            mem_cfg.write_text(
                json.dumps(
                    {
                        "host": {"maxBytes": 24_000_000_000},
                        "vram": {"maxBytes": 10_800_000_000},
                    }
                )
            )
            port = free_tcp_port()
            log_path = args.log_dir / f"{name}.log"
            cmd = [
                str(args.binary),
                "serve",
                "--installation",
                str(args.installation),
                "--model-store",
                str(args.store),
                "--cache-root",
                str(args.cache),
                "--local-models-config",
                str(local_cfg),
                "--memory-limits-config",
                str(mem_cfg),
                "--context-tokens",
                str(ctx_tokens),
                "--plain",
                "--bind",
                f"127.0.0.1:{port}",
            ]
            log_f = log_path.open("w", encoding="utf-8")
            proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
            base_url = f"http://127.0.0.1:{port}"
            try:
                for _ in range(120):
                    try:
                        http_json(f"{base_url}/health", timeout=2.0)
                        break
                    except Exception:
                        if proc.poll() is not None:
                            raise RuntimeError(f"magnitude exited early:\n{log_path.read_text()[-2000:]}")
                        time.sleep(0.5)
                lm = http_json(f"{base_url}/api/v1/local-models", timeout=10.0)
                model_id = lm["models"][0]["modelId"]
                with VramMonitor() as vmon:
                    t0 = time.perf_counter()
                    inst = http_json(f"{base_url}/api/v1/instances", {"modelId": model_id}, timeout=900.0)
                    load_s = round(time.perf_counter() - t0, 2)
                    resp = http_json(
                        f"{base_url}/v1/chat/completions",
                        {
                            "model": model_id,
                            "messages": [{"role": "user", "content": "Reply with OK and sum 19+23."}],
                            "max_tokens": 96,
                            "temperature": 0.0,
                        },
                        timeout=300.0,
                    )
                peak_gb = round(vmon.peak_mib * 1024 * 1024 / 1e9, 3)
                timings = resp.get("timings", {})
                out_rows.append(
                    {
                        "name": name,
                        "context_tokens": ctx_tokens,
                        "load_s": load_s,
                        "peak_vram_mib": vmon.peak_mib,
                        "peak_vram_gb": peak_gb,
                        "desktop12_vram_ok": peak_gb <= 11.2,
                        "predicted_per_second": timings.get("predicted_per_second"),
                        "allocation": inst["lifecycle"].get("allocation"),
                    }
                )
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                log_f.close()

    args.out.write_text(
        json.dumps(
            {
                "model": "OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF (Q8_0, ~60 GB)",
                "lean_harness2_plan": plan.to_dict(),
                "results": out_rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Saved Phase D results -> {args.out}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase D Qwen4 Q8_0 @ 252k context runner & dry-run planner.")
    parser.add_argument("--dry-run-plan", action="store_true", help="Verify Lean 4 & Harness² 252k plan locally without GPU.")
    parser.add_argument("--context-tokens", type=int, default=258048, help="Target context window (default: 258048 = 252k).")
    parser.add_argument("--hardware", choices=("desktop12", "laptop8"), default="desktop12")
    parser.add_argument("--min-free-gb", type=float, default=140.0)
    parser.add_argument("--binary", type=Path, default=Path("/root/work/magnitude-custom-icn/bin/magnitude-inference"))
    parser.add_argument("--installation", type=Path, default=Path("/root/work/magnitude-custom-icn/installation.json"))
    parser.add_argument("--store", type=Path, default=Path("/root/work/mag_store"))
    parser.add_argument("--cache", type=Path, default=Path("/root/work/mag_cache"))
    parser.add_argument("--log-dir", type=Path, default=Path("/root/work/mag_logs_phase_d"))
    parser.add_argument("--profiles", nargs="*", default=None)
    parser.add_argument("--out", type=Path, default=Path("/root/work/results_phase_d_q8_252k.json"))
    args = parser.parse_args()

    if args.dry_run_plan or not args.binary.exists():
        report = plan_q8_252k_harness2(context_tokens=args.context_tokens, hardware=args.hardware)
        print(json.dumps(report.to_dict(), indent=2))
        return 0 if report.ok else 1

    return run_live_q8_252k(args)


if __name__ == "__main__":
    raise SystemExit(main())
