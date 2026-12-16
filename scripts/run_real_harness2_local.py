#!/usr/bin/env python3
"""Run official Google `vendor/harness2` locally (`harness2-demo` or OpenAI-compatible bridge)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from openquantum.real_harness2_adapter import (  # noqa: E402
    OpenAIChatTarget,
    run_local_harness2_workspace,
)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Validate official google-research/harness2 (vendor/harness2) locally or against Magnitude."
    )
    p.add_argument("--official-demo", action="store_true", help="Run upstream `harness2.cli.demo` directly.")
    p.add_argument("--dry-run", action="store_true", help="Run LocalWorkspaceAgentAdapter with deterministic mock proposer.")
    p.add_argument("--base-url", type=str, default=None, help="OpenAI-compatible endpoint (e.g. http://127.0.0.1:8080).")
    p.add_argument("--model", type=str, default="local", help="Model id for --base-url mode.")
    p.add_argument("--api-key", type=str, default="", help="Optional API key for --base-url mode.")
    p.add_argument("--k", type=int, default=1, help="Harness² recursion budget k.")
    p.add_argument("--mode", choices=("parallel", "sequential", "both"), default="parallel")
    p.add_argument("--out", type=Path, default=Path("/tmp/oq_real_harness2_workspace"))
    args = p.parse_args(argv)

    if args.official_demo:
        vendor_root = REPO_ROOT / "vendor" / "harness2"
        if vendor_root.is_dir() and str(vendor_root) not in sys.path:
            sys.path.insert(0, str(vendor_root))
        from harness2.cli.demo import main as demo_main

        return int(demo_main(["--output", str(args.out), "--k", str(args.k), "--mode", args.mode]))

    if not args.dry_run and not args.base_url:
        p.error("Specify one of --official-demo, --dry-run, or --base-url.")

    target = (
        OpenAIChatTarget(base_url=args.base_url, model=args.model, api_key=args.api_key)
        if args.base_url and not args.dry_run
        else None
    )
    res = run_local_harness2_workspace(
        output_dir=args.out,
        k=args.k,
        mode=args.mode,
        dry_run=bool(args.dry_run),
        target=target,
    )
    print(json.dumps(res, indent=2))
    return int(res.get("failed", 0) > 0)


if __name__ == "__main__":
    raise SystemExit(main())
