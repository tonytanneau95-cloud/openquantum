"""RLVR (Reinforcement Learning with Verifiable Rewards) dataset exporter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def export_rlvr_dataset(
    runs_dir: Path,
    out_path: Path,
    *,
    verified_only: bool = False,
) -> dict[str, int]:
    """Convert `runs_dir/**/trace.jsonl` logs into a flat RLVR JSONL training dataset."""
    runs_root = Path(runs_dir)
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    trace_files = sorted(runs_root.rglob("trace.jsonl")) if runs_root.exists() else []
    records_written = 0
    verified_records = 0

    with target.open("w", encoding="utf-8") as out_handle:
        for trace_file in trace_files:
            run_id = trace_file.parent.name
            prev_best_cost: int | None = None

            for raw_line in trace_file.read_text(encoding="utf-8").splitlines():
                if not raw_line.strip():
                    continue
                rec: dict[str, Any] = json.loads(raw_line)
                ok = bool(rec.get("ok"))
                if verified_only and not ok:
                    continue

                cost = rec.get("cost")
                cost_int = int(cost) if isinstance(cost, int) else None
                cost_delta: int | None = None
                if ok and cost_int is not None and prev_best_cost is not None:
                    cost_delta = cost_int - prev_best_cost

                reward = 0.0
                if ok:
                    reward = 1.0
                    if rec.get("is_new_best") or (cost_delta is not None and cost_delta < 0):
                        reward = 1.5
                    if cost_int is not None and (prev_best_cost is None or cost_int < prev_best_cost):
                        prev_best_cost = cost_int

                rlvr_row = {
                    "run_id": run_id,
                    "challenge_module": rec.get("challenge_module", ""),
                    "iteration": int(rec.get("iteration") or 0),
                    "mode": rec.get("mode", ""),
                    "model": rec.get("model", ""),
                    "verified": ok,
                    "stage": rec.get("stage", ""),
                    "cost": cost_int,
                    "cost_delta": cost_delta,
                    "reward": reward,
                    "diagnostics": rec.get("diagnostics") or [],
                    "architect_plan": rec.get("architect_plan"),
                    "critic_report": rec.get("critic_report"),
                    "code": rec.get("candidate_code", ""),
                    "prompt_tokens": int(rec.get("prompt_tokens") or 0),
                    "completion_tokens": int(rec.get("completion_tokens") or 0),
                    "timestamp": rec.get("timestamp", ""),
                }
                out_handle.write(json.dumps(rlvr_row, ensure_ascii=False) + "\n")
                records_written += 1
                if ok:
                    verified_records += 1

    return {
        "runs_scanned": len(trace_files),
        "records_written": records_written,
        "verified_records": verified_records,
    }
