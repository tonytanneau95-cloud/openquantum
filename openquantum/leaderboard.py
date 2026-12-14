"""Leaderboard aggregation and Markdown rendering for verified quantum proofs."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class LeaderboardRow:
    """Single entry on the formal-quantum-computation verified leaderboard."""

    challenge: str
    model: str
    cost: int | None
    verified_iters: int
    total_iters: int
    date: str
    source: str


def load_results(path: Path) -> list[LeaderboardRow]:
    """Load leaderboard rows from a JSON file."""
    target = Path(path)
    if not target.exists():
        return []
    raw = json.loads(target.read_text(encoding="utf-8"))
    return [LeaderboardRow(**item) for item in raw]


def render_markdown(rows: list[LeaderboardRow]) -> str:
    """Render a sorted Markdown leaderboard table."""
    ordered = sorted(
        rows,
        key=lambda r: (r.challenge, r.cost is None, r.cost if r.cost is not None else 0, r.model),
    )
    lines = [
        "# OpenQuantum Verified Leaderboard",
        "",
        "All entries below represent Lean 4 verified solutions (zero `sorry`, zero custom axioms).",
        "",
        "| Challenge | Model / System | Verified Cost | Verified / Total Iters | Date | Source |",
        "|---|---|---:|---:|---|---|",
    ]
    for r in ordered:
        cost_str = f"`{r.cost:,}`" if r.cost is not None else "Open (no record yet)"
        ratio_str = f"{r.verified_iters}/{r.total_iters}" if r.total_iters > 0 else "—"
        lines.append(
            f"| {r.challenge} | {r.model} | {cost_str} | {ratio_str} | {r.date} | {r.source} |"
        )

    lines.extend(
        [
            "",
            "## Submitting a Verified Record",
            "1. Run `openquantum run --challenge <challenge.json> --use-comparator ...`.",
            "2. Submit a PR adding your verified `.lean` solution and updated `leaderboard/results.json`.",
            "3. GitHub Actions validates the challenge schema, static rules, and tests.",
            "",
        ]
    )
    return "\n".join(lines)


def _scan_runs(runs_dir: Path) -> list[LeaderboardRow]:
    rows: list[LeaderboardRow] = []
    if not runs_dir.exists():
        return rows

    for trace_file in sorted(runs_dir.rglob("trace.jsonl")):
        run_dir = trace_file.parent
        archive_file = run_dir / "archive.json"
        traces = [
            json.loads(line)
            for line in trace_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not traces:
            continue

        archive: list[dict[str, Any]] = []
        if archive_file.exists():
            archive = json.loads(archive_file.read_text(encoding="utf-8"))
        if not archive:
            continue

        best = archive[0]
        challenge_name = str(traces[0].get("challenge_module") or run_dir.name)
        model_name = str(traces[-1].get("model") or "unknown")
        ts = str(best.get("timestamp") or datetime.now(timezone.utc).isoformat())[:10]
        rows.append(
            LeaderboardRow(
                challenge=challenge_name,
                model=model_name,
                cost=int(best["cost"]) if isinstance(best.get("cost"), int) else None,
                verified_iters=len(archive),
                total_iters=len(traces),
                date=ts,
                source=f"run:{run_dir.name}",
            )
        )
    return rows


def update_leaderboard_from_runs(
    runs_dir: Path,
    results_json: Path,
    markdown_out: Path,
) -> list[LeaderboardRow]:
    """Merge existing results with verified runs under `runs_dir` and write JSON + Markdown."""
    existing = load_results(results_json)
    discovered = _scan_runs(Path(runs_dir))

    merged_by_key: dict[tuple[str, str, str], LeaderboardRow] = {
        (r.challenge, r.model, r.source): r for r in existing
    }
    for row in discovered:
        merged_by_key[(row.challenge, row.model, row.source)] = row

    merged = sorted(
        merged_by_key.values(),
        key=lambda r: (r.challenge, r.cost is None, r.cost if r.cost is not None else 0, r.model),
    )

    res_path = Path(results_json)
    res_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.write_text(
        json.dumps([asdict(r) for r in merged], indent=2) + "\n",
        encoding="utf-8",
    )

    md_path = Path(markdown_out)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render_markdown(merged), encoding="utf-8")
    return merged
