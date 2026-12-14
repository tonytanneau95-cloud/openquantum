"""Evolutionary archive and RLVR-ready JSONL trace logging."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ArchiveEntry:
    """Single verified candidate recorded in the evolutionary archive."""

    iteration: int
    cost: int | None
    duration_s: float
    file_path: str
    timestamp: str


class RunArchive:
    """Manages `runs/<run_id>/` artifacts: `trace.jsonl`, `archive.json`, `candidates/`, and `best.lean`."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = Path(run_dir)
        self.candidates_dir = self.run_dir / "candidates"
        self.trace_path = self.run_dir / "trace.jsonl"
        self.archive_path = self.run_dir / "archive.json"
        self.best_path = self.run_dir / "best.lean"

        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.candidates_dir.mkdir(parents=True, exist_ok=True)
        self._entries: list[ArchiveEntry] = self._load_entries()

    def _load_entries(self) -> list[ArchiveEntry]:
        if not self.archive_path.exists():
            return []
        raw = json.loads(self.archive_path.read_text(encoding="utf-8"))
        return [ArchiveEntry(**item) for item in raw]

    def _save_entries(self) -> None:
        ordered = sorted(
            self._entries,
            key=lambda e: (e.cost is None, e.cost if e.cost is not None else 0, e.iteration),
        )
        self._entries = ordered
        self.archive_path.write_text(
            json.dumps([asdict(e) for e in ordered], indent=2) + "\n",
            encoding="utf-8",
        )

    def record_trace(self, record: dict[str, Any]) -> None:
        """Append one JSON record to `trace.jsonl`."""
        payload = {"timestamp": datetime.now(timezone.utc).isoformat(), **record}
        with self.trace_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def best_entry(self) -> ArchiveEntry | None:
        """Return the lowest-cost verified entry, or None if none verified yet."""
        if not self._entries:
            return None
        return self._entries[0]

    def top_entries(self, limit: int = 3) -> list[ArchiveEntry]:
        """Return up to `limit` top-ranked verified entries in the population."""
        return list(self._entries[:limit])

    def code_for(self, entry: ArchiveEntry) -> str:
        """Load the Lean source code corresponding to an ArchiveEntry."""
        return (self.run_dir / entry.file_path).read_text(encoding="utf-8")

    def best_code(self) -> str | None:
        """Return the source code of `best.lean` if it exists."""
        if not self.best_path.exists():
            return None
        return self.best_path.read_text(encoding="utf-8")

    def record_verified(
        self,
        iteration: int,
        code: str,
        cost: int | None,
        duration_s: float,
    ) -> bool:
        """Store a verified candidate and update `best.lean` if strictly better.

        Returns True if this candidate became the new best solution.
        """
        prev_best = self.best_entry()
        cand_path = self.candidates_dir / f"iter_{iteration:03d}.lean"
        cand_path.write_text(code, encoding="utf-8")

        entry = ArchiveEntry(
            iteration=iteration,
            cost=cost,
            duration_s=round(duration_s, 3),
            file_path=str(cand_path.relative_to(self.run_dir)),
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
        self._entries.append(entry)
        self._save_entries()

        is_new_best = False
        if prev_best is None:
            is_new_best = True
        elif cost is not None and (prev_best.cost is None or cost < prev_best.cost):
            is_new_best = True

        if is_new_best:
            self.best_path.write_text(code, encoding="utf-8")

        return is_new_best

    @staticmethod
    def summarize(run_dir: Path) -> dict[str, Any]:
        """Compute summary metrics from a run directory's `trace.jsonl` and `archive.json`."""
        run_path = Path(run_dir)
        trace_path = run_path / "trace.jsonl"
        archive_path = run_path / "archive.json"

        traces: list[dict[str, Any]] = []
        if trace_path.exists():
            for line in trace_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    traces.append(json.loads(line))

        archive: list[dict[str, Any]] = []
        if archive_path.exists():
            archive = json.loads(archive_path.read_text(encoding="utf-8"))

        best = archive[0] if archive else None
        return {
            "run_dir": str(run_path),
            "iterations": len(traces),
            "verified_count": len(archive),
            "best_cost": best.get("cost") if best else None,
            "best_iteration": best.get("iteration") if best else None,
            "total_prompt_tokens": sum(int(t.get("prompt_tokens") or 0) for t in traces),
            "total_completion_tokens": sum(int(t.get("completion_tokens") or 0) for t in traces),
        }
