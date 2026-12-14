"""Persistent Lemma Wiki extracting and ranking verified Lean 4 declarations."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from openquantum.lean_verifier import strip_lean_comments_and_strings


@dataclass(frozen=True)
class LemmaEntry:
    """Verified Lean declaration stored for reuse in future prompts."""

    name: str
    kind: str
    signature: str
    source_iter: int
    cost: int | None = None


@dataclass(frozen=True)
class StrategyNote:
    """Short architectural/optimization note associated with a verified iteration."""

    iteration: int
    summary: str
    cost: int | None = None


_DECL_RE = re.compile(
    r"(?m)^\s*(?:private\s+|protected\s+|noncomputable\s+|@\[[^\]]+\]\s+)*"
    r"(theorem|lemma|def|abbrev)\s+([A-Za-z0-9_.']+)(.*)$"
)


def extract_lean_declarations(code: str) -> list[tuple[str, str, str]]:
    """Extract `(kind, name, compact_header)` tuples for verified Lean declarations."""
    stripped = strip_lean_comments_and_strings(code)
    results: list[tuple[str, str, str]] = []
    seen: set[str] = set()

    for match in _DECL_RE.finditer(stripped):
        kind = match.group(1)
        name = match.group(2)
        rest = match.group(3).split(":=", 1)[0].strip()
        header = re.sub(r"\s+", " ", f"{kind} {name} {rest}").strip()
        if len(header) > 160:
            header = header[:157] + "..."
        if name not in seen:
            seen.add(name)
            results.append((kind, name, header))
    return results


class LemmaWiki:
    """Persists verified helper lemmas and strategy notes across iterations or runs."""

    def __init__(self, wiki_path: Path) -> None:
        self.wiki_path = Path(wiki_path)
        self.lemmas: dict[str, LemmaEntry] = {}
        self.notes: list[StrategyNote] = []
        self._load()

    def _load(self) -> None:
        if not self.wiki_path.exists():
            return
        raw = json.loads(self.wiki_path.read_text(encoding="utf-8"))
        for item in raw.get("lemmas", []):
            entry = LemmaEntry(**item)
            self.lemmas[entry.name] = entry
        for item in raw.get("notes", []):
            self.notes.append(StrategyNote(**item))

    def _save(self) -> None:
        self.wiki_path.parent.mkdir(parents=True, exist_ok=True)
        ordered_lemmas = sorted(
            self.lemmas.values(),
            key=lambda e: (e.cost is None, e.cost if e.cost is not None else 0, e.name),
        )
        payload = {
            "lemmas": [asdict(e) for e in ordered_lemmas],
            "notes": [asdict(n) for n in self.notes],
        }
        self.wiki_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def ingest_verified(
        self,
        iteration: int,
        code: str,
        cost: int | None,
        note: str | None = None,
    ) -> int:
        """Extract declarations from verified code and update the wiki.

        Returns the number of lemmas added or improved (strictly lower cost).
        """
        updated = 0
        for kind, name, sig in extract_lean_declarations(code):
            existing = self.lemmas.get(name)
            should_replace = False
            if existing is None:
                should_replace = True
            elif cost is not None and (existing.cost is None or cost < existing.cost):
                should_replace = True

            if should_replace:
                self.lemmas[name] = LemmaEntry(
                    name=name,
                    kind=kind,
                    signature=sig,
                    source_iter=iteration,
                    cost=cost,
                )
                updated += 1

        if note:
            clean_note = re.sub(r"\s+", " ", note).strip()
            if len(clean_note) > 220:
                clean_note = clean_note[:217] + "..."
            self.notes.append(StrategyNote(iteration=iteration, summary=clean_note, cost=cost))

        self._save()
        return updated

    def render_for_prompt(self, max_lemmas: int = 12, max_notes: int = 6) -> list[str]:
        """Format top verified declarations and recent notes for LLM prompt injection."""
        lines: list[str] = []
        ordered = sorted(
            self.lemmas.values(),
            key=lambda e: (e.cost is None, e.cost if e.cost is not None else 0, e.source_iter),
        )
        for entry in ordered[:max_lemmas]:
            cost_lbl = f" (cost={entry.cost})" if entry.cost is not None else ""
            lines.append(f"`{entry.signature}`{cost_lbl}")

        for note in self.notes[-max_notes:]:
            cost_lbl = f" [cost={note.cost}]" if note.cost is not None else ""
            lines.append(f"Strategy iter {note.iteration}{cost_lbl}: {note.summary}")
        return lines
