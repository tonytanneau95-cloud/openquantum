"""Static checks and Lean 4 (`lake build` / `lake comparator`) verifier."""

from __future__ import annotations

import re
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from openquantum.config import ChallengeConfig


@dataclass(frozen=True)
class LeanDiagnostic:
    """Single compiler diagnostic parsed from Lean 4 output."""

    file: str
    line: int
    col: int
    severity: str
    message: str


@dataclass(frozen=True)
class VerificationResult:
    """Outcome of verifying a candidate Lean 4 solution."""

    ok: bool
    stage: str
    diagnostics: list[LeanDiagnostic] = field(default_factory=list)
    raw_output: str = ""
    cost: int | None = None
    duration_s: float = 0.0
    forbidden_tokens: list[str] = field(default_factory=list)


class Verifier(Protocol):
    """Protocol implemented by real and mock verifiers."""

    def verify(
        self,
        candidate_code: str,
        challenge: ChallengeConfig,
        cost_def: str | None = None,
    ) -> VerificationResult:
        """Verify candidate Lean 4 source against the challenge."""
        ...


def strip_lean_comments_and_strings(code: str) -> str:
    """Strip Lean 4 line comments (`--`), nested block comments (`/- ... -/`), and strings."""
    out: list[str] = []
    n = len(code)
    i = 0
    block_depth = 0
    in_line_comment = False
    in_string = False

    while i < n:
        ch = code[i]
        nxt = code[i + 1] if i + 1 < n else ""

        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
                out.append("\n")
            i += 1
            continue

        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                i += 2
                continue
            if ch == "-" and nxt == "/":
                block_depth -= 1
                i += 2
                continue
            if ch == "\n":
                out.append("\n")
            i += 1
            continue

        if in_string:
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue

        if ch == "-" and nxt == "-":
            in_line_comment = True
            i += 2
            continue
        if ch == "/" and nxt == "-":
            block_depth = 1
            i += 2
            continue
        if ch == '"':
            in_string = True
            out.append(" ")
            i += 1
            continue

        out.append(ch)
        i += 1

    return "".join(out)


def find_forbidden_tokens(code: str) -> list[str]:
    """Detect forbidden proof-bypassing tokens (`sorry`, `admit`, `axiom`) outside comments/strings."""
    stripped = strip_lean_comments_and_strings(code)
    found: list[str] = []
    for token in ("sorry", "admit"):
        if re.search(rf"\b{token}\b", stripped):
            found.append(token)
    if re.search(r"(?m)^\s*axiom\b", stripped):
        found.append("axiom")
    return found


_DIAG_HEADER_RE = re.compile(r"^(.+?):(\d+):(\d+):\s*(error|warning|info):\s*(.*)$")
_DIAG_PREFIXED_RE = re.compile(r"^(error|warning|info):\s*(.+?):(\d+):(\d+):\s*(.*)$")
_DIAG_STOP_PREFIXES = ("trace:", "✔", "✖", "Some required targets", "error: build failed")


def parse_lean_diagnostics(output: str) -> list[LeanDiagnostic]:
    """Parse Lean 4 compiler diagnostics (both `file:line:col: sev:` and `sev: file:line:col:` formats)."""
    diagnostics: list[LeanDiagnostic] = []
    current: dict[str, object] | None = None

    def flush() -> None:
        nonlocal current
        if current is not None:
            diagnostics.append(
                LeanDiagnostic(
                    file=str(current["file"]),
                    line=int(current["line"]),
                    col=int(current["col"]),
                    severity=str(current["severity"]),
                    message="\n".join(current["lines"]).strip(),  # type: ignore[arg-type]
                )
            )
            current = None

    for raw_line in output.splitlines():
        prefixed = _DIAG_PREFIXED_RE.match(raw_line)
        if prefixed:
            flush()
            current = {
                "file": prefixed.group(2),
                "line": int(prefixed.group(3)),
                "col": int(prefixed.group(4)),
                "severity": prefixed.group(1),
                "lines": [prefixed.group(5)],
            }
            continue

        match = _DIAG_HEADER_RE.match(raw_line)
        if match:
            flush()
            current = {
                "file": match.group(1),
                "line": int(match.group(2)),
                "col": int(match.group(3)),
                "severity": match.group(4),
                "lines": [match.group(5)],
            }
            continue

        if current is not None:
            stripped_line = raw_line.strip()
            if not stripped_line or any(stripped_line.startswith(p) for p in _DIAG_STOP_PREFIXES):
                flush()
            else:
                lines = current["lines"]
                assert isinstance(lines, list)
                lines.append(raw_line.rstrip())

    flush()
    return diagnostics


def extract_nat_constant(code: str, def_name: str) -> int | None:
    """Extract an integer literal from `def <short_name> ... := <digits>`."""
    short = def_name.rsplit(".", 1)[-1]
    stripped = strip_lean_comments_and_strings(code)
    pattern = re.compile(
        rf"\b(?:def|abbrev)\s+{re.escape(short)}\b[^:=\n]*?(?::\s*(?:ℕ|Nat)\s*)?:=\s*([0-9][0-9_]*)\b"
    )
    match = pattern.search(stripped)
    if not match:
        return None
    return int(match.group(1).replace("_", ""))


class LeanVerifier:
    """Verifies candidate Lean 4 code inside a `formal-quantum-computation` checkout."""

    def __init__(
        self,
        fqc_dir: Path,
        challenge_path: Path,
        *,
        use_comparator: bool = False,
        build_timeout_s: int = 300,
    ) -> None:
        self.fqc_dir = Path(fqc_dir)
        self.challenge_path = Path(challenge_path).resolve()
        self.use_comparator = use_comparator
        self.build_timeout_s = build_timeout_s

    def verify(
        self,
        candidate_code: str,
        challenge: ChallengeConfig,
        cost_def: str | None = None,
    ) -> VerificationResult:
        t0 = time.monotonic()

        forbidden = find_forbidden_tokens(candidate_code)
        if forbidden:
            return VerificationResult(
                ok=False,
                stage="static_check",
                raw_output=f"Forbidden tokens found outside comments/strings: {', '.join(forbidden)}",
                duration_s=time.monotonic() - t0,
                forbidden_tokens=forbidden,
            )

        target_file = self.fqc_dir / challenge.solution_rel_path()
        if not target_file.parent.exists():
            return VerificationResult(
                ok=False,
                stage="setup_error",
                raw_output=f"Target directory does not exist: {target_file.parent}",
                duration_s=time.monotonic() - t0,
            )

        had_original = target_file.exists()
        original_content = target_file.read_text(encoding="utf-8") if had_original else None

        try:
            target_file.write_text(candidate_code, encoding="utf-8")

            build_proc = subprocess.run(
                ["lake", "build", challenge.solution_module],
                cwd=self.fqc_dir,
                capture_output=True,
                text=True,
                timeout=self.build_timeout_s,
            )
            build_out = (build_proc.stdout + "\n" + build_proc.stderr).strip()
            if build_proc.returncode != 0:
                return VerificationResult(
                    ok=False,
                    stage="lake_build",
                    diagnostics=parse_lean_diagnostics(build_out),
                    raw_output=build_out,
                    duration_s=time.monotonic() - t0,
                )

            if self.use_comparator:
                comp_proc = subprocess.run(
                    ["lake", "comparator", "--config", str(self.challenge_path)],
                    cwd=self.fqc_dir,
                    capture_output=True,
                    text=True,
                    timeout=self.build_timeout_s,
                )
                comp_out = (comp_proc.stdout + "\n" + comp_proc.stderr).strip()
                if comp_proc.returncode != 0:
                    return VerificationResult(
                        ok=False,
                        stage="comparator",
                        diagnostics=parse_lean_diagnostics(comp_out),
                        raw_output=comp_out,
                        duration_s=time.monotonic() - t0,
                    )

            resolved_cost_def = cost_def or challenge.cost_definition_name()
            cost = (
                extract_nat_constant(candidate_code, resolved_cost_def)
                if resolved_cost_def
                else None
            )
            return VerificationResult(
                ok=True,
                stage="verified",
                raw_output=build_out,
                cost=cost,
                duration_s=time.monotonic() - t0,
            )
        except subprocess.TimeoutExpired:
            return VerificationResult(
                ok=False,
                stage="lake_build",
                raw_output=f"lake timed out after {self.build_timeout_s}s.",
                duration_s=time.monotonic() - t0,
            )
        finally:
            # Always restore the repository file so upstream checkouts remain clean.
            if had_original and original_content is not None:
                target_file.write_text(original_content, encoding="utf-8")
            elif not had_original and target_file.exists():
                target_file.unlink()


class MockLeanVerifier:
    """Offline mock verifier used by `--dry-run` and unit tests."""

    def verify(
        self,
        candidate_code: str,
        challenge: ChallengeConfig,
        cost_def: str | None = None,
    ) -> VerificationResult:
        t0 = time.monotonic()
        forbidden = find_forbidden_tokens(candidate_code)
        if forbidden:
            return VerificationResult(
                ok=False,
                stage="static_check",
                raw_output=f"Forbidden tokens found outside comments/strings: {', '.join(forbidden)}",
                duration_s=time.monotonic() - t0,
                forbidden_tokens=forbidden,
            )

        if "TYPE_ERROR_MARKER" in candidate_code:
            err_msg = (
                f"{challenge.solution_rel_path()}:4:27: error: unknown identifier 'TYPE_ERROR_MARKER'"
            )
            return VerificationResult(
                ok=False,
                stage="lake_build",
                diagnostics=parse_lean_diagnostics(err_msg),
                raw_output=err_msg,
                duration_s=time.monotonic() - t0,
            )

        resolved_cost_def = cost_def or challenge.cost_definition_name()
        cost = (
            extract_nat_constant(candidate_code, resolved_cost_def)
            if resolved_cost_def
            else None
        )
        return VerificationResult(
            ok=True,
            stage="verified",
            raw_output="Mock lake build succeeded.",
            cost=cost,
            duration_s=time.monotonic() - t0,
        )
