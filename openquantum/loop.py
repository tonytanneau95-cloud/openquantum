"""Main synthesis -> verify -> repair -> optimize discovery loop."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from openquantum.archive import RunArchive
from openquantum.config import ChallengeConfig, RunConfig
from openquantum.lean_verifier import VerificationResult, Verifier
from openquantum.llm import LLMClient
from openquantum.prompts import (
    SYSTEM_PROMPT,
    build_initial_prompt,
    build_optimize_prompt,
    build_repair_prompt,
    extract_lean_code,
)


@dataclass(frozen=True)
class RunSummary:
    """Final statistics returned after a DiscoveryLoop run finishes."""

    run_dir: Path
    iterations: int
    verified_count: int
    best_cost: int | None
    total_prompt_tokens: int
    total_completion_tokens: int


class DiscoveryLoop:
    """Orchestrates iterative LLM code synthesis, Lean 4 verification, and cost optimization."""

    def __init__(
        self,
        *,
        challenge: ChallengeConfig,
        run_config: RunConfig,
        llm_client: LLMClient,
        verifier: Verifier,
        max_consecutive_repairs: int = 3,
    ) -> None:
        self.challenge = challenge
        self.run_config = run_config
        self.llm = llm_client
        self.verifier = verifier
        self.max_consecutive_repairs = max_consecutive_repairs

        run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        self.archive = RunArchive(Path(run_config.runs_dir) / run_id)

    def _load_spec_source(self) -> str:
        spec_file = Path(self.run_config.fqc_dir) / self.challenge.challenge_rel_path()
        if spec_file.exists():
            return spec_file.read_text(encoding="utf-8")
        # Fallback placeholder for offline dry-runs without a local checkout.
        return (
            f"-- Spec module: {self.challenge.challenge_module}\n"
            f"-- Definitions: {', '.join(self.challenge.definition_names)}\n"
            f"-- Theorems: {', '.join(self.challenge.theorem_names)}\n"
        )

    def run(self) -> RunSummary:
        """Execute up to `run_config.max_iters` iterations of synthesis/repair/optimization."""
        spec_source = self._load_spec_source()
        cost_def = self.run_config.cost_def or self.challenge.cost_definition_name()

        last_code: str | None = None
        last_result: VerificationResult | None = None
        consecutive_repairs = 0
        total_prompt = 0
        total_completion = 0

        for iteration in range(1, self.run_config.max_iters + 1):
            best_entry = self.archive.best_entry()
            best_code = self.archive.best_code()

            if last_result is not None and not last_result.ok and last_code is not None:
                if consecutive_repairs < self.max_consecutive_repairs:
                    mode = "repair"
                    user_prompt = build_repair_prompt(self.challenge, last_code, last_result)
                    consecutive_repairs += 1
                elif best_code is not None and best_entry is not None:
                    mode = "optimize_reset"
                    user_prompt = build_optimize_prompt(
                        self.challenge, best_code, best_entry.cost, cost_def
                    )
                    consecutive_repairs = 0
                else:
                    mode = "fresh_reset"
                    user_prompt = build_initial_prompt(self.challenge, spec_source)
                    consecutive_repairs = 0
            elif best_code is not None and best_entry is not None:
                mode = "optimize"
                user_prompt = build_optimize_prompt(
                    self.challenge, best_code, best_entry.cost, cost_def
                )
                consecutive_repairs = 0
            else:
                mode = "initial"
                user_prompt = build_initial_prompt(self.challenge, spec_source)
                consecutive_repairs = 0

            resp = self.llm.generate(SYSTEM_PROMPT, user_prompt)
            total_prompt += resp.prompt_tokens
            total_completion += resp.completion_tokens

            try:
                candidate_code = extract_lean_code(resp.content)
            except ValueError as exc:
                result = VerificationResult(
                    ok=False,
                    stage="extract_error",
                    raw_output=str(exc),
                )
                self.archive.record_trace(
                    {
                        "iteration": iteration,
                        "mode": mode,
                        "ok": False,
                        "stage": result.stage,
                        "cost": None,
                        "duration_s": 0.0,
                        "prompt_tokens": resp.prompt_tokens,
                        "completion_tokens": resp.completion_tokens,
                        "model": resp.model,
                        "error": result.raw_output,
                    }
                )
                print(f"[iter {iteration}/{self.run_config.max_iters}] mode={mode} FAIL stage=extract_error")
                last_result = result
                continue

            result = self.verifier.verify(candidate_code, self.challenge, cost_def=cost_def)
            last_code = candidate_code
            last_result = result

            is_new_best = False
            if result.ok:
                consecutive_repairs = 0
                is_new_best = self.archive.record_verified(
                    iteration, candidate_code, result.cost, result.duration_s
                )

            self.archive.record_trace(
                {
                    "iteration": iteration,
                    "mode": mode,
                    "ok": result.ok,
                    "stage": result.stage,
                    "cost": result.cost,
                    "is_new_best": is_new_best,
                    "duration_s": round(result.duration_s, 3),
                    "prompt_tokens": resp.prompt_tokens,
                    "completion_tokens": resp.completion_tokens,
                    "model": resp.model,
                    "forbidden_tokens": result.forbidden_tokens,
                    "diagnostics": [
                        {
                            "file": d.file,
                            "line": d.line,
                            "col": d.col,
                            "severity": d.severity,
                            "message": d.message,
                        }
                        for d in result.diagnostics
                    ],
                    "raw_output": result.raw_output if not result.ok else "",
                }
            )

            status_lbl = "OK" if result.ok else f"FAIL ({result.stage})"
            best_lbl = " [NEW BEST]" if is_new_best else ""
            cost_lbl = f" cost={result.cost}" if result.cost is not None else ""
            print(
                f"[iter {iteration}/{self.run_config.max_iters}] mode={mode} {status_lbl}{cost_lbl}{best_lbl}"
            )

        summary = RunArchive.summarize(self.archive.run_dir)
        return RunSummary(
            run_dir=self.archive.run_dir,
            iterations=int(summary["iterations"]),
            verified_count=int(summary["verified_count"]),
            best_cost=summary["best_cost"],
            total_prompt_tokens=total_prompt,
            total_completion_tokens=total_completion,
        )
