"""Main synthesis -> verify -> repair -> optimize discovery loop."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from openquantum.agents import AgentTeam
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
from openquantum.wiki import LemmaWiki

if TYPE_CHECKING:
    from openquantum.harness2 import HarnessConfig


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
        agent_team: AgentTeam | None = None,
        wiki_path: Path | None = None,
        enable_multi_agent: bool = False,
        population_size: int = 3,
        harness_config: HarnessConfig | None = None,
    ) -> None:
        self.challenge = challenge
        self.run_config = run_config
        self.llm = llm_client
        self.verifier = verifier
        self.harness_config = harness_config
        self.max_consecutive_repairs = (
            harness_config.max_consecutive_repairs
            if harness_config is not None
            else max_consecutive_repairs
        )
        self.enable_multi_agent = enable_multi_agent
        self.population_size = max(
            1,
            harness_config.population_size if harness_config is not None else population_size,
        )
        self.team = agent_team or AgentTeam.from_single_client(llm_client)

        run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        self.archive = RunArchive(Path(run_config.runs_dir) / run_id)
        self.wiki = LemmaWiki(wiki_path or (self.archive.run_dir / "lemma_wiki.json"))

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

    def _select_parent(self, iteration: int) -> tuple[str, int | None] | None:
        top = self.archive.top_entries(self.population_size)
        if not top:
            return None
        chosen = top[(iteration - 1) % len(top)]
        return self.archive.code_for(chosen), chosen.cost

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
            wiki_notes = self.wiki.render_for_prompt()
            if self.harness_config is not None and self.harness_config.architect_guidelines:
                wiki_notes = wiki_notes + list(self.harness_config.architect_guidelines)
            architect_plan: str | None = None
            critic_report: str | None = None

            if last_result is not None and not last_result.ok and last_code is not None:
                if consecutive_repairs < self.max_consecutive_repairs:
                    mode = "repair"
                    if (
                        self.enable_multi_agent
                        and self.harness_config is not None
                        and consecutive_repairs >= self.harness_config.routing.escalate_after_failures
                    ):
                        critic_report, c_resp = self.team.critique(
                            self.challenge, last_code, last_result, best_entry.cost if best_entry else None
                        )
                        total_prompt += c_resp.prompt_tokens
                        total_completion += c_resp.completion_tokens
                    user_prompt = build_repair_prompt(self.challenge, last_code, last_result)
                    if critic_report:
                        user_prompt += f"\n\nEscalated Critic analysis:\n{critic_report}\n"
                    consecutive_repairs += 1
                elif best_code is not None and best_entry is not None:
                    mode = "optimize_reset"
                    user_prompt = build_optimize_prompt(
                        self.challenge,
                        best_code,
                        best_entry.cost,
                        cost_def,
                        wiki_notes=wiki_notes or None,
                    )
                    consecutive_repairs = 0
                else:
                    mode = "fresh_reset"
                    user_prompt = build_initial_prompt(
                        self.challenge, spec_source, lemma_notes=wiki_notes or None
                    )
                    consecutive_repairs = 0
            elif best_code is not None and best_entry is not None:
                mode = "optimize"
                parent = self._select_parent(iteration)
                parent_code, parent_cost = parent if parent is not None else (best_code, best_entry.cost)
                if self.enable_multi_agent:
                    critic_report, c_resp = self.team.critique(
                        self.challenge, parent_code, last_result, best_entry.cost
                    )
                    total_prompt += c_resp.prompt_tokens
                    total_completion += c_resp.completion_tokens

                    architect_plan, a_resp = self.team.propose_architecture(
                        self.challenge,
                        parent_code,
                        parent_cost,
                        wiki_notes,
                        critic_report=critic_report,
                    )
                    total_prompt += a_resp.prompt_tokens
                    total_completion += a_resp.completion_tokens

                user_prompt = build_optimize_prompt(
                    self.challenge,
                    parent_code,
                    parent_cost,
                    cost_def,
                    wiki_notes=wiki_notes or None,
                    architect_plan=architect_plan,
                )
                consecutive_repairs = 0
            else:
                mode = "initial"
                user_prompt = build_initial_prompt(
                    self.challenge, spec_source, lemma_notes=wiki_notes or None
                )
                consecutive_repairs = 0

            prover_client = self.team.prover if self.enable_multi_agent else self.llm
            effective_system_prompt = (
                self.harness_config.render_system_prompt(SYSTEM_PROMPT)
                if self.harness_config is not None
                else SYSTEM_PROMPT
            )
            resp = prover_client.generate(effective_system_prompt, user_prompt)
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
                        "challenge_module": self.challenge.challenge_module,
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
                        "harness_version": self.harness_config.version if self.harness_config else 1,
                    "architect_plan": architect_plan,
                        "critic_report": critic_report,
                    }
                )
                print(
                    f"[iter {iteration}/{self.run_config.max_iters}] mode={mode} FAIL stage=extract_error"
                )
                last_result = result
                continue

            result = self.verifier.verify(candidate_code, self.challenge, cost_def=cost_def)
            last_code = candidate_code
            last_result = result

            is_new_best = False
            lemmas_updated = 0
            if result.ok:
                consecutive_repairs = 0
                is_new_best = self.archive.record_verified(
                    iteration, candidate_code, result.cost, result.duration_s
                )
                lemmas_updated = self.wiki.ingest_verified(
                    iteration,
                    candidate_code,
                    result.cost,
                    note=architect_plan,
                )

            self.archive.record_trace(
                {
                    "challenge_module": self.challenge.challenge_module,
                    "iteration": iteration,
                    "mode": mode,
                    "ok": result.ok,
                    "stage": result.stage,
                    "cost": result.cost,
                    "is_new_best": is_new_best,
                    "lemmas_updated": lemmas_updated,
                    "duration_s": round(result.duration_s, 3),
                    "prompt_tokens": resp.prompt_tokens,
                    "completion_tokens": resp.completion_tokens,
                    "model": resp.model,
                    "forbidden_tokens": result.forbidden_tokens,
                    "harness_version": self.harness_config.version if self.harness_config else 1,
                    "architect_plan": architect_plan,
                    "critic_report": critic_report,
                    "candidate_code": candidate_code,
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
