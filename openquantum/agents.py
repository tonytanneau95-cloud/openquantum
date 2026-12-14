"""Multi-agent role prompts and coordination (Architect, Critic, Prover)."""

from __future__ import annotations

from dataclasses import dataclass

from openquantum.config import ChallengeConfig
from openquantum.lean_verifier import VerificationResult
from openquantum.llm import LLMClient, LLMResponse

ARCHITECT_SYSTEM_PROMPT = """You are the Quantum Circuit Architect in a formal verification team working on google-deepmind/formal-quantum-computation (Lean 4.35.0).

Your role is NOT to write full Lean proofs, but to design a concise, high-leverage optimization blueprint:
- Identify algebraic symmetries (e.g. sign/parity symmetry, piecewise slicing).
- Reduce Clifford+T spacetime volume (`T_count * total_qubits`): reuse clean ancillas via uncomputation, replace Toffoli gates with measurement-assisted 4-T constructions, or merge lookup tables.
Output a concise bulleted blueprint (max 6 bullets).
"""

CRITIC_SYSTEM_PROMPT = """You are the Verification & Resource Critic in a formal verification team working on google-deepmind/formal-quantum-computation (Lean 4.35.0).

Analyze the current candidate circuit or failure diagnostics and pinpoint the top 2-3 bottlenecks:
- Where are extra T gates or ancilla qubits being wasted?
- Which proof obligations or Lean type errors are blocking verification?
Output a compact checklist (max 5 bullets).
"""


@dataclass
class AgentTeam:
    """Coordinates Architect, Critic, and Prover LLM clients."""

    prover: LLMClient
    architect: LLMClient
    critic: LLMClient

    @classmethod
    def from_single_client(cls, client: LLMClient) -> AgentTeam:
        """Create a team backed by a single shared LLM client."""
        return cls(prover=client, architect=client, critic=client)

    def critique(
        self,
        challenge: ChallengeConfig,
        code: str,
        result: VerificationResult | None,
        best_cost: int | None,
    ) -> tuple[str, LLMResponse]:
        """Run the Critic role to summarize resource or proof bottlenecks."""
        diag_summary = ""
        if result is not None and not result.ok:
            diag_summary = (
                f"\nLast failure stage: {result.stage}\n"
                f"Diagnostics: {result.raw_output[:1000]}\n"
            )
        user_prompt = "\n".join(
            [
                f"Target module: `{challenge.solution_module}`",
                f"Current best cost: {best_cost}",
                diag_summary.strip(),
                "",
                "Candidate Lean code (excerpt):",
                "```lean",
                code[:4000],
                "```",
                "",
                "List the top bottlenecks limiting cost reduction or proof completion.",
            ]
        )
        resp = self.critic.generate(CRITIC_SYSTEM_PROMPT, user_prompt)
        return resp.content.strip(), resp

    def propose_architecture(
        self,
        challenge: ChallengeConfig,
        best_code: str,
        best_cost: int | None,
        wiki_notes: list[str],
        critic_report: str | None = None,
    ) -> tuple[str, LLMResponse]:
        """Run the Architect role to propose a concrete circuit/proof optimization plan."""
        parts = [
            f"Target module: `{challenge.solution_module}`",
            f"Current best verified cost: {best_cost}",
        ]
        if critic_report:
            parts.extend(["", "Critic report:", critic_report])
        if wiki_notes:
            parts.extend(["", "Verified lemmas & notes:"] + [f"- {n}" for n in wiki_notes[:10]])
        parts.extend(
            [
                "",
                "Current best code (excerpt):",
                "```lean",
                best_code[:4000],
                "```",
                "",
                "Propose a concrete optimization plan to strictly lower the spacetime cost.",
            ]
        )
        resp = self.architect.generate(ARCHITECT_SYSTEM_PROMPT, "\n".join(parts))
        return resp.content.strip(), resp
