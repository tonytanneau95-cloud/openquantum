"""Prompt builders and Lean code-block extraction."""

from __future__ import annotations

import re

from openquantum.config import ChallengeConfig
from openquantum.lean_verifier import VerificationResult

SYSTEM_PROMPT = """You are an expert Lean 4.35.0 formal verification engineer and quantum algorithm designer working on google-deepmind/formal-quantum-computation.

Strict rules:
1. Never use `sorry`, `admit`, or custom `axiom` declarations anywhere in your code.
2. Preserve all required module imports, signatures, theorem names, and namespaces from the specification.
3. Decompose any Toffoli / high-level gates into allowed primitive Clifford+T+measurement operations when required by the specification.
4. Output the complete, self-contained Lean 4 module inside a single ```lean ... ``` fenced code block.

Key `QuantumComputation` Lean 4 APIs available when imported:
- `DynamicCircuit Var n` constructors: `.circuit c`, `.measure v r`, `.qIf b d₁ d₂`, `.seq d₁ d₂`
- `Circuit n` gates: `Circuit.H`, `Circuit.X`, `Circuit.S`, `Circuit.T`, `Circuit.CNOT`, composed with `;;ᶜ`
- `QuantumComputation.Circuits.Toffoli` gadgets:
  - `DynamicCircuit.andCompute c₁ c₂ anc h₁a h₂a` (`4` T gates, `0` TOFF)
  - `DynamicCircuit.andUncompute (v : Var) c₁ c₂ anc h₁₂` (`0` T gates, `0` TOFF)
  - `DynamicCircuit.jonesToffoli (v : Var) (c₁ c₂ target anc : Wire n) h₁₂ h₁a h₂a hta` (pass classical variable first, e.g. `Toffoli4T.Var.v`)
  - `DynamicCircuit.realizesCleanSubroutine_jonesToffoli` proves `RealizesCleanSubroutine` for `jonesToffoli`
- `QuantumComputation.Circuits.ResourceCounting` lemmas:
  - `DynamicCircuit.count_jonesToffoli_t (v : Var) c₁ c₂ target anc h₁₂ h₁a h₂a hta` (equals `4`)
  - `DynamicCircuit.count_jonesToffoli_toff (v : Var) c₁ c₂ target anc h₁₂ h₁a h₂a hta` (equals `0`)
  - `DynamicCircuit.count_andCompute_t`, `DynamicCircuit.count_andCompute_toff`
  - `DynamicCircuit.count_andUncompute_t`, `DynamicCircuit.count_andUncompute_toff`
"""


def build_initial_prompt(
    challenge: ChallengeConfig,
    spec_source: str,
    lemma_notes: list[str] | None = None,
) -> str:
    """Build the initial synthesis prompt from a ChallengeConfig and spec file."""
    defs = "\n".join(f"- {d}" for d in challenge.definition_names)
    thms = "\n".join(f"- {t}" for t in challenge.theorem_names)
    axioms = ", ".join(challenge.permitted_axioms)

    parts = [
        f"Target challenge module: `{challenge.challenge_module}`",
        f"Target solution module: `{challenge.solution_module}`",
        f"Permitted axioms: {axioms}",
        "",
        "Definitions to implement (replace all `sorry`):",
        defs,
        "",
        "Theorems to prove (replace all `sorry`):",
        thms,
    ]
    if lemma_notes:
        parts.extend(["", "Reusable hints / lemma notes:"] + [f"- {n}" for n in lemma_notes])

    parts.extend(
        [
            "",
            "Specification source (`Lean 4`):",
            "```lean",
            spec_source.strip(),
            "```",
            "",
            "Provide a complete, compiling Lean 4 solution inside a single ```lean ... ``` block.",
        ]
    )
    return "\n".join(parts)


def build_repair_prompt(
    challenge: ChallengeConfig,
    previous_code: str,
    result: VerificationResult,
) -> str:
    """Build a compiler-feedback repair prompt after a failed verification attempt."""
    if result.diagnostics:
        diag_text = "\n".join(
            f"- {d.file}:{d.line}:{d.col} [{d.severity}] {d.message}"
            for d in result.diagnostics[:15]
        )
    else:
        diag_text = result.raw_output[-3000:] if result.raw_output else "Unknown failure."

    return "\n".join(
        [
            f"The previous candidate for `{challenge.solution_module}` failed at stage `{result.stage}`.",
            "",
            "Compiler / verifier diagnostics:",
            diag_text,
            "",
            "Previous candidate code:",
            "```lean",
            previous_code.strip(),
            "```",
            "",
            "Fix all errors without using `sorry`, `admit`, or custom `axiom`. Return the complete updated Lean 4 file inside a single ```lean ... ``` block.",
        ]
    )


def build_optimize_prompt(
    challenge: ChallengeConfig,
    best_code: str,
    best_cost: int | None,
    cost_def: str | None,
    *,
    wiki_notes: list[str] | None = None,
    architect_plan: str | None = None,
) -> str:
    """Build an optimization prompt targeting a strictly lower verified cost."""
    cost_label = cost_def or challenge.cost_definition_name() or "the cost constant"
    cost_info = (
        f"Current best verified cost (`{cost_label}`): {best_cost}"
        if best_cost is not None
        else "A verified baseline exists."
    )

    parts = [
        f"We have a verified Lean 4 solution for `{challenge.solution_module}`.",
        cost_info,
        "",
        "Your goal is to discover an improved circuit and proof that achieves a STRICTLY LOWER verified cost",
        "(e.g., fewer T gates, fewer ancilla qubits, cleaner uncomputation, or mathematical symmetries),",
        "while keeping all theorems proven with zero `sorry`.",
    ]
    if architect_plan:
        parts.extend(["", "Architect optimization blueprint:", architect_plan.strip()])
    if wiki_notes:
        parts.extend(["", "Reusable verified lemmas & notes:"] + [f"- {n}" for n in wiki_notes])

    parts.extend(
        [
            "",
            "Current best verified code:",
            "```lean",
            best_code.strip(),
            "```",
            "",
            "Return the complete improved Lean 4 file inside a single ```lean ... ``` block.",
        ]
    )
    return "\n".join(parts)


_LEAN_BLOCK_RE = re.compile(r"```lean\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_ANY_BLOCK_RE = re.compile(r"```\s*\n(.*?)```", re.DOTALL)


def extract_lean_code(text: str) -> str:
    """Extract the largest fenced Lean code block from an LLM response."""
    lean_matches = [m.strip() for m in _LEAN_BLOCK_RE.findall(text) if m.strip()]
    if lean_matches:
        return max(lean_matches, key=len) + "\n"

    any_matches = [m.strip() for m in _ANY_BLOCK_RE.findall(text) if m.strip()]
    if any_matches:
        return max(any_matches, key=len) + "\n"

    raise ValueError("No fenced ```lean ... ``` code block found in LLM response.")
