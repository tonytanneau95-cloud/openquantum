"""Tests for ChallengeConfig and prompt / code-extraction utilities."""

from __future__ import annotations

import unittest
from pathlib import Path

from openquantum.config import ChallengeConfig
from openquantum.prompts import build_initial_prompt, extract_lean_code

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestConfigAndPrompts(unittest.TestCase):
    def test_load_arcsin_example(self) -> None:
        cfg = ChallengeConfig.from_json(REPO_ROOT / "examples" / "arcsin_k25.json")
        self.assertEqual(cfg.challenge_module, "QuantumComputationSpecs.Primitives.Arcsin")
        self.assertEqual(cfg.solution_module, "QuantumComputationSpecs.Primitives.Arcsin")
        self.assertEqual(
            cfg.challenge_rel_path(),
            Path("QuantumComputationSpecs/Primitives/Arcsin.lean"),
        )
        self.assertEqual(
            cfg.cost_definition_name(),
            "QuantumComputation.Specs.arcsinK25ConstCost",
        )
        self.assertEqual(len(cfg.definition_names), 3)
        self.assertEqual(len(cfg.theorem_names), 2)
        self.assertFalse(cfg.allow_disproofs)

    def test_extract_lean_code_prefers_largest_lean_block(self) -> None:
        text = (
            "Here is a snippet:\n```lean\ndef small := 1\n```\n"
            "And the full solution:\n```lean\nnamespace Foo\ndef big := 42\nend Foo\n```\n"
        )
        extracted = extract_lean_code(text)
        self.assertIn("namespace Foo", extracted)
        self.assertNotIn("def small", extracted)

    def test_extract_lean_code_raises_when_missing(self) -> None:
        with self.assertRaises(ValueError):
            extract_lean_code("No fenced block here.")

    def test_build_initial_prompt_includes_holes_and_spec(self) -> None:
        cfg = ChallengeConfig.from_json(REPO_ROOT / "examples" / "arcsin_k25.json")
        prompt = build_initial_prompt(cfg, "-- spec source", lemma_notes=["Use symmetry."])
        self.assertIn("arcsin_correctness", prompt)
        self.assertIn("arcsinK25ConstCost", prompt)
        self.assertIn("Use symmetry.", prompt)
        self.assertIn("-- spec source", prompt)


if __name__ == "__main__":
    unittest.main()
