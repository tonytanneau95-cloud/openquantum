"""Tests for ChallengeConfig and prompt / code-extraction utilities."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from openquantum.cli import build_parser
from openquantum.config import ChallengeConfig, load_dotenv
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

    def test_load_dotenv_and_short_cli_subcommands(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            env_file = Path(tmpdir) / ".env"
            env_file.write_text(
                '# comment\n'
                'OPENQUANTUM_TEST_A="hello world"\n'
                "export OPENQUANTUM_TEST_B='secret'\n",
                encoding="utf-8",
            )
            os.environ["OPENQUANTUM_TEST_B"] = "already_set"
            os.environ.pop("OPENQUANTUM_TEST_A", None)
            try:
                load_dotenv(env_file)
                self.assertEqual(os.environ.get("OPENQUANTUM_TEST_A"), "hello world")
                self.assertEqual(os.environ.get("OPENQUANTUM_TEST_B"), "already_set")
            finally:
                os.environ.pop("OPENQUANTUM_TEST_A", None)
                os.environ.pop("OPENQUANTUM_TEST_B", None)

        parser = build_parser()
        args_install = parser.parse_args(["install-challenges"])
        self.assertEqual(args_install.fqc_dir, "vendor/formal-quantum-computation")
        args_demo = parser.parse_args(["demo"])
        self.assertEqual(args_demo.iters, 4)
        args_go = parser.parse_args(["go", "--target", "relu8", "--comparator"])
        self.assertEqual(args_go.target, "relu8")
        self.assertTrue(args_go.comparator)
        args_ui = parser.parse_args(["ui"])
        self.assertEqual(args_ui.port, 8765)


if __name__ == "__main__":
    unittest.main()
