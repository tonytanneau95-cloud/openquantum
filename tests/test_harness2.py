"""Tests for Stage 6: Harness² recursive self-improvement engine."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from openquantum.cli import build_parser
from openquantum.config import ChallengeConfig
from openquantum.harness2 import (
    Harness2Engine,
    HarnessConfig,
    apply_mutation_patch,
    mine_weaknesses,
)
from openquantum.lean_verifier import MockLeanVerifier
from openquantum.llm import MockLLMClient

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestHarness2(unittest.TestCase):
    def test_config_roundtrip_and_mutation_clamping(self) -> None:
        base = HarnessConfig.default()
        self.assertEqual(base.version, 1)

        patch = {
            "system_addendum": "Avoid undefined identifiers.",
            "add_tactic_hints": ["Use omega", "Use omega", "Decompose Toffoli"],
            "add_architect_guidelines": ["Uncompute ancillas early"],
            "max_consecutive_repairs": 99,
            "temperature": -5.0,
            "escalate_after_failures": 0,
        }
        mutated, summary = apply_mutation_patch(base, patch)
        self.assertEqual(mutated.version, 2)
        self.assertEqual(mutated.tactic_hints, ["Use omega", "Decompose Toffoli"])
        self.assertEqual(mutated.architect_guidelines, ["Uncompute ancillas early"])
        self.assertEqual(mutated.max_consecutive_repairs, 6)
        self.assertEqual(mutated.temperature, 0.0)
        self.assertEqual(mutated.routing.escalate_after_failures, 1)
        self.assertIn("+2 tactic_hints", summary)

        rendered = mutated.render_system_prompt("BASE")
        self.assertIn("Avoid undefined identifiers.", rendered)
        self.assertIn("Use omega", rendered)

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "active_harness.json"
            mutated.save(cfg_path)
            loaded = HarnessConfig.load(cfg_path)
            self.assertEqual(loaded, mutated)

    def test_mine_weaknesses_and_evolve_adopts_improvement(self) -> None:
        challenge_path = REPO_ROOT / "challenges" / "crypto" / "MiniSBox4ConstCost.json"
        challenge = ChallengeConfig.from_json(challenge_path)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            runs_dir = tmp_path / "runs"
            sample_run = runs_dir / "20261214_000001"
            sample_run.mkdir(parents=True)
            (sample_run / "trace.jsonl").write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "iteration": 1,
                                "ok": False,
                                "stage": "lake_build",
                                "diagnostics": [{"message": "unknown identifier 'foo'"}],
                            }
                        ),
                        json.dumps({"iteration": 2, "ok": True, "cost": 500000}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            weakness = mine_weaknesses(runs_dir)
            self.assertEqual(weakness.runs_analyzed, 1)
            self.assertEqual(weakness.total_iters, 2)
            self.assertEqual(weakness.verified_iters, 1)
            self.assertEqual(weakness.best_cost, 500000)
            self.assertEqual(weakness.failure_stages["lake_build"], 1)

            harness_dir = tmp_path / "harness"
            engine = Harness2Engine(
                challenge=challenge,
                challenge_path=challenge_path,
                fqc_dir=tmp_path / "no_fqc",
                harness_dir=harness_dir,
                runs_dir=runs_dir,
                proposer_llm=MockLLMClient(cost_def_short="sbox4ConstCost"),
                probe_llm_factory=lambda: MockLLMClient(cost_def_short="sbox4ConstCost"),
                verifier=MockLeanVerifier(),
                probe_iters=3,
                dry_run=True,
            )
            entries = engine.evolve(generations=1)
            self.assertEqual(len(entries), 1)
            exp = entries[0]
            self.assertTrue(exp.adopted)
            self.assertGreater(exp.probe_score, exp.baseline_score)
            self.assertIsNotNone(exp.probe_cost)
            self.assertIsNotNone(exp.baseline_cost)
            assert exp.probe_cost is not None and exp.baseline_cost is not None
            self.assertLess(exp.probe_cost, exp.baseline_cost)

            saved_cfg = HarnessConfig.load(harness_dir / "active_harness.json")
            self.assertEqual(saved_cfg.version, 2)
            self.assertTrue((harness_dir / "experience_library.json").exists())

    def test_cli_parses_evolve_commands(self) -> None:
        parser = build_parser()
        args_ev = parser.parse_args(["evolve", "--dry-run", "--generations", "2"])
        self.assertTrue(args_ev.dry_run)
        self.assertEqual(args_ev.generations, 2)

        args_eh = parser.parse_args(["evolve-harness", "--dry-run", "--probe-iters", "4"])
        self.assertTrue(args_eh.dry_run)
        self.assertEqual(args_eh.probe_iters, 4)


if __name__ == "__main__":
    unittest.main()
