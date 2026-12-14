"""Tests for Stage 3 mini-challenges and Stage 4 RLVR export, installer, and leaderboard."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from openquantum.cli import install_challenges
from openquantum.config import ChallengeConfig
from openquantum.dataset import export_rlvr_dataset
from openquantum.lean_verifier import MockLeanVerifier
from openquantum.leaderboard import render_markdown, update_leaderboard_from_runs
from openquantum.llm import MockLLMClient
from openquantum.loop import DiscoveryLoop
from openquantum.config import RunConfig

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestChallengesAndStage4(unittest.TestCase):
    def test_stage3_challenge_jsons_and_lean_specs(self) -> None:
        sbox_cfg = ChallengeConfig.from_json(
            REPO_ROOT / "challenges" / "crypto" / "MiniSBox4ConstCost.json"
        )
        self.assertEqual(sbox_cfg.cost_definition_name(), "QuantumComputation.Specs.sbox4ConstCost")
        sbox_lean = (REPO_ROOT / "challenges" / "crypto" / "MiniSBox4.lean").read_text(encoding="utf-8")
        self.assertIn("presentSBox4Table", sbox_lean)
        self.assertIn("theorem sbox4_correctness", sbox_lean)
        self.assertIn("theorem sbox4_const_cost", sbox_lean)

        relu_cfg = ChallengeConfig.from_json(
            REPO_ROOT / "challenges" / "quantum_ai" / "FixedPointReLU8ConstCost.json"
        )
        self.assertEqual(relu_cfg.cost_definition_name(), "QuantumComputation.Specs.relu8ConstCost")
        relu_lean = (REPO_ROOT / "challenges" / "quantum_ai" / "FixedPointReLU8.lean").read_text(
            encoding="utf-8"
        )
        self.assertIn("relu8Table", relu_lean)
        self.assertIn("theorem relu8_correctness", relu_lean)
        self.assertIn("theorem relu8_const_cost", relu_lean)

    def test_install_challenges_into_temp_checkout(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fqc_dir = Path(tmpdir) / "fqc"
            lean_n, json_n = install_challenges(REPO_ROOT / "challenges", fqc_dir)
            self.assertEqual(lean_n, 3)
            self.assertEqual(json_n, 3)
            self.assertTrue((fqc_dir / "QuantumComputationSpecs/Primitives/Toffoli4T.lean").exists())
            self.assertTrue((fqc_dir / "QuantumComputationSpecs/Primitives/MiniSBox4.lean").exists())
            self.assertTrue((fqc_dir / "QuantumComputationSpecs/Primitives/FixedPointReLU8.lean").exists())
            self.assertTrue(
                (fqc_dir / "QuantumComputationSpecs/ChallengeJsons/Primitives/MiniSBox4ConstCost.json").exists()
            )
            self.assertTrue(
                (
                    fqc_dir
                    / "QuantumComputationSpecs/ChallengeJsons/Primitives/FixedPointReLU8ConstCost.json"
                ).exists()
            )

    def test_export_rlvr_and_update_leaderboard(self) -> None:
        challenge_path = REPO_ROOT / "challenges" / "crypto" / "MiniSBox4ConstCost.json"
        challenge = ChallengeConfig.from_json(challenge_path)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            runs_dir = tmp_path / "runs"
            run_cfg = RunConfig(
                fqc_dir=tmp_path / "no_fqc",
                challenge_path=challenge_path,
                runs_dir=runs_dir,
                max_iters=3,
                dry_run=True,
            )
            DiscoveryLoop(
                challenge=challenge,
                run_config=run_cfg,
                llm_client=MockLLMClient(cost_def_short="sbox4ConstCost"),
                verifier=MockLeanVerifier(),
            ).run()

            out_jsonl = tmp_path / "rlvr.jsonl"
            stats = export_rlvr_dataset(runs_dir, out_jsonl)
            self.assertEqual(stats["runs_scanned"], 1)
            self.assertEqual(stats["records_written"], 3)
            self.assertEqual(stats["verified_records"], 2)

            rows = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(rows[0]["reward"], 0.0)
            self.assertEqual(rows[1]["reward"], 1.5)
            self.assertEqual(rows[2]["cost_delta"], -150000)
            self.assertEqual(rows[2]["reward"], 1.5)

            results_json = tmp_path / "results.json"
            results_json.write_text(
                (REPO_ROOT / "leaderboard" / "results.json").read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            md_out = tmp_path / "LEADERBOARD.md"
            board_rows = update_leaderboard_from_runs(runs_dir, results_json, md_out)
            self.assertGreaterEqual(len(board_rows), 5)
            md_text = render_markdown(board_rows)
            self.assertIn("350,000", md_text)
            self.assertIn("369,800", md_text)


if __name__ == "__main__":
    unittest.main()
