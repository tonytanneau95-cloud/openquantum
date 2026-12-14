"""End-to-end tests for DiscoveryLoop and RunArchive using deterministic mocks."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from openquantum.archive import RunArchive
from openquantum.config import ChallengeConfig, RunConfig
from openquantum.lean_verifier import MockLeanVerifier
from openquantum.llm import MockLLMClient
from openquantum.loop import DiscoveryLoop

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestDiscoveryLoop(unittest.TestCase):
    def test_mock_loop_repairs_and_optimizes(self) -> None:
        challenge_path = REPO_ROOT / "examples" / "arcsin_k25.json"
        challenge = ChallengeConfig.from_json(challenge_path)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            run_cfg = RunConfig(
                fqc_dir=tmp_path / "nonexistent_fqc",
                challenge_path=challenge_path,
                runs_dir=tmp_path / "runs",
                max_iters=3,
                dry_run=True,
            )
            loop = DiscoveryLoop(
                challenge=challenge,
                run_config=run_cfg,
                llm_client=MockLLMClient(cost_def_short="arcsinK25ConstCost"),
                verifier=MockLeanVerifier(),
            )
            summary = loop.run()

            self.assertEqual(summary.iterations, 3)
            self.assertEqual(summary.verified_count, 2)
            self.assertEqual(summary.best_cost, 350000)

            trace_lines = (summary.run_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(trace_lines), 3)
            records = [json.loads(line) for line in trace_lines]
            self.assertEqual(records[0]["ok"], False)
            self.assertEqual(records[0]["stage"], "lake_build")
            self.assertEqual(records[1]["ok"], True)
            self.assertEqual(records[1]["cost"], 500000)
            self.assertEqual(records[2]["ok"], True)
            self.assertEqual(records[2]["cost"], 350000)

            best_lean = (summary.run_dir / "best.lean").read_text(encoding="utf-8")
            self.assertIn("350000", best_lean)

            stats = RunArchive.summarize(summary.run_dir)
            self.assertEqual(stats["best_cost"], 350000)
            self.assertEqual(stats["best_iteration"], 3)
            self.assertEqual(stats["verified_count"], 2)


if __name__ == "__main__":
    unittest.main()
