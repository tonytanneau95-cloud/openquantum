"""Tests for Stage 9: Harness² closed-loop local quality engine."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from openquantum.cli import main as cli_main
from openquantum.quality_bench import (
    check_candidate_ast,
    default_quality_tasks,
    verify_python_solution,
)
from openquantum.verify_assist import (
    MockQualityLLMClient,
    QualityHarnessLoop,
    export_quality_rlvr,
)


class TestStage9QualityHarness(unittest.TestCase):
    def test_ast_safety_blocks_unsafe_code(self) -> None:
        self.assertIsNotNone(check_candidate_ast("import os\nos.system('ls')\n"))
        self.assertIsNotNone(check_candidate_ast("eval('1+1')\n"))
        self.assertIsNone(check_candidate_ast("import math\ndef f(x):\n    return math.exp(x)\n"))

        task = default_quality_tasks()[0]
        ver = verify_python_solution(task, "import os\n")
        self.assertFalse(ver.passed)
        self.assertIn("Unsafe import blocked", ver.error_message)

    def test_quality_harness_loop_improves_over_oneshot_and_exports_rlvr(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            summary = QualityHarnessLoop(
                llm_client=MockQualityLLMClient(),
                runs_dir=tmp / "quality_runs",
                max_attempts=3,
            ).run()

            self.assertEqual(summary.tasks_total, 6)
            self.assertLess(summary.oneshot_passed, summary.verified_passed)
            self.assertEqual(summary.verified_passed, 6)
            self.assertEqual(summary.verified_pass_rate, 1.0)
            self.assertTrue((summary.run_dir / "summary.json").is_file())
            self.assertTrue((summary.run_dir / "traces.jsonl").is_file())

            rlvr_path = tmp / "rlvr_quality.jsonl"
            written = export_quality_rlvr(summary, rlvr_path)
            self.assertEqual(written, 6)
            lines = rlvr_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 6)
            first = json.loads(lines[0])
            self.assertTrue(first["verified"])
            self.assertEqual(first["reward"], 1.0)

    def test_cli_eval_quality_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            rlvr = tmp / "out_rlvr.jsonl"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(
                    [
                        "eval-quality",
                        "--dry-run",
                        "--runs-dir",
                        str(tmp / "runs"),
                        "--export-rlvr",
                        str(rlvr),
                    ]
                )
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            self.assertIn("Harness2 verified=6/6 (100.0%)", out)
            self.assertIn("RLVR exported : 6 verified trajectories", out)
            self.assertTrue(rlvr.is_file())
