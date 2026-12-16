"""Tests for Stage 11: Qwen4-35B Q8_0 @ 252k context Lean 4 budget spec & Harness² planner."""

from __future__ import annotations

import contextlib
import io
import subprocess
import sys
import unittest
from pathlib import Path

from openquantum.cli import build_parser, main as cli_main
from openquantum.kv_cache_opt import plan_q8_252k_harness2

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestStage11Q8252k(unittest.TestCase):
    def test_lean_spec_and_252k_plan_on_12gb_32gb(self) -> None:
        spec_path = REPO_ROOT / "formal_kernels" / "KV252kBudgetSpec.lean"
        meta_path = REPO_ROOT / "formal_kernels" / "KV252kBudgetSpec.json"
        self.assertTrue(spec_path.is_file())
        self.assertTrue(meta_path.is_file())
        lean_text = spec_path.read_text(encoding="utf-8")
        self.assertNotIn("sorry", lean_text)
        self.assertIn("theorem fp16_252k_q8_overflows_12gb", lean_text)
        self.assertIn("theorem hadamard_kv_unlocks_q8_experts", lean_text)
        self.assertIn("theorem q8_weights_plus_hadamard_kv_error_bound", lean_text)
        self.assertIn("theorem paged_kv_252k_conservation", lean_text)

        rep = plan_q8_252k_harness2(context_tokens=258048, hardware="desktop12")
        self.assertTrue(rep.ok, msg=f"Errors: {rep.errors}")
        self.assertFalse(rep.lean_has_sorry)
        self.assertEqual(rep.missing_theorems, [])
        self.assertFalse(rep.fp16_fits_vram)
        self.assertEqual(rep.fp16_vram_q8_slots, 0)
        self.assertTrue(rep.compressed_fits_vram)
        self.assertGreaterEqual(rep.vram_q8_slots, 40)
        self.assertGreaterEqual(rep.vram_ram_coverage_pct, 75.0)
        self.assertEqual(rep.vram_q8_slots + rep.ram_q8_slots + rep.ssd_q8_slots, 256)
        self.assertGreaterEqual(rep.harness_result.best.estimated_needle_recall, 0.98)

    def test_cli_plan_252k_and_phase_d_script_dry_run(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["plan-252k", "--context", "258048", "--hardware", "desktop12"])
        self.assertEqual(args.context, 258048)

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["plan-252k"])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("KV252kBudgetSpec: ok=True", out)
        self.assertIn("fits=False", out)
        self.assertIn("fits=True", out)

        script = REPO_ROOT / "scripts" / "bench_phase_d_q8_252k.py"
        proc = subprocess.run(
            [sys.executable, str(script), "--dry-run-plan"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn('"compressed_fits_vram": true', proc.stdout)
