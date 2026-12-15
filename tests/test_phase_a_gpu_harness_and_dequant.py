"""Tests for Phase A: real-GPU telemetry mining, GPU Harness², and 3-bit dequant formal spec."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from openquantum.cli import build_parser, main as cli_main
from openquantum.dequant_oracle import (
    dot8_scaled,
    emit_cuda_dequant3_inline,
    emit_rust_dequant3_inline,
    pack8_u3,
    verify_dequant3_invariants,
)
from openquantum.gpu_telemetry import mine_gpu_telemetry, parse_magnitude_logs
from openquantum.harness2 import MockGpuProposerLLM, evolve_gpu_harness

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestPhaseAGpuHarnessAndDequant(unittest.TestCase):
    def test_mine_gpu_telemetry_on_real_runpod_benchmarks(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            logs_dir = Path(tmpdir) / "logs"
            logs_dir.mkdir()
            (logs_dir / "mag.log").write_text(
                "\n".join(
                    [
                        "expert landings (req 1): demand 8: read 1.000 ms (mean of 328), queued 24.5 ms; hinted 0: read 0.000 ms",
                        "expert proactive prefill (req 1): issued=0 adopted=0 evicted=42 unused=3 evicted_reread=19 evicted_reread_bytes=19922944",
                        "expert dma phases (req 1): b_wait_ms=32.126 b_issue_ms=24.778 sig_ms=0.109",
                        "expert decode timeline (req 1): ce_tail_file_ms=8.755 ce_tail_ram_ms=0.000 reactor_file=40 reactor_ram=0",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            lm = parse_magnitude_logs([logs_dir / "mag.log"])
            self.assertEqual(lm.demand_landings, 8)
            self.assertEqual(lm.hinted_landings, 0)
            self.assertEqual(lm.evicted_reread, 19)
            self.assertEqual(lm.reactor_file_total, 40)
            self.assertAlmostEqual(lm.b_wait_ms_mean, 32.126)

            report = mine_gpu_telemetry(
                benchmarks_dir=REPO_ROOT / "benchmarks",
                logs_dir=logs_dir,
                vram_budget_gb=7.2,
            )
            self.assertGreaterEqual(report.benchmarks_scanned, 2)
            self.assertIsNotNone(report.lamq)
            self.assertIsNotNone(report.magnitude)
            assert report.lamq is not None and report.magnitude is not None
            self.assertGreater(report.lamq.best_overall_tok_s, report.lamq.baseline_cold_tok_s)
            self.assertGreater(report.lamq.ssd_io_reduction_x, 5.0)
            self.assertTrue(report.magnitude.laptop8_vram_ok)
            self.assertGreater(report.magnitude.reference_tok_s, 100.0)
            self.assertTrue(any("evicted_reread" in b for b in report.bottlenecks))
            self.assertTrue(any("MoESideGEMV" in m for m in report.recommended_mutations))

    def test_evolve_gpu_harness_and_inference_loop_hook(self) -> None:
        report = mine_gpu_telemetry(benchmarks_dir=REPO_ROOT / "benchmarks")
        with tempfile.TemporaryDirectory() as tmpdir:
            harness_dir = Path(tmpdir) / "harness"
            cfg, entry = evolve_gpu_harness(
                report=report,
                harness_dir=harness_dir,
                proposer_llm=MockGpuProposerLLM(),
                target="prefetch",
                hardware="laptop8",
                probe_iters=3,
                dry_run=True,
            )
            self.assertTrue(entry.adopted)
            self.assertGreater(entry.probe_score, entry.baseline_score)
            self.assertGreaterEqual(cfg.version, 2)
            self.assertTrue((harness_dir / "gpu_active_harness.json").exists())
            lib = json.loads((harness_dir / "gpu_experience_library.json").read_text(encoding="utf-8"))
            self.assertEqual(len(lib), 1)
            self.assertTrue(lib[0]["adopted"])

    def test_dequant3_lean_spec_and_exhaustive_oracle(self) -> None:
        spec_path = REPO_ROOT / "formal_kernels" / "Dequant3BitSpec.lean"
        spec_meta = REPO_ROOT / "formal_kernels" / "Dequant3BitSpec.json"
        self.assertTrue(spec_path.is_file())
        self.assertTrue(spec_meta.is_file())

        lean_text = spec_path.read_text(encoding="utf-8")
        self.assertNotIn("sorry", lean_text)
        self.assertIn("theorem decodeLaneFast_eq_ref", lean_text)
        self.assertIn("theorem dot8_no_int32_overflow", lean_text)

        report = verify_dequant3_invariants(spec_path)
        self.assertTrue(report.ok, msg=f"Errors: {report.errors}")
        self.assertFalse(report.lean_has_sorry)
        self.assertEqual(report.max_abs_scaled, 1020)
        self.assertLessEqual(report.max_abs_dot8, 1_044_480)

        w = pack8_u3([0, 1, 2, 3, 4, 5, 6, 7])
        self.assertEqual(dot8_scaled(w, 1, 0, [1] * 8), sum([-4, -3, -2, -1, 0, 1, 2, 3]))
        self.assertIn("__device__", emit_cuda_dequant3_inline())
        self.assertIn("pub fn oq_dot8_u3_i8", emit_rust_dequant3_inline())

    def test_cli_parses_and_runs_mine_gpu_and_verify_dequant(self) -> None:
        parser = build_parser()
        args_mg = parser.parse_args(["mine-gpu", "--dry-run", "--evolve"])
        self.assertTrue(args_mg.evolve)
        args_vd = parser.parse_args(["verify-dequant", "--emit-cuda", "--emit-rust"])
        self.assertTrue(args_vd.emit_cuda)
        self.assertTrue(args_vd.emit_rust)

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["verify-dequant", "--emit-rust"])
        self.assertEqual(rc, 0)
        self.assertIn("Dequant3BitSpec: ok=True", buf.getvalue())
        self.assertIn("oq_dot8_u3_i8", buf.getvalue())
