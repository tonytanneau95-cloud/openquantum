"""Tests for Stage 8: 12 GB / 32 GB preset, Phase B mine-gpu, and Lean 4 Hadamard oracle."""

from __future__ import annotations

import contextlib
import io
import unittest
from pathlib import Path

from openquantum.bench_verifier import BenchmarkVerifier
from openquantum.cli import build_parser, main as cli_main
from openquantum.gpu_telemetry import mine_gpu_telemetry
from openquantum.hadamard_quant import (
    emit_rust_fwht8_inline,
    evaluate_moe_router_stability,
    verify_hadamard_quant_invariants,
)
from openquantum.moe_sim import HardwareProfile, Qwen4MoEModelSpec

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestStage8HadamardAndProfiles(unittest.TestCase):
    def test_desktop12_preset_and_verifier(self) -> None:
        p12 = HardwareProfile.from_preset("desktop12")
        self.assertEqual(p12.name, "desktop_12gb_32gb_nvme")
        self.assertEqual(p12.vram_budget_gb, 11.2)
        self.assertGreaterEqual(p12.ram_budget_gb, 24.0)
        with self.assertRaises(ValueError):
            HardwareProfile.from_preset("unknown_tier")

        pref_src = (
            REPO_ROOT / "challenges" / "inference" / "magnitude_prefetch_baseline.py"
        ).read_text(encoding="utf-8")
        metrics, _ = BenchmarkVerifier(
            target="prefetch",
            profile=p12,
            model_spec=Qwen4MoEModelSpec(),
        ).verify(pref_src)
        self.assertTrue(metrics.ok, msg=metrics.error)
        self.assertLessEqual(metrics.vram_gb, p12.vram_budget_gb)

    def test_mine_gpu_includes_phase_b2_winning_results(self) -> None:
        report = mine_gpu_telemetry(benchmarks_dir=REPO_ROOT / "benchmarks")
        self.assertGreaterEqual(report.benchmarks_scanned, 4)
        self.assertIsNotNone(report.magnitude)
        assert report.magnitude is not None
        self.assertTrue(report.magnitude.laptop8_vram_ok)
        self.assertGreaterEqual(report.magnitude.laptop8_warm_tok_s, 22.0)
        self.assertGreaterEqual(report.magnitude.laptop8_steady_tok_s, 25.0)
        self.assertGreater(report.magnitude.reference_tok_s, 100.0)
        self.assertIn("steady:", report.render_markdown())

    def test_hadamard_lean_spec_and_router_stability(self) -> None:
        spec_path = REPO_ROOT / "formal_kernels" / "HadamardQuantSpec.lean"
        meta_path = REPO_ROOT / "formal_kernels" / "HadamardQuantSpec.json"
        self.assertTrue(spec_path.is_file())
        self.assertTrue(meta_path.is_file())
        lean_text = spec_path.read_text(encoding="utf-8")
        self.assertNotIn("sorry", lean_text)
        self.assertIn("theorem fwht8_involution", lean_text)
        self.assertIn("theorem router_pair_order_preserved", lean_text)

        report = verify_hadamard_quant_invariants(spec_path, bits=3)
        self.assertTrue(report.ok, msg=f"Errors: {report.errors}")
        self.assertFalse(report.lean_has_sorry)
        self.assertEqual(report.missing_theorems, [])
        self.assertLess(report.hadamard.l2_rel_error, report.naive.l2_rel_error)
        self.assertGreater(report.hadamard.topk_overlap_rate, report.naive.topk_overlap_rate)
        self.assertGreaterEqual(report.protected_q8.topk_overlap_rate, 0.99)

        st4 = evaluate_moe_router_stability(bits=4)
        self.assertLess(st4["hadamard"].l2_rel_error, st4["naive"].l2_rel_error)
        self.assertIn("pub fn oq_fwht8_f32", emit_rust_fwht8_inline())

    def test_cli_verify_hadamard_and_desktop12(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["bench-laptop", "--hardware", "desktop12"])
        self.assertEqual(args.hardware, "desktop12")

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["verify-hadamard", "--bits", "3", "--emit-rust"])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("HadamardQuantSpec: ok=True", out)
        self.assertIn("oq_fwht8_f32", out)
