"""Tests for Stage 10: Lean 4 Hadamard KV-cache spec and Harness² context optimizer."""

from __future__ import annotations

import contextlib
import io
import unittest
from pathlib import Path

from openquantum.cli import build_parser, main as cli_main
from openquantum.kv_cache_opt import (
    emit_rust_kv_hadamard_dot8_inline,
    optimize_kv_policy_harness2,
    verify_kv_hadamard_invariants,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestStage10KVCacheHadamard(unittest.TestCase):
    def test_kv_hadamard_lean_spec_and_oracle(self) -> None:
        spec_path = REPO_ROOT / "formal_kernels" / "KVCacheHadamardSpec.lean"
        meta_path = REPO_ROOT / "formal_kernels" / "KVCacheHadamardSpec.json"
        self.assertTrue(spec_path.is_file())
        self.assertTrue(meta_path.is_file())
        lean_text = spec_path.read_text(encoding="utf-8")
        self.assertNotIn("sorry", lean_text)
        self.assertIn("theorem dot4_fwht4_invariant", lean_text)
        self.assertIn("theorem dot8_fwht8_invariant", lean_text)
        self.assertIn("theorem dot4_quant_error_bound", lean_text)
        self.assertIn("theorem attention_argmax_preserved", lean_text)

        report = verify_kv_hadamard_invariants(spec_path)
        self.assertTrue(report.ok, msg=f"Errors: {report.errors}")
        self.assertFalse(report.lean_has_sorry)
        self.assertEqual(report.missing_theorems, [])
        self.assertLess(
            report.metrics["hadamard_3bit"].attn_l2_rel_error,
            report.metrics["naive_3bit"].attn_l2_rel_error,
        )
        self.assertGreaterEqual(report.metrics["hadamard_4bit"].needle_top1_recall, 0.93)
        self.assertGreaterEqual(
            report.metrics["hybrid_sink_recent_had3"].needle_top1_recall, 0.98
        )
        self.assertIn("oq_kv_hadamard_dot8_f32", emit_rust_kv_hadamard_dot8_inline())

    def test_harness2_kv_optimizer_long_context(self) -> None:
        res_8gb = optimize_kv_policy_harness2(
            model_kind="qwen4_35b",
            context_tokens=65536,
            hardware="laptop8",
            max_ctx_gb=0.60,
            min_recall=0.98,
        )
        self.assertTrue(res_8gb.best.fits_ctx_budget)
        self.assertGreaterEqual(res_8gb.best.compression_x, 3.8)
        self.assertLessEqual(res_8gb.best.compressed_ctx_gb, 0.60)
        self.assertGreaterEqual(res_8gb.best.extra_moe_slots_gained, 20)
        self.assertGreaterEqual(res_8gb.best.estimated_needle_recall, 0.98)
        self.assertTrue(res_8gb.best.policy.use_hadamard)
        self.assertGreater(res_8gb.candidates_rejected, 0)

        res_dense = optimize_kv_policy_harness2(
            model_kind="dense_32b",
            context_tokens=65536,
            hardware="desktop12",
            max_ctx_gb=2.80,
            min_recall=0.98,
        )
        self.assertTrue(res_dense.best.fits_ctx_budget)
        self.assertGreater(res_dense.baseline.fp16_ctx_gb, 10.0)
        self.assertGreater(res_dense.best.vram_saved_gb, 7.0)

    def test_cli_verify_and_optimize_kv(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["optimize-kv", "--context", "65536", "--hardware", "desktop12"])
        self.assertEqual(args.hardware, "desktop12")

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc1 = cli_main(["verify-kv", "--context", "65536", "--emit-rust"])
            rc2 = cli_main(["optimize-kv", "--context", "65536", "--hardware", "laptop8"])
        self.assertEqual(rc1, 0)
        self.assertEqual(rc2, 0)
        out = buf.getvalue()
        self.assertIn("KVCacheHadamardSpec: ok=True", out)
        self.assertIn("oq_kv_hadamard_dot8_f32", out)
        self.assertIn("MoE VRAM slots", out)
