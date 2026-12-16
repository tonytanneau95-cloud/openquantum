"""Stage 14 tests: Double-Hadamard Clifford proofs, Clifford 2-bit simulator, C99 oracle, and K2/V4 G64 patch."""

from __future__ import annotations

import shutil
import subprocess
import sys
import unittest
from pathlib import Path

from openquantum.clifford_sim import (
    double_clifford_forward,
    evaluate_hybrid_256k_l2_plan,
    verify_clifford_k2_invariants,
)
from openquantum.kv_cache_opt import verify_c_hadamard_oracle

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestStage14CliffordK2V4(unittest.TestCase):
    def test_clifford_lean_spec_oracle_and_256k_l2_plan(self) -> None:
        rep = verify_clifford_k2_invariants(context_tokens=262144, num_candidates=8)
        self.assertTrue(rep.ok, rep.errors)
        self.assertFalse(rep.lean_has_sorry)
        self.assertEqual(rep.missing_theorems, [])
        self.assertEqual(rep.double_clifford_oracle_cases, 1000)

        naive = rep.calibration.metrics["naive_2bit_g64"]
        cliff2 = rep.calibration.metrics["double_clifford_2bit_g64"]
        self.assertLess(cliff2.mean_coherence, naive.mean_coherence)
        self.assertLess(cliff2.attn_l2_rel_error, naive.attn_l2_rel_error)
        self.assertGreaterEqual(cliff2.needle_top1_recall, 0.95)

        plan = evaluate_hybrid_256k_l2_plan(context_tokens=262144)
        self.assertTrue(plan.fits_32mb_l2_cache)
        self.assertLess(plan.cold_key_l2_footprint_mb, 32.0)
        self.assertGreater(plan.compression_k2v4_vs_fp16, 4.0)
        self.assertGreater(plan.compression_k2v2_vs_fp16, 6.0)

        # Direct inner-product invariance on 256-dim random vector with outlier spike
        q = [((i % 7) - 3) * 0.25 for i in range(256)]
        k = [((i % 5) - 2) * 0.2 for i in range(256)]
        k[0] = 18.0
        k[128] = -16.0
        dot_raw = sum(a * b for a, b in zip(q, k))
        qd = double_clifford_forward(q, seed1=42, seed2=1337)
        kd = double_clifford_forward(k, seed1=42, seed2=1337)
        dot_rot = sum(a * b for a, b in zip(qd, kd))
        self.assertAlmostEqual(dot_rot, dot_raw, places=6)

    def test_cli_verify_clifford_and_c99_double_clifford(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "openquantum", "verify-clifford", "--context", "262144", "--candidates", "4"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertIn("CliffordK2Spec: ok=True", proc.stdout)
        self.assertIn("single_head<32MB_L2=True", proc.stdout)
        self.assertIn("fits_32MB_L2=False", proc.stdout)

        if shutil.which("cc") or shutil.which("gcc") or shutil.which("clang"):
            metrics = verify_c_hadamard_oracle(REPO_ROOT)
            self.assertLess(metrics["clifford_dot_err"], 1e-4)
            self.assertEqual(metrics["clifford_k2_needle_recall"], 1.0)
            self.assertGreater(metrics["clifford_k2_mae_reduction_pct"], 10.0)

    def test_clifford_k2v4_patch_and_256k_artifacts(self) -> None:
        patch_path = REPO_ROOT / "patches" / "magnitude_hadamard_clifford_k2v4.patch"
        self.assertTrue(patch_path.is_file())
        pt = patch_path.read_text(encoding="utf-8")
        for needle in (
            "const AFFINE_GROUP = 64",
            "const AFFINE_KEY_BITS = 2",
            "const AFFINE_VALUE_BITS = 4",
            "oq_maybe_clifford256",
            "chunk_2bit_half",
            "KEY_BITS == 2",
            "if GROUP == 32 && group_width == GROUP",
        ):
            self.assertIn(needle, pt)

        cu = (REPO_ROOT / "cuda_kernels" / "fwht_kv_hadamard.cu").read_text(encoding="utf-8")
        self.assertIn("262144", cu)
        phase_e = (REPO_ROOT / "scripts" / "run_phase_e_real8gb_bench.py").read_text(encoding="utf-8")
        self.assertIn("needle_192k_in_256k", phase_e)
        win_wf = (REPO_ROOT / ".github" / "workflows" / "build-windows-magnitude.yml").read_text(encoding="utf-8")
        self.assertIn("enable_clifford_k2v4", win_wf)


if __name__ == "__main__":
    unittest.main()
