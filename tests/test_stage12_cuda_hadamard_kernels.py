"""Stage 12 tests: CUDA + C99 Hadamard kernels (K4V4 KV + 3-bit MoE) & Windows-first build suite."""

from __future__ import annotations

import shutil
import subprocess
import unittest
from pathlib import Path

from openquantum.kv_cache_opt import verify_c_hadamard_oracle

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestStage12CudaHadamardKernels(unittest.TestCase):
    def test_cuda_and_windows_artifacts_match_magnitude_contracts(self) -> None:
        cuh = REPO_ROOT / "cuda_kernels" / "fwht_kv_hadamard.cuh"
        cu = REPO_ROOT / "cuda_kernels" / "fwht_kv_hadamard.cu"
        c_test = REPO_ROOT / "cuda_kernels" / "test_fwht_kv_cpu.c"
        ps1 = REPO_ROOT / "scripts" / "windows_openquantum_magnitude.ps1"
        sh = REPO_ROOT / "scripts" / "build_and_bench_openquantum_magnitude.sh"
        phase_b = REPO_ROOT / "scripts" / "bench_phase_b_magnitude.py"
        phase_e = REPO_ROOT / "scripts" / "run_phase_e_real8gb_bench.py"

        for path in (cuh, cu, c_test, ps1, sh, phase_b, phase_e):
            self.assertTrue(path.is_file(), f"Missing artifact: {path}")

        cuh_text = cuh.read_text(encoding="utf-8")
        # SplitMix64 constants must match magnitudedev/magnitude rht.cuh
        self.assertIn("0x9E3779B97F4A7C15ULL", cuh_text)
        self.assertIn("0xBF58476D1CE4E5B9ULL", cuh_text)
        self.assertIn("0x94D049BB133111EBULL", cuh_text)
        self.assertIn("fwht_256_forward_warp", cuh_text)
        self.assertIn("fwht_256_inverse_warp", cuh_text)

        cu_text = cu.read_text(encoding="utf-8")
        for kernel_name in (
            "kv_append_rotated_k4v4_kernel",
            "kv_decode_rotated_k4v4_kernel",
            "kv_decode_dense_fp16_ref_kernel",
            "kv_decode_affine_k8v4_ref_kernel",
            "moe_gemv_had3_kernel",
        ):
            self.assertIn(kernel_name, cu_text)

        ps1_text = ps1.read_text(encoding="utf-8")
        self.assertIn("magnitude-icn-base-windows-x64-msvc.tar.gz", ps1_text)
        self.assertIn('"quick", "cuda-bench", "build", "all"', ps1_text)
        self.assertIn("magnitude_laptop8_optimizer.patch", ps1_text)
        self.assertIn(r"inference\Cargo.toml", ps1_text)
        self.assertIn("magnitude-service-server", ps1_text)

        sh_text = sh.read_text(encoding="utf-8")
        self.assertIn("inference/Cargo.toml", sh_text)
        self.assertIn("magnitude-service-server", sh_text)

        win_wf = REPO_ROOT / ".github" / "workflows" / "build-windows-magnitude.yml"
        self.assertTrue(win_wf.is_file(), f"Missing workflow: {win_wf}")
        wf_text = win_wf.read_text(encoding="utf-8")
        self.assertIn("windows-latest", wf_text)
        self.assertIn("1.91.1", wf_text)
        self.assertIn("magnitude_laptop8_optimizer.patch", wf_text)
        self.assertIn("magnitude-service-server", wf_text)
        self.assertIn("inference\\Cargo.toml", wf_text)
        self.assertIn("openquantum-magnitude-win64-patched", wf_text)

        phase_b_text = phase_b.read_text(encoding="utf-8")
        self.assertIn('hasattr(os, "posix_fadvise")', phase_b_text)

        if shutil.which("bash") and not Path("C:/Windows").is_dir():
            res = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True, errors="replace")
            self.assertEqual(res.returncode, 0, res.stderr)

    def test_c99_hadamard_oracle_invariants_and_needle_recall(self) -> None:
        if not (shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")):
            self.skipTest("No C99 compiler available")

        metrics = verify_c_hadamard_oracle(REPO_ROOT)
        self.assertLess(metrics["involution_max_err"], 1e-5)
        self.assertLess(metrics["parseval_max_rel_err"], 1e-5)
        self.assertLess(metrics["dot_invariance_max_rel_err"], 1e-5)
        self.assertEqual(metrics["rotated_k4v4_needle_recall"], 1.0)
        self.assertLess(metrics["rotated_k4v4_mae"], metrics["naive_k4v4_mae"])
        self.assertLess(metrics["moe_hadamard_3bit_rel_l2"], metrics["moe_naive_3bit_rel_l2"])
        self.assertGreaterEqual(metrics["kv_compression_vs_fp16"], 3.2)
        self.assertGreaterEqual(metrics["kv_bandwidth_saved_vs_k8v4"], 0.33)


if __name__ == "__main__":
    unittest.main()
