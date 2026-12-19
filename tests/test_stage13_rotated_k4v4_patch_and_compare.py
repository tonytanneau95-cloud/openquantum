"""Stage 13/14 tests: Hadamard Rotated K4/V4 CUDA patch, workflow toggle, and Win-vs-Linux comparator."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from compare_windows_vs_linux_8gb import build_comparison_markdown  # noqa: E402


class TestStage13RotatedK4V4PatchAndCompare(unittest.TestCase):
    def test_hadamard_rotated_k4v4_patch_and_workflow_toggle(self) -> None:
        patch_path = REPO_ROOT / "patches" / "magnitude_hadamard_rotated_k4v4.patch"
        self.assertTrue(patch_path.is_file(), f"Missing patch: {patch_path}")
        patch_text = patch_path.read_text(encoding="utf-8")

        self.assertIn("inference/engine/kernels/kernels/attention.seismic", patch_text)
        self.assertIn("inference/engine/kernels/kernels/cuda/lib/attention/attention.cuh", patch_text)
        self.assertIn("inference/engine/kernels/kernels/cuda/lib/attention/history.cuh", patch_text)
        self.assertIn("AFFINE_KEY_BITS = 4", patch_text)
        self.assertIn("rht::fwht_256_warp", patch_text)
        self.assertIn("SEISMIC_CONST_AFFINE_KEY_BITS", patch_text)
        self.assertIn("KEY_BITS == 4", patch_text)

        wf_text = (REPO_ROOT / ".github" / "workflows" / "build-windows-magnitude.yml").read_text(
            encoding="utf-8"
        )
        self.assertIn("enable_hadamard_k4v4", wf_text)
        self.assertIn("magnitude_hadamard_rotated_k4v4.patch", wf_text)
        self.assertIn("openquantum-magnitude-win64-patched-k4v4", wf_text)

        ps1_text = (REPO_ROOT / "scripts" / "windows_openquantum_magnitude.ps1").read_text(
            encoding="utf-8"
        )
        self.assertIn("EnableHadamardK4V4", ps1_text)
        self.assertIn("magnitude_hadamard_rotated_k4v4.patch", ps1_text)

        sh_text = (REPO_ROOT / "scripts" / "build_and_bench_openquantum_magnitude.sh").read_text(
            encoding="utf-8"
        )
        self.assertIn("ENABLE_HADAMARD_K4V4", sh_text)
        self.assertIn("magnitude_hadamard_rotated_k4v4.patch", sh_text)

        if shutil.which("bash") and not Path("C:/Windows").is_dir():
            res = subprocess.run(
                ["bash", "-n", str(REPO_ROOT / "scripts" / "build_and_bench_openquantum_magnitude.sh")],
                capture_output=True,
                text=True,
                errors="replace",
            )
            self.assertEqual(res.returncode, 0, res.stderr)

    def test_compare_windows_vs_linux_8gb_script_and_deltas(self) -> None:
        md_linux_only = build_comparison_markdown(REPO_ROOT / "benchmarks")
        self.assertIn("laptop8_plain_warm_ram", md_linux_only)
        self.assertIn("needle_96k_in_128k", md_linux_only)
        self.assertIn("14.16", md_linux_only)
        self.assertIn("4.73", md_linux_only)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for fname in (
                "vastai_rtx4060ti_8gb_real_magnitude.json",
                "vastai_rtx4060ti_8gb_needle_kv.json",
            ):
                shutil.copy2(REPO_ROOT / "benchmarks" / fname, tmp_dir / fname)

            (tmp_dir / "windows_rtx_8gb_real_magnitude.json").write_text(
                json.dumps(
                    {
                        "gpu": "NVIDIA GeForce RTX 4060 Laptop 8GB (Windows)",
                        "results": [
                            {
                                "name": "laptop8_plain_warm_ram",
                                "overall_decode_tok_s": 16.997,
                                "peak_vram_gb": 6.85,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (tmp_dir / "windows_rtx_8gb_needle_kv.json").write_text(
                json.dumps(
                    {
                        "benchmark_type": "real8gb_needle_kv",
                        "gpu": "NVIDIA GeForce RTX 4060 Laptop 8GB (Windows)",
                        "results": [
                            {
                                "name": "needle_96k_in_128k",
                                "predicted_per_second": 7.101,
                                "needle_found": True,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            md_both = build_comparison_markdown(tmp_dir)
            self.assertIn("+20.0%", md_both)
            self.assertIn("+50.0%", md_both)
            self.assertIn("7.10 (PASS)", md_both)


if __name__ == "__main__":
    unittest.main()
