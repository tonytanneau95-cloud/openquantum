"""Stage 16 tests: real Lean 4 compilation, L2 per-head vs full-model honesty, clean leaderboard, and real vendor/harness2 adapter."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from openquantum.clifford_sim import evaluate_hybrid_256k_l2_plan
from openquantum.real_harness2_adapter import apply_harness_file_edits, parse_file_edits

REPO_ROOT = Path(__file__).resolve().parent.parent


def _find_lean_binary() -> str | None:
    found = shutil.which("lean")
    if found:
        return found
    for cand in (
        Path.home() / ".elan/toolchains/leanprover--lean4---v4.20.0/bin/lean",
        Path.home() / ".elan/bin/lean",
    ):
        if cand.is_file():
            return str(cand)
    return None


class TestStage16RealLeanAndHarness2(unittest.TestCase):
    def test_real_lean4_compiles_all_formal_kernels(self) -> None:
        kernel_files = sorted((REPO_ROOT / "formal_kernels").glob("*.lean"))
        self.assertEqual(
            [p.name for p in kernel_files],
            [
                "Dequant3BitSpec.lean",
                "HadamardQuantSpec.lean",
                "KV252kBudgetSpec.lean",
                "KVCacheHadamardSpec.lean",
                "TurboQuantLloyd3Spec.lean",
            ],
        )
        kv_txt = (REPO_ROOT / "formal_kernels" / "KVCacheHadamardSpec.lean").read_text(encoding="utf-8")
        self.assertIn("clifford_k2_256k_two_kv_heads_exceeds_l2_32mb", kv_txt)
        for p in kernel_files:
            txt = p.read_text(encoding="utf-8")
            self.assertNotIn("sorry", txt)
            self.assertNotIn("axiom ", txt)

        lean_bin = _find_lean_binary()
        if lean_bin is not None:
            for p in kernel_files:
                proc = subprocess.run([lean_bin, str(p)], capture_output=True, text=True, timeout=60)
                self.assertEqual(
                    proc.returncode,
                    0,
                    f"Real Lean 4 failed on {p.name}:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
                )
                self.assertNotIn("warning:", proc.stdout + proc.stderr)

    def test_l2_cache_per_head_vs_full_model_honesty(self) -> None:
        plan = evaluate_hybrid_256k_l2_plan(context_tokens=262144)
        self.assertTrue(plan.fits_32mb_l2_cache)
        self.assertLess(plan.cold_key_l2_footprint_mb, 32.0)
        self.assertGreater(plan.per_layer_2_kv_heads_mb, 32.0)
        self.assertGreater(plan.full_model_keys_2bit_mb, 100.0)
        self.assertFalse(plan.full_model_keys_fit_32mb_l2)

    def test_leaderboard_clean_and_readme_honest(self) -> None:
        results = json.loads((REPO_ROOT / "leaderboard" / "results.json").read_text(encoding="utf-8"))
        self.assertFalse(any("Toffoli4T" in str(r.get("challenge")) for r in results))
        lb_md = (REPO_ROOT / "leaderboard" / "LEADERBOARD.md").read_text(encoding="utf-8")
        self.assertNotIn("Toffoli4T", lb_md)

        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        for expected in ("QuaRot", "SpinQuant", "KIVI", "google-research/harness2", "RULER-like"):
            self.assertIn(expected, readme)

    def test_real_harness2_adapter_helpers_and_live_vendor_dryrun(self) -> None:
        sample = (
            'Note:\n'
            '<file path="scripts/summarize.py">print("ok")\n</file>\n'
            '<file path="../escape.py">bad</file>\n'
            '<file path="/etc/passwd">bad</file>\n'
        )
        edits = parse_file_edits(sample)
        self.assertEqual(list(edits.keys()), ["scripts/summarize.py"])
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            written = apply_harness_file_edits(root, edits)
            self.assertEqual(written, ["scripts/summarize.py"])
            self.assertEqual((root / "scripts/summarize.py").read_text(encoding="utf-8"), 'print("ok")')

        vendor_py = REPO_ROOT / "vendor" / "harness2" / ".venv" / "bin" / "python"
        if vendor_py.is_file():
            with tempfile.TemporaryDirectory() as td:
                proc = subprocess.run(
                    [
                        str(vendor_py),
                        str(REPO_ROOT / "scripts" / "run_real_harness2_local.py"),
                        "--dry-run",
                        "--k",
                        "1",
                        "--mode",
                        "parallel",
                        "--out",
                        td,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
                out_json = json.loads((Path(td) / "real_harness2_workspace.json").read_text(encoding="utf-8"))
                self.assertTrue(out_json["google_harness2_official"])
                self.assertEqual(out_json["done"], 2)
                self.assertEqual(out_json["failed"], 0)
                self.assertEqual(out_json["tasks"][0]["library_entries_before"]["agg"], 0)
                self.assertEqual(out_json["tasks"][1]["library_entries_before"]["agg"], 1)


if __name__ == "__main__":
    unittest.main()
