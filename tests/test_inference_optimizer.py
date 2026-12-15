"""Tests for Stage 7: Laptop 8GB VRAM / 16GB RAM / NVMe MoE simulator & inference optimizer."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from openquantum.bench_verifier import BenchmarkVerifier, find_forbidden_python_imports
from openquantum.cli import build_parser
from openquantum.inference_loop import InferenceDiscoveryLoop, MockInferenceLLMClient
from openquantum.moe_sim import (
    HardwareProfile,
    Qwen4MoEModelSpec,
    evaluate_allocator_plan,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestInferenceOptimizer(unittest.TestCase):
    def test_strict_laptop_budget_and_ast_sandbox(self) -> None:
        profile = HardwareProfile.laptop_8gb_16gb_nvme()
        spec = Qwen4MoEModelSpec()

        bad_plan = {
            "hot_fraction": 0.90,
            "warm_fraction": 0.10,
            "hot_bpw": 4.0,
            "warm_bpw": 3.0,
            "cold_bpw": 2.0,
            "use_mtp": True,
            "use_cpu_cold_compute": False,
            "kv_8bit": True,
        }
        res = evaluate_allocator_plan(bad_plan, profile, spec)
        self.assertFalse(res.ok)
        self.assertIn("VRAM overflow", res.error)

        forbidden = find_forbidden_python_imports("import os\nfrom subprocess import run\n")
        self.assertEqual(forbidden, ["os", "subprocess"])

        bv = BenchmarkVerifier(target="allocator", profile=profile, model_spec=spec)
        metrics, _ = bv.verify("import os\ndef build_plan(p, m): return {}\n")
        self.assertFalse(metrics.ok)
        self.assertIn("Forbidden imports", metrics.error)

    def test_baselines_pass_benchmark_verifier(self) -> None:
        alloc_code = (
            REPO_ROOT / "challenges" / "inference" / "lamq_allocator_baseline.py"
        ).read_text(encoding="utf-8")
        alloc_m, _ = BenchmarkVerifier(target="allocator").verify(alloc_code)
        self.assertTrue(alloc_m.ok, alloc_m.error)
        self.assertLessEqual(alloc_m.vram_gb, 7.2)
        self.assertLessEqual(alloc_m.ram_gb, 9.2)

        pref_code = (
            REPO_ROOT / "challenges" / "inference" / "magnitude_prefetch_baseline.py"
        ).read_text(encoding="utf-8")
        pref_m, _ = BenchmarkVerifier(target="prefetch").verify(pref_code)
        self.assertTrue(pref_m.ok, pref_m.error)
        self.assertGreater(pref_m.tok_s, 0.0)

    def test_inference_loop_improves_allocator_and_prefetch(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            runs_dir = Path(tmpdir) / "runs"

            alloc_summary = InferenceDiscoveryLoop(
                target="allocator",
                baseline_path=REPO_ROOT / "challenges" / "inference" / "lamq_allocator_baseline.py",
                runs_dir=runs_dir,
                llm_client=MockInferenceLLMClient(target="allocator"),
                max_iters=3,
            ).run()
            self.assertEqual(alloc_summary.verified_count, 2)
            self.assertGreater(alloc_summary.best_score, alloc_summary.baseline_score)
            self.assertGreater(alloc_summary.best_tok_s, alloc_summary.baseline_tok_s)

            pref_summary = InferenceDiscoveryLoop(
                target="prefetch",
                baseline_path=REPO_ROOT / "challenges" / "inference" / "magnitude_prefetch_baseline.py",
                runs_dir=runs_dir,
                llm_client=MockInferenceLLMClient(target="prefetch"),
                max_iters=3,
            ).run()
            self.assertEqual(pref_summary.verified_count, 2)
            self.assertGreater(pref_summary.best_score, pref_summary.baseline_score)
            self.assertGreater(pref_summary.best_tok_s, pref_summary.baseline_tok_s)
            self.assertTrue((pref_summary.run_dir / "best.py").exists())
            traces = [
                json.loads(line)
                for line in (pref_summary.run_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(traces), 3)

    def test_cli_parses_stage7_commands(self) -> None:
        parser = build_parser()
        a1 = parser.parse_args(["bench-laptop", "--hardware", "laptop8"])
        self.assertEqual(a1.hardware, "laptop8")
        a2 = parser.parse_args(["optimize-llm", "--target", "allocator", "--dry-run", "--iters", "3"])
        self.assertEqual(a2.target, "allocator")
        self.assertTrue(a2.dry_run)


if __name__ == "__main__":
    unittest.main()
