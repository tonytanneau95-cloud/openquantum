"""Stage 15 tests: standardized GSM8K, HumanEval, RULER A/B runner and McNemar stats."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import run_standard_benchmarks_ab as std_ab  # noqa: E402


class TestStage15StandardBenchmarks(unittest.TestCase):
    def test_gsm8k_extraction_and_decimal_equality(self) -> None:
        self.assertEqual(std_ab.extract_gsm8k_number("Step 1...\n#### $1,200"), "1200")
        self.assertEqual(std_ab.extract_gsm8k_number(r"Therefore \boxed{42.0}"), "42.0")
        self.assertEqual(std_ab.extract_gsm8k_number("Wait $99, the final answer is: -17.5."), "-17.5")
        self.assertEqual(std_ab.extract_gsm8k_number("Total profit was 305 dollars"), "305")
        self.assertIsNone(std_ab.extract_gsm8k_number("No digits here at all"))

        self.assertTrue(std_ab.gsm8k_numbers_equal("42.0", "42"))
        self.assertTrue(std_ab.gsm8k_numbers_equal("1,200", "1200"))
        self.assertFalse(std_ab.gsm8k_numbers_equal(None, "42"))
        self.assertFalse(std_ab.gsm8k_numbers_equal("not-a-num", "42"))

    def test_humaneval_assembly_verification_no_leak_and_timeout(self) -> None:
        prompt = (
            "from typing import List\n\n"
            "def sum_pos(nums: List[int]) -> int:\n"
            "    \"\"\"Sum positives.\"\"\"\n"
        )
        test_code = (
            "def check(candidate):\n"
            "    secret_assert_marker = 987654321\n"
            "    assert candidate([1, -2, 3]) == 4, f'mismatch {secret_assert_marker}'\n"
        )

        # Full-def completion prepends missing `from typing import List` header.
        full_prog = std_ab.assemble_humaneval_program(
            prompt,
            "```python\ndef sum_pos(nums: List[int]) -> int:\n    return sum(x for x in nums if x > 0)\n```",
            "sum_pos",
        )
        self.assertIn("from typing import List", full_prog)
        ok, err = std_ab.verify_humaneval_program(full_prog, test_code, "sum_pos")
        self.assertTrue(ok, err)
        self.assertEqual(err, "")

        # Body-only unindented completion gets properly indented under prompt.
        body_prog = std_ab.assemble_humaneval_program(prompt, "return sum(x for x in nums if x > 0)", "sum_pos")
        ok_body, err_body = std_ab.verify_humaneval_program(body_prog, test_code, "sum_pos")
        self.assertTrue(ok_body, err_body)

        # Failing test must NOT leak `test_code` lines into sanitized error.
        bad_prog = std_ab.assemble_humaneval_program(prompt, "return 0", "sum_pos")
        ok_bad, err_bad = std_ab.verify_humaneval_program(bad_prog, test_code, "sum_pos")
        self.assertFalse(ok_bad)
        self.assertTrue(err_bad.startswith("AssertionError"))
        self.assertNotIn("secret_assert_marker", err_bad)
        self.assertNotIn("candidate([1, -2, 3])", err_bad)

        # Infinite loop triggers clean timeout error.
        loop_prog = std_ab.assemble_humaneval_program(prompt, "while True:\n    pass", "sum_pos")
        ok_loop, err_loop = std_ab.verify_humaneval_program(loop_prog, test_code, "sum_pos", timeout_s=0.3)
        self.assertFalse(ok_loop)
        self.assertIn("TimeoutExpired", err_loop)

    def test_ruler_tasks_pass_and_fail(self) -> None:
        tasks = std_ab.build_ruler_tasks(filler_lines=25, context_tier=32768, trials=1)
        self.assertEqual(len(tasks), 4)
        mock = std_ab.MockStandardBenchmarkClient("Stock")
        for task in tasks:
            resp, _ = mock.generate_with_stats(task["system"], task["user"])
            ok, err = task["verifier"](resp.content)
            self.assertTrue(ok, f"{task['task_id']} failed: {err}")

            ok_bad, _ = task["verifier"]("completely wrong answer xyz 000")
            self.assertFalse(ok_bad, f"{task['task_id']} unexpectedly accepted wrong answer")

    def test_mcnemar_and_paired_comparison_and_logprobs_probe(self) -> None:
        self.assertEqual(std_ab.mcnemar_exact_p(0, 0), 1.0)
        self.assertAlmostEqual(std_ab.mcnemar_exact_p(5, 0), 0.0625, places=6)
        self.assertAlmostEqual(std_ab.mcnemar_exact_p(3, 3), 1.0, places=6)

        stock = {
            "label": "Stock",
            "suites": {
                "gsm8k": {
                    "mean_decode_tok_s": 15.0,
                    "tasks": [
                        {"task_id": "g0", "passed": True},
                        {"task_id": "g1", "passed": True},
                        {"task_id": "g2", "passed": False},
                        {"task_id": "g3", "passed": True},
                    ],
                },
                "humaneval": {
                    "mean_decode_tok_s": 16.0,
                    "tasks": [
                        {"task_id": "h0", "oneshot_passed": True, "harness2_passed": True},
                        {"task_id": "h1", "oneshot_passed": False, "harness2_passed": True},
                    ],
                },
            },
        }
        cand = {
            "label": "Clifford",
            "suites": {
                "gsm8k": {
                    "mean_decode_tok_s": 21.0,
                    "tasks": [
                        {"task_id": "g0", "passed": True},
                        {"task_id": "g1", "passed": False},
                        {"task_id": "g2", "passed": True},
                        {"task_id": "g3", "passed": True},
                    ],
                },
                "humaneval": {
                    "mean_decode_tok_s": 22.0,
                    "tasks": [
                        {"task_id": "h0", "oneshot_passed": True, "harness2_passed": True},
                        {"task_id": "h1", "oneshot_passed": True, "harness2_passed": True},
                    ],
                },
            },
        }
        comp = std_ab.compute_paired_comparison(stock, cand)
        gsm = comp["suites"]["gsm8k"]
        self.assertEqual(gsm["both_pass"], 2)
        self.assertEqual(gsm["stock_only"], 1)
        self.assertEqual(gsm["arm_only"], 1)
        self.assertEqual(gsm["mcnemar_p"], 1.0)
        self.assertEqual(gsm["decode_speedup_pct"], 40.0)

        he1 = comp["suites"]["humaneval_oneshot"]
        self.assertEqual(he1["stock_rate"], 0.5)
        self.assertEqual(he1["arm_rate"], 1.0)
        self.assertEqual(he1["arm_only"], 1)

        # OpenAPI logprobs probe
        unsupported = std_ab.probe_logprobs_capability(
            {
                "paths": {"/v1/chat/completions": {}},
                "components": {"schemas": {"ChatCompletionRequest": {"properties": {"model": {}, "messages": {}}}}},
            }
        )
        self.assertFalse(unsupported["supported"])
        supported = std_ab.probe_logprobs_capability(
            {
                "paths": {"/v1/completions": {}, "/v1/chat/completions": {}},
                "components": {
                    "schemas": {
                        "ChatCompletionRequest": {"properties": {"model": {}}},
                        "CompletionRequest": {"properties": {"echo": {}, "logprobs": {}}},
                    }
                },
            }
        )
        self.assertTrue(supported["supported"])

    def test_dry_run_end_to_end_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "std_bench.json"
            rc = std_ab.main(
                [
                    "--dry-run",
                    "--ruler-contexts",
                    "32768",
                    "--ruler-trials",
                    "1",
                    "--out",
                    str(out_path),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(out_path.exists())
            ckpt_path = Path(f"{out_path}.ckpt.json")
            self.assertTrue(ckpt_path.exists())

            data = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(len(data["engines"]), 2)
            self.assertEqual(len(data["paired_comparisons"]), 1)
            stock, cliff = data["engines"]
            self.assertEqual(stock["suites"]["gsm8k"]["passed"], 3)
            self.assertEqual(cliff["suites"]["gsm8k"]["passed"], 2)
            self.assertEqual(cliff["suites"]["humaneval"]["oneshot_passed"], 2)
            self.assertEqual(cliff["suites"]["humaneval"]["harness2_passed"], 3)
            self.assertEqual(cliff["suites"]["ruler_32768"]["passed"], 4)

            # Corrupt output file slightly and verify --resume reloads all cached tasks cleanly.
            out_path.unlink()
            rc_res = std_ab.main(
                [
                    "--dry-run",
                    "--resume",
                    "--ruler-contexts",
                    "32768",
                    "--ruler-trials",
                    "1",
                    "--out",
                    str(out_path),
                ]
            )
            self.assertEqual(rc_res, 0)
            resumed = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(resumed["engines"][1]["suites"]["gsm8k"]["passed"], 2)
            self.assertEqual(resumed["engines"][1]["suites"]["humaneval"]["harness2_passed"], 3)


if __name__ == "__main__":
    unittest.main()
