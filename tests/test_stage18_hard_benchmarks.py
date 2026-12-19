"""Stage 18 tests: Non-saturated hard benchmark graders (AIME24, MATH-500, MMLU-Pro, HumanEval+) and dry-run A/B."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import run_hard_benchmarks_ab as hb  # noqa: E402


class TestStage18HardBenchmarks(unittest.TestCase):
    def test_aime_math_mmlu_graders(self) -> None:
        self.assertEqual(hb.grade_aime_answer(r"Therefore \boxed{042}.", "42"), (True, "42"))
        self.assertEqual(hb.grade_aime_answer("Final Answer: 204", "204"), (True, "204"))
        self.assertFalse(hb.grade_aime_answer(r"\boxed{205}", "204")[0])

        self.assertTrue(
            hb.grade_math_answer(
                r"Answer: \boxed{\left( 3, \frac{\pi}{2} \right)}",
                r"\left( 3, \frac{\pi}{2} \right)",
            )[0]
        )
        self.assertTrue(hb.grade_math_answer(r"We get \boxed{\dfrac{6}{8}}", r"\frac{3}{4}")[0])
        self.assertTrue(hb.grade_math_answer(r"\boxed{0.75}", "3/4")[0])
        self.assertFalse(hb.grade_math_answer(r"\boxed{5}", "4")[0])

        self.assertEqual(hb.grade_mmlu_pro_answer(r"Reasoning... \boxed{I}", "I", 10), (True, "I"))
        self.assertEqual(hb.grade_mmlu_pro_answer("The answer is (G)", "G", 10), (True, "G"))
        self.assertFalse(hb.grade_mmlu_pro_answer("The answer is (A)", "G", 10)[0])

    def test_humaneval_plus_runner_distinguishes_base_vs_plus(self) -> None:
        task = {
            "prompt": 'def add(a: int, b: int) -> int:\n    """Add two ints."""\n',
            "entry_point": "add",
            "canonical_solution": "    return a + b\n",
            "test": "def check(c):\n    assert c(1, 2) == 3\n",
            "base_input": [[1, 2]],
            "plus_input": [[10, -3], [0, 0]],
            "atol": 0,
        }
        self.assertEqual(hb.run_humaneval_plus_tests(task, "def add(a, b):\n    return a + b\n")[:2], (True, True))
        self.assertEqual(hb.run_humaneval_plus_tests(task, "def add(a, b):\n    return 3\n")[:2], (True, False))

    def test_dry_run_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "hard_ab.json"
            rc = hb.main(["--dry-run", "--out", str(out_path)])
            self.assertEqual(rc, 0)
            payload = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(len(payload["engines"]), 3)
            self.assertEqual(len(payload["paired_comparisons"]), 2)
            for comp in payload["paired_comparisons"]:
                self.assertIn("aime24", comp["suites"])
                self.assertIn("math500_hard", comp["suites"])
                self.assertIn("mmlu_pro", comp["suites"])
                self.assertIn("humaneval_plus", comp["suites"])
                self.assertEqual(comp["suites"]["aime24"]["mcnemar_exact_p"], 1.0)

    def test_evaluators_call_generate_with_stats(self) -> None:
        from openquantum.llm import LLMResponse

        class _FakeClient:
            def __init__(self, reply: str) -> None:
                self._reply = reply

            def generate_with_stats(self, system_prompt: str, user_prompt: str, max_tokens: int | None = None):
                return (
                    LLMResponse(content=self._reply, prompt_tokens=10, completion_tokens=20, model="mock"),
                    {"wall_s": 0.5, "completion_tokens": 20, "predicted_per_second": 11.5},
                )

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "c.json"
            ckpt: dict = {}
            r1 = hb.evaluate_aime24(_FakeClient(r"\boxed{42}"), [{"task_id": "a0", "problem": "p", "gold": "42"}], "arm", 64, ckpt, ckpt_path)
            self.assertEqual(r1["passed"], 1)
            r2 = hb.evaluate_math500(_FakeClient(r"\boxed{3/4}"), [{"task_id": "m0", "subject": "Alg", "level": 5, "problem": "p", "gold": r"\frac{3}{4}"}], "arm", 64, ckpt, ckpt_path)
            self.assertEqual(r2["passed"], 1)
            r3 = hb.evaluate_mmlu_pro(_FakeClient(r"\boxed{C}"), [{"task_id": "q0", "category": "math", "question": "q", "options": ["a", "b", "c"], "gold": "C"}], "arm", 64, ckpt, ckpt_path)
            self.assertEqual(r3["passed"], 1)
            he_task = {
                "task_id": "HumanEval/0",
                "prompt": "def f(x):\n",
                "entry_point": "f",
                "canonical_solution": "    return x + 1\n",
                "test": "def check(c): assert c(1) == 2",
                "base_input": [[1]],
                "plus_input": [[5]],
                "atol": 0,
            }
            r4 = hb.evaluate_humaneval_plus(_FakeClient("```python\ndef f(x):\n    return x + 1\n```"), [he_task], "arm", 64, ckpt, ckpt_path)
            self.assertEqual(r4["passed"], 1)


if __name__ == "__main__":
    unittest.main()
