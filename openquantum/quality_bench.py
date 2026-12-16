"""Deterministic verifiable quality benchmark tasks for local quantized LLMs."""

from __future__ import annotations

import ast
import subprocess
import sys
import time
from dataclasses import asdict, dataclass

_ALLOWED_IMPORTS = frozenset(
    {
        "collections",
        "dataclasses",
        "functools",
        "heapq",
        "itertools",
        "math",
        "re",
        "typing",
    }
)
_FORBIDDEN_CALLS = frozenset(
    {
        "__import__",
        "compile",
        "delattr",
        "eval",
        "exec",
        "getattr",
        "globals",
        "locals",
        "open",
        "setattr",
    }
)


@dataclass(frozen=True)
class QualityTask:
    """A practical programming/math/AI task with deterministic subprocess verification."""

    task_id: str
    domain: str
    title: str
    prompt: str
    test_suite: str
    tactic_hint: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class TaskVerification:
    """Result of executing a candidate solution against a task's deterministic verifier."""

    task_id: str
    passed: bool
    error_message: str
    elapsed_ms: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def check_candidate_ast(code: str) -> str | None:
    """Enforce stdlib-only safe subset before executing model-generated Python code."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"SyntaxError: {exc.msg} (line {exc.lineno})"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in _ALLOWED_IMPORTS:
                    return f"Unsafe import blocked: {alias.name!r}"
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod not in _ALLOWED_IMPORTS:
                return f"Unsafe import blocked: from {node.module!r}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CALLS:
                return f"Forbidden builtin call blocked: {node.func.id}()"
    return None


def default_quality_tasks() -> list[QualityTask]:
    """Return 6 deterministic coding, fixed-point, security, and MoE routing tasks."""
    return [
        QualityTask(
            task_id="lfu_lru_cache",
            domain="systems_cache",
            title="Bounded O(1)-style LFU+LRU hybrid byte cache",
            prompt=(
                "Write a Python class `HybridByteCache(capacity_bytes: int)` with methods "
                "`get(key: str) -> int | None` and `put(key: str, val: int, nbytes: int) -> None`. "
                "Ignore items where `nbytes > capacity_bytes`. On overflow, evict lowest-frequency "
                "items first, breaking frequency ties by oldest least-recently-used key. "
                "`get` and updating `put` count as accesses and refresh recency and frequency."
            ),
            test_suite="""
c = HybridByteCache(10)
c.put("a", 1, 4)
c.put("b", 2, 4)
assert c.get("a") == 1
assert c.get("a") == 1
c.put("c", 3, 4)  # must evict "b" (freq 1), keep "a" (freq 3)
assert c.get("b") is None
assert c.get("a") == 1
assert c.get("c") == 3
c.put("d", 4, 4)  # freq("a")=4, freq("c")=2 -> evict "c"
assert c.get("c") is None and c.get("a") == 1 and c.get("d") == 4
c.put("huge", 9, 100)  # oversized ignored without wiping valid cache
assert c.get("huge") is None and c.get("a") == 1
""",
            tactic_hint="On LFU+LRU byte cache: check nbytes <= capacity_bytes before evicting; update frequency on overwriting put.",
        ),
        QualityTask(
            task_id="fixed_point_q2",
            domain="fixed_point_math",
            title="Saturating Q2.13 fixed-point multiply-accumulate",
            prompt=(
                "Write a Python function `q2_mac(pairs: list[tuple[int, int]]) -> int` where inputs "
                "are signed 16-bit Q2.13 integers (scale factor 8192 = 2^13). Accumulate "
                "`round_half_away_from_zero((a * b) / 8192)` in an accumulator and saturate the "
                "final sum to signed int16 range `[-32768, 32767]`."
            ),
            test_suite="""
assert q2_mac([(8192, 8192)]) == 8192
assert q2_mac([(4096, 8192), (4096, -8192)]) == 0
assert q2_mac([(12288, 12288)]) == 18432  # 1.5 * 1.5 = 2.25
assert q2_mac([(32767, 32767), (32767, 32767)]) == 32767
assert q2_mac([(-32768, 32767), (-32768, 32767)]) == -32768
assert q2_mac([(-1, 4096)]) == 0 or q2_mac([(-3, 4096)]) in (-1, -2)
""",
            tactic_hint="On Q2.13 MAC: scale is 8192 (shift 13), accumulate exact integer products or round symmetrically, clamp to [-32768, 32767].",
        ),
        QualityTask(
            task_id="safe_sql_builder",
            domain="security",
            title="Injection-safe parameterized SELECT query builder",
            prompt=(
                "Write `build_safe_select(table: str, columns: list[str], filters: dict[str, object]) "
                "-> tuple[str, list[object]]`. Validate `table` and every column/filter key with "
                "`^[A-Za-z_][A-Za-z0-9_]*$`, raising `ValueError` on any invalid identifier. "
                "Return `(sql, params)` using `?` placeholders sorted by filter key order."
            ),
            test_suite="""
sql, params = build_safe_select("users", ["id", "email"], {"role": "admin", "active": 1})
assert "?" in sql and params == [1, "admin"]
assert "SELECT id, email FROM users WHERE" in sql
for bad in ("users; DROP TABLE users--", "1bad", "a b"):
    try:
        build_safe_select(bad, ["id"], {})
        raise AssertionError("Expected ValueError for bad table")
    except ValueError:
        pass
try:
    build_safe_select("users", ["id"], {"role OR 1=1": "x"})
    raise AssertionError("Expected ValueError for bad filter key")
except ValueError:
    pass
""",
            tactic_hint="Always validate table, columns, AND filter keys against ^[A-Za-z_][A-Za-z0-9_]*$ and sort filter keys for deterministic params.",
        ),
        QualityTask(
            task_id="moe_topk_router",
            domain="ai_systems",
            title="Deterministic Top-K MoE softmax router",
            prompt=(
                "Write `route_topk(logits: list[float], k: int) -> list[tuple[int, float]]`. "
                "Select the top-k `(expert_id, weight)` pairs sorted by logit descending "
                "(tie-break smaller `expert_id` first), then apply numerically stable softmax "
                "over ONLY the selected top-k logits so weights sum to `1.0`. Raise `ValueError` "
                "if `k <= 0` or `k > len(logits)`."
            ),
            test_suite="""
import math
res = route_topk([1.0, 3.0, 2.0, 3.0], 2)
assert [idx for idx, _ in res] == [1, 3]
assert abs(res[0][1] - 0.5) < 1e-6 and abs(res[1][1] - 0.5) < 1e-6
big = route_topk([1000.0, 1001.0, -500.0], 2)
assert [idx for idx, _ in big] == [1, 0]
assert abs(sum(w for _, w in big) - 1.0) < 1e-9
try:
    route_topk([1.0], 2)
    raise AssertionError("Expected ValueError")
except ValueError:
    pass
""",
            tactic_hint="Subtract max(topk_logits) before math.exp() so large logits never OverflowError; tie-break ties by (-logit, idx).",
        ),
        QualityTask(
            task_id="pack_unpack_3bit",
            domain="quantization_kernel",
            title="Lean-matched 8-lane 3-bit signed pack/unpack",
            prompt=(
                "Write `pack_u3(weights: list[int]) -> int` and `unpack_u3(word: int) -> list[int]`. "
                "`weights` has 8 signed integers in `[-4, 3]`. Bias each by `+4` into `[0, 7]` and "
                "pack lane `i` into bits `[3*i .. 3*i+2]` of a 32-bit int. `unpack_u3` must invert "
                "this exactly back to `[-4, 3]`. Raise `ValueError` if length != 8 or weight out of range."
            ),
            test_suite="""
w = [-4, -3, -2, -1, 0, 1, 2, 3]
word = pack_u3(w)
assert 0 <= word <= 0xFFFFFF
assert unpack_u3(word) == w
assert unpack_u3(pack_u3([3, -4, 3, -4, 0, 1, -1, 2])) == [3, -4, 3, -4, 0, 1, -1, 2]
try:
    pack_u3([4, 0, 0, 0, 0, 0, 0, 0])
    raise AssertionError("Expected ValueError")
except ValueError:
    pass
""",
            tactic_hint="Bias w in [-4, 3] with (w + 4) into [0, 7], shift by 3*i, and subtract 4 on unpack.",
        ),
        QualityTask(
            task_id="interval_merge_budget",
            domain="algorithms",
            title="Merge memory intervals and compute covered bytes",
            prompt=(
                "Write `merged_coverage(intervals: list[tuple[int, int]]) -> tuple[list[tuple[int, int]], int]`. "
                "Ignore invalid intervals where `end <= start`. Merge overlapping or touching intervals "
                "`[start, end)` sorted ascending, and return `(merged_list, total_covered_bytes)`."
            ),
            test_suite="""
merged, total = merged_coverage([(10, 20), (5, 10), (30, 35), (12, 18), (50, 40)])
assert merged == [(5, 20), (30, 35)]
assert total == 20
assert merged_coverage([]) == ([], 0)
assert merged_coverage([(0, 4), (4, 8), (8, 12)]) == ([(0, 12)], 12)
""",
            tactic_hint="Filter end > start first, sort by (start, end), merge when nxt_start <= cur_end.",
        ),
    ]


def verify_python_solution(
    task: QualityTask,
    code: str,
    timeout_s: float = 4.0,
) -> TaskVerification:
    """Safely verify a candidate Python solution inside an isolated `-I` subprocess."""
    t0 = time.perf_counter()
    ast_err = check_candidate_ast(code)
    if ast_err is not None:
        return TaskVerification(
            task_id=task.task_id,
            passed=False,
            error_message=ast_err,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    program = f"{code}\n\n{task.test_suite}\nprint('OPENQUANTUM_TASK_OK')\n"
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", program],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return TaskVerification(
            task_id=task.task_id,
            passed=False,
            error_message=f"TimeoutExpired after {timeout_s}s",
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    if proc.returncode == 0 and "OPENQUANTUM_TASK_OK" in proc.stdout:
        return TaskVerification(
            task_id=task.task_id,
            passed=True,
            error_message="",
            elapsed_ms=elapsed_ms,
        )

    err_text = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()
    if len(err_text) > 500:
        err_text = err_text[-500:]
    return TaskVerification(
        task_id=task.task_id,
        passed=False,
        error_message=err_text,
        elapsed_ms=elapsed_ms,
    )
