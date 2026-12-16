"""Harness² closed-loop quality enhancer for local quantized LLMs."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openquantum.harness2 import HarnessConfig
from openquantum.llm import LLMClient, LLMResponse
from openquantum.quality_bench import (
    QualityTask,
    TaskVerification,
    default_quality_tasks,
    verify_python_solution,
)

_PY_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_python_code(text: str) -> str:
    """Extract the largest fenced Python code block, or fall back to raw text."""
    blocks = _PY_BLOCK_RE.findall(text or "")
    if blocks:
        return max(blocks, key=len).strip()
    return (text or "").strip()


@dataclass(frozen=True)
class QualityAttemptRecord:
    """One generate -> verify attempt inside `QualityHarnessLoop`."""

    attempt: int
    passed: bool
    error_message: str
    elapsed_ms: float
    prompt_tokens: int
    completion_tokens: int
    code: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class QualityTaskResult:
    """Aggregated outcome across attempts for a single task."""

    task_id: str
    domain: str
    title: str
    oneshot_passed: bool
    verified_passed: bool
    attempts_used: int
    best_code: str
    prompt_tokens: int
    completion_tokens: int
    attempts: list[QualityAttemptRecord]

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "domain": self.domain,
            "title": self.title,
            "oneshot_passed": self.oneshot_passed,
            "verified_passed": self.verified_passed,
            "attempts_used": self.attempts_used,
            "best_code": self.best_code,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "attempts": [a.to_dict() for a in self.attempts],
        }


@dataclass(frozen=True)
class QualityEvalSummary:
    """Overall comparison between raw one-shot inference and Harness² verified repair."""

    run_dir: Path
    tasks_total: int
    oneshot_passed: int
    verified_passed: int
    oneshot_pass_rate: float
    verified_pass_rate: float
    total_prompt_tokens: int
    total_completion_tokens: int
    results: list[QualityTaskResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_dir": str(self.run_dir),
            "tasks_total": self.tasks_total,
            "oneshot_passed": self.oneshot_passed,
            "verified_passed": self.verified_passed,
            "oneshot_pass_rate": self.oneshot_pass_rate,
            "verified_pass_rate": self.verified_pass_rate,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "results": [r.to_dict() for r in self.results],
        }


class MockQualityLLMClient:
    """Deterministic `--dry-run` client simulating a 3-4 bit quantized model repaired by Harness²."""

    _BUGGY_FIRST_ATTEMPT: dict[str, str] = {
        "lfu_lru_cache": """\
from collections import OrderedDict

class HybridByteCache:
    def __init__(self, capacity_bytes: int) -> None:
        self.cap = capacity_bytes
        self.used = 0
        self.data: dict[str, tuple[int, int, int]] = {}
        self.tick = 0

    def get(self, key: str) -> int | None:
        if key not in self.data:
            return None
        val, nb, freq = self.data[key]
        self.tick += 1
        self.data[key] = (val, nb, freq + 1)
        return val

    def put(self, key: str, val: int, nbytes: int) -> None:
        self.data[key] = (val, nbytes, 1)  # Bug: forgets capacity check and eviction
""",
        "fixed_point_q2": """\
def q2_mac(pairs: list[tuple[int, int]]) -> int:
    acc = 0
    for a, b in pairs:
        acc += (a * b) // 8192
    return acc  # Bug: missing int16 saturation clamp
""",
        "safe_sql_builder": """\
import re

def build_safe_select(table: str, columns: list[str], filters: dict[str, object]) -> tuple[str, list[object]]:
    ident = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
    if not ident.match(table):
        raise ValueError("bad table")
    for col in columns:
        if not ident.match(col):
            raise ValueError("bad col")
    # Bug: forgets to validate filter keys against SQL injection
    where_parts = [f"{k} = ?" for k in sorted(filters)]
    params = [filters[k] for k in sorted(filters)]
    sql = f"SELECT {', '.join(columns)} FROM {table}"
    if where_parts:
        sql += " WHERE " + " AND ".join(where_parts)
    return sql, params
""",
        "moe_topk_router": """\
import math

def route_topk(logits: list[float], k: int) -> list[tuple[int, float]]:
    if k <= 0 or k > len(logits):
        raise ValueError("invalid k")
    top = sorted(range(len(logits)), key=lambda i: (-logits[i], i))[:k]
    exps = [math.exp(logits[i]) for i in top]  # Bug: overflows on large logits without max subtraction
    total = sum(exps)
    return [(i, e / total) for i, e in zip(top, exps)]
""",
    }

    _VERIFIED_SOLUTIONS: dict[str, str] = {
        "lfu_lru_cache": """\
class HybridByteCache:
    def __init__(self, capacity_bytes: int) -> None:
        self.cap = capacity_bytes
        self.used = 0
        self.tick = 0
        self.items: dict[str, tuple[int, int, int, int]] = {}  # key -> (val, nbytes, freq, last_tick)

    def get(self, key: str) -> int | None:
        if key not in self.items:
            return None
        val, nb, freq, _ = self.items[key]
        self.tick += 1
        self.items[key] = (val, nb, freq + 1, self.tick)
        return val

    def put(self, key: str, val: int, nbytes: int) -> None:
        if nbytes > self.cap or nbytes < 0:
            return
        self.tick += 1
        if key in self.items:
            _, old_nb, freq, _ = self.items.pop(key)
            self.used -= old_nb
            next_freq = freq + 1
        else:
            next_freq = 1
        while self.used + nbytes > self.cap and self.items:
            victim = min(self.items.items(), key=lambda kv: (kv[1][2], kv[1][3], kv[0]))[0]
            _, v_nb, _, _ = self.items.pop(victim)
            self.used -= v_nb
        self.items[key] = (val, nbytes, next_freq, self.tick)
        self.used += nbytes
""",
        "fixed_point_q2": """\
def q2_mac(pairs: list[tuple[int, int]]) -> int:
    acc = 0
    for a, b in pairs:
        prod = a * b
        if prod >= 0:
            acc += (prod + 4096) // 8192
        else:
            acc -= (-prod + 4096) // 8192
    return max(-32768, min(32767, acc))
""",
        "safe_sql_builder": """\
import re

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

def build_safe_select(table: str, columns: list[str], filters: dict[str, object]) -> tuple[str, list[object]]:
    if not _IDENT_RE.match(table):
        raise ValueError(f"Unsafe table name: {table!r}")
    if not columns:
        raise ValueError("columns cannot be empty")
    for col in columns:
        if not _IDENT_RE.match(col):
            raise ValueError(f"Unsafe column name: {col!r}")
    keys = sorted(filters.keys())
    for key in keys:
        if not _IDENT_RE.match(key):
            raise ValueError(f"Unsafe filter key: {key!r}")
    sql = f"SELECT {', '.join(columns)} FROM {table}"
    params = [filters[k] for k in keys]
    if keys:
        sql += " WHERE " + " AND ".join(f"{k} = ?" for k in keys)
    return sql, params
""",
        "moe_topk_router": """\
import math

def route_topk(logits: list[float], k: int) -> list[tuple[int, float]]:
    if k <= 0 or k > len(logits):
        raise ValueError("k out of bounds")
    top = sorted(range(len(logits)), key=lambda i: (-logits[i], i))[:k]
    m = max(logits[i] for i in top)
    exps = [math.exp(logits[i] - m) for i in top]
    denom = sum(exps)
    return [(i, e / denom) for i, e in zip(top, exps)]
""",
        "pack_unpack_3bit": """\
def pack_u3(weights: list[int]) -> int:
    if len(weights) != 8:
        raise ValueError("expected 8 weights")
    word = 0
    for i, w in enumerate(weights):
        if w < -4 or w > 3:
            raise ValueError(f"weight {w} out of [-4, 3]")
        word |= ((w + 4) & 0x7) << (3 * i)
    return word & 0xFFFFFFFF

def unpack_u3(word: int) -> list[int]:
    return [((word >> (3 * i)) & 0x7) - 4 for i in range(8)]
""",
        "interval_merge_budget": """\
def merged_coverage(intervals: list[tuple[int, int]]) -> tuple[list[tuple[int, int]], int]:
    valid = sorted((s, e) for s, e in intervals if e > s)
    if not valid:
        return [], 0
    merged: list[tuple[int, int]] = [valid[0]]
    for s, e in valid[1:]:
        ls, le = merged[-1]
        if s <= le:
            merged[-1] = (ls, max(le, e))
        else:
            merged.append((s, e))
    total = sum(e - s for s, e in merged)
    return merged, total
""",
    }

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        del system_prompt
        is_repair = "Verifier failure diagnostic" in user_prompt
        for task_id, sol in self._VERIFIED_SOLUTIONS.items():
            if f"TASK_ID: {task_id}" in user_prompt:
                code = sol if (is_repair or task_id not in self._BUGGY_FIRST_ATTEMPT) else self._BUGGY_FIRST_ATTEMPT[task_id]
                return LLMResponse(
                    content=f"```python\n{code.strip()}\n```",
                    prompt_tokens=110 if not is_repair else 185,
                    completion_tokens=95,
                    model="mock-quantized-llm",
                )
        raise ValueError("Unrecognized quality task in MockQualityLLMClient")


class QualityHarnessLoop:
    """Closed-loop test-time scaling & Harness² repair runner for local quantized models."""

    def __init__(
        self,
        llm_client: LLMClient,
        runs_dir: Path,
        tasks: list[QualityTask] | None = None,
        max_attempts: int = 3,
        harness_config: HarnessConfig | None = None,
    ) -> None:
        self.llm_client = llm_client
        self.runs_dir = Path(runs_dir)
        self.tasks = tasks if tasks is not None else default_quality_tasks()
        self.max_attempts = max(1, int(max_attempts))
        self.harness_config = harness_config or HarnessConfig.default()

    def _system_prompt(self) -> str:
        base = (
            "You are a precise software, math, and systems engineer. "
            "Return ONLY clean, self-contained stdlib Python code inside a single ```python``` block. "
            "Never use unsafe imports or eval/exec."
        )
        if self.harness_config.system_addendum:
            return f"{base}\n\nHarness guidance:\n{self.harness_config.system_addendum}"
        return base

    def run(self) -> QualityEvalSummary:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        run_dir = self.runs_dir / stamp
        run_dir.mkdir(parents=True, exist_ok=True)
        traces_path = run_dir / "traces.jsonl"

        learned_tactics: list[str] = list(self.harness_config.tactic_hints)
        results: list[QualityTaskResult] = []
        tot_prompt = 0
        tot_completion = 0

        with traces_path.open("w", encoding="utf-8") as trace_f:
            for task in self.tasks:
                attempts: list[QualityAttemptRecord] = []
                best_code = ""
                task_prompt_toks = 0
                task_comp_toks = 0
                last_code = ""
                last_err = ""

                for idx in range(1, self.max_attempts + 1):
                    if idx == 1:
                        hints = "\n".join(f"- {h}" for h in learned_tactics[-4:])
                        user_prompt = (
                            f"TASK_ID: {task.task_id}\nDOMAIN: {task.domain}\nTITLE: {task.title}\n\n"
                            f"Specification:\n{task.prompt}\n"
                            + (f"\nVerified tactics:\n{hints}\n" if hints else "")
                        )
                    else:
                        user_prompt = (
                            f"TASK_ID: {task.task_id}\nDOMAIN: {task.domain}\nTITLE: {task.title}\n\n"
                            f"Specification:\n{task.prompt}\n\n"
                            f"Previous attempt:\n```python\n{last_code}\n```\n\n"
                            f"Verifier failure diagnostic:\n{last_err}\n\n"
                            "Fix the root cause cleanly and return the full corrected ```python``` implementation."
                        )

                    resp = self.llm_client.generate(self._system_prompt(), user_prompt)
                    code = extract_python_code(resp.content)
                    ver: TaskVerification = verify_python_solution(task, code)
                    rec = QualityAttemptRecord(
                        attempt=idx,
                        passed=ver.passed,
                        error_message=ver.error_message,
                        elapsed_ms=ver.elapsed_ms,
                        prompt_tokens=resp.prompt_tokens,
                        completion_tokens=resp.completion_tokens,
                        code=code,
                    )
                    attempts.append(rec)
                    task_prompt_toks += resp.prompt_tokens
                    task_comp_toks += resp.completion_tokens
                    last_code = code
                    last_err = ver.error_message

                    trace_f.write(
                        json.dumps(
                            {
                                "task_id": task.task_id,
                                "domain": task.domain,
                                "attempt": idx,
                                "passed": ver.passed,
                                "error_message": ver.error_message,
                                "elapsed_ms": ver.elapsed_ms,
                                "prompt": user_prompt,
                                "response": resp.content,
                            }
                        )
                        + "\n"
                    )

                    if ver.passed:
                        best_code = code
                        if task.tactic_hint and task.tactic_hint not in learned_tactics:
                            learned_tactics.append(task.tactic_hint)
                        break

                tot_prompt += task_prompt_toks
                tot_completion += task_comp_toks
                results.append(
                    QualityTaskResult(
                        task_id=task.task_id,
                        domain=task.domain,
                        title=task.title,
                        oneshot_passed=attempts[0].passed if attempts else False,
                        verified_passed=any(a.passed for a in attempts),
                        attempts_used=len(attempts),
                        best_code=best_code or last_code,
                        prompt_tokens=task_prompt_toks,
                        completion_tokens=task_comp_toks,
                        attempts=attempts,
                    )
                )

        n = len(results)
        oneshot_ok = sum(1 for r in results if r.oneshot_passed)
        verified_ok = sum(1 for r in results if r.verified_passed)
        summary = QualityEvalSummary(
            run_dir=run_dir,
            tasks_total=n,
            oneshot_passed=oneshot_ok,
            verified_passed=verified_ok,
            oneshot_pass_rate=round(oneshot_ok / n, 4) if n else 0.0,
            verified_pass_rate=round(verified_ok / n, 4) if n else 0.0,
            total_prompt_tokens=tot_prompt,
            total_completion_tokens=tot_completion,
            results=results,
        )
        (run_dir / "summary.json").write_text(
            json.dumps(summary.to_dict(), indent=2) + "\n",
            encoding="utf-8",
        )
        return summary


def export_quality_rlvr(summary: QualityEvalSummary, out_jsonl: Path) -> int:
    """Export all verified task solutions from `QualityEvalSummary` into an RLVR JSONL file."""
    out_path = Path(out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with out_path.open("w", encoding="utf-8") as handle:
        for res in summary.results:
            if not res.verified_passed:
                continue
            record = {
                "task_id": res.task_id,
                "domain": res.domain,
                "title": res.title,
                "reward": 1.0,
                "oneshot_passed": res.oneshot_passed,
                "attempts_used": res.attempts_used,
                "verified": True,
                "response": f"```python\n{res.best_code}\n```",
            }
            handle.write(json.dumps(record) + "\n")
            written += 1
    return written
