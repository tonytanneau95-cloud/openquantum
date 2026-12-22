#!/usr/bin/env python3
"""Non-saturated public benchmark A/B suite for OpenQuantum vs Stock Magnitude.

Breaks the ceiling effect of GSM8K / HumanEval on 35B+ models by running paired,
deterministic (temperature=0.0) A/B evaluations on classic hard public benchmarks:

  1. AIME 2024 (`HuggingFaceH4/aime_2024`, Olympiad math, exact integer 000..999)
  2. MATH-500 Hard (`HuggingFaceH4/MATH-500`, Level 5 competition math, exact \\boxed{} grading)
  3. MMLU-Pro (`TIGER-Lab/MMLU-Pro`, 10-choice A..J college/PhD reasoning across STEM & humanities)
  4. HumanEval+ (`evalplus/humanevalplus_release` v0.1.10, 80x stricter edge-case unit tests)
  5. RULER-like 128k (`~92,592` real tokens: multi-key NIAH, multi-value NIAH, 4-hop VT, multi-hop QA)

Outputs exact paired McNemar p-values, Wilson 95% confidence intervals, and an explicit
per-task disagreement list (`stock_only_pass` vs `candidate_only_pass`) for every suite.
"""

from __future__ import annotations

import argparse
import fractions
import gzip
import hashlib
import json
import math
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from openquantum.verify_assist import extract_python_code  # noqa: E402
from run_ab_agentic_quality import (  # noqa: E402
    DeterministicMagnitudeClient,
    _start_server_and_load,
    _stop_server,
    _sync_installation,
)
from run_standard_benchmarks_ab import (  # noqa: E402
    _ckpt_key,
    _evaluate_ruler_tier,
    _load_checkpoint,
    _parse_int_csv,
    _save_checkpoint,
    _slugify,
    mcnemar_exact_p,
)


def wilson_ci(passed: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total <= 0:
        return (0.0, 0.0)
    p = passed / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return (max(0.0, center - half), min(1.0, center + half))

AIME24_URL = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=HuggingFaceH4%2Faime_2024&config=default&split=train&offset=0&length=30"
)
MATH500_URL_TMPL = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=HuggingFaceH4%2FMATH-500&config=default&split=test&offset={offset}&length=100"
)
MMLU_PRO_URL_TMPL = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=TIGER-Lab%2FMMLU-Pro&config=default&split=test&offset={offset}&length=100"
)
HUMANEVAL_PLUS_URL = (
    "https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus.jsonl.gz"
)

LETTERS_10 = "ABCDEFGHIJ"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _download_bytes(url: str, timeout: float = 60.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "openquantum-hard-bench/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


# ---------------------------------------------------------------------------
# Dataset loaders (cached locally with SHA-256 provenance)
# ---------------------------------------------------------------------------

def load_aime24_tasks(cache_dir: Path, limit: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "aime_2024.json"
    if not cache_path.exists():
        raw = json.loads(_download_bytes(AIME24_URL).decode("utf-8"))
        rows = [r["row"] for r in raw.get("rows", [])]
        if not rows:
            raise RuntimeError("AIME 2024 returned zero rows")
        cache_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    rows = json.loads(cache_path.read_text(encoding="utf-8"))
    items: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        ans_int = int(str(row["answer"]).strip())
        items.append({
            "task_id": f"aime24_{idx:02d}_id{row.get('id', idx)}",
            "problem": str(row["problem"]),
            "gold": str(ans_int),
            "url": str(row.get("url") or ""),
        })
    if limit > 0:
        items = items[:limit]
    return items, {
        "dataset": "HuggingFaceH4/aime_2024",
        "split": "train",
        "source_url": AIME24_URL,
        "sha256": _sha256_file(cache_path),
        "total_available": len(rows),
        "selected": len(items),
    }


def load_math500_tasks(
    cache_dir: Path,
    limit: int,
    min_level: int = 5,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "math500_test.json"
    if not cache_path.exists():
        all_rows: list[dict[str, Any]] = []
        for offset in range(0, 500, 100):
            page = json.loads(_download_bytes(MATH500_URL_TMPL.format(offset=offset)).decode("utf-8"))
            all_rows.extend(r["row"] for r in page.get("rows", []))
        if len(all_rows) < 400:
            raise RuntimeError(f"MATH-500 incomplete fetch: {len(all_rows)} rows")
        cache_path.write_text(json.dumps(all_rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    all_rows = json.loads(cache_path.read_text(encoding="utf-8"))
    filtered = [r for r in all_rows if int(r.get("level", 0)) >= min_level]
    items: list[dict[str, Any]] = []
    for idx, row in enumerate(filtered):
        items.append({
            "task_id": f"math500_L{row.get('level')}_{idx:03d}",
            "unique_id": str(row.get("unique_id") or ""),
            "subject": str(row.get("subject") or ""),
            "level": int(row.get("level", 0)),
            "problem": str(row["problem"]),
            "gold": str(row["answer"]).strip(),
        })
    if limit > 0:
        items = items[:limit]
    return items, {
        "dataset": "HuggingFaceH4/MATH-500",
        "split": "test",
        "min_level": min_level,
        "sha256": _sha256_file(cache_path),
        "total_filtered": len(filtered),
        "selected": len(items),
    }


def load_mmlu_pro_tasks(cache_dir: Path, limit: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fetch stratified slice of TIGER-Lab/MMLU-Pro across diverse STEM & hard categories."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "mmlu_pro_stratified.json"
    if not cache_path.exists():
        # Sample spread across the 12,032 test set to hit all major categories (math, physics, CS, chem, law, bio, eng)
        offsets = [0, 1500, 3000, 4500, 6000, 7500, 9000, 10500]
        all_rows: list[dict[str, Any]] = []
        for off in offsets:
            page = json.loads(_download_bytes(MMLU_PRO_URL_TMPL.format(offset=off)).decode("utf-8"))
            all_rows.extend(r["row"] for r in page.get("rows", []))
        if len(all_rows) < 400:
            raise RuntimeError(f"MMLU-Pro incomplete fetch: {len(all_rows)} rows")
        cache_path.write_text(json.dumps(all_rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    all_rows = json.loads(cache_path.read_text(encoding="utf-8"))
    # Round-robin across categories deterministically so every subject is represented
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for row in all_rows:
        cat = str(row.get("category") or "other")
        by_cat.setdefault(cat, []).append(row)
    cats = sorted(by_cat.keys())
    selected_rows: list[dict[str, Any]] = []
    idx_in_cat = {c: 0 for c in cats}
    target = limit if limit > 0 else len(all_rows)
    while len(selected_rows) < target:
        progressed = False
        for c in cats:
            if idx_in_cat[c] < len(by_cat[c]):
                selected_rows.append(by_cat[c][idx_in_cat[c]])
                idx_in_cat[c] += 1
                progressed = True
                if len(selected_rows) >= target:
                    break
        if not progressed:
            break

    items: list[dict[str, Any]] = []
    for row in selected_rows:
        opts = [str(o) for o in row.get("options", [])]
        ans_letter = str(row.get("answer") or "").strip().upper()
        if not ans_letter and "answer_index" in row:
            ans_letter = LETTERS_10[int(row["answer_index"])]
        items.append({
            "task_id": f"mmlupro_{row.get('question_id')}",
            "category": str(row.get("category") or ""),
            "question": str(row["question"]),
            "options": opts,
            "gold": ans_letter,
        })
    return items, {
        "dataset": "TIGER-Lab/MMLU-Pro",
        "split": "test (stratified across 8 offsets / all sampled categories)",
        "sha256": _sha256_file(cache_path),
        "categories": sorted({it["category"] for it in items}),
        "selected": len(items),
    }


def load_humaneval_plus_tasks(
    cache_dir: Path,
    limit: int,
    start: int = 0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "HumanEvalPlus.jsonl.gz"
    if not cache_path.exists():
        cache_path.write_bytes(_download_bytes(HUMANEVAL_PLUS_URL, timeout=120.0))
    raw = gzip.decompress(cache_path.read_bytes()).decode("utf-8")
    all_items = [json.loads(line) for line in raw.splitlines() if line.strip()]
    sliced = all_items[start : (start + limit if limit > 0 else len(all_items))]
    return sliced, {
        "dataset": "evalplus/humanevalplus_release (v0.1.10)",
        "source_url": HUMANEVAL_PLUS_URL,
        "sha256": _sha256_file(cache_path),
        "total_available": len(all_items),
        "start": start,
        "selected": len(sliced),
    }


# ---------------------------------------------------------------------------
# Graders (exact, deterministic, zero-LLM-judge)
# ---------------------------------------------------------------------------

def extract_last_boxed(text: str) -> str | None:
    """Extract the content of the LAST \\boxed{...} with balanced braces."""
    idx = text.rfind("\\boxed{")
    if idx < 0:
        idx = text.rfind("\\fbox{")
        if idx < 0:
            return None
        start = idx + 6
    else:
        start = idx + 7
    depth = 1
    pos = start
    while pos < len(text) and depth > 0:
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        pos += 1
    if depth != 0:
        return None
    return text[start : pos - 1].strip()


def normalize_math_expr(expr: str) -> str:
    """Canonicalize simple LaTeX math answers for exact equivalence checking."""
    s = (expr or "").strip()
    s = s.strip("$").strip()
    # Strip trailing punctuation
    s = s.rstrip(".,;")
    # Remove sizing/formatting macros
    for tok in (
        "\\left", "\\right", "\\displaystyle", "\\textstyle", "\\,", "\\;", "\\!", "\\ ",
        "\\quad", "\\qquad", "\\cdot",
    ):
        s = s.replace(tok, "")
    # Unwrap \text{...}, \mathrm{...}, \mathbf{...}, \textbf{...}
    s = re.sub(r"\\(?:text|mathrm|mathbf|textbf|mbox)\{([^{}]*)\}", r"\1", s)
    # Normalize dfrac / tfrac -> frac
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    # Convert \frac ab -> \frac{a}{b} for single-char args
    s = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*([0-9a-zA-Z])", r"\\frac{\1}{\2}", s)
    # Normalize \sqrt a -> \sqrt{a}
    s = re.sub(r"\\sqrt\s*([0-9a-zA-Z])", r"\\sqrt{\1}", s)
    # Remove degree symbol variations
    s = s.replace("^\\circ", "").replace("^{\\circ}", "").replace("°", "")
    # Remove spaces & thousands commas inside pure numbers
    s = re.sub(r"\s+", "", s)
    if re.fullmatch(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?", s):
        s = s.replace(",", "")
    # Convert simple \frac{a}{b} of integers to reduced fraction string
    m_frac = re.fullmatch(r"(-?)\\frac\{(-?\d+)\}\{(-?\d+)\}", s)
    if m_frac:
        sign = -1 if m_frac.group(1) == "-" else 1
        num = sign * int(m_frac.group(2))
        den = int(m_frac.group(3))
        if den != 0:
            fr = fractions.Fraction(num, den)
            return str(fr.numerator) if fr.denominator == 1 else f"\\frac{{{fr.numerator}}}{{{fr.denominator}}}"
    m_slash = re.fullmatch(r"(-?\d+)/(-?\d+)", s)
    if m_slash:
        num, den = int(m_slash.group(1)), int(m_slash.group(2))
        if den != 0:
            fr = fractions.Fraction(num, den)
            return str(fr.numerator) if fr.denominator == 1 else f"\\frac{{{fr.numerator}}}{{{fr.denominator}}}"
    # Normalize plain decimal/integer e.g. 42.0 -> 42
    if re.fullmatch(r"-?\d+(?:\.\d+)?", s):
        try:
            f = float(s)
            if f.is_integer():
                return str(int(f))
            return f"{f:.10g}"
        except ValueError:
            pass
    return s


def _try_eval_numeric(norm: str) -> float | None:
    """Evaluate pure numeric / simple fraction / pi / sqrt expressions safely."""
    s = norm
    m_frac = re.fullmatch(r"(-?)\\frac\{(-?\d+)\}\{(-?\d+)\}", s)
    if m_frac:
        sign = -1.0 if m_frac.group(1) == "-" else 1.0
        den = float(m_frac.group(3))
        return (sign * float(m_frac.group(2)) / den) if den != 0 else None
    try:
        return float(s)
    except ValueError:
        return None


def grade_math_answer(pred_text: str, gold: str) -> tuple[bool, str | None]:
    boxed = extract_last_boxed(pred_text)
    if boxed is None:
        # Fallback: look for "Final Answer: ..." or last line
        m = re.search(r"(?:final\s+answer|answer)\s*(?:is|:)\s*([^\n]+)", pred_text, re.IGNORECASE)
        boxed = m.group(1).strip() if m else None
    if boxed is None:
        return False, None
    pn = normalize_math_expr(boxed)
    gn = normalize_math_expr(gold)
    if pn == gn:
        return True, boxed
    pv = _try_eval_numeric(pn)
    gv = _try_eval_numeric(gn)
    if pv is not None and gv is not None and math.isclose(pv, gv, rel_tol=1e-6, abs_tol=1e-6):
        return True, boxed
    return False, boxed


def grade_aime_answer(pred_text: str, gold: str) -> tuple[bool, str | None]:
    boxed = extract_last_boxed(pred_text)
    cand = boxed
    if cand is None:
        m = re.search(r"(?:final\s+answer|answer)\s*(?:is|:)\s*\$?\s*(\d{1,3})\b", pred_text, re.IGNORECASE)
        if m:
            cand = m.group(1)
    if cand is None:
        return False, None
    digits = re.findall(r"-?\d+", cand.replace(",", ""))
    if not digits:
        return False, cand
    try:
        val = int(digits[-1])
        return val == int(gold), str(val)
    except ValueError:
        return False, cand


def grade_mmlu_pro_answer(pred_text: str, gold: str, n_options: int) -> tuple[bool, str | None]:
    valid = LETTERS_10[: max(1, min(10, n_options))]
    # Priority 1: \boxed{X}
    boxed = extract_last_boxed(pred_text)
    if boxed:
        m = re.search(rf"\b([{valid}])\b", boxed.upper())
        if m:
            return m.group(1) == gold.upper(), m.group(1)
    # Priority 2: "Answer: (X)" / "The answer is X"
    patterns = [
        rf"(?:the\s+answer\s+is|final\s+answer\s*(?:is|:)|answer\s*:)\s*\(?([{valid}])\)?\b",
        rf"\*\*([{valid}])\*\*",
        rf"(?:^|\n)\s*\(?([{valid}])\)?\s*$",
    ]
    for pat in patterns:
        matches = re.findall(pat, pred_text, re.IGNORECASE)
        if matches:
            pick = matches[-1].upper()
            return pick == gold.upper(), pick
    return False, None


def run_humaneval_plus_tests(
    task: dict[str, Any],
    candidate_code: str,
    timeout_s: float = 12.0,
) -> tuple[bool, bool, str]:
    """Execute official HumanEval base + HumanEval+ (EvalPlus) tests in an isolated subprocess.

    Returns (base_passed, plus_passed, error_summary).
    """
    prompt = str(task["prompt"])
    entry_point = str(task["entry_point"])
    canonical_solution = str(task["canonical_solution"])
    base_inputs = task.get("base_input") or []
    plus_inputs = task.get("plus_input") or []
    atol = float(task.get("atol") or 0.0)
    orig_test = str(task.get("test") or "")

    # Build candidate module source (handle either full function or indented body)
    cand_stripped = candidate_code.strip()
    if f"def {entry_point}" in cand_stripped:
        idx_def = prompt.find(f"def {entry_point}")
        preamble = prompt[:idx_def] if idx_def >= 0 else ""
        cand_src = preamble + "\n" + cand_stripped + "\n"
    else:
        cand_src = prompt + "\n" + candidate_code + "\n"
    ref_src = prompt + "\n" + canonical_solution + "\n"

    harness = f"""
import copy, json, math, sys, traceback

def _eq(a, b, atol):
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if math.isnan(a) and math.isnan(b):
            return True
        if atol > 0.0:
            return abs(a - b) <= atol + 1e-9 * max(abs(a), abs(b))
        return a == b or (isinstance(a, float) or isinstance(b, float)) and math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_eq(x, y, atol) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_eq(a[k], b[k], atol) for k in a)
    return a == b

ref_ns = {{}}
cand_ns = {{}}
try:
    exec(compile({ref_src!r}, '<ref>', 'exec'), ref_ns)
    exec(compile({cand_src!r}, '<cand>', 'exec'), cand_ns)
except Exception as e:
    print(json.dumps({{"base_ok": False, "plus_ok": False, "err": f"compile/exec: {{type(e).__name__}}: {{e}}"}}))
    sys.exit(0)

if {entry_point!r} not in cand_ns:
    print(json.dumps({{"base_ok": False, "plus_ok": False, "err": "missing entry_point"}}))
    sys.exit(0)

ref_fn = ref_ns[{entry_point!r}]
cand_fn = cand_ns[{entry_point!r}]
atol = {atol!r}

base_ok = True
base_err = ""
try:
    test_ns = dict(cand_ns)
    exec(compile({orig_test!r}, '<orig_test>', 'exec'), test_ns)
    test_ns['check'](cand_fn)
except Exception as e:
    base_ok = False
    base_err = f"orig_test: {{type(e).__name__}}: {{e}}"

def _check_inputs(inputs, tag):
    for i, args in enumerate(inputs):
        a_ref = copy.deepcopy(args)
        a_cand = copy.deepcopy(args)
        try:
            exp = ref_fn(*a_ref)
        except Exception:
            continue
        try:
            got = cand_fn(*a_cand)
        except Exception as e:
            return False, f"{{tag}}[{{i}}]: {{type(e).__name__}}: {{e}}"
        if not _eq(got, exp, atol):
            return False, f"{{tag}}[{{i}}]: mismatch got={{repr(got)[:80]}} exp={{repr(exp)[:80]}}"
    return True, ""

if base_ok:
    b_ok, b_err = _check_inputs({base_inputs!r}, "base")
    if not b_ok:
        base_ok = False
        base_err = b_err

plus_ok = False
plus_err = base_err
if base_ok:
    plus_ok, plus_err = _check_inputs({plus_inputs!r}, "plus")

print(json.dumps({{"base_ok": base_ok, "plus_ok": plus_ok, "err": plus_err}}))
"""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(harness)
        tmp_path = Path(tf.name)
    try:
        proc = subprocess.run(
            [sys.executable, str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        out = (proc.stdout or "").strip().splitlines()
        if not out:
            return False, False, f"no output rc={proc.returncode} stderr={(proc.stderr or '')[:160]}"
        res = json.loads(out[-1])
        return bool(res.get("base_ok")), bool(res.get("plus_ok")), str(res.get("err") or "")
    except subprocess.TimeoutExpired:
        return False, False, f"timeout>{timeout_s}s"
    except Exception as exc:
        return False, False, f"runner error: {exc}"
    finally:
        tmp_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Suite evaluators
# ---------------------------------------------------------------------------

def _summarize_binary_suite(records: list[dict[str, Any]], key: str = "passed") -> dict[str, Any]:
    n = len(records)
    passed = sum(1 for r in records if r.get(key))
    lo, hi = wilson_ci(passed, n)
    decs = [float(r["decode_tok_s"]) for r in records if r.get("decode_tok_s")]
    toks = [int(r["completion_tokens"]) for r in records if r.get("completion_tokens")]
    return {
        "tasks_total": n,
        "passed": passed,
        "pass_rate": round(passed / max(1, n), 4),
        "wilson_95ci": [round(lo, 4), round(hi, 4)],
        "mean_decode_tok_s": round(sum(decs) / max(1, len(decs)), 3) if decs else None,
        "mean_completion_tokens": round(sum(toks) / max(1, len(toks)), 1) if toks else None,
        "tasks": records,
    }


def evaluate_aime24(
    client: DeterministicMagnitudeClient | None,
    tasks: list[dict[str, Any]],
    arm_slug: str,
    max_tokens: int,
    ckpt_entries: dict[str, Any],
    ckpt_path: Path,
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for idx, t in enumerate(tasks, 1):
        ck = _ckpt_key(arm_slug, "aime24", t["task_id"])
        if ck in ckpt_entries:
            records.append(ckpt_entries[ck])
            continue
        assert client is not None
        prompt = (
            "Solve the following AIME competition math problem carefully step by step.\n"
            "Every AIME answer is an integer from 0 to 999.\n"
            "End your response with the final integer inside \\boxed{...}.\n\n"
            f"Problem:\n{t['problem']}\n"
        )
        t0 = time.monotonic()
        resp, stats = client.generate_with_stats(
            "You are a precise Olympiad mathematics solver. End with \\boxed{integer}.",
            prompt,
            max_tokens=max_tokens,
        )
        wall = time.monotonic() - t0
        ok, extracted = grade_aime_answer(resp.content, t["gold"])
        dec = stats.get("predicted_per_second") or None
        ctok = stats.get("completion_tokens") or resp.completion_tokens
        rec = {
            "task_id": t["task_id"],
            "gold": t["gold"],
            "extracted": extracted,
            "passed": ok,
            "completion_tokens": ctok,
            "decode_tok_s": round(float(dec), 3) if dec else None,
            "wall_s": round(wall, 2),
        }
        records.append(rec)
        ckpt_entries[ck] = rec
        _save_checkpoint(ckpt_path, ckpt_entries)
        p_so_far = sum(1 for r in records if r["passed"])
        print(
            f"  [aime24] {idx}/{len(tasks)} {t['task_id']} pass={ok} "
            f"(pred={extracted} gold={t['gold']}) tot={p_so_far}/{idx} "
            f"tok={ctok} dec={rec['decode_tok_s']}",
            flush=True,
        )
    return _summarize_binary_suite(records)


def evaluate_math500(
    client: DeterministicMagnitudeClient | None,
    tasks: list[dict[str, Any]],
    arm_slug: str,
    max_tokens: int,
    ckpt_entries: dict[str, Any],
    ckpt_path: Path,
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for idx, t in enumerate(tasks, 1):
        ck = _ckpt_key(arm_slug, "math500_hard", t["task_id"])
        if ck in ckpt_entries:
            records.append(ckpt_entries[ck])
            continue
        assert client is not None
        prompt = (
            "Solve the following competition mathematics problem step by step.\n"
            "Put your final simplified answer inside \\boxed{...}.\n\n"
            f"Problem:\n{t['problem']}\n"
        )
        t0 = time.monotonic()
        resp, stats = client.generate_with_stats(
            "You are a precise competition mathematics solver. End with \\boxed{answer}.",
            prompt,
            max_tokens=max_tokens,
        )
        wall = time.monotonic() - t0
        ok, extracted = grade_math_answer(resp.content, t["gold"])
        dec = stats.get("predicted_per_second") or None
        ctok = stats.get("completion_tokens") or resp.completion_tokens
        rec = {
            "task_id": t["task_id"],
            "subject": t["subject"],
            "level": t["level"],
            "gold": t["gold"],
            "extracted": extracted,
            "passed": ok,
            "completion_tokens": ctok,
            "decode_tok_s": round(float(dec), 3) if dec else None,
            "wall_s": round(wall, 2),
        }
        records.append(rec)
        ckpt_entries[ck] = rec
        _save_checkpoint(ckpt_path, ckpt_entries)
        if idx % 5 == 0 or idx == len(tasks):
            p_so_far = sum(1 for r in records if r["passed"])
            print(f"  [math500_hard] {idx}/{len(tasks)} passed={p_so_far}/{idx}", flush=True)
    return _summarize_binary_suite(records)


def evaluate_mmlu_pro(
    client: DeterministicMagnitudeClient | None,
    tasks: list[dict[str, Any]],
    arm_slug: str,
    max_tokens: int,
    ckpt_entries: dict[str, Any],
    ckpt_path: Path,
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for idx, t in enumerate(tasks, 1):
        ck = _ckpt_key(arm_slug, "mmlu_pro", t["task_id"])
        if ck in ckpt_entries:
            records.append(ckpt_entries[ck])
            continue
        assert client is not None
        opts_txt = "\n".join(f"({LETTERS_10[i]}) {opt}" for i, opt in enumerate(t["options"]))
        prompt = (
            f"The following is a multiple-choice question in {t['category']}.\n"
            "Reason concisely step by step, then conclude with ONLY the single capital letter "
            "of the correct option inside \\boxed{X}.\n\n"
            f"Question:\n{t['question']}\n\nOptions:\n{opts_txt}\n"
        )
        t0 = time.monotonic()
        resp, stats = client.generate_with_stats(
            "You are an expert across science, math, engineering, and law. Conclude with \\boxed{X}.",
            prompt,
            max_tokens=max_tokens,
        )
        wall = time.monotonic() - t0
        ok, extracted = grade_mmlu_pro_answer(resp.content, t["gold"], len(t["options"]))
        dec = stats.get("predicted_per_second") or None
        ctok = stats.get("completion_tokens") or resp.completion_tokens
        rec = {
            "task_id": t["task_id"],
            "category": t["category"],
            "gold": t["gold"],
            "extracted": extracted,
            "passed": ok,
            "completion_tokens": ctok,
            "decode_tok_s": round(float(dec), 3) if dec else None,
            "wall_s": round(wall, 2),
        }
        records.append(rec)
        ckpt_entries[ck] = rec
        _save_checkpoint(ckpt_path, ckpt_entries)
        if idx % 5 == 0 or idx == len(tasks):
            p_so_far = sum(1 for r in records if r["passed"])
            print(f"  [mmlu_pro] {idx}/{len(tasks)} passed={p_so_far}/{idx}", flush=True)
    return _summarize_binary_suite(records)


def evaluate_humaneval_plus(
    client: DeterministicMagnitudeClient | None,
    tasks: list[dict[str, Any]],
    arm_slug: str,
    max_tokens: int,
    ckpt_entries: dict[str, Any],
    ckpt_path: Path,
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for idx, t in enumerate(tasks, 1):
        ck = _ckpt_key(arm_slug, "humaneval_plus", t["task_id"])
        if ck in ckpt_entries:
            records.append(ckpt_entries[ck])
            continue
        assert client is not None
        prompt = (
            "Complete the following Python function accurately, handling all edge cases.\n"
            "Return ONLY valid Python code inside a ```python``` code block.\n\n"
            f"```python\n{t['prompt']}\n```\n"
        )
        t0 = time.monotonic()
        resp, stats = client.generate_with_stats(
            "You are an expert Python engineer. Return ONLY valid Python code inside ```python```.",
            prompt,
            max_tokens=max_tokens,
        )
        wall = time.monotonic() - t0
        code = extract_python_code(resp.content) or resp.content
        base_ok, plus_ok, err = run_humaneval_plus_tests(t, code)
        dec = stats.get("predicted_per_second") or None
        ctok = stats.get("completion_tokens") or resp.completion_tokens
        rec = {
            "task_id": t["task_id"],
            "base_passed": base_ok,
            "passed": plus_ok,
            "error": err[:200] if err else None,
            "completion_tokens": ctok,
            "decode_tok_s": round(float(dec), 3) if dec else None,
            "wall_s": round(wall, 2),
        }
        records.append(rec)
        ckpt_entries[ck] = rec
        _save_checkpoint(ckpt_path, ckpt_entries)
        if idx % 5 == 0 or idx == len(tasks):
            b_ok = sum(1 for r in records if r.get("base_passed"))
            p_ok = sum(1 for r in records if r.get("passed"))
            print(f"  [humaneval_plus] {idx}/{len(tasks)} base={b_ok}/{idx} plus={p_ok}/{idx}", flush=True)

    summary = _summarize_binary_suite(records, key="passed")
    base_passed = sum(1 for r in records if r.get("base_passed"))
    summary["base_passed"] = base_passed
    summary["base_pass_rate"] = round(base_passed / max(1, len(records)), 4)
    return summary


# ---------------------------------------------------------------------------
# Paired statistical comparison + explicit per-task disagreement audit
# ---------------------------------------------------------------------------

def compute_hard_paired_comparison(stock: dict[str, Any], cand: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "baseline": stock["label"],
        "candidate": cand["label"],
        "suites": {},
    }
    s_suites = stock.get("suites") or {}
    c_suites = cand.get("suites") or {}
    for sname in sorted(set(s_suites) & set(c_suites)):
        st = {r["task_id"]: bool(r.get("passed")) for r in (s_suites[sname].get("tasks") or [])}
        ct = {r["task_id"]: bool(r.get("passed")) for r in (c_suites[sname].get("tasks") or [])}
        common = sorted(set(st) & set(ct))
        if not common:
            continue
        both_pass = sum(1 for k in common if st[k] and ct[k])
        stock_only = [k for k in common if st[k] and not ct[k]]
        cand_only = [k for k in common if not st[k] and ct[k]]
        both_fail = sum(1 for k in common if not st[k] and not ct[k])
        n = len(common)
        s_rate = (both_pass + len(stock_only)) / n
        c_rate = (both_pass + len(cand_only)) / n
        out["suites"][sname] = {
            "paired_n": n,
            "baseline_passed": both_pass + len(stock_only),
            "candidate_passed": both_pass + len(cand_only),
            "baseline_rate": round(s_rate, 4),
            "candidate_rate": round(c_rate, 4),
            "delta_pp": round((c_rate - s_rate) * 100.0, 2),
            "both_pass": both_pass,
            "both_fail": both_fail,
            "stock_only_pass_n": len(stock_only),
            "candidate_only_pass_n": len(cand_only),
            "stock_only_pass_ids": stock_only,
            "candidate_only_pass_ids": cand_only,
            "mcnemar_exact_p": round(mcnemar_exact_p(len(stock_only), len(cand_only)), 6),
        }
    return out


# ---------------------------------------------------------------------------
# Arm runner & CLI
# ---------------------------------------------------------------------------

def _run_hard_arm(
    *,
    label: str,
    mag_bin: Path | None,
    mag_inst: Path | None,
    args: argparse.Namespace,
    aime_tasks: list[dict[str, Any]],
    math_tasks: list[dict[str, Any]],
    mmlu_tasks: list[dict[str, Any]],
    hep_tasks: list[dict[str, Any]],
    ruler_contexts: list[int],
    ckpt_entries: dict[str, Any],
    ckpt_path: Path,
) -> dict[str, Any]:
    arm_slug = _slugify(label)
    suites: dict[str, Any] = {}
    peak_vram: dict[str, int | None] = {}

    if args.dry_run:
        native_build = "dry-run"
        if aime_tasks:
            suites["aime24"] = _summarize_binary_suite([
                {"task_id": t["task_id"], "gold": t["gold"], "extracted": t["gold"], "passed": True, "completion_tokens": 50, "decode_tok_s": 10.0, "wall_s": 0.1}
                for t in aime_tasks
            ])
        if math_tasks:
            suites["math500_hard"] = _summarize_binary_suite([
                {"task_id": t["task_id"], "gold": t["gold"], "extracted": t["gold"], "passed": True, "completion_tokens": 50, "decode_tok_s": 10.0, "wall_s": 0.1}
                for t in math_tasks
            ])
        if mmlu_tasks:
            suites["mmlu_pro"] = _summarize_binary_suite([
                {"task_id": t["task_id"], "gold": t["gold"], "extracted": t["gold"], "passed": True, "completion_tokens": 50, "decode_tok_s": 10.0, "wall_s": 0.1}
                for t in mmlu_tasks
            ])
        if hep_tasks:
            s = _summarize_binary_suite([
                {"task_id": t["task_id"], "base_passed": True, "passed": True, "completion_tokens": 50, "decode_tok_s": 10.0, "wall_s": 0.1}
                for t in hep_tasks
            ])
            s["base_passed"] = len(hep_tasks)
            s["base_pass_rate"] = 1.0
            suites["humaneval_plus"] = s
        return {"label": label, "slug": arm_slug, "native_build": native_build, "peak_vram_mib": peak_vram, "suites": suites}

    assert mag_bin is not None and mag_inst is not None
    native_build = _sync_installation(mag_bin, mag_inst)

    short_cached = (
        all(_ckpt_key(arm_slug, "aime24", t["task_id"]) in ckpt_entries for t in aime_tasks)
        and all(_ckpt_key(arm_slug, "math500_hard", t["task_id"]) in ckpt_entries for t in math_tasks)
        and all(_ckpt_key(arm_slug, "mmlu_pro", t["task_id"]) in ckpt_entries for t in mmlu_tasks)
        and all(_ckpt_key(arm_slug, "humaneval_plus", t["task_id"]) in ckpt_entries for t in hep_tasks)
    )

    if aime_tasks or math_tasks or mmlu_tasks or hep_tasks:
        if short_cached:
            client = None
            proc = log_f = vmon = None
        else:
            proc, log_f, base_url, model_id, chat_props, _load_s, vmon = _start_server_and_load(
                mag_bin=mag_bin,
                mag_inst=mag_inst,
                model_dir=args.model_dir,
                mag_store=args.store,
                mag_cache=args.cache,
                log_path=args.log_dir / f"{arm_slug}_hard_ctx8192.log",
                context_tokens=8192,
                vram_max_bytes=args.vram_max_bytes,
                host_max_bytes=args.host_max_bytes,
            )
            client = DeterministicMagnitudeClient(base_url, model_id, chat_props, max_tokens=args.aime_max_tokens)
        try:
            if mmlu_tasks:
                print(f"\n=== [{label}] MMLU-Pro ({len(mmlu_tasks)} tasks) ===", flush=True)
                suites["mmlu_pro"] = evaluate_mmlu_pro(client, mmlu_tasks, arm_slug, args.mmlu_max_tokens, ckpt_entries, ckpt_path)
            if hep_tasks:
                print(f"\n=== [{label}] HumanEval+ ({len(hep_tasks)} tasks) ===", flush=True)
                suites["humaneval_plus"] = evaluate_humaneval_plus(client, hep_tasks, arm_slug, args.humaneval_max_tokens, ckpt_entries, ckpt_path)
            if math_tasks:
                print(f"\n=== [{label}] MATH-500 L{args.math_min_level}+ ({len(math_tasks)} tasks) ===", flush=True)
                suites["math500_hard"] = evaluate_math500(client, math_tasks, arm_slug, args.math_max_tokens, ckpt_entries, ckpt_path)
            if aime_tasks:
                print(f"\n=== [{label}] AIME 2024 ({len(aime_tasks)} tasks) ===", flush=True)
                suites["aime24"] = evaluate_aime24(client, aime_tasks, arm_slug, args.aime_max_tokens, ckpt_entries, ckpt_path)
        finally:
            if proc is not None and log_f is not None and vmon is not None:
                peak_vram["hard_8k"] = _stop_server(proc, log_f, vmon)

    for ctx in ruler_contexts:
        print(f"\n=== [{label}] RULER-{ctx} ({4 * args.ruler_trials} tasks) ===", flush=True)
        expected_rids = [
            f"ruler_{ctx}_{fam}_t{tr}"
            for tr in range(args.ruler_trials)
            for fam in ("niah_multikey_2", "niah_multivalue", "vt_4hop", "qa_multihop")
        ]
        if all(_ckpt_key(arm_slug, f"ruler_{ctx}", tid) in ckpt_entries for tid in expected_rids):
            suites[f"ruler_{ctx}"] = _evaluate_ruler_tier(
                client=None, context_tier=ctx, trials=args.ruler_trials, arm_slug=arm_slug,
                ckpt_entries=ckpt_entries, ckpt_path=ckpt_path, dry_filler_lines=20,
            )
            continue
        proc, log_f, base_url, model_id, chat_props, _load_s, vmon = _start_server_and_load(
            mag_bin=mag_bin,
            mag_inst=mag_inst,
            model_dir=args.model_dir,
            mag_store=args.store,
            mag_cache=args.cache,
            log_path=args.log_dir / f"{arm_slug}_ruler_{ctx}.log",
            context_tokens=ctx,
            vram_max_bytes=args.vram_max_bytes,
            host_max_bytes=args.host_max_bytes,
        )
        try:
            client_r = DeterministicMagnitudeClient(base_url, model_id, chat_props, max_tokens=160)
            suites[f"ruler_{ctx}"] = _evaluate_ruler_tier(
                client=client_r, context_tier=ctx, trials=args.ruler_trials, arm_slug=arm_slug,
                ckpt_entries=ckpt_entries, ckpt_path=ckpt_path,
            )
        finally:
            peak_vram[f"ruler_{ctx}"] = _stop_server(proc, log_f, vmon)

    return {
        "label": label,
        "slug": arm_slug,
        "native_build": native_build,
        "peak_vram_mib": peak_vram,
        "suites": suites,
    }


def _print_hard_summary(arm: dict[str, Any]) -> None:
    print(f"\n--- Hard Suite Summary: {arm['label']} ({arm['native_build']}) ---", flush=True)
    for k, s in (arm.get("suites") or {}).items():
        if k == "humaneval_plus":
            print(
                f"  {k:14s}: base={s.get('base_passed')}/{s['tasks_total']} ({s.get('base_pass_rate', 0):.1%}) | "
                f"plus={s['passed']}/{s['tasks_total']} ({s['pass_rate']:.1%}) | dec={s.get('mean_decode_tok_s')} tok/s",
                flush=True,
            )
        else:
            print(
                f"  {k:14s}: {s['passed']}/{s['tasks_total']} ({s['pass_rate']:.1%}) | "
                f"dec={s.get('mean_decode_tok_s')} tok/s",
                flush=True,
            )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Non-saturated public benchmark A/B suite (AIME24, MATH-500 L5, MMLU-Pro, HumanEval+, RULER-128k).")
    p.add_argument("--stock-bin", type=Path, required=False, default=None)
    p.add_argument("--stock-inst", type=Path, required=False, default=None)
    p.add_argument("--hadamard-bin", type=Path, default=None)
    p.add_argument("--hadamard-inst", type=Path, default=None)
    p.add_argument("--clifford-bin", type=Path, default=None)
    p.add_argument("--clifford-inst", type=Path, default=None)
    p.add_argument("--turboquant-bin", type=Path, default=None)
    p.add_argument("--turboquant-inst", type=Path, default=None)
    p.add_argument("--turboquant-label", type=str, default="OpenQuantum TurboQuant LM3 3-bit Vulkan")
    p.add_argument("--model-dir", type=Path, default=Path("work_win64/models/qwen4-heretic-v3-iq4xs"))
    p.add_argument("--store", type=Path, default=Path("work_win64/mag_store_k4v4_vk"))
    p.add_argument("--cache", type=Path, default=Path("work_win64/mag_cache_k4v4_vk"))
    p.add_argument("--dataset-cache", type=Path, default=Path("work_win64/dataset_cache"))
    p.add_argument("--log-dir", type=Path, default=Path("work_win64/mag_logs_hard_bench"))
    p.add_argument("--vram-max-bytes", type=int, default=6_600_000_000)
    p.add_argument("--host-max-bytes", type=int, default=10_000_000_000)
    p.add_argument("--aime-limit", type=int, default=15, help="AIME 2024 items (15 = full AIME I, 30 = I+II, 0 = skip).")
    p.add_argument("--math-limit", type=int, default=25, help="MATH-500 hard items (0 = skip).")
    p.add_argument("--math-min-level", type=int, default=5)
    p.add_argument("--mmlu-pro-limit", type=int, default=40, help="Stratified MMLU-Pro 10-choice items (0 = skip).")
    p.add_argument("--humaneval-plus-start", type=int, default=50)
    p.add_argument("--humaneval-plus-limit", type=int, default=30, help="HumanEval+ items (0 = skip).")
    p.add_argument("--ruler-contexts", type=str, default="131072", help="Comma-separated RULER context sizes (e.g. 131072).")
    p.add_argument("--ruler-trials", type=int, default=1)
    p.add_argument("--aime-max-tokens", type=int, default=2048)
    p.add_argument("--math-max-tokens", type=int, default=1536)
    p.add_argument("--mmlu-max-tokens", type=int, default=768)
    p.add_argument("--humaneval-max-tokens", type=int, default=768)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--out", type=Path, default=Path("work_win64/hard_bench/windows_rtx2070s_8gb_hard_benchmarks_ab.json"))
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    ruler_contexts = _parse_int_csv(args.ruler_contexts) if args.ruler_contexts.strip() else []
    ckpt_path = args.out.with_suffix(args.out.suffix + ".ckpt.json")
    ckpt_entries = _load_checkpoint(ckpt_path) if args.resume else {}

    provenance: dict[str, Any] = {}
    aime_tasks, math_tasks, mmlu_tasks, hep_tasks = [], [], [], []
    if args.dry_run:
        aime_tasks = [{"task_id": "aime24_00", "problem": "2+2", "gold": "4"}]
        math_tasks = [{"task_id": "math500_L5_000", "subject": "Algebra", "level": 5, "problem": "x=1", "gold": "1"}]
        mmlu_tasks = [{"task_id": "mmlupro_0", "category": "math", "question": "1+1?", "options": ["1", "2", "3"], "gold": "B"}]
        hep_tasks = [{"task_id": "HumanEval/0", "prompt": "def f(x):\n", "entry_point": "f", "canonical_solution": "    return x\n", "test": "def check(c): assert c(1)==1", "base_input": [[1]], "plus_input": [[2]], "atol": 0}]
        ruler_contexts = []
    else:
        if args.aime_limit > 0:
            aime_tasks, provenance["aime24"] = load_aime24_tasks(args.dataset_cache, args.aime_limit)
        if args.math_limit > 0:
            math_tasks, provenance["math500_hard"] = load_math500_tasks(args.dataset_cache, args.math_limit, args.math_min_level)
        if args.mmlu_pro_limit > 0:
            mmlu_tasks, provenance["mmlu_pro"] = load_mmlu_pro_tasks(args.dataset_cache, args.mmlu_pro_limit)
        if args.humaneval_plus_limit > 0:
            hep_tasks, provenance["humaneval_plus"] = load_humaneval_plus_tasks(
                args.dataset_cache, args.humaneval_plus_limit, args.humaneval_plus_start
            )

    gpu_name = "mock-gpu"
    if not args.dry_run:
        try:
            gpu_name = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                text=True,
            ).strip().splitlines()[0]
        except Exception:
            gpu_name = sys.platform

    arms_spec: list[tuple[str, Path | None, Path | None]] = []
    if args.dry_run:
        arms_spec = [
            ("Stock magnitude 0.1.0 (K8/V4)", None, None),
            ("OpenQuantum Hadamard K4/V4 Vulkan", None, None),
            ("OpenQuantum Clifford K2/V4 G64 Vulkan", None, None),
        ]
    else:
        if args.stock_bin and args.stock_inst:
            arms_spec.append(("Stock magnitude 0.1.0 (K8/V4)", args.stock_bin, args.stock_inst))
        if args.hadamard_bin and args.hadamard_inst:
            arms_spec.append(("OpenQuantum Hadamard K4/V4 Vulkan", args.hadamard_bin, args.hadamard_inst))
        if args.clifford_bin and args.clifford_inst:
            arms_spec.append(("OpenQuantum Clifford K2/V4 G64 Vulkan", args.clifford_bin, args.clifford_inst))
        if args.turboquant_bin and args.turboquant_inst:
            arms_spec.append((args.turboquant_label, args.turboquant_bin, args.turboquant_inst))

    existing_engines: list[dict[str, Any]] = []
    if args.resume and args.out.exists():
        try:
            prev = json.loads(args.out.read_text(encoding="utf-8"))
            new_labels = {lbl for lbl, _, _ in arms_spec}
            existing_engines = [e for e in prev.get("engines", []) if e.get("label") not in new_labels]
        except Exception:
            existing_engines = []

    report: dict[str, Any] = {
        "benchmark_type": "hard_public_benchmarks_ab",
        "dry_run": bool(args.dry_run),
        "gpu": gpu_name,
        "model": "OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF (UD-IQ4_XS, 32.04 GB)",
        "temperature": 0.0,
        "vram_max_bytes": args.vram_max_bytes,
        "host_max_bytes": args.host_max_bytes,
        "provenance": provenance,
        "engines": existing_engines,
        "paired_comparisons": [],
    }

    for label, bin_p, inst_p in arms_spec:
        arm_res = _run_hard_arm(
            label=label,
            mag_bin=bin_p,
            mag_inst=inst_p,
            args=args,
            aime_tasks=aime_tasks,
            math_tasks=math_tasks,
            mmlu_tasks=mmlu_tasks,
            hep_tasks=hep_tasks,
            ruler_contexts=ruler_contexts,
            ckpt_entries=ckpt_entries,
            ckpt_path=ckpt_path,
        )
        report["engines"].append(arm_res)
        _print_hard_summary(arm_res)
        if len(report["engines"]) >= 2:
            stock_arm = report["engines"][0]
            report["paired_comparisons"] = [
                compute_hard_paired_comparison(stock_arm, cand) for cand in report["engines"][1:]
            ]
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    _save_checkpoint(ckpt_path, ckpt_entries)
    print(f"\nHARD_BENCH_DONE -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
