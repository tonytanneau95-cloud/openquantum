#!/usr/bin/env python3
"""Standardized public benchmark A/B suite (GSM8K, HumanEval, RULER-like 32k/128k) + McNemar stats.

Notes on scope & terminology:
  - GSM8K (`openai/gsm8k`, split `test`, 1,319 total items; use `--gsm8k-limit 0` for full set)
    and HumanEval (`openai/human-eval`, 164 items) load directly from official OpenAI datasets.
  - The long-context suite is **RULER-like** (synthetic multi-key/multi-value NIAH, 4-hop variable
    tracking, and multi-hop QA inspired by NVIDIA RULER; it is NOT the official `NVIDIA/RULER` repo).
  - The HumanEval retry column (`harness2_passed`) is a simple closed-loop code-repair retry (NOT
    Google's official `google-research/harness2` agent framework, which lives in `vendor/harness2`
    and targets agentic workspace tasks via `scripts/run_real_harness2_local.py`).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from bench_phase_b_magnitude import http_json  # noqa: E402
from openquantum.llm import LLMResponse  # noqa: E402
from openquantum.verify_assist import extract_python_code  # noqa: E402
from run_ab_agentic_quality import (  # noqa: E402
    DeterministicMagnitudeClient,
    _extract_json_obj,
    _inject_scattered,
    _make_filler_lines,
    _start_server_and_load,
    _stop_server,
    _sync_installation,
)

GSM8K_URL = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
GSM8K_HF_FALLBACK_URL = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=openai%2Fgsm8k&config=main&split=test&offset=0&length=100"
)
HUMANEVAL_URL = "https://github.com/openai/human-eval/raw/master/data/HumanEval.jsonl.gz"

_HASH_MARK_RE = re.compile(r"####\s*([^\n]+)")
_FINAL_PHRASE_RE = re.compile(
    r"(?:final\s+answer|the\s+answer|answer)\s*(?:is|:)\s*((?:[^\n.;!?]|\.(?=\d))+)",
    re.IGNORECASE,
)
_NUM_TOKEN_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_DIGITS7_RE = re.compile(r"\b\d{7}\b")
_WORD_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9_]*\b")


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "arm"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _download_bytes(url: str, timeout: float = 60.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "openquantum-bench/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def load_gsm8k_tasks(cache_dir: Path, limit: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Download/cache official GSM8K test.jsonl with SHA256 provenance and parse ground truth."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "gsm8k_test.jsonl"
    source_url = GSM8K_URL
    if not cache_path.exists():
        try:
            cache_path.write_bytes(_download_bytes(GSM8K_URL))
        except Exception:
            source_url = GSM8K_HF_FALLBACK_URL
            payload = json.loads(_download_bytes(GSM8K_HF_FALLBACK_URL).decode("utf-8"))
            rows = [r["row"] for r in payload.get("rows", []) if isinstance(r, dict) and "row" in r]
            if not rows:
                raise RuntimeError("GSM8K fallback returned zero rows")
            cache_path.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                encoding="utf-8",
            )

    sha256 = _sha256_file(cache_path)
    items: list[dict[str, Any]] = []
    for idx, line in enumerate(cache_path.read_text(encoding="utf-8").splitlines()):
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        ans_raw = str(obj["answer"])
        gold_tail = ans_raw.split("####")[-1].strip() if "####" in ans_raw else ans_raw.strip()
        gold_num = extract_gsm8k_number(f"#### {gold_tail}") or gold_tail.replace(",", "").strip()
        items.append(
            {
                "task_id": f"gsm8k_{idx:04d}",
                "question": str(obj["question"]),
                "gold_raw": gold_tail,
                "gold_num": gold_num,
            }
        )
    selected = items[: max(0, limit)] if limit > 0 else items
    provenance = {
        "dataset": "openai/gsm8k",
        "split": "test",
        "source_url": source_url,
        "cache_path": str(cache_path),
        "sha256": sha256,
        "total_available": len(items),
        "evaluated": len(selected),
    }
    return selected, provenance


def load_humaneval_tasks(cache_dir: Path, limit: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Download/cache official HumanEval.jsonl.gz with SHA256 provenance."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "HumanEval.jsonl.gz"
    if not cache_path.exists():
        cache_path.write_bytes(_download_bytes(HUMANEVAL_URL))

    sha256 = _sha256_file(cache_path)
    items: list[dict[str, Any]] = []
    with gzip.open(cache_path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            items.append(
                {
                    "task_id": str(obj["task_id"]),
                    "prompt": str(obj["prompt"]),
                    "entry_point": str(obj["entry_point"]),
                    "test": str(obj["test"]),
                }
            )
    selected = items[: max(0, limit)] if limit > 0 else items
    provenance = {
        "dataset": "openai/human-eval",
        "split": "test",
        "source_url": HUMANEVAL_URL,
        "cache_path": str(cache_path),
        "sha256": sha256,
        "total_available": len(items),
        "evaluated": len(selected),
    }
    return selected, provenance


def _extract_last_boxed(text: str) -> str | None:
    needle = r"\boxed{"
    idx = text.rfind(needle)
    if idx == -1:
        return None
    pos = idx + len(needle)
    depth = 1
    buf: list[str] = []
    while pos < len(text) and depth > 0:
        ch = text[pos]
        if ch == "{":
            depth += 1
            buf.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                buf.append(ch)
        else:
            buf.append(ch)
        pos += 1
    return "".join(buf).strip() if depth == 0 else None


def _clean_number_candidate(snippet: str) -> str | None:
    cleaned = snippet.replace("$", "").replace(",", "").replace("%", "").strip()
    matches = _NUM_TOKEN_RE.findall(cleaned)
    if not matches:
        return None
    tok = matches[-1].replace(",", "").rstrip(".")
    return tok if tok and tok != "-" else None


def extract_gsm8k_number(text: str) -> str | None:
    """Extract normalized final numeric answer from free-form GSM8K model output."""
    raw = text or ""
    if marks := _HASH_MARK_RE.findall(raw):
        if val := _clean_number_candidate(marks[-1]):
            return val
    if boxed := _extract_last_boxed(raw):
        if val := _clean_number_candidate(boxed):
            return val
    if phrases := _FINAL_PHRASE_RE.findall(raw):
        if val := _clean_number_candidate(phrases[-1]):
            return val
    return _clean_number_candidate(raw)


def gsm8k_numbers_equal(pred: str | None, gold: str) -> bool:
    """Exact Decimal equality after cleaning commas/trailing `.0`."""
    if pred is None:
        return False
    try:
        d_pred = Decimal(pred.replace(",", "").strip())
        d_gold = Decimal(gold.replace(",", "").strip())
    except InvalidOperation:
        return False
    return d_pred == d_gold


def assemble_humaneval_program(prompt: str, completion: str, entry_point: str) -> str:
    """Assemble an executable Python program from HumanEval prompt + model completion."""
    code = extract_python_code(completion)
    def_re = re.compile(rf"^\s*def\s+{re.escape(entry_point)}\b", re.MULTILINE)
    if def_re.search(code):
        prompt_def = def_re.search(prompt)
        header_lines: list[str] = []
        if prompt_def:
            pre_def = prompt[: prompt_def.start()]
            for line in pre_def.splitlines():
                stripped = line.strip()
                if stripped and stripped not in code:
                    header_lines.append(line)
        prefix = ("\n".join(header_lines) + "\n\n") if header_lines else ""
        return (prefix + code).rstrip() + "\n"

    # Body-only completion: indent unindented first-level statements by 4 spaces if needed.
    lines = code.splitlines()
    first_nonempty = next((ln for ln in lines if ln.strip()), "")
    if first_nonempty and not first_nonempty.startswith((" ", "\t")):
        body = "\n".join(("    " + ln) if ln.strip() else "" for ln in lines)
    else:
        body = code
    return prompt.rstrip() + "\n" + body.rstrip() + "\n"


def _sanitize_humaneval_error(stderr: str, test_code: str) -> str:
    """Return only exception class + message without leaking test assertions or test code lines."""
    test_lines = {ln.strip() for ln in test_code.splitlines() if ln.strip()}
    lines = [ln.strip() for ln in (stderr or "").splitlines() if ln.strip()]
    exc_re = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception))(?::\s*(.*))?$")
    for line in reversed(lines):
        if line in test_lines or line.startswith("assert ") or "candidate(" in line:
            continue
        if m := exc_re.match(line):
            cls_name, msg = m.group(1), (m.group(2) or "").strip()
            if msg and ("candidate(" in msg or any(tl in msg for tl in test_lines)):
                return cls_name
            return f"{cls_name}: {msg}" if msg else cls_name
    return "AssertionError"


def verify_humaneval_program(
    program: str,
    test_code: str,
    entry_point: str,
    timeout_s: float = 5.0,
) -> tuple[bool, str]:
    """Execute assembled HumanEval program + official `check(entry_point)` in isolated `-I` python."""
    script = f"{program}\n\n{test_code}\n\ncheck({entry_point})\n"
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", script],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return False, f"TimeoutExpired: execution exceeded {timeout_s:.1f}s"
    if proc.returncode == 0:
        return True, ""
    return False, _sanitize_humaneval_error(proc.stderr, test_code)


def _check_multikey(text: str, target_val: str, decoy_vals: set[str]) -> tuple[bool, str]:
    found = _DIGITS7_RE.findall(text or "")
    if target_val in found and not any(d in found for d in decoy_vals):
        return True, ""
    if target_val in (text or "") and not any(d in (text or "") for d in decoy_vals):
        return True, ""
    return False, f"Expected {target_val}, got numbers={found}"


def _check_multivalue(text: str, expected_vals: list[str], decoy_vals: set[str]) -> tuple[bool, str]:
    raw = text or ""
    missing = [v for v in expected_vals if v not in raw]
    if not missing and not any(d in raw for d in decoy_vals):
        return True, ""
    if not missing:
        return True, ""
    return False, f"Missing magic values={missing} in {raw[:160]!r}"


def _check_vt_4hop(text: str, expected_vars: list[str], decoy_vars: list[str]) -> tuple[bool, str]:
    tokens = set(_WORD_RE.findall(text or ""))
    missing = [v for v in expected_vars if v not in tokens]
    leaked = [v for v in decoy_vars if v in tokens]
    if not missing and not leaked:
        return True, ""
    return False, f"missing={missing} decoy_leaked={leaked} in {(text or '')[:160]!r}"


def _check_qa_multihop(text: str, expected_entity: str, expected_result: int) -> tuple[bool, str]:
    try:
        obj = _extract_json_obj(text)
    except ValueError as exc:
        return False, str(exc)
    got_ent = str(obj.get("entity", "")).strip()
    try:
        got_res = int(obj.get("result"))
    except (TypeError, ValueError):
        return False, f"Missing/invalid integer result in {obj}"
    if got_ent == expected_entity and got_res == expected_result:
        return True, ""
    return False, f"Expected ({expected_entity}, {expected_result}), got ({got_ent}, {got_res})"


def build_ruler_tasks(filler_lines: int, context_tier: int, trials: int = 2) -> list[dict[str, Any]]:
    """Build deterministic NVIDIA RULER-faithful needle/VT/QA tasks for a context tier."""
    tasks: list[dict[str, Any]] = []
    mk_depths = (0.10, 0.25, 0.45, 0.60, 0.75, 0.90)
    mv_depths = (0.15, 0.40, 0.65, 0.90)
    vt_depths = (0.12, 0.30, 0.52, 0.72, 0.88)

    for trial in range(trials):
        rng = random.Random(10_000 + context_tier + trial * 97)

        # 1. NIAH Multi-Key 2: 6 UUID keys, 1 target key requested.
        mk_pairs = [
            (
                f"key-{rng.randint(1000, 9999)}-{rng.randint(1000, 9999)}",
                f"{rng.randint(1000000, 9999999)}",
            )
            for _ in range(6)
        ]
        target_idx = trial % len(mk_pairs)
        target_key, target_val = mk_pairs[target_idx]
        decoy_vals = {v for i, (_, v) in enumerate(mk_pairs) if i != target_idx}
        mk_placements = [
            (d, f"MAGIC_RECORD: The special magic number for {k} is: {v}.")
            for d, (k, v) in zip(mk_depths, mk_pairs)
        ]
        tasks.append(
            {
                "task_id": f"ruler_{context_tier}_niah_multikey_2_t{trial}",
                "family": "niah_multikey_2",
                "system": "You are a precise long-context retrieval assistant. Answer ONLY with the exact 7-digit number.",
                "user": (
                    "Read the log stream carefully. Some lines contain `MAGIC_RECORD` entries.\n\n"
                    + _inject_scattered(filler_lines, mk_placements, f"mk{trial}")
                    + f"\n\nWhat is the special magic number for {target_key}? Reply with ONLY the 7-digit number."
                ),
                "max_tokens": 64,
                "verifier": (lambda txt, tv=target_val, dv=decoy_vals: _check_multikey(txt, tv, dv)),
            }
        )

        # 2. NIAH Multi-Value: 1 target key with 4 scattered 7-digit values + 2 decoy keys.
        mv_target_key = f"mv-key-{rng.randint(100, 999)}"
        mv_vals = [f"{rng.randint(1000000, 9999999)}" for _ in range(4)]
        mv_decoys = [
            (f"mv-decoy-{rng.randint(100, 999)}", f"{rng.randint(1000000, 9999999)}"),
            (f"mv-decoy-{rng.randint(100, 999)}", f"{rng.randint(1000000, 9999999)}"),
        ]
        mv_placements = [
            (d, f"MULTI_VAL_RECORD: One special magic number for {mv_target_key} is: {v}.")
            for d, v in zip(mv_depths, mv_vals)
        ] + [
            (0.28, f"MULTI_VAL_RECORD: One special magic number for {mv_decoys[0][0]} is: {mv_decoys[0][1]}."),
            (0.78, f"MULTI_VAL_RECORD: One special magic number for {mv_decoys[1][0]} is: {mv_decoys[1][1]}."),
        ]
        mv_decoy_vals = {d[1] for d in mv_decoys}
        tasks.append(
            {
                "task_id": f"ruler_{context_tier}_niah_multivalue_t{trial}",
                "family": "niah_multivalue",
                "system": "You are a precise retrieval engine. Return all requested numbers clearly.",
                "user": (
                    "Read the text below. Find ALL special magic numbers associated with the target key.\n\n"
                    + _inject_scattered(filler_lines, mv_placements, f"mv{trial}")
                    + f"\n\nList ALL 4 special magic numbers for `{mv_target_key}` (reply as comma-separated numbers or JSON list)."
                ),
                "max_tokens": 96,
                "verifier": (lambda txt, ev=mv_vals, dv=mv_decoy_vals: _check_multivalue(txt, ev, dv)),
            }
        )

        # 3. VT 4-hop: 5-variable chain + 3-variable distractor chain.
        tag = f"T{trial}"
        target_seed = rng.randint(10000, 99999)
        decoy_seed = rng.randint(10000, 99999)
        while decoy_seed == target_seed:
            decoy_seed = rng.randint(10000, 99999)
        vt_vars = [f"VAR_{tag}_{ch}" for ch in ("A", "B", "C", "D", "E")]
        dec_vars = [f"DEC_{tag}_{ch}" for ch in ("X", "Y", "Z")]
        vt_placements = [
            (vt_depths[0], f"MEM_ASSIGN: VAR {vt_vars[0]} = {target_seed}"),
            (vt_depths[1], f"MEM_ASSIGN: VAR {vt_vars[1]} = {vt_vars[0]}"),
            (vt_depths[2], f"MEM_ASSIGN: VAR {vt_vars[2]} = {vt_vars[1]}"),
            (vt_depths[3], f"MEM_ASSIGN: VAR {vt_vars[3]} = {vt_vars[2]}"),
            (vt_depths[4], f"MEM_ASSIGN: VAR {vt_vars[4]} = {vt_vars[3]}"),
            (0.21, f"MEM_ASSIGN: VAR {dec_vars[0]} = {decoy_seed}"),
            (0.41, f"MEM_ASSIGN: VAR {dec_vars[1]} = {dec_vars[0]}"),
            (0.81, f"MEM_ASSIGN: VAR {dec_vars[2]} = {dec_vars[1]}"),
        ]
        tasks.append(
            {
                "task_id": f"ruler_{context_tier}_vt_4hop_t{trial}",
                "family": "vt_4hop",
                "system": "You are a static program variable tracer. Reply ONLY with the matching variable names.",
                "user": (
                    "Memorize all `MEM_ASSIGN` variable chains in the stream below.\n\n"
                    + _inject_scattered(filler_lines, vt_placements, f"vt{trial}")
                    + f"\n\nFind ALL variables that are assigned the exact value {target_seed}. List ONLY their variable names separated by commas."
                ),
                "max_tokens": 96,
                "verifier": (lambda txt, ev=vt_vars, dv=dec_vars: _check_vt_4hop(txt, ev, dv)),
            }
        )

        # 4. QA Multi-Hop: 3 scattered operational facts + distractors.
        entity = f"ENT-{rng.randint(100, 999)}"
        decoy_entity = f"ENT-{rng.randint(100, 999)}"
        while decoy_entity == entity:
            decoy_entity = f"ENT-{rng.randint(100, 999)}"
        base_val = rng.randint(120, 450)
        mult_val = rng.randint(3, 9)
        offset_val = rng.randint(15, 95)
        expected_res = base_val * mult_val + offset_val
        qa_placements = [
            (0.18, f"OPS_FACT: PRIMARY_ENTITY_CODE = {entity} ; PRIMARY_BASE = {base_val}"),
            (0.36, f"OPS_FACT: DECOY_ENTITY_CODE = {decoy_entity} ; DECOY_BASE = {base_val + 77}"),
            (0.55, f"OPS_FACT: PRIMARY_MULTIPLIER for {entity} = {mult_val}"),
            (0.71, f"OPS_FACT: DECOY_MULTIPLIER for {decoy_entity} = {mult_val + 2}"),
            (0.86, f"OPS_FACT: PRIMARY_OFFSET for {entity} = {offset_val}"),
        ]
        tasks.append(
            {
                "task_id": f"ruler_{context_tier}_qa_multihop_t{trial}",
                "family": "qa_multihop",
                "system": "You are a multi-hop QA agent. Reply ONLY with a single valid JSON object.",
                "user": (
                    "Read the `OPS_FACT` entries embedded in the log stream and compute `PRIMARY_BASE * PRIMARY_MULTIPLIER + PRIMARY_OFFSET` for the PRIMARY entity.\n\n"
                    + _inject_scattered(filler_lines, qa_placements, f"qa{trial}")
                    + '\n\nReply ONLY with {"entity": "<PRIMARY_ENTITY_CODE>", "result": <int>}'
                ),
                "max_tokens": 96,
                "verifier": (lambda txt, ee=entity, er=expected_res: _check_qa_multihop(txt, ee, er)),
            }
        )

    return tasks


def probe_logprobs_capability(openapi: dict[str, Any]) -> dict[str, Any]:
    """Inspect OpenAPI paths/schema to detect whether WikiText-2 logprobs PPL is supported."""
    paths = openapi.get("paths") or {}
    has_completions = "/v1/completions" in paths or "/completions" in paths
    schemas = (openapi.get("components") or {}).get("schemas") or {}
    chat_props = set((schemas.get("ChatCompletionRequest") or {}).get("properties", {}).keys())
    comp_props = set((schemas.get("CompletionRequest") or {}).get("properties", {}).keys())

    has_chat_logprobs = "logprobs" in chat_props
    has_prompt_logprobs = (
        "prompt_logprobs" in chat_props
        or "prompt_logprobs" in comp_props
        or ("echo" in comp_props and "logprobs" in comp_props)
    )
    supported = bool(has_completions and has_prompt_logprobs)
    reason = (
        "Server exposes completions prompt logprobs (WikiText-2 PPL supported)."
        if supported
        else (
            "Magnitude OpenAPI does not expose `/v1/completions` prompt logprobs (`echo`+`logprobs` or "
            "`prompt_logprobs`); skipping WikiText-2 perplexity cleanly."
        )
    )
    return {
        "supported": supported,
        "has_completions_endpoint": has_completions,
        "has_chat_logprobs": has_chat_logprobs,
        "has_prompt_logprobs": has_prompt_logprobs,
        "reason": reason,
    }


def mcnemar_exact_p(b: int, c: int) -> float:
    """Exact two-sided binomial McNemar p-value for paired discordant counts `(b, c)`."""
    n = b + c
    if n <= 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2**n)
    return round(min(1.0, 2.0 * tail), 6)


def _compare_task_lists(stock_tasks: list[dict[str, Any]], arm_tasks: list[dict[str, Any]], key: str = "passed") -> dict[str, Any]:
    s_map = {str(t["task_id"]): bool(t.get(key)) for t in stock_tasks}
    a_map = {str(t["task_id"]): bool(t.get(key)) for t in arm_tasks}
    common = [tid for tid in s_map if tid in a_map]
    both_pass = both_fail = stock_only = arm_only = 0
    for tid in common:
        sp, ap = s_map[tid], a_map[tid]
        if sp and ap:
            both_pass += 1
        elif not sp and not ap:
            both_fail += 1
        elif sp and not ap:
            stock_only += 1
        else:
            arm_only += 1
    s_rate = (sum(1 for tid in common if s_map[tid]) / len(common)) if common else 0.0
    a_rate = (sum(1 for tid in common if a_map[tid]) / len(common)) if common else 0.0
    return {
        "n_paired": len(common),
        "stock_rate": round(s_rate, 4),
        "arm_rate": round(a_rate, 4),
        "delta_pct": round((a_rate - s_rate) * 100.0, 2),
        "both_pass": both_pass,
        "both_fail": both_fail,
        "stock_only": stock_only,
        "arm_only": arm_only,
        "mcnemar_p": mcnemar_exact_p(stock_only, arm_only),
    }


def _pct_speedup(base_val: float, new_val: float) -> float | None:
    if base_val <= 0.0 or new_val <= 0.0:
        return None
    return round(((new_val - base_val) / base_val) * 100.0, 2)


def compute_paired_comparison(stock_arm: dict[str, Any], other_arm: dict[str, Any]) -> dict[str, Any]:
    """Compute paired pass rates, McNemar exact p-values, and speedups vs Stock baseline."""
    suites: dict[str, Any] = {}
    s_suites = stock_arm.get("suites") or {}
    o_suites = other_arm.get("suites") or {}

    if "gsm8k" in s_suites and "gsm8k" in o_suites:
        comp = _compare_task_lists(s_suites["gsm8k"]["tasks"], o_suites["gsm8k"]["tasks"], key="passed")
        comp["decode_speedup_pct"] = _pct_speedup(
            float(s_suites["gsm8k"].get("mean_decode_tok_s", 0.0)),
            float(o_suites["gsm8k"].get("mean_decode_tok_s", 0.0)),
        )
        suites["gsm8k"] = comp

    if "humaneval" in s_suites and "humaneval" in o_suites:
        comp1 = _compare_task_lists(s_suites["humaneval"]["tasks"], o_suites["humaneval"]["tasks"], key="oneshot_passed")
        comp1["decode_speedup_pct"] = _pct_speedup(
            float(s_suites["humaneval"].get("mean_decode_tok_s", 0.0)),
            float(o_suites["humaneval"].get("mean_decode_tok_s", 0.0)),
        )
        suites["humaneval_oneshot"] = comp1
        suites["humaneval_harness2"] = _compare_task_lists(
            s_suites["humaneval"]["tasks"], o_suites["humaneval"]["tasks"], key="harness2_passed"
        )

    for key in sorted(s_suites):
        if key.startswith("ruler_") and key in o_suites:
            comp_r = _compare_task_lists(s_suites[key]["tasks"], o_suites[key]["tasks"], key="passed")
            comp_r["decode_speedup_pct"] = _pct_speedup(
                float(s_suites[key].get("mean_decode_tok_s", 0.0)),
                float(o_suites[key].get("mean_decode_tok_s", 0.0)),
            )
            comp_r["prefill_speedup_pct"] = _pct_speedup(
                float(s_suites[key].get("mean_prefill_tok_s", 0.0)),
                float(o_suites[key].get("mean_prefill_tok_s", 0.0)),
            )
            suites[key] = comp_r

    return {
        "baseline_arm": stock_arm.get("label"),
        "candidate_arm": other_arm.get("label"),
        "suites": suites,
    }


def _load_checkpoint(ckpt_path: Path) -> dict[str, dict[str, Any]]:
    if not ckpt_path.exists():
        return {}
    try:
        data = json.loads(ckpt_path.read_text(encoding="utf-8"))
        entries = data.get("entries")
        return dict(entries) if isinstance(entries, dict) else {}
    except Exception:
        return {}


def _save_checkpoint(ckpt_path: Path, entries: dict[str, dict[str, Any]]) -> None:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = ckpt_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps({"entries": entries}, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(ckpt_path)


def _ckpt_key(arm_slug: str, suite_name: str, task_id: str) -> str:
    return f"{arm_slug}::{suite_name}::{task_id}"


def _mean_positive(rows: list[dict[str, Any]], field: str) -> float:
    vals = [float(r[field]) for r in rows if float(r.get(field, 0.0)) > 0.0]
    return round(sum(vals) / len(vals), 3) if vals else 0.0


def _evaluate_gsm8k(
    *,
    client: Any,
    tasks: list[dict[str, Any]],
    arm_slug: str,
    ckpt_entries: dict[str, dict[str, Any]],
    ckpt_path: Path,
    max_tokens: int,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    sys_prompt = "You are a careful math reasoner. Solve step by step and end with `#### <number>`."
    for idx, item in enumerate(tasks, start=1):
        key = _ckpt_key(arm_slug, "gsm8k", item["task_id"])
        if key in ckpt_entries:
            rows.append(ckpt_entries[key])
            continue
        user_prompt = f"{item['question']}\n\nShow brief steps and finish with `#### <final_number>`."
        try:
            resp, stats = client.generate_with_stats(sys_prompt, user_prompt, max_tokens=max_tokens)
            pred = extract_gsm8k_number(resp.content)
            passed = gsm8k_numbers_equal(pred, item["gold_num"])
            row = {
                "task_id": item["task_id"],
                "passed": bool(passed),
                "gold": item["gold_num"],
                "predicted": pred,
                "prompt_tokens": stats["prompt_tokens"],
                "completion_tokens": stats["completion_tokens"],
                "prompt_per_second": stats["prompt_per_second"],
                "predicted_per_second": stats["predicted_per_second"],
                "wall_s": stats["wall_s"],
                "error": "",
            }
        except Exception as exc:
            row = {
                "task_id": item["task_id"],
                "passed": False,
                "gold": item["gold_num"],
                "predicted": None,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "prompt_per_second": 0.0,
                "predicted_per_second": 0.0,
                "wall_s": 0.0,
                "error": f"{type(exc).__name__}: {exc}",
            }
        rows.append(row)
        ckpt_entries[key] = row
        if idx % 5 == 0 or idx == len(tasks):
            _save_checkpoint(ckpt_path, ckpt_entries)
            done_ok = sum(1 for r in rows if r["passed"])
            print(f"  [gsm8k] {idx}/{len(tasks)} passed={done_ok}/{len(rows)}", flush=True)

    passed_cnt = sum(1 for r in rows if r["passed"])
    return {
        "tasks_total": len(rows),
        "passed": passed_cnt,
        "pass_rate": round(passed_cnt / len(rows), 4) if rows else 0.0,
        "mean_decode_tok_s": _mean_positive(rows, "predicted_per_second"),
        "mean_prefill_tok_s": _mean_positive(rows, "prompt_per_second"),
        "tasks": rows,
    }


def _evaluate_humaneval(
    *,
    client: Any,
    tasks: list[dict[str, Any]],
    arm_slug: str,
    ckpt_entries: dict[str, dict[str, Any]],
    ckpt_path: Path,
    max_tokens: int,
    harness_retries: int,
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    sys_prompt = "You are an expert Python programmer. Complete the requested function inside one clean ```python code block."
    for idx, item in enumerate(tasks, start=1):
        key = _ckpt_key(arm_slug, "humaneval", item["task_id"])
        if key in ckpt_entries:
            rows.append(ckpt_entries[key])
            continue
        user_prompt = (
            f"Complete the following Python function `{item['entry_point']}`.\n"
            "Return ONLY a single ```python ... ``` code block containing the complete function (or imports + function).\n\n"
            f"```python\n{item['prompt']}\n```"
        )
        attempts_used = 0
        oneshot_passed = False
        harness2_passed = False
        first_err = ""
        last_err = ""
        last_program = ""
        tot_prompt = 0
        tot_comp = 0
        last_stats: dict[str, Any] = {"prompt_per_second": 0.0, "predicted_per_second": 0.0, "wall_s": 0.0}

        try:
            resp, stats = client.generate_with_stats(sys_prompt, user_prompt, max_tokens=max_tokens)
            attempts_used = 1
            tot_prompt += int(stats["prompt_tokens"])
            tot_comp += int(stats["completion_tokens"])
            last_stats = stats
            last_program = assemble_humaneval_program(item["prompt"], resp.content, item["entry_point"])
            oneshot_passed, first_err = verify_humaneval_program(
                last_program, item["test"], item["entry_point"], timeout_s=timeout_s
            )
            harness2_passed = oneshot_passed
            last_err = first_err

            for retry in range(1, max(0, harness_retries) + 1):
                if harness2_passed:
                    break
                # Strictly sanitized error only (zero test code leakage).
                repair_prompt = (
                    f"Your previous implementation of `{item['entry_point']}` failed verification with: {last_err}.\n"
                    f"Original specification:\n```python\n{item['prompt']}\n```\n\n"
                    f"Previous attempt:\n```python\n{last_program}\n```\n\n"
                    "Fix the logic bug and return ONLY the corrected ```python ... ``` code block."
                )
                r_resp, r_stats = client.generate_with_stats(sys_prompt, repair_prompt, max_tokens=max_tokens)
                attempts_used = 1 + retry
                tot_prompt += int(r_stats["prompt_tokens"])
                tot_comp += int(r_stats["completion_tokens"])
                last_stats = r_stats
                last_program = assemble_humaneval_program(item["prompt"], r_resp.content, item["entry_point"])
                ok_r, err_r = verify_humaneval_program(
                    last_program, item["test"], item["entry_point"], timeout_s=timeout_s
                )
                harness2_passed = ok_r
                last_err = err_r
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if not first_err:
                first_err = last_err

        row = {
            "task_id": item["task_id"],
            "entry_point": item["entry_point"],
            "oneshot_passed": bool(oneshot_passed),
            "harness2_passed": bool(harness2_passed),
            "attempts_used": attempts_used,
            "prompt_tokens": tot_prompt,
            "completion_tokens": tot_comp,
            "prompt_per_second": last_stats["prompt_per_second"],
            "predicted_per_second": last_stats["predicted_per_second"],
            "wall_s": last_stats["wall_s"],
            "first_error": first_err,
            "final_error": "" if harness2_passed else last_err,
        }
        rows.append(row)
        ckpt_entries[key] = row
        if idx % 5 == 0 or idx == len(tasks):
            _save_checkpoint(ckpt_path, ckpt_entries)
            one_ok = sum(1 for r in rows if r["oneshot_passed"])
            h2_ok = sum(1 for r in rows if r["harness2_passed"])
            print(f"  [humaneval] {idx}/{len(tasks)} pass@1={one_ok}/{len(rows)} harness2={h2_ok}/{len(rows)}", flush=True)

    one_cnt = sum(1 for r in rows if r["oneshot_passed"])
    h2_cnt = sum(1 for r in rows if r["harness2_passed"])
    return {
        "tasks_total": len(rows),
        "oneshot_passed": one_cnt,
        "harness2_passed": h2_cnt,
        "oneshot_pass_rate": round(one_cnt / len(rows), 4) if rows else 0.0,
        "harness2_pass_rate": round(h2_cnt / len(rows), 4) if rows else 0.0,
        "mean_decode_tok_s": _mean_positive(rows, "predicted_per_second"),
        "mean_prefill_tok_s": _mean_positive(rows, "prompt_per_second"),
        "tasks": rows,
    }


def _evaluate_ruler_tier(
    *,
    client: Any,
    context_tier: int,
    trials: int,
    arm_slug: str,
    ckpt_entries: dict[str, dict[str, Any]],
    ckpt_path: Path,
    dry_filler_lines: int | None = None,
) -> dict[str, Any]:
    suite_name = f"ruler_{context_tier}"
    if dry_filler_lines is not None:
        filler_lines = dry_filler_lines
        tok_per_line = 22.0
    else:
        probe_text = "\n".join(_make_filler_lines(40, f"rcal{context_tier}"))
        _, cal_stats = client.generate_with_stats("Reply OK.", f"Count ok:\n{probe_text}", max_tokens=8)
        tok_per_line = max(12.0, (cal_stats["prompt_tokens"] - 25) / 40.0)
        target_tokens = min(int(context_tier * 0.82), max(1024, context_tier - 2048))
        filler_lines = max(350, int((target_tokens - 160) / tok_per_line))

    tasks = build_ruler_tasks(filler_lines=filler_lines, context_tier=context_tier, trials=trials)
    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(tasks, start=1):
        key = _ckpt_key(arm_slug, suite_name, item["task_id"])
        if key in ckpt_entries:
            rows.append(ckpt_entries[key])
            continue
        try:
            resp, stats = client.generate_with_stats(item["system"], item["user"], max_tokens=item["max_tokens"])
            passed, err = item["verifier"](resp.content)
            row = {
                "task_id": item["task_id"],
                "family": item["family"],
                "passed": bool(passed),
                "prompt_tokens": stats["prompt_tokens"],
                "completion_tokens": stats["completion_tokens"],
                "prompt_per_second": stats["prompt_per_second"],
                "predicted_per_second": stats["predicted_per_second"],
                "wall_s": stats["wall_s"],
                "error": err,
                "response_preview": (resp.content or "")[:200],
            }
        except Exception as exc:
            row = {
                "task_id": item["task_id"],
                "family": item["family"],
                "passed": False,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "prompt_per_second": 0.0,
                "predicted_per_second": 0.0,
                "wall_s": 0.0,
                "error": f"{type(exc).__name__}: {exc}",
                "response_preview": "",
            }
        rows.append(row)
        ckpt_entries[key] = row
        _save_checkpoint(ckpt_path, ckpt_entries)
        print(
            f"  [{suite_name}] {idx}/{len(tasks)} {item['task_id']} pass={row['passed']} "
            f"ptok={row['prompt_tokens']} dec={row['predicted_per_second']}",
            flush=True,
        )

    passed_cnt = sum(1 for r in rows if r["passed"])
    return {
        "context_tokens": context_tier,
        "calibrated_tok_per_line": round(tok_per_line, 2),
        "filler_lines": filler_lines,
        "tasks_total": len(rows),
        "passed": passed_cnt,
        "pass_rate": round(passed_cnt / len(rows), 4) if rows else 0.0,
        "mean_decode_tok_s": _mean_positive(rows, "predicted_per_second"),
        "mean_prefill_tok_s": _mean_positive(rows, "prompt_per_second"),
        "tasks": rows,
    }


class MockStandardBenchmarkClient:
    """In-process deterministic mock client for `--dry-run` testing (0 GPU / 0 network)."""

    def __init__(self, arm_label: str) -> None:
        self.arm_label = arm_label
        self.is_clifford = "clifford" in arm_label.lower()

    def generate_with_stats(
        self, system_prompt: str, user_prompt: str, max_tokens: int | None = None
    ) -> tuple[LLMResponse, dict[str, Any]]:
        if "#### <final_number>" in user_prompt:
            # Extract expected expression marker placed in synthetic dry-run questions: `[ANS=42]`
            m = re.search(r"\[SYNTH_ANS=([^\]]+)\]", user_prompt)
            ans = m.group(1) if m else "0"
            if self.is_clifford and "[CLIFFORD_MISS]" in user_prompt:
                ans = "99999"
            content = f"Step 1: compute carefully.\n#### {ans}"
        elif "Complete the following Python function" in user_prompt or "Fix the logic bug" in user_prompt:
            m_fn = re.search(r"Complete the following Python function `([^`]+)`|implementation of `([^`]+)`", user_prompt)
            fn_name = (m_fn.group(1) or m_fn.group(2)) if m_fn else "solve"
            if fn_name == "add_two":
                content = "```python\ndef add_two(a: int, b: int) -> int:\n    return a + b\n```"
            elif fn_name == "square_pos":
                if self.is_clifford and "Fix the logic bug" not in user_prompt:
                    content = "```python\ndef square_pos(x: int) -> int:\n    return x * x + 1\n```"
                else:
                    content = "```python\ndef square_pos(x: int) -> int:\n    return max(0, x) * max(0, x)\n```"
            else:
                content = "```python\ndef double_val(x: int) -> int:\n    return x * 2\n```"
        elif "What is the special magic number for" in user_prompt:
            mk = re.search(r"What is the special magic number for (key-\d{4}-\d{4})\?", user_prompt)
            tkey = mk.group(1) if mk else ""
            mv = re.search(rf"special magic number for {re.escape(tkey)} is: (\d{{7}})\.", user_prompt)
            content = mv.group(1) if mv else "0000000"
        elif "List ALL 4 special magic numbers for" in user_prompt:
            mt = re.search(r"List ALL 4 special magic numbers for `([^`]+)`", user_prompt)
            tkey = mt.group(1) if mt else ""
            vals = re.findall(rf"special magic number for {re.escape(tkey)} is: (\d{{7}})\.", user_prompt)
            content = ", ".join(vals)
        elif "Find ALL variables that are assigned the exact value" in user_prompt:
            ms = re.search(r"assigned the exact value (\d+)\.", user_prompt)
            seed = ms.group(1) if ms else ""
            # Follow assignments simply
            assigns = dict(re.findall(r"MEM_ASSIGN: VAR ([A-Za-z0-9_]+) = ([A-Za-z0-9_]+)", user_prompt))
            resolved: dict[str, str] = {}
            for k in assigns:
                cur = assigns[k]
                while cur in assigns:
                    cur = assigns[cur]
                resolved[k] = cur
            hits = [k for k, v in resolved.items() if v == seed]
            content = ", ".join(hits)
        elif "compute `PRIMARY_BASE * PRIMARY_MULTIPLIER + PRIMARY_OFFSET`" in user_prompt:
            mb = re.search(r"PRIMARY_ENTITY_CODE = (ENT-\d+) ; PRIMARY_BASE = (\d+)", user_prompt)
            ent, base = (mb.group(1), int(mb.group(2))) if mb else ("ENT-000", 0)
            mm = re.search(rf"PRIMARY_MULTIPLIER for {re.escape(ent)} = (\d+)", user_prompt)
            mo = re.search(rf"PRIMARY_OFFSET for {re.escape(ent)} = (\d+)", user_prompt)
            res = base * (int(mm.group(1)) if mm else 1) + (int(mo.group(1)) if mo else 0)
            content = json.dumps({"entity": ent, "result": res})
        else:
            content = "OK"

        ptok = max(16, len(user_prompt) // 4)
        ctok = max(4, len(content) // 4)
        dec_speed = 21.8 if self.is_clifford else 15.5
        return (
            LLMResponse(content=content, prompt_tokens=ptok, completion_tokens=ctok, model="mock-qwen4"),
            {
                "wall_s": 0.01,
                "prompt_tokens": ptok,
                "completion_tokens": ctok,
                "prompt_per_second": 1200.0 if self.is_clifford else 1000.0,
                "predicted_per_second": dec_speed,
            },
        )


def _build_dry_run_datasets() -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    gsm = [
        {"task_id": "gsm8k_dry_0", "question": "What is 6 * 7? [SYNTH_ANS=42]", "gold_raw": "42", "gold_num": "42"},
        {"task_id": "gsm8k_dry_1", "question": "What is 1000 + 200? [SYNTH_ANS=1200]", "gold_raw": "1200", "gold_num": "1200"},
        {"task_id": "gsm8k_dry_2", "question": "What is 9 * 9? [SYNTH_ANS=81][CLIFFORD_MISS]", "gold_raw": "81", "gold_num": "81"},
    ]
    gsm_prov = {"dataset": "dry_run/gsm8k", "split": "test", "source_url": "dry-run", "sha256": "0" * 64, "total_available": 3, "evaluated": 3}
    he = [
        {
            "task_id": "HumanEval/dry_0",
            "prompt": "def add_two(a: int, b: int) -> int:\n    \"\"\"Add two ints.\"\"\"\n",
            "entry_point": "add_two",
            "test": "def check(candidate):\n    assert candidate(2, 3) == 5\n    assert candidate(-1, 1) == 0\n",
        },
        {
            "task_id": "HumanEval/dry_1",
            "prompt": "def square_pos(x: int) -> int:\n    \"\"\"Return x*x if x > 0 else 0.\"\"\"\n",
            "entry_point": "square_pos",
            "test": "def check(candidate):\n    assert candidate(4) == 16\n    assert candidate(-3) == 0\n",
        },
        {
            "task_id": "HumanEval/dry_2",
            "prompt": "def double_val(x: int) -> int:\n    \"\"\"Double x.\"\"\"\n",
            "entry_point": "double_val",
            "test": "def check(candidate):\n    assert candidate(7) == 14\n",
        },
    ]
    he_prov = {"dataset": "dry_run/humaneval", "split": "test", "source_url": "dry-run", "sha256": "0" * 64, "total_available": 3, "evaluated": 3}
    return gsm, gsm_prov, he, he_prov


def _parse_int_csv(raw: str) -> list[int]:
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def _run_arm_suites(
    *,
    label: str,
    mag_bin: Path | None,
    mag_inst: Path | None,
    external_url: str | None,
    args: argparse.Namespace,
    gsm_tasks: list[dict[str, Any]],
    he_tasks: list[dict[str, Any]],
    ruler_contexts: list[int],
    ckpt_entries: dict[str, dict[str, Any]],
    ckpt_path: Path,
) -> dict[str, Any]:
    arm_slug = _slugify(label)
    suites: dict[str, Any] = {}
    native_build = "external" if external_url else ("dry-run" if args.dry_run else "unknown")
    logprobs_info: dict[str, Any] = {
        "supported": False,
        "has_completions_endpoint": False,
        "has_chat_logprobs": False,
        "has_prompt_logprobs": False,
        "reason": "Dry-run mock mode",
    }
    peak_vram_by_stage: dict[str, int] = {}

    if args.dry_run:
        mock = MockStandardBenchmarkClient(label)
        if gsm_tasks:
            suites["gsm8k"] = _evaluate_gsm8k(
                client=mock, tasks=gsm_tasks, arm_slug=arm_slug, ckpt_entries=ckpt_entries,
                ckpt_path=ckpt_path, max_tokens=args.gsm8k_max_tokens,
            )
        if he_tasks:
            suites["humaneval"] = _evaluate_humaneval(
                client=mock, tasks=he_tasks, arm_slug=arm_slug, ckpt_entries=ckpt_entries,
                ckpt_path=ckpt_path, max_tokens=args.humaneval_max_tokens,
                harness_retries=args.humaneval_harness_retries,
            )
        for ctx in ruler_contexts:
            suites[f"ruler_{ctx}"] = _evaluate_ruler_tier(
                client=mock, context_tier=ctx, trials=args.ruler_trials, arm_slug=arm_slug,
                ckpt_entries=ckpt_entries, ckpt_path=ckpt_path, dry_filler_lines=20,
            )
        return {
            "label": label,
            "slug": arm_slug,
            "native_build": native_build,
            "wikitext2_logprobs": logprobs_info,
            "peak_vram_mib": peak_vram_by_stage,
            "suites": suites,
        }

    def _run_short_suites_with_client(client: DeterministicMagnitudeClient) -> None:
        if gsm_tasks:
            print(f"\n=== [{label}] Running GSM8K ({len(gsm_tasks)} tasks) ===", flush=True)
            suites["gsm8k"] = _evaluate_gsm8k(
                client=client, tasks=gsm_tasks, arm_slug=arm_slug, ckpt_entries=ckpt_entries,
                ckpt_path=ckpt_path, max_tokens=args.gsm8k_max_tokens,
            )
        if he_tasks:
            print(f"\n=== [{label}] Running HumanEval ({len(he_tasks)} tasks) ===", flush=True)
            suites["humaneval"] = _evaluate_humaneval(
                client=client, tasks=he_tasks, arm_slug=arm_slug, ckpt_entries=ckpt_entries,
                ckpt_path=ckpt_path, max_tokens=args.humaneval_max_tokens,
                harness_retries=args.humaneval_harness_retries,
            )

    if external_url:
        base_url = external_url.rstrip("/")
        openapi = http_json(f"{base_url}/openapi.json", timeout=10.0)
        logprobs_info = probe_logprobs_capability(openapi)
        chat_props = set(openapi["components"]["schemas"]["ChatCompletionRequest"]["properties"].keys())
        lm = http_json(f"{base_url}/api/v1/local-models", timeout=10.0)
        model_id = args.model_id or lm["models"][0]["modelId"]
        client = DeterministicMagnitudeClient(base_url, model_id, chat_props, max_tokens=args.gsm8k_max_tokens)
        _run_short_suites_with_client(client)
        for ctx in ruler_contexts:
            print(f"\n=== [{label}] Running RULER {ctx} ({4 * args.ruler_trials} tasks) ===", flush=True)
            suites[f"ruler_{ctx}"] = _evaluate_ruler_tier(
                client=client, context_tier=ctx, trials=args.ruler_trials, arm_slug=arm_slug,
                ckpt_entries=ckpt_entries, ckpt_path=ckpt_path,
            )
    else:
        assert mag_bin is not None and mag_inst is not None
        native_build = _sync_installation(mag_bin, mag_inst)
        if gsm_tasks or he_tasks:
            short_all_cached = all(
                _ckpt_key(arm_slug, "gsm8k", t["task_id"]) in ckpt_entries for t in gsm_tasks
            ) and all(
                _ckpt_key(arm_slug, "humaneval", t["task_id"]) in ckpt_entries for t in he_tasks
            )
            if short_all_cached:
                _run_short_suites_with_client(None)  # type: ignore[arg-type]
            else:
                proc, log_f, base_url, model_id, chat_props, _load_s, vmon = _start_server_and_load(
                    mag_bin=mag_bin,
                    mag_inst=mag_inst,
                    model_dir=args.model_dir,
                    mag_store=args.store,
                    mag_cache=args.cache,
                    log_path=args.log_dir / f"{arm_slug}_short_ctx8192.log",
                    context_tokens=8192,
                    vram_max_bytes=args.vram_max_bytes,
                    host_max_bytes=args.host_max_bytes,
                )
                try:
                    openapi = http_json(f"{base_url}/openapi.json", timeout=10.0)
                    logprobs_info = probe_logprobs_capability(openapi)
                    client = DeterministicMagnitudeClient(base_url, model_id, chat_props, max_tokens=args.gsm8k_max_tokens)
                    _run_short_suites_with_client(client)
                finally:
                    peak_vram_by_stage["short_8k"] = _stop_server(proc, log_f, vmon)

        for ctx in ruler_contexts:
            print(f"\n=== [{label}] Running RULER {ctx} ({4 * args.ruler_trials} tasks) ===", flush=True)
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
                if not logprobs_info.get("reason"):
                    openapi = http_json(f"{base_url}/openapi.json", timeout=10.0)
                    logprobs_info = probe_logprobs_capability(openapi)
                client_r = DeterministicMagnitudeClient(base_url, model_id, chat_props, max_tokens=160)
                suites[f"ruler_{ctx}"] = _evaluate_ruler_tier(
                    client=client_r, context_tier=ctx, trials=args.ruler_trials, arm_slug=arm_slug,
                    ckpt_entries=ckpt_entries, ckpt_path=ckpt_path,
                )
            finally:
                peak_vram_by_stage[f"ruler_{ctx}"] = _stop_server(proc, log_f, vmon)

    return {
        "label": label,
        "slug": arm_slug,
        "native_build": native_build,
        "wikitext2_logprobs": logprobs_info,
        "peak_vram_mib": peak_vram_by_stage,
        "suites": suites,
    }


def _print_arm_summary(arm: dict[str, Any]) -> None:
    print(f"\n--- Summary: {arm['label']} (build={arm['native_build']}) ---", flush=True)
    suites = arm.get("suites") or {}
    if "gsm8k" in suites:
        g = suites["gsm8k"]
        print(f"  GSM8K:     {g['passed']}/{g['tasks_total']} ({g['pass_rate']:.1%}) | dec={g['mean_decode_tok_s']} tok/s", flush=True)
    if "humaneval" in suites:
        h = suites["humaneval"]
        print(
            f"  HumanEval: pass@1={h['oneshot_passed']}/{h['tasks_total']} ({h['oneshot_pass_rate']:.1%}) | "
            f"Harness2={h['harness2_passed']}/{h['tasks_total']} ({h['harness2_pass_rate']:.1%}) | "
            f"dec={h['mean_decode_tok_s']} tok/s",
            flush=True,
        )
    for k in sorted(suites):
        if k.startswith("ruler_"):
            r = suites[k]
            print(
                f"  {k:9s}: {r['passed']}/{r['tasks_total']} ({r['pass_rate']:.1%}) | "
                f"prefill={r['mean_prefill_tok_s']} tok/s | dec={r['mean_decode_tok_s']} tok/s",
                flush=True,
            )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Standardized GSM8K, HumanEval, and RULER-like synthetic long-context A/B benchmark suite."
    )
    p.add_argument("--stock-bin", type=Path, default=Path("/workspace/work/magnitude-base-icn/bin/magnitude-inference"))
    p.add_argument("--stock-inst", type=Path, default=Path("/workspace/work/magnitude-base-icn/installation.json"))
    p.add_argument("--hadamard-bin", type=Path, default=None)
    p.add_argument("--hadamard-inst", type=Path, default=None)
    p.add_argument("--clifford-bin", type=Path, default=Path("/workspace/work/magnitude-openquantum-clifford-icn/bin/magnitude-inference"))
    p.add_argument("--clifford-inst", type=Path, default=Path("/workspace/work/magnitude-openquantum-clifford-icn/installation.json"))
    p.add_argument("--turboquant-bin", type=Path, default=None)
    p.add_argument("--turboquant-inst", type=Path, default=None)
    p.add_argument("--turboquant-label", type=str, default="OpenQuantum TurboQuant LM3 3-bit Vulkan")
    p.add_argument("--base-url", type=str, default=None, help="Run against an already-running OpenAI-compatible Magnitude server.")
    p.add_argument("--arm-label", type=str, default="External Magnitude", help="Label for --base-url arm.")
    p.add_argument("--model-id", type=str, default=None, help="Optional override modelId for --base-url mode.")
    p.add_argument("--model-dir", type=Path, default=Path("/workspace/work/models/qwen4-heretic-v3-iq4xs"))
    p.add_argument("--store", type=Path, default=Path("/workspace/work/mag_store"))
    p.add_argument("--cache", type=Path, default=Path("/workspace/work/mag_cache"))
    p.add_argument("--dataset-cache", type=Path, default=Path("/workspace/work/dataset_cache"))
    p.add_argument("--log-dir", type=Path, default=Path("/workspace/work/mag_logs_std_bench"))
    p.add_argument("--vram-max-bytes", type=int, default=6_600_000_000)
    p.add_argument("--host-max-bytes", type=int, default=10_000_000_000)
    p.add_argument("--gsm8k-limit", type=int, default=100, help="Number of GSM8K test items (0 = all 1,319 items).")
    p.add_argument("--humaneval-limit", type=int, default=164, help="Number of HumanEval items (0 = all 164 items).")
    p.add_argument("--ruler-contexts", type=str, default="32768,131072", help="Comma-separated context sizes for RULER-like synthetic tasks.")
    p.add_argument("--ruler-trials", type=int, default=2)
    p.add_argument("--gsm8k-max-tokens", type=int, default=512)
    p.add_argument("--humaneval-max-tokens", type=int, default=768)
    p.add_argument("--humaneval-harness-retries", type=int, default=2)
    p.add_argument("--skip-stock", action="store_true")
    p.add_argument("--skip-clifford", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--out", type=Path, default=Path("/workspace/work/vastai_rtx4060ti_8gb_standard_benchmarks_ab.json"))
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    ruler_contexts = _parse_int_csv(args.ruler_contexts) if args.ruler_contexts.strip() else []
    ckpt_path = args.out.with_suffix(args.out.suffix + ".ckpt.json")
    ckpt_entries = _load_checkpoint(ckpt_path) if args.resume else {}

    provenance: dict[str, Any] = {}
    if args.dry_run:
        gsm_tasks, gsm_prov, he_tasks, he_prov = _build_dry_run_datasets()
        if args.gsm8k_limit <= 0:
            gsm_tasks = []
        if args.humaneval_limit <= 0:
            he_tasks = []
        provenance["gsm8k"] = gsm_prov
        provenance["humaneval"] = he_prov
    else:
        gsm_tasks, he_tasks = [], []
        if args.gsm8k_limit > 0:
            gsm_tasks, provenance["gsm8k"] = load_gsm8k_tasks(args.dataset_cache, args.gsm8k_limit)
        if args.humaneval_limit > 0:
            he_tasks, provenance["humaneval"] = load_humaneval_tasks(args.dataset_cache, args.humaneval_limit)

    gpu_name = "mock-gpu"
    if not args.dry_run:
        try:
            gpu_name = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                text=True,
            ).strip().splitlines()[0]
        except Exception:
            gpu_name = sys.platform

    arms_spec: list[tuple[str, Path | None, Path | None, str | None]] = []
    if args.base_url:
        arms_spec.append((args.arm_label, None, None, args.base_url))
    else:
        if not args.skip_stock:
            arms_spec.append(("Stock magnitude 0.1.0 (K8/V4)", args.stock_bin, args.stock_inst, None))
        if args.hadamard_bin and args.hadamard_inst:
            arms_spec.append(("OpenQuantum Hadamard K4/V4 (+21.2% staging)", args.hadamard_bin, args.hadamard_inst, None))
        if not args.skip_clifford:
            arms_spec.append(("OpenQuantum Clifford K2/V4 G64 (+21.2% staging)", args.clifford_bin, args.clifford_inst, None))
        if args.turboquant_bin and args.turboquant_inst:
            arms_spec.append((args.turboquant_label, args.turboquant_bin, args.turboquant_inst, None))

    existing_engines: list[dict[str, Any]] = []
    if args.resume and args.out.exists():
        try:
            prev = json.loads(args.out.read_text(encoding="utf-8"))
            new_labels = {lbl for lbl, _, _, _ in arms_spec}
            existing_engines = [e for e in prev.get("engines", []) if e.get("label") not in new_labels]
        except Exception:
            existing_engines = []

    report: dict[str, Any] = {
        "benchmark_type": "standardized_public_benchmarks_ab",
        "long_context_suite_note": "RULER-like synthetic tasks inspired by NVIDIA RULER (not the official NVIDIA/RULER repository).",
        "repair_retry_note": "HumanEval retry column is a basic error-feedback retry, not Google's official vendor/harness2 agent framework.",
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

    for label, bin_path, inst_path, ext_url in arms_spec:
        arm_res = _run_arm_suites(
            label=label,
            mag_bin=bin_path,
            mag_inst=inst_path,
            external_url=ext_url,
            args=args,
            gsm_tasks=gsm_tasks,
            he_tasks=he_tasks,
            ruler_contexts=ruler_contexts,
            ckpt_entries=ckpt_entries,
            ckpt_path=ckpt_path,
        )
        report["engines"].append(arm_res)
        _print_arm_summary(arm_res)

        if len(report["engines"]) >= 2:
            stock_arm = report["engines"][0]
            report["paired_comparisons"] = [
                compute_paired_comparison(stock_arm, cand) for cand in report["engines"][1:]
            ]

        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    _save_checkpoint(ckpt_path, ckpt_entries)
    print(f"\nSTANDARD_BENCH_DONE -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
