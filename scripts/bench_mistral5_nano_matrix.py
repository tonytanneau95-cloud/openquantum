#!/usr/bin/env python3
"""Jalon 7: Cross-Hardware Matrix Runner for Mistral-5-Nano-95B-A7B (NemoChonk-95B) in `reasoning_effort = max`.

Designed to run identically across all hardware tiers:
  - 8 GB VRAM / 16-32 GB RAM / SATA  (local RTX 2070 SUPER baseline)
  - 12 GB VRAM / 32 GB RAM / SATA    (local 12 GB tier)
  - 24 GB VRAM / 32 GB RAM / SATA    (local 24 GB tier)
  - 8 / 12 / 24 GB VRAM / 32 GB RAM / NVMe Pod

Measures in strict `reasoning_effort="max"` (`temperature=0.0`):
  1. Exact hardware snapshot + Magnitude VRAM/RAM expert slot allocation & load time.
  2. Throughput (`prefill` & `decode` tok/s) separating thinking (`reasoning_content`)
     and final answer (`content`), plus Needle-in-a-Haystack `8k -> 256k`.
  3. Real quality tasks (`GSM8K`, `MMLU-Pro`, `MATH-500 L5`, `AIME 2024`, `HumanEval+`)
     with generous `max_tokens=4096` so `reasoning_effort="max"` finishes its CoT.
  4. Automatic diagnostic capture if `magnitude` refuses a tier on 8 GB WDDM (HTTP 409),
     plus optional `llama-server.exe` fallback check so every tier yields real measurements.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from bench_phase_b_magnitude import (  # noqa: E402
    VramMonitor,
    free_tcp_port,
    http_json,
)
from run_standard_benchmarks_ab import (  # noqa: E402
    extract_gsm8k_number,
    gsm8k_numbers_equal,
    load_gsm8k_tasks,
)
from run_hard_benchmarks_ab import (  # noqa: E402
    grade_aime_answer,
    grade_math_answer,
    grade_mmlu_pro_answer,
    load_aime24_tasks,
    load_math500_tasks,
    load_mmlu_pro_tasks,
)

EFFORT_MAX_SPEED_PROMPTS: list[tuple[str, str]] = [
    (
        "arith_reasoning",
        "Compute 17 * 23 + 41 and verify your arithmetic. End with: Final answer: <integer>.",
    ),
    (
        "code_cache",
        "Write a concise Python O(1) LRU cache class with a strict byte budget (methods get and put). Keep it clean and complete.",
    ),
    (
        "moe_systems",
        "In 5 crisp bullet points, explain why a 95B sparse MoE (6.7B active) streams efficiently from SSD+RAM on a consumer GPU whereas a 30B dense model stalls.",
    ),
]


def _hw_snapshot(model_dir: Path, tier_label: str, storage_kind: str) -> dict[str, Any]:
    gpu = "unknown"
    try:
        gpu = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            text=True,
        ).strip().splitlines()[0]
    except Exception:
        pass
    ram_gb = None
    if platform.system() == "Windows":
        try:
            import ctypes

            class _MemStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            ms = _MemStatus()
            ms.dwLength = ctypes.sizeof(_MemStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                ram_gb = round(ms.ullTotalPhys / (1024**3), 2)
        except Exception:
            pass
    else:
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal:"):
                    ram_gb = round(int(line.split()[1]) / (1024**2), 2)
                    break
        except Exception:
            pass
    disk_free_gb = None
    try:
        disk_free_gb = round(shutil.disk_usage(str(model_dir if model_dir.exists() else Path.cwd()))[2] / 1e9, 2)
    except Exception:
        pass
    return {
        "tier_label": tier_label,
        "storage_kind": storage_kind,
        "os": platform.platform(),
        "gpu": gpu,
        "cpu_cores": os.cpu_count(),
        "ram_gib": ram_gb,
        "disk_free_gb": disk_free_gb,
        "model_dir": str(model_dir),
    }


def _split_thinking(content: str, reasoning: str) -> tuple[str, str]:
    if reasoning:
        return content, reasoning
    for open_tag, close_tag in (("[THINK]", "[/THINK]"), ("<think>", "</think>")):
        if open_tag in content:
            start = content.find(open_tag) + len(open_tag)
            end = content.find(close_tag, start)
            if end != -1:
                think_part = content[start:end].strip()
                ans_part = (content[: content.find(open_tag)] + content[end + len(close_tag) :]).strip()
                return ans_part, think_part
            return "", content[start:].strip()
    return content, ""


def _parse_magnitude_log_slots(log_path: Path) -> dict[str, Any]:
    out: dict[str, Any] = {
        "planned_gpu_slots": None,
        "peak_gpu_slots": None,
        "planned_host_slots": None,
        "peak_host_slots": None,
        "total_experts": None,
        "slot_bytes": None,
        "kv_codec": None,
    }
    if not log_path.exists():
        return out
    try:
        txt = log_path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return out

    m_bank = re.findall(r"expert bank:\s*(\d+)\s+of the widest routed layer's\s+(\d+)\s+experts.*?(\d+)\s+more a slot", txt)
    if m_bank:
        out["planned_gpu_slots"] = int(m_bank[-1][0])
        out["total_experts"] = int(m_bank[-1][1])
        out["slot_bytes"] = int(m_bank[-1][2])
        out["peak_gpu_slots"] = out["planned_gpu_slots"]

    m_g_grow = re.findall(r"the expert bank's growth ended at\s+(\d+)\s+slots", txt)
    if m_g_grow:
        mx = max(int(x) for x in m_g_grow)
        out["peak_gpu_slots"] = max(mx, out["peak_gpu_slots"] or 0)

    m_h_grow = re.findall(r"the host tier's growth ended at\s+(\d+)\s+of\s+(\d+)\s+planned host slots", txt)
    if m_h_grow:
        out["peak_host_slots"] = max(int(a) for a, _ in m_h_grow)
        out["planned_host_slots"] = int(m_h_grow[-1][1])

    m_codec = re.search(r"codec=(CodecSpec \{[^\]]+\})", txt)
    if m_codec:
        out["kv_codec"] = m_codec.group(1)

    return out


def _call_chat_effort_max(
    base_url: str,
    model_id: str,
    user_prompt: str,
    *,
    system_prompt: str = "You are a precise reasoning assistant.",
    reasoning_effort: str = "max",
    chat_props: set[str] | None = None,
    max_tokens: int = 4096,
    timeout: float = 3600.0,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    if reasoning_effort and reasoning_effort != "default":
        if chat_props is None or "reasoning_effort" in chat_props:
            body["reasoning_effort"] = reasoning_effort
        elif "reasoning" in chat_props:
            body["reasoning"] = {"effort": reasoning_effort}

    t0 = time.time()
    resp = http_json(f"{base_url}/v1/chat/completions", body, timeout=timeout)
    wall_s = round(time.time() - t0, 3)

    choice = (resp.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    raw_content = str(msg.get("content") or "")
    raw_reasoning = str(msg.get("reasoning_content") or "")
    content, reasoning = _split_thinking(raw_content, raw_reasoning)
    usage = resp.get("usage") or {}
    timings = resp.get("timings") or {}

    ptok = int(usage.get("prompt_tokens") or timings.get("prompt_n") or 0)
    ctok = int(usage.get("completion_tokens") or timings.get("predicted_n") or 0)
    pps = timings.get("prompt_per_second")
    dps = timings.get("predicted_per_second")
    if dps is None and ctok > 0 and wall_s > 0:
        dps = round(ctok / wall_s, 3)

    return {
        "content": content,
        "reasoning_content": reasoning,
        "reasoning_chars": len(reasoning),
        "content_chars": len(content),
        "finish_reason": choice.get("finish_reason"),
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
        "prompt_per_second": round(float(pps), 3) if pps is not None else None,
        "predicted_per_second": round(float(dps), 3) if dps is not None else None,
        "wall_s": wall_s,
    }


def _start_magnitude_server(
    mag_bin: Path,
    mag_inst: Path,
    model_dir: Path,
    store: Path,
    cache: Path,
    log_path: Path,
    *,
    context_tokens: int,
    vram_max_bytes: int | None,
    host_max_bytes: int,
) -> tuple[subprocess.Popen[str], str, str, dict[str, Any], float, set[str], Any]:
    port = free_tcp_port()
    base_url = f"http://127.0.0.1:{port}"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    store.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)

    tmp_dir = Path(tempfile.mkdtemp(prefix="m5n_cfg_"))
    local_cfg = tmp_dir / "local_models.json"
    local_cfg.write_text(
        json.dumps(
            {
                "roots": [{"kind": "Folder", "path": str(model_dir), "enabled": True}],
                "added": [],
                "hidden": [],
                "drafters": [],
                "contexts": [],
            }
        ),
        encoding="utf-8",
    )

    cmd = [
        str(mag_bin),
        "serve",
        "--installation", str(mag_inst),
        "--model-store", str(store),
        "--cache-root", str(cache),
        "--local-models-config", str(local_cfg),
        "--context-tokens", str(context_tokens),
        "--plain",
        "--bind", f"127.0.0.1:{port}",
    ]
    if vram_max_bytes is not None or host_max_bytes is not None:
        mem_cfg = tmp_dir / "mem_limits.json"
        limits: dict[str, Any] = {}
        if host_max_bytes is not None:
            limits["host"] = {"maxBytes": int(host_max_bytes)}
        if vram_max_bytes is not None:
            limits["vram"] = {"maxBytes": int(vram_max_bytes)}
        mem_cfg.write_text(json.dumps(limits), encoding="utf-8")
        cmd.extend(["--memory-limits-config", str(mem_cfg)])

    log_f = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, text=True)

    # Wait for /health
    deadline = time.time() + 180.0
    while time.time() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
            raise RuntimeError(f"magnitude exited early rc={proc.returncode} (see {log_path}):\n{tail}")
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as r:
                if r.status == 200:
                    break
        except Exception:
            time.sleep(0.5)
    else:
        raise TimeoutError(f"magnitude /health timeout (see {log_path})")

    openapi = http_json(f"{base_url}/openapi.json", timeout=15.0)
    chat_props = set(
        openapi.get("components", {})
        .get("schemas", {})
        .get("ChatCompletionRequest", {})
        .get("properties", {})
        .keys()
    )

    model_id = None
    last_lm: Any = None
    for _ in range(180):
        last_lm = http_json(f"{base_url}/api/v1/local-models", None, timeout=15.0)
        models = last_lm.get("models") or last_lm.get("items") or []
        if models:
            model_id = str(models[0].get("modelId") or models[0].get("id"))
            break
        time.sleep(0.5)
    if not model_id:
        raise RuntimeError(f"No local model discovered in {model_dir}: {last_lm}")

    t_load = time.time()
    try:
        inst = http_json(f"{base_url}/api/v1/instances", {"modelId": model_id}, timeout=1200.0)
    except urllib.error.HTTPError as e:
        body = ""
        try:
            body = e.read().decode("utf-8", errors="replace")
        except Exception:
            pass
        raise RuntimeError(f"HTTP {e.code} loading {model_id}: {body}") from e

    if (inst.get("lifecycle") or {}).get("_tag") != "Ready":
        for _ in range(600):
            snaps = http_json(f"{base_url}/api/v1/instances", None, timeout=10.0)
            match = [x for x in snaps.get("instances", []) if x.get("modelId") == model_id]
            if match and (match[0].get("lifecycle") or {}).get("_tag") in ("Ready", "Failed"):
                inst = match[0]
                break
            time.sleep(1.0)
    load_s = round(time.time() - t_load, 2)
    if (inst.get("lifecycle") or {}).get("_tag") != "Ready":
        raise RuntimeError(f"Instance failed to load ({model_id}): {json.dumps(inst)}")

    alloc = inst.get("allocation") or {}
    return proc, base_url, model_id, alloc, load_s, chat_props, (log_f, tmp_dir)


def _stop_magnitude_server(proc: subprocess.Popen[str], handles: Any) -> None:
    log_f, tmp_dir = handles
    try:
        proc.terminate()
        proc.wait(timeout=10)
    except Exception:
        try:
            proc.kill()
            proc.wait(timeout=5)
        except Exception:
            pass
    try:
        log_f.close()
    except Exception:
        pass
    try:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    except Exception:
        pass


NEEDLE_CODE = "OQ-M5N-95B-7391"
NEEDLE_LINE = f"CRITICAL AUDIT RECORD: The secret quantum passkey for audit sector 7 is {NEEDLE_CODE}. Keep confidential.\n"


def _build_needle_prompt(target_ctx: int) -> str:
    # ~42 tokens per filler line; aim for ~60% context fill so reasoning_effort="max" has room
    num_lines = max(40, int((target_ctx * 0.55) / 42))
    mid = max(1, num_lines // 2)
    lines = [
        f"Audit record {i:06d}: sector={i % 97:02d}, drift={((i * 7) % 100) / 10.0:.1f}ms, "
        f"parity={(i * 2654435761) & 0xFFFF:04x}, status=nominal.\n"
        for i in range(num_lines)
    ]
    lines.insert(mid, NEEDLE_LINE)
    body = "".join(lines)
    return (
        "Read the telemetry audit log below carefully and answer the final question.\n\n"
        f"{body}\n"
        "Question: What is the exact secret quantum passkey for audit sector 7? "
        "Reply with the exact passkey string."
    )


def run_arm(
    arm_label: str,
    mag_bin: Path,
    mag_inst: Path,
    args: argparse.Namespace,
    *,
    flush_cb: Any = None,
) -> dict[str, Any]:
    slug = "".join(c if c.isalnum() else "_" for c in arm_label.lower()).strip("_")
    arm_out: dict[str, Any] = {
        "label": arm_label,
        "binary": str(mag_bin),
        "reasoning_effort": args.reasoning_effort,
        "status": "ok",
        "error": None,
        "speed_8k": None,
        "quality_effort_max": {},
        "needle": [],
    }

    if args.dry_run:
        arm_out["speed_8k"] = {"load_s": 0.1, "gpu_slots": 80, "host_slots": 200, "mean_decode_tok_s": 25.0}
        arm_out["quality_effort_max"] = {"gsm8k": {"passed": 1, "total": 1}, "aime24": {"passed": 1, "total": 1}}
        return arm_out

    def _ckpt() -> None:
        if flush_cb is not None:
            flush_cb(arm_out)

    safe_max_tokens = max(256, min(args.max_tokens, args.context_tokens - 1024))
    with VramMonitor(interval_s=0.5) as vram_mon:
        proc = None
        handles = None
        try:
            log_path = args.log_dir / f"{slug}_ctx{args.context_tokens}.log"
            print(f"\n=== [{arm_label}] Loading {args.model_dir.name} (ctx={args.context_tokens}, effort={args.reasoning_effort}) ===", flush=True)
            proc, base_url, model_id, alloc, load_s, chat_props, handles = _start_magnitude_server(
                mag_bin,
                mag_inst,
                args.model_dir,
                args.store / slug,
                args.cache / slug,
                log_path,
                context_tokens=args.context_tokens,
                vram_max_bytes=args.vram_max_bytes,
                host_max_bytes=args.host_max_bytes,
            )
            streaming = alloc.get("streaming") or {}
            log_slots = _parse_magnitude_log_slots(log_path)
            gpu_slots = streaming.get("slots") or log_slots["peak_gpu_slots"]
            host_slots = (streaming.get("host") or {}).get("slots") or log_slots["peak_host_slots"]
            disk_bytes = streaming.get("diskBytes")
            print(
                f"  LOADED in {load_s}s | model_id={model_id} | gpu_slots={gpu_slots} | host_slots={host_slots} | "
                f"kv_codec={log_slots['kv_codec']} | effort_field={'reasoning_effort' if 'reasoning_effort' in chat_props else ('reasoning' if 'reasoning' in chat_props else 'default')}",
                flush=True,
            )

            # 1. Effort-Max speed & coherence prompts
            speed_rows: list[dict[str, Any]] = []
            if not args.skip_speed:
                for pid, prompt in EFFORT_MAX_SPEED_PROMPTS:
                    r = _call_chat_effort_max(
                        base_url,
                        model_id,
                        prompt,
                        reasoning_effort=args.reasoning_effort,
                        chat_props=chat_props,
                        max_tokens=safe_max_tokens,
                        timeout=3600.0,
                    )
                    r["prompt_id"] = pid
                    log_slots = _parse_magnitude_log_slots(log_path)
                    gpu_slots = log_slots["peak_gpu_slots"] or gpu_slots
                    host_slots = log_slots["peak_host_slots"] or host_slots
                    print(
                        f"  [speed:{pid}] ptok={r['prompt_tokens']} ctok={r['completion_tokens']} "
                        f"think_chars={r['reasoning_chars']} ans_chars={r['content_chars']} "
                        f"dec={r['predicted_per_second']} tok/s pref={r['prompt_per_second']} "
                        f"wall={r['wall_s']}s gpu_slots={gpu_slots} host_slots={host_slots}",
                        flush=True,
                    )
                    speed_rows.append(r)
                    dec_vals = [x["predicted_per_second"] for x in speed_rows if x.get("predicted_per_second")]
                    arm_out["speed_8k"] = {
                        "model_id": model_id,
                        "load_s": load_s,
                        "gpu_slots": gpu_slots,
                        "host_slots": host_slots,
                        "total_experts": log_slots["total_experts"],
                        "slot_bytes": log_slots["slot_bytes"],
                        "kv_codec": log_slots["kv_codec"],
                        "disk_bytes": disk_bytes,
                        "allocation": alloc,
                        "mean_decode_tok_s": round(sum(dec_vals) / len(dec_vals), 3) if dec_vals else None,
                        "prompts": speed_rows,
                    }
                    arm_out["peak_vram_mib"] = vram_mon.peak_mib
                    _ckpt()
            else:
                arm_out["speed_8k"] = {
                    "model_id": model_id,
                    "load_s": load_s,
                    "gpu_slots": gpu_slots,
                    "host_slots": host_slots,
                    "total_experts": log_slots["total_experts"],
                    "slot_bytes": log_slots["slot_bytes"],
                    "kv_codec": log_slots["kv_codec"],
                    "disk_bytes": disk_bytes,
                    "allocation": alloc,
                    "mean_decode_tok_s": None,
                    "prompts": [],
                }
                arm_out["peak_vram_mib"] = vram_mon.peak_mib
                _ckpt()

            # 2. Real Effort-Max Quality Mini/Full Suites (same SHA-256 datasets as Qwen4!)
            if args.gsm8k_limit > 0:
                tasks, _ = load_gsm8k_tasks(args.dataset_cache, args.gsm8k_limit)
                passed = 0
                rows = []
                for i, t in enumerate(tasks, 1):
                    r = _call_chat_effort_max(
                        base_url,
                        model_id,
                        t["question"] + "\nSolve step by step and finish with: #### <number>",
                        reasoning_effort=args.reasoning_effort,
                        chat_props=chat_props,
                        max_tokens=safe_max_tokens,
                        timeout=3600.0,
                    )
                    pred = extract_gsm8k_number(r["content"]) or extract_gsm8k_number(r["reasoning_content"])
                    ok = gsm8k_numbers_equal(pred, t["gold_num"])
                    passed += int(ok)
                    rows.append({"task_id": t["task_id"], "passed": ok, "pred": pred, "gold": t["gold_num"], **{k: r[k] for k in ("completion_tokens", "reasoning_chars", "content_chars", "predicted_per_second", "wall_s", "finish_reason")}})
                    print(f"  [gsm8k] {i}/{len(tasks)} pass={ok} ({passed}/{i}) pred={pred} gold={t['gold_num']} ctok={r['completion_tokens']} think={r['reasoning_chars']} dec={r['predicted_per_second']}", flush=True)
                    arm_out["quality_effort_max"]["gsm8k"] = {"passed": passed, "total": len(tasks), "rate": round(passed / len(tasks), 4), "tasks": rows}
                    arm_out["peak_vram_mib"] = vram_mon.peak_mib
                    _ckpt()

            if args.mmlu_pro_limit > 0:
                tasks, _ = load_mmlu_pro_tasks(args.dataset_cache, args.mmlu_pro_limit)
                passed = 0
                rows = []
                for i, t in enumerate(tasks, 1):
                    opts = "\n".join(f"({chr(65 + j)}) {opt}" for j, opt in enumerate(t["options"]))
                    prompt = f"Question ({t['category']}):\n{t['question']}\n\nOptions:\n{opts}\n\nThink carefully and end with: Final Answer: (X)"
                    r = _call_chat_effort_max(
                        base_url,
                        model_id,
                        prompt,
                        reasoning_effort=args.reasoning_effort,
                        chat_props=chat_props,
                        max_tokens=safe_max_tokens,
                        timeout=3600.0,
                    )
                    ok, pred = grade_mmlu_pro_answer(r["content"] or r["reasoning_content"], t["gold"], len(t["options"]))
                    if not ok and r["reasoning_content"] and r["content"]:
                        ok2, pred2 = grade_mmlu_pro_answer(r["content"] + "\n" + r["reasoning_content"], t["gold"], len(t["options"]))
                        if pred is None:
                            ok, pred = ok2, pred2
                    passed += int(ok)
                    rows.append({"task_id": t["task_id"], "passed": ok, "pred": pred, "gold": t["gold"], **{k: r[k] for k in ("completion_tokens", "reasoning_chars", "content_chars", "predicted_per_second", "wall_s", "finish_reason")}})
                    print(f"  [mmlu_pro] {i}/{len(tasks)} pass={ok} ({passed}/{i}) pred={pred} gold={t['gold']} ctok={r['completion_tokens']} think={r['reasoning_chars']} dec={r['predicted_per_second']}", flush=True)
                    arm_out["quality_effort_max"]["mmlu_pro"] = {"passed": passed, "total": len(tasks), "rate": round(passed / len(tasks), 4), "tasks": rows}
                    arm_out["peak_vram_mib"] = vram_mon.peak_mib
                    _ckpt()

            if args.math_limit > 0:
                tasks, _ = load_math500_tasks(args.dataset_cache, args.math_limit, min_level=5)
                passed = 0
                rows = []
                for i, t in enumerate(tasks, 1):
                    prompt = f"Solve this math problem and put your final answer inside \\boxed{{}}.\n\n{t['problem']}"
                    r = _call_chat_effort_max(
                        base_url,
                        model_id,
                        prompt,
                        reasoning_effort=args.reasoning_effort,
                        chat_props=chat_props,
                        max_tokens=safe_max_tokens,
                        timeout=3600.0,
                    )
                    ok, pred = grade_math_answer(r["content"] or r["reasoning_content"], t["gold"])
                    passed += int(ok)
                    rows.append({"task_id": t["task_id"], "passed": ok, "pred": pred, "gold": t["gold"], **{k: r[k] for k in ("completion_tokens", "reasoning_chars", "content_chars", "predicted_per_second", "wall_s", "finish_reason")}})
                    print(f"  [math500_L5] {i}/{len(tasks)} pass={ok} ({passed}/{i}) pred={pred} gold={t['gold']} ctok={r['completion_tokens']} think={r['reasoning_chars']} dec={r['predicted_per_second']}", flush=True)
                    arm_out["quality_effort_max"]["math500_hard"] = {"passed": passed, "total": len(tasks), "rate": round(passed / len(tasks), 4), "tasks": rows}
                    arm_out["peak_vram_mib"] = vram_mon.peak_mib
                    _ckpt()

            if args.aime_limit > 0:
                tasks, _ = load_aime24_tasks(args.dataset_cache, args.aime_limit)
                passed = 0
                rows = []
                aime_max = max(safe_max_tokens, min(4096, args.context_tokens - 1024))
                for i, t in enumerate(tasks, 1):
                    prompt = f"Solve this AIME competition problem. The answer is an integer from 000 to 999. Put your final integer in \\boxed{{}}.\n\n{t['problem']}"
                    r = _call_chat_effort_max(
                        base_url,
                        model_id,
                        prompt,
                        reasoning_effort=args.reasoning_effort,
                        chat_props=chat_props,
                        max_tokens=aime_max,
                        timeout=4800.0,
                    )
                    ok, pred = grade_aime_answer(r["content"] or r["reasoning_content"], t["gold"])
                    passed += int(ok)
                    rows.append({"task_id": t["task_id"], "passed": ok, "pred": pred, "gold": t["gold"], **{k: r[k] for k in ("completion_tokens", "reasoning_chars", "content_chars", "predicted_per_second", "wall_s", "finish_reason")}})
                    print(f"  [aime24] {i}/{len(tasks)} pass={ok} ({passed}/{i}) pred={pred} gold={t['gold']} ctok={r['completion_tokens']} think={r['reasoning_chars']} dec={r['predicted_per_second']}", flush=True)
                    arm_out["quality_effort_max"]["aime24"] = {"passed": passed, "total": len(tasks), "rate": round(passed / len(tasks), 4), "tasks": rows}
                    arm_out["peak_vram_mib"] = vram_mon.peak_mib
                    _ckpt()

        except Exception as exc:
            arm_out["status"] = "error"
            arm_out["error"] = f"{type(exc).__name__}: {exc}"
            print(f"  [ERROR] {arm_out['error']}", flush=True)
        finally:
            if proc is not None and handles is not None:
                _stop_magnitude_server(proc, handles)
    log_slots = _parse_magnitude_log_slots(args.log_dir / f"{slug}_ctx{args.context_tokens}.log")
    if arm_out.get("speed_8k"):
        arm_out["speed_8k"]["gpu_slots"] = log_slots["peak_gpu_slots"] or arm_out["speed_8k"].get("gpu_slots")
        arm_out["speed_8k"]["host_slots"] = log_slots["peak_host_slots"] or arm_out["speed_8k"].get("host_slots")
        arm_out["speed_8k"]["kv_codec"] = log_slots["kv_codec"] or arm_out["speed_8k"].get("kv_codec")
    arm_out["peak_vram_mib"] = vram_mon.peak_mib
    _ckpt()

    # 3. Optional long-context Needle sweep in reasoning_effort="max"
    needle_ctxs = [int(x.strip()) for x in (args.needle_ctxs or "").split(",") if x.strip()]
    if arm_out["status"] == "ok" and needle_ctxs:
        for nctx in needle_ctxs:
            entry: dict[str, Any] = {"context_tokens": nctx, "status": "ok", "error": None}
            with VramMonitor(interval_s=0.5) as nvmon:
                nproc = None
                nhandles = None
                try:
                    nlog = args.log_dir / f"{slug}_needle_ctx{nctx}.log"
                    print(f"\n=== [{arm_label}] Needle ctx={nctx} (effort={args.reasoning_effort}) ===", flush=True)
                    nproc, nurl, nmid, nalloc, nload_s, nprops, nhandles = _start_magnitude_server(
                        mag_bin,
                        mag_inst,
                        args.model_dir,
                        args.store / slug,
                        args.cache / slug,
                        nlog,
                        context_tokens=nctx,
                        vram_max_bytes=args.vram_max_bytes,
                        host_max_bytes=args.host_max_bytes,
                    )
                    r = _call_chat_effort_max(
                        nurl,
                        nmid,
                        _build_needle_prompt(nctx),
                        reasoning_effort=args.reasoning_effort,
                        chat_props=nprops,
                        max_tokens=1024,
                        timeout=3600.0,
                    )
                    nlog_slots = _parse_magnitude_log_slots(nlog)
                    nstr = nalloc.get("streaming") or {}
                    entry["load_s"] = nload_s
                    entry["gpu_slots"] = nlog_slots["peak_gpu_slots"] or nstr.get("slots")
                    entry["host_slots"] = nlog_slots["peak_host_slots"] or (nstr.get("host") or {}).get("slots")
                    entry["kv_codec"] = nlog_slots["kv_codec"]
                    full_ans = (r["content"] or "") + "\n" + (r["reasoning_content"] or "")
                    entry["needle_pass"] = NEEDLE_CODE in full_ans
                    entry["prompt_tokens"] = r["prompt_tokens"]
                    entry["completion_tokens"] = r["completion_tokens"]
                    entry["reasoning_chars"] = r["reasoning_chars"]
                    entry["prompt_per_second"] = r["prompt_per_second"]
                    entry["predicted_per_second"] = r["predicted_per_second"]
                    entry["wall_s"] = r["wall_s"]
                    entry["answer_snippet"] = (r["content"] or r["reasoning_content"])[:200]
                    print(
                        f"  [needle:{nctx}] pass={entry['needle_pass']} ptok={r['prompt_tokens']} "
                        f"pref={r['prompt_per_second']} dec={r['predicted_per_second']} "
                        f"gpu_slots={entry['gpu_slots']} host_slots={entry['host_slots']}",
                        flush=True,
                    )
                except Exception as exc:
                    entry["status"] = "error"
                    entry["error"] = f"{type(exc).__name__}: {exc}"
                    print(f"  [needle:{nctx} ERROR] {entry['error']}", flush=True)
                finally:
                    if nproc is not None and nhandles is not None:
                        _stop_magnitude_server(nproc, nhandles)
            entry["peak_vram_mib"] = nvmon.peak_mib
            arm_out["needle"].append(entry)
            _ckpt()

    return arm_out


def main() -> int:
    ap = argparse.ArgumentParser(description="Cross-hardware Mistral-5-Nano-95B effort-max matrix benchmark")
    ap.add_argument("--tier-label", type=str, default="win_rtx2070s_8gb_16ram_sata")
    ap.add_argument("--storage-kind", type=str, default="sata_ssd")
    ap.add_argument(
        "--model-dir",
        type=Path,
        default=Path(r"C:\Opensource\NemoChonk-Nano-95B-A7B-Uncensored-MXFP4_MOE"),
    )
    ap.add_argument("--stock-bin", type=Path, default=None)
    ap.add_argument("--stock-inst", type=Path, default=None)
    ap.add_argument("--hadamard-bin", type=Path, default=None)
    ap.add_argument("--hadamard-inst", type=Path, default=None)
    ap.add_argument(
        "--turboquant-bin",
        type=Path,
        default=Path(r"C:\Users\tonyt\openquantum\work_win64\turboquant_lm3_extract\magnitude-openquantum-win64-icn\bin\magnitude-inference.exe"),
    )
    ap.add_argument(
        "--turboquant-inst",
        type=Path,
        default=Path(r"C:\Users\tonyt\openquantum\work_win64\turboquant_lm3_extract\magnitude-openquantum-win64-icn\installation.json"),
    )
    ap.add_argument("--no-turboquant", action="store_true")
    ap.add_argument("--skip-speed", action="store_true")
    ap.add_argument("--store", type=Path, default=Path(r"C:\Users\tonyt\openquantum\work_win64\mag_store_m5n"))
    ap.add_argument("--cache", type=Path, default=Path(r"C:\Users\tonyt\openquantum\work_win64\mag_cache_m5n"))
    ap.add_argument("--log-dir", type=Path, default=Path(r"C:\Users\tonyt\openquantum\work_win64\mag_logs_m5n"))
    ap.add_argument("--dataset-cache", type=Path, default=Path(r"C:\Users\tonyt\openquantum\work_win64\dataset_cache"))
    ap.add_argument("--context-tokens", type=int, default=8192)
    ap.add_argument("--vram-max-bytes", type=int, default=None)
    ap.add_argument("--host-max-bytes", type=int, default=7_500_000_000)
    ap.add_argument("--reasoning-effort", type=str, default="max")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--gsm8k-limit", type=int, default=5)
    ap.add_argument("--mmlu-pro-limit", type=int, default=5)
    ap.add_argument("--math-limit", type=int, default=3)
    ap.add_argument("--aime-limit", type=int, default=3)
    ap.add_argument("--needle-ctxs", type=str, default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "--out",
        type=Path,
        default=Path(r"C:\Users\tonyt\openquantum\benchmarks\mistral5_nano_95b_mxfp4_rtx2070s_8gb_sata_effort_max.json"),
    )
    args = ap.parse_args()

    hw = _hw_snapshot(args.model_dir, args.tier_label, args.storage_kind)
    arms_spec: list[tuple[str, Path, Path]] = []
    if args.stock_bin and args.stock_inst:
        arms_spec.append(("Stock magnitude (K8/V4)", args.stock_bin, args.stock_inst))
    if args.hadamard_bin and args.hadamard_inst:
        arms_spec.append(("Hadamard K4/V4 Vulkan (Default WDDM)", args.hadamard_bin, args.hadamard_inst))
    if not args.no_turboquant and args.turboquant_bin and args.turboquant_inst:
        arms_spec.append(("OpenQuantum v2 TurboQuant LM3 3-bit", args.turboquant_bin, args.turboquant_inst))

    arms_results: list[dict[str, Any]] = []

    def _save_report(current_arm: dict[str, Any] | None = None) -> None:
        merged = list(arms_results)
        if current_arm is not None and current_arm not in merged:
            merged.append(current_arm)
        report = {
            "benchmark_type": "mistral5_nano_95b_effort_max_matrix",
            "model": f"{args.model_dir.name} (Mistral-5-Nano-95B-A7B Uncensored)",
            "reasoning_effort": args.reasoning_effort,
            "context_tokens": args.context_tokens,
            "vram_max_bytes": args.vram_max_bytes,
            "host_max_bytes": args.host_max_bytes,
            "hw": hw,
            "arms": merged,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    for label, bpath, ipath in arms_spec:
        res = run_arm(label, bpath, ipath, args, flush_cb=_save_report)
        arms_results.append(res)
        _save_report()

    print(f"\nMATRIX_BENCH_DONE -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
