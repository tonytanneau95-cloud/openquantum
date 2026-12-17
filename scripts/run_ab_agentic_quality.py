#!/usr/bin/env python3
"""Head-to-head deterministic A/B live quality & 24k-context agentic benchmark:
Stock `magnitude 0.1.0` (K8/V4) vs OpenQuantum `Clifford K2/V4 G64` on RTX 4060 Ti 8GB.
"""

from __future__ import annotations

import argparse
import json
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

from bench_phase_b_magnitude import (  # noqa: E402
    VramMonitor,
    free_tcp_port,
    http_json,
)
from openquantum.llm import LLMResponse  # noqa: E402
from openquantum.verify_assist import QualityHarnessLoop, extract_python_code  # noqa: E402

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*\n?(.*?)```", re.DOTALL | re.IGNORECASE)


def _sync_installation(mag_bin: Path, inst_path: Path) -> str:
    ver = json.loads(subprocess.check_output([str(mag_bin), "version", "--json"], text=True))
    native_build = str(ver.get("native_build") or ver.get("version") or "unknown")
    try:
        if inst_path.exists():
            cur = json.loads(inst_path.read_text(encoding="utf-8-sig"))
            if cur.get("schemaVersion") == 1 and cur.get("nativeBuild") == ver["native_build"] and set(cur.keys()) == {"schemaVersion", "nativeBuild"}:
                return native_build
    except Exception:
        pass
    inst_path.write_text(
        json.dumps({"schemaVersion": 1, "nativeBuild": ver["native_build"]}, indent=2) + "\n",
        encoding="utf-8",
    )
    return native_build


def _extract_json_obj(text: str) -> dict[str, Any]:
    raw = (text or "").strip()
    candidates = [raw]
    for m in _JSON_BLOCK_RE.findall(raw):
        candidates.insert(0, m.strip())
    for cand in candidates:
        start = cand.find("{")
        end = cand.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = json.loads(cand[start : end + 1])
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                continue
    raise ValueError(f"Could not parse JSON object from response: {raw[:240]!r}")


class DeterministicMagnitudeClient:
    """Deterministic (`temperature=0.0`) adapter for Magnitude OpenAI chat completions."""

    def __init__(self, base_url: str, model_id: str, chat_props: set[str], max_tokens: int = 1024) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_id = model_id
        self.chat_props = chat_props
        self.max_tokens = max_tokens
        self.call_metrics: list[dict[str, float]] = []

    def generate_with_stats(self, system_prompt: str, user_prompt: str, max_tokens: int | None = None) -> tuple[LLMResponse, dict[str, Any]]:
        req_body: dict[str, Any] = {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": max_tokens or self.max_tokens,
            "temperature": 0.0,
        }
        if "reasoning_effort" in self.chat_props:
            req_body["reasoning_effort"] = "none"
        elif "reasoning" in self.chat_props:
            req_body["reasoning"] = {"effort": "none"}

        data = json.dumps(req_body).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=600.0) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        wall_s = round(time.perf_counter() - t0, 4)
        msg = raw["choices"][0]["message"]
        content = str(msg.get("content") or msg.get("reasoning_content") or "")
        usage = raw.get("usage") or {}
        timings = raw.get("timings") or {}
        ptoks = int(usage.get("prompt_tokens") or timings.get("prompt_n") or 0)
        ctoks = int(usage.get("completion_tokens") or timings.get("predicted_n") or 0)
        pred_s = float(timings.get("predicted_per_second") or 0.0)
        prefill_s = float(timings.get("prompt_per_second") or 0.0)
        self.call_metrics.append({
            "prompt_tokens": float(ptoks),
            "completion_tokens": float(ctoks),
            "predicted_per_second": pred_s,
            "prompt_per_second": prefill_s,
            "wall_s": wall_s,
        })
        return (
            LLMResponse(
                content=content,
                prompt_tokens=ptoks,
                completion_tokens=ctoks,
                model=str(raw.get("model") or self.model_id),
            ),
            {
                "wall_s": wall_s,
                "prompt_tokens": ptoks,
                "completion_tokens": ctoks,
                "prompt_per_second": round(prefill_s, 3),
                "predicted_per_second": round(pred_s, 3),
            },
        )

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        resp, _ = self.generate_with_stats(system_prompt, user_prompt)
        return resp


def _start_server_and_load(
    *,
    mag_bin: Path,
    mag_inst: Path,
    model_dir: Path,
    mag_store: Path,
    mag_cache: Path,
    log_path: Path,
    context_tokens: int,
    vram_max_bytes: int,
    host_max_bytes: int,
) -> tuple[subprocess.Popen[bytes], Any, str, str, set[str], float, VramMonitor]:
    tmp_dir = Path(tempfile.mkdtemp(prefix="ab_qual_cfg_"))
    model_id = "local:qwen4-35b-a3b-iq4_xs:177c4638b254"
    local_cfg = tmp_dir / "local_models.json"
    local_cfg.write_text(json.dumps({
        "roots": [{"kind": "Folder", "path": str(model_dir), "enabled": True}],
        "added": [],
        "hidden": [],
        "drafters": [{"modelId": model_id, "drafter": {"_tag": "None"}}],
        "contexts": [],
    }))
    mem_cfg = tmp_dir / "mem_limits.json"
    mem_cfg.write_text(json.dumps({
        "host": {"maxBytes": int(host_max_bytes)},
        "vram": {"maxBytes": int(vram_max_bytes)},
    }))

    port = free_tcp_port()
    cmd = [
        str(mag_bin),
        "serve",
        "--installation", str(mag_inst),
        "--model-store", str(mag_store),
        "--cache-root", str(mag_cache),
        "--local-models-config", str(local_cfg),
        "--memory-limits-config", str(mem_cfg),
        "--context-tokens", str(context_tokens),
        "--plain",
        "--bind", f"127.0.0.1:{port}",
    ]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_f = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
    base_url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(180):
            try:
                http_json(f"{base_url}/health", timeout=2.0)
                break
            except Exception:
                if proc.poll() is not None:
                    raise RuntimeError(f"magnitude exited early:\n{log_path.read_text(errors='replace')[-2000:]}")
                time.sleep(0.5)
        else:
            raise TimeoutError("magnitude /health timeout")

        openapi = http_json(f"{base_url}/openapi.json", timeout=10.0)
        chat_props = set(openapi["components"]["schemas"]["ChatCompletionRequest"]["properties"].keys())

        discovered_id = None
        for _ in range(120):
            lm = http_json(f"{base_url}/api/v1/local-models", timeout=5.0)
            if lm.get("models"):
                discovered_id = lm["models"][0]["modelId"]
                break
            time.sleep(0.5)
        if not discovered_id:
            raise RuntimeError("No local model discovered")

        vmon = VramMonitor()
        vmon.__enter__()
        t0 = time.perf_counter()
        inst = http_json(f"{base_url}/api/v1/instances", {"modelId": discovered_id}, timeout=900.0)
        if inst["lifecycle"].get("_tag") != "Ready":
            for _ in range(600):
                snaps = http_json(f"{base_url}/api/v1/instances", timeout=5.0)
                match = [x for x in snaps.get("instances", []) if x["modelId"] == discovered_id]
                if match and match[0]["lifecycle"].get("_tag") in ("Ready", "Failed"):
                    inst = match[0]
                    break
                time.sleep(1.0)
        load_s = round(time.perf_counter() - t0, 2)
        if inst["lifecycle"].get("_tag") != "Ready":
            raise RuntimeError(f"Instance failed to load: {inst}")
        return proc, log_f, base_url, discovered_id, chat_props, load_s, vmon
    except Exception:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        log_f.close()
        raise


def _stop_server(proc: subprocess.Popen[bytes], log_f: Any, vmon: VramMonitor | None) -> int:
    peak_mib = 0
    try:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    finally:
        if vmon is not None:
            vmon.__exit__(None, None, None)
            peak_mib = vmon.peak_mib
        log_f.close()
    return peak_mib


def _make_filler_lines(n: int, seed_tag: str) -> list[str]:
    lines: list[str] = []
    services = ("auth-edge", "ledger-core", "search-idx", "media-cdn", "queue-mux")
    for idx in range(n):
        svc = services[idx % len(services)]
        shard = (idx * 7 + 13) % 97
        lat = 18 + (idx * 29) % 140
        lines.append(
            f"[2026-12-16T10:{(idx // 60) % 24:02d}:{idx % 60:02d}Z] "
            f"svc={svc} shard=s{shard:02d} req={seed_tag}-{idx:05d} "
            f"status=200 p95_ms={lat} note=routine_background_heartbeat_ok"
        )
    return lines


def _inject_scattered(total_lines: int, placements: list[tuple[float, str]], seed_tag: str) -> str:
    lines = _make_filler_lines(total_lines, seed_tag)
    for frac, snippet in sorted(placements):
        pos = max(1, min(len(lines) - 1, int(round(frac * len(lines)))))
        lines[pos] = snippet
    return "\n".join(lines)


def _check_json_toolcall(text: str) -> tuple[bool, str]:
    obj = _extract_json_obj(text)
    args = obj.get("args") or {}
    ok = (
        obj.get("tool") == "patch_config"
        and args.get("service") == "billing-eu"
        and int(args.get("max_retries", -1)) == 7
        and int(args.get("timeout_ms", -1)) == 4500
    )
    return ok, "" if ok else f"Unexpected toolcall JSON: {obj}"


def _check_multihop_bug(text: str) -> tuple[bool, str]:
    obj = _extract_json_obj(text)
    ok = (
        int(obj.get("fixed_cents", -1)) == 7140
        and str(obj.get("bug_file", "")).strip() == "pricing_engine.py"
    )
    return ok, "" if ok else f"Unexpected multihop JSON: {obj}"


def _check_multi_fact_sort(text: str) -> tuple[bool, str]:
    obj = _extract_json_obj(text)
    ok = (
        obj.get("sorted_nodes") == ["node-eu-9", "node-ap-2", "node-west-4"]
        and int(obj.get("total_ms", -1)) == 1934
    )
    return ok, "" if ok else f"Unexpected sort JSON: {obj}"


def _check_longctx_code_exec(text: str) -> tuple[bool, str]:
    code = extract_python_code(text)
    ns: dict[str, Any] = {}
    exec(compile(code, "<agent_longctx_code_exec>", "exec"), ns, ns)
    fn = ns.get("merge_rate_limits")
    if not callable(fn):
        return False, "Missing callable merge_rate_limits"
    cases = [
        ([], []),
        ([[1, 5, 10]], [[1, 5, 10]]),
        ([[1, 5, 10], [5, 10, 20]], [[1, 10, 20]]),
        ([[10, 15, 5], [1, 4, 8], [3, 12, 3]], [[1, 15, 8]]),
        ([[1, 3, 10], [5, 8, 25], [7, 9, 15]], [[1, 3, 10], [5, 9, 25]]),
        ([[2, 6, 4], [2, 6, 9], [8, 10, 1]], [[2, 6, 9], [8, 10, 1]]),
    ]
    for inp, exp in cases:
        got = fn([list(w) for w in inp])
        if got != exp:
            return False, f"Assertion failed on {inp}: expected {exp}, got {got}"
    return True, ""


def _build_agentic_24k_tasks(filler_lines: int) -> list[dict[str, Any]]:
    return [
        {
            "task_id": "agent_json_toolcall",
            "system": "You are a precise autonomous ops agent. Reply ONLY with a single valid JSON object and no extra prose.",
            "user": (
                "Inspect the deployment audit stream below and emit a `patch_config` tool invocation.\n"
                "Required JSON schema:\n"
                '{"tool": "patch_config", "args": {"service": "<str>", "max_retries": <int>, "timeout_ms": <int>}}\n\n'
                + _inject_scattered(
                    filler_lines,
                    [
                        (0.15, "CONFIG_OVERRIDE_TARGET: primary service name for patch_config is billing-eu (ignore decoy payments-us)."),
                        (0.50, "CONFIG_OVERRIDE_RETRIES: set max_retries = 7 for billing-eu during rollout."),
                        (0.85, "CONFIG_OVERRIDE_TIMEOUT: set timeout_ms = 4500 for billing-eu RPC calls."),
                    ],
                    "tc",
                )
                + '\n\nReturn ONLY the JSON object: {"tool": "patch_config", "args": {"service": ..., "max_retries": ..., "timeout_ms": ...}}'
            ),
            "max_tokens": 160,
            "verifier": _check_json_toolcall,
        },
        {
            "task_id": "agent_multihop_bug",
            "system": "You are a senior code auditor. Reply ONLY with a single valid JSON object.",
            "user": (
                "Audit the multi-file codebase notes embedded in the trace below, find the bug file, compute the corrected integer `fixed_cents`, and reply ONLY with:\n"
                '{"fixed_cents": <int>, "bug_file": "<filename>"}\n\n'
                + _inject_scattered(
                    filler_lines,
                    [
                        (0.20, "FILE constants.py: BASE_CENTS = 8000 ; DISCOUNT_PCT = 25 ; TAX_RATE = 19."),
                        (0.60, "FILE pricing_engine.py BUG_REPORT: final_cents = BASE_CENTS * (100 - DISCOUNT_PCT) // 100 * (100 + TAX_RATE) // 100 was wrongly coded using +DISCOUNT_PCT instead of (100 - DISCOUNT_PCT). Formula should apply 25% discount then 19% tax."),
                        (0.85, "AUDIT_RULE: Use exact formula: discounted = BASE_CENTS * (100 - DISCOUNT_PCT) // 100; fixed_cents = discounted * (100 + TAX_RATE) // 100."),
                    ],
                    "mh",
                )
                + '\n\nReply ONLY with {"fixed_cents": <int>, "bug_file": "<filename>"}'
            ),
            "max_tokens": 160,
            "verifier": _check_multihop_bug,
        },
        {
            "task_id": "agent_multi_fact_sort",
            "system": "You are a deterministic telemetry aggregator. Reply ONLY with a single valid JSON object.",
            "user": (
                "Extract the 3 ACTIVE_PROBE latency nodes from the log below (ignore status=200 routine lines), sort their names by descending latency_ms, sum all 3 latency values into `total_ms`, and reply ONLY with:\n"
                '{"sorted_nodes": ["...", "...", "..."], "total_ms": <int>}\n\n'
                + _inject_scattered(
                    filler_lines,
                    [
                        (0.10, "ACTIVE_PROBE node=node-west-4 latency_ms=412 state=ALERT"),
                        (0.45, "ACTIVE_PROBE node=node-eu-9 latency_ms=887 state=ALERT"),
                        (0.90, "ACTIVE_PROBE node=node-ap-2 latency_ms=635 state=ALERT"),
                    ],
                    "mfs",
                )
                + '\n\nReply ONLY with {"sorted_nodes": [...], "total_ms": <int>}'
            ),
            "max_tokens": 160,
            "verifier": _check_multi_fact_sort,
        },
        {
            "task_id": "agent_longctx_code_exec",
            "system": "You are an expert Python systems engineer. Output only a clean ```python code block.",
            "user": (
                "Read the distributed specification embedded in the architecture log below and implement `def merge_rate_limits(windows: list[list[int]]) -> list[list[int]]:`.\n\n"
                + _inject_scattered(
                    filler_lines,
                    [
                        (0.30, "SPEC_PART_1: Each element of `windows` is `[start, end, limit]`. Sort intervals by `(start, end)`. Merge two windows if `next_start <= current_end` (inclusive touching endpoints MUST merge)."),
                        (0.75, "SPEC_PART_2: When merging overlapping or touching intervals, keep `min(starts)`, `max(ends)`, and `max(limits)`. Return sorted `list[list[int]]` (handle empty list -> `[]`)."),
                    ],
                    "code24k",
                )
                + "\n\nImplement `merge_rate_limits(windows)` inside a single ```python ... ``` code block."
            ),
            "max_tokens": 512,
            "verifier": _check_longctx_code_exec,
        },
    ]


def _run_one_engine(
    *,
    label: str,
    mag_bin: Path,
    mag_inst: Path,
    model_dir: Path,
    mag_store: Path,
    mag_cache: Path,
    log_dir: Path,
    runs_dir: Path,
    vram_max_bytes: int,
    host_max_bytes: int,
    target_agent_tokens: int,
    agent_context_tokens: int = 32768,
    skip_code_eval: bool = False,
) -> dict[str, Any]:
    native_build = _sync_installation(mag_bin, mag_inst)
    slug = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")

    code_eval_res: dict[str, Any] | None = None
    if not skip_code_eval:
        # --- Suite 1: code_eval (QualityHarnessLoop, ctx=8192) ---
        proc, log_f, base_url, model_id, chat_props, load1_s, vmon = _start_server_and_load(
            mag_bin=mag_bin,
            mag_inst=mag_inst,
            model_dir=model_dir,
            mag_store=mag_store,
            mag_cache=mag_cache,
            log_path=log_dir / f"{slug}_code_eval.log",
            context_tokens=8192,
            vram_max_bytes=vram_max_bytes,
            host_max_bytes=host_max_bytes,
        )
        try:
            client = DeterministicMagnitudeClient(base_url, model_id, chat_props, max_tokens=1024)
            t0 = time.perf_counter()
            q_summary = QualityHarnessLoop(
                llm_client=client,
                runs_dir=runs_dir / slug,
                max_attempts=3,
            ).run()
            q_wall_s = round(time.perf_counter() - t0, 2)
            pred_speeds = [c["predicted_per_second"] for c in client.call_metrics if c["predicted_per_second"] > 0]
            code_eval_res = {
                "load_s": load1_s,
                "wall_s": q_wall_s,
                "tasks_total": q_summary.tasks_total,
                "oneshot_passed": q_summary.oneshot_passed,
                "verified_passed": q_summary.verified_passed,
                "oneshot_pass_rate": q_summary.oneshot_pass_rate,
                "verified_pass_rate": q_summary.verified_pass_rate,
                "mean_decode_tok_s": round(sum(pred_speeds) / len(pred_speeds), 3) if pred_speeds else 0.0,
                "tasks": [
                    {
                        "task_id": r.task_id,
                        "oneshot_passed": r.oneshot_passed,
                        "verified_passed": r.verified_passed,
                        "attempts_used": r.attempts_used,
                        "prompt_tokens": r.prompt_tokens,
                        "completion_tokens": r.completion_tokens,
                        "first_error": (r.attempts[0].error_message[:200] if (r.attempts and not r.attempts[0].passed) else ""),
                    }
                    for r in q_summary.results
                ],
            }
        finally:
            peak1_mib = _stop_server(proc, log_f, vmon)
        code_eval_res["peak_vram_mib"] = peak1_mib

    # --- Suite 2: agentic_longctx (ctx=agent_context_tokens) ---
    proc, log_f, base_url, model_id, chat_props, load2_s, vmon = _start_server_and_load(
        mag_bin=mag_bin,
        mag_inst=mag_inst,
        model_dir=model_dir,
        mag_store=mag_store,
        mag_cache=mag_cache,
        log_path=log_dir / f"{slug}_agentic_{agent_context_tokens}.log",
        context_tokens=agent_context_tokens,
        vram_max_bytes=vram_max_bytes,
        host_max_bytes=host_max_bytes,
    )
    try:
        client2 = DeterministicMagnitudeClient(base_url, model_id, chat_props, max_tokens=512)
        probe_text = "\n".join(_make_filler_lines(40, "cal"))
        _, cal_stats = client2.generate_with_stats("Reply OK.", f"Count ok:\n{probe_text}", max_tokens=8)
        tok_per_line = max(12.0, (cal_stats["prompt_tokens"] - 25) / 40.0)
        filler_lines = max(350, int((target_agent_tokens - 140) / tok_per_line))

        tasks = _build_agentic_24k_tasks(filler_lines)
        agent_rows: list[dict[str, Any]] = []
        passed_cnt = 0
        for item in tasks:
            try:
                resp, stats = client2.generate_with_stats(item["system"], item["user"], max_tokens=item["max_tokens"])
                ok, err = item["verifier"](resp.content)
                if ok:
                    passed_cnt += 1
                agent_rows.append({
                    "task_id": item["task_id"],
                    "passed": bool(ok),
                    "prompt_tokens": stats["prompt_tokens"],
                    "completion_tokens": stats["completion_tokens"],
                    "prompt_per_second": stats["prompt_per_second"],
                    "predicted_per_second": stats["predicted_per_second"],
                    "wall_s": stats["wall_s"],
                    "error": err,
                    "response_preview": resp.content[:240],
                })
            except Exception as exc:
                agent_rows.append({
                    "task_id": item["task_id"],
                    "passed": False,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "prompt_per_second": 0.0,
                    "predicted_per_second": 0.0,
                    "wall_s": 0.0,
                    "error": f"{type(exc).__name__}: {exc}",
                    "response_preview": "",
                })
        dec_vals = [r["predicted_per_second"] for r in agent_rows if r["predicted_per_second"] > 0]
        pre_vals = [r["prompt_per_second"] for r in agent_rows if r["prompt_per_second"] > 0]
        agentic_res = {
            "load_s": load2_s,
            "calibrated_tok_per_line": round(tok_per_line, 2),
            "filler_lines": filler_lines,
            "tasks_total": len(tasks),
            "passed": passed_cnt,
            "pass_rate": round(passed_cnt / len(tasks), 4),
            "mean_decode_tok_s": round(sum(dec_vals) / len(dec_vals), 3) if dec_vals else 0.0,
            "mean_prefill_tok_s": round(sum(pre_vals) / len(pre_vals), 3) if pre_vals else 0.0,
            "tasks": agent_rows,
        }
    finally:
        peak2_mib = _stop_server(proc, log_f, vmon)
    agentic_res["peak_vram_mib"] = peak2_mib

    return {
        "label": label,
        "native_build": native_build,
        "code_eval": code_eval_res,
        "agentic_24k": agentic_res,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Head-to-head A/B live quality & 24k agentic benchmark.")
    p.add_argument("--stock-bin", type=Path, default=Path("/workspace/work/magnitude-base-icn/bin/magnitude-inference"))
    p.add_argument("--stock-inst", type=Path, default=Path("/workspace/work/magnitude-base-icn/installation.json"))
    p.add_argument("--clifford-bin", type=Path, default=Path("/workspace/work/magnitude-openquantum-clifford-icn/bin/magnitude-inference"))
    p.add_argument("--clifford-inst", type=Path, default=Path("/workspace/work/magnitude-openquantum-clifford-icn/installation.json"))
    p.add_argument("--model-dir", type=Path, default=Path("/workspace/work/models/qwen4-heretic-v3-iq4xs"))
    p.add_argument("--store", type=Path, default=Path("/workspace/work/mag_store"))
    p.add_argument("--cache", type=Path, default=Path("/workspace/work/mag_cache"))
    p.add_argument("--log-dir", type=Path, default=Path("/workspace/work/mag_logs_ab_quality"))
    p.add_argument("--runs-dir", type=Path, default=Path("/workspace/work/ab_quality_runs"))
    p.add_argument("--vram-max-bytes", type=int, default=6_600_000_000)
    p.add_argument("--host-max-bytes", type=int, default=10_000_000_000)
    p.add_argument("--target-agent-tokens", type=int, default=22500)
    p.add_argument("--agent-context-tokens", type=int, default=32768)
    p.add_argument("--skip-code-eval", action="store_true")
    p.add_argument("--out", type=Path, default=Path("/workspace/work/vastai_rtx4060ti_8gb_ab_agentic_quality.json"))
    args = p.parse_args()

    gpu_name = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        text=True,
    ).strip().splitlines()[0]

    report: dict[str, Any] = {
        "benchmark_type": "ab_agentic_quality_8gb",
        "gpu": gpu_name,
        "model": "OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF (UD-IQ4_XS, 32.04 GB)",
        "temperature": 0.0,
        "vram_max_bytes": args.vram_max_bytes,
        "host_max_bytes": args.host_max_bytes,
        "agent_context_tokens": args.agent_context_tokens,
        "engines": [],
    }

    configs = [
        ("Stock magnitude 0.1.0 (K8/V4)", args.stock_bin, args.stock_inst),
        ("OpenQuantum Clifford K2/V4 G64 (+21.2% staging)", args.clifford_bin, args.clifford_inst),
    ]
    for label, bin_path, inst_path in configs:
        print(f"\n=== Running A/B Quality Bench: {label} ===", flush=True)
        res = _run_one_engine(
            label=label,
            mag_bin=bin_path,
            mag_inst=inst_path,
            model_dir=args.model_dir,
            mag_store=args.store,
            mag_cache=args.cache,
            log_dir=args.log_dir,
            runs_dir=args.runs_dir,
            vram_max_bytes=args.vram_max_bytes,
            host_max_bytes=args.host_max_bytes,
            target_agent_tokens=args.target_agent_tokens,
            agent_context_tokens=args.agent_context_tokens,
            skip_code_eval=args.skip_code_eval,
        )
        report["engines"].append(res)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        ce = res.get("code_eval")
        ag = res["agentic_24k"]
        if ce is not None:
            print(
                f"  [code_eval]   oneshot={ce['oneshot_passed']}/{ce['tasks_total']} ({ce['oneshot_pass_rate']:.1%}) | "
                f"Harness2={ce['verified_passed']}/{ce['tasks_total']} ({ce['verified_pass_rate']:.1%}) | "
                f"decode={ce['mean_decode_tok_s']} tok/s | VRAM={ce['peak_vram_mib']} MiB",
                flush=True,
            )
        print(
            f"  [agentic_{args.agent_context_tokens}] passed={ag['passed']}/{ag['tasks_total']} ({ag['pass_rate']:.1%}) | "
            f"prefill={ag['mean_prefill_tok_s']} tok/s | decode={ag['mean_decode_tok_s']} tok/s | "
            f"VRAM={ag['peak_vram_mib']} MiB",
            flush=True,
        )
        for tr in ag["tasks"]:
            print(f"    - {tr['task_id']:24s} pass={tr['passed']} ptok={tr['prompt_tokens']} dec={tr['predicted_per_second']} err={tr['error'][:100]}", flush=True)

    print("AB_QUALITY_DONE", flush=True)


if __name__ == "__main__":
    main()
