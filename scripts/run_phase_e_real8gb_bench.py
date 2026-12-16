#!/usr/bin/env python3
"""Phase E benchmark: Real RTX 4060 Ti 8GB VRAM throughput & filled-context Needle-in-a-Haystack KV test."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from bench_phase_b_magnitude import (  # noqa: E402
    PROMPTS,
    VramMonitor,
    flush_gguf_page_cache,
    free_tcp_port,
    http_json,
    parse_log_telemetry,
)

DEFAULT_MODEL_DIR = Path("/workspace/work/models/qwen4-heretic-v3-iq4xs")
DEFAULT_BIN = Path("/workspace/work/magnitude-icn/bin/magnitude-inference")
DEFAULT_INST = Path("/workspace/work/magnitude-icn/installation.json")
DEFAULT_STORE = Path("/workspace/work/mag_store")
DEFAULT_CACHE = Path("/workspace/work/mag_cache")
DEFAULT_LOG_DIR = Path("/workspace/work/mag_logs_phase_e")

NEEDLE_CODE = "OQ-7391-ALPHA"
NEEDLE_LINE = f"CRITICAL AUDIT RECORD: The secret quantum passkey for audit sector 7 is {NEEDLE_CODE}. Keep confidential.\n"


def _host_hw_snapshot(work_dir: Path) -> dict[str, Any]:
    gpu_info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        text=True,
    ).strip().splitlines()[0]
    is_win = platform.system() == "Windows"
    cpu_cores: Any = os.cpu_count() or "unknown"
    if not is_win:
        try:
            nproc_out = subprocess.check_output(["nproc"], text=True).strip()
            if nproc_out.isdigit():
                cpu_cores = int(nproc_out)
        except Exception:
            pass
    cgroup_path = Path("/sys/fs/cgroup/memory.max")
    if cgroup_path.exists():
        mem_bytes = cgroup_path.read_text().strip()
    elif is_win:
        mem_bytes = "windows-native"
    else:
        mem_bytes = "unknown"
    return {
        "os": platform.platform(),
        "gpu": gpu_info,
        "vcpu": cpu_cores,
        "cgroup_memory_max": mem_bytes,
        "cpu_model": platform.processor() or "unknown",
        "work_dir": str(work_dir),
    }


def _assert_real_gpu(res: dict[str, Any]) -> None:
    peak_mib = int(res.get("peak_vram_mib") or 0)
    if peak_mib < 2500:
        raise RuntimeError(
            f"GPU sanity assertion failed for {res.get('name')}: peak_vram_mib={peak_mib} < 2500 (possible CPU fallback!)"
        )
    domains = (res.get("allocation") or {}).get("memoryDomains") or []
    has_device = any(str(d.get("memoryDomainId", "")).startswith("device-memory:") for d in domains)
    if not has_device:
        raise RuntimeError(
            f"GPU sanity assertion failed for {res.get('name')}: no device-memory domain in allocation={domains}"
        )


def _extract_gpu_alloc(allocation: dict[str, Any] | None) -> tuple[int, int]:
    if not allocation:
        return 0, 0
    ctx_bytes = 0
    for dom in allocation.get("memoryDomains") or []:
        if str(dom.get("memoryDomainId", "")).startswith("device-memory:"):
            ctx_bytes += int(dom.get("contextBytes") or 0)
    slots = int(((allocation.get("streaming") or {}).get("slots")) or 0)
    return ctx_bytes, slots


def _make_filler_line(idx: int) -> str:
    return (
        f"Audit record {idx:06d}: sector={idx % 97:02d}, "
        f"drift={((idx * 7) % 100) / 10.0:.1f}ms, "
        f"parity={(idx * 2654435761) & 0xFFFF:04x}, status=nominal.\n"
    )


def _build_needle_prompt(num_lines: int) -> str:
    mid = max(1, num_lines // 2)
    lines = [_make_filler_line(i) for i in range(num_lines)]
    lines.insert(mid, NEEDLE_LINE)
    body = "".join(lines)
    return (
        "Read the telemetry audit log below carefully and answer the final question.\n\n"
        f"{body}\n"
        "Question: What is the exact secret quantum passkey for audit sector 7? "
        "Reply with ONLY the passkey string and nothing else."
    )


def _run_magnitude_once(
    name: str,
    *,
    model_dir: Path,
    mag_bin: Path,
    mag_inst: Path,
    mag_store: Path,
    mag_cache: Path,
    log_dir: Path,
    context_tokens: int,
    vram_max_bytes: int | None,
    host_max_bytes: int | None,
    cold_flush: bool,
    warm_second_pass: bool,
    prompts: list[str],
    max_tokens: int,
) -> dict[str, Any]:
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{name}.log"

    if cold_flush:
        flush_gguf_page_cache(model_dir)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        local_cfg = tmp_dir / "local_models.json"
        local_cfg.write_text(json.dumps({
            "roots": [{"kind": "Folder", "path": str(model_dir), "enabled": True}],
            "added": [],
            "hidden": [],
            "drafters": [],
            "contexts": [],
        }))
        port = free_tcp_port()
        cmd = [
            str(mag_bin),
            "serve",
            "--installation", str(mag_inst),
            "--model-store", str(mag_store),
            "--cache-root", str(mag_cache),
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
            mem_cfg.write_text(json.dumps(limits))
            cmd.extend(["--memory-limits-config", str(mem_cfg)])

        log_f = log_path.open("w", encoding="utf-8")
        proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
        base_url = f"http://127.0.0.1:{port}"
        try:
            for _ in range(120):
                try:
                    http_json(f"{base_url}/health", timeout=2.0)
                    break
                except Exception:
                    if proc.poll() is not None:
                        raise RuntimeError(f"magnitude exited early:\n{log_path.read_text()[-2000:]}")
                    time.sleep(0.5)
            else:
                raise TimeoutError("magnitude /health timeout")

            openapi = http_json(f"{base_url}/openapi.json", timeout=10.0)
            chat_props = set(openapi["components"]["schemas"]["ChatCompletionRequest"]["properties"].keys())

            model_id = None
            for _ in range(120):
                lm = http_json(f"{base_url}/api/v1/local-models", timeout=5.0)
                if lm.get("models"):
                    model_id = lm["models"][0]["modelId"]
                    break
                time.sleep(0.5)
            if not model_id:
                raise RuntimeError(f"No model discovered in {model_dir}")

            with VramMonitor() as vmon:
                t_load0 = time.perf_counter()
                inst = http_json(f"{base_url}/api/v1/instances", {"modelId": model_id}, timeout=900.0)
                if inst["lifecycle"].get("_tag") != "Ready":
                    for _ in range(450):
                        snaps = http_json(f"{base_url}/api/v1/instances", timeout=5.0)
                        match = [x for x in snaps.get("instances", []) if x["modelId"] == model_id]
                        if match and match[0]["lifecycle"].get("_tag") in ("Ready", "Failed"):
                            inst = match[0]
                            break
                        time.sleep(1.0)
                load_s = time.perf_counter() - t_load0
                if inst["lifecycle"].get("_tag") != "Ready":
                    raise RuntimeError(f"Instance failed to load: {inst}")

                def _run_pass() -> tuple[list[dict[str, Any]], float, int, float, int]:
                    p_res: list[dict[str, Any]] = []
                    tot_toks = 0
                    tot_s = 0.0
                    steady_toks = 0
                    steady_s = 0.0
                    for idx, prompt in enumerate(prompts):
                        body: dict[str, Any] = {
                            "model": model_id,
                            "messages": [{"role": "user", "content": prompt}],
                            "max_tokens": max_tokens,
                            "temperature": 0.0,
                        }
                        if "reasoning_effort" in chat_props:
                            body["reasoning_effort"] = "none"
                        elif "reasoning" in chat_props:
                            body["reasoning"] = {"effort": "none"}

                        tp0 = time.perf_counter()
                        resp = http_json(f"{base_url}/v1/chat/completions", body, timeout=1200.0)
                        wall_s = time.perf_counter() - tp0
                        usage = resp.get("usage", {})
                        timings = resp.get("timings", {})
                        comp_toks = int(usage.get("completion_tokens", 0))
                        prompt_toks = int(usage.get("prompt_tokens", 0))
                        msg = resp["choices"][0]["message"]
                        text = (msg.get("content") or msg.get("reasoning_content") or "").strip()
                        pred_tps = timings.get("predicted_per_second")
                        prompt_tps = timings.get("prompt_per_second")
                        pred_ms = timings.get("predicted_ms")
                        decode_s = (pred_ms / 1000.0) if pred_ms else wall_s

                        tot_toks += comp_toks
                        tot_s += decode_s
                        if idx >= 1:
                            steady_toks += comp_toks
                            steady_s += decode_s

                        p_res.append({
                            "prompt_idx": idx,
                            "prompt_tokens": prompt_toks,
                            "completion_tokens": comp_toks,
                            "wall_s": round(wall_s, 4),
                            "predicted_per_second": round(float(pred_tps), 3) if pred_tps else None,
                            "prompt_per_second": round(float(prompt_tps), 3) if prompt_tps else None,
                            "timings": timings,
                            "text_preview": text[:180],
                        })
                    return p_res, tot_s, tot_toks, steady_s, steady_toks

                if warm_second_pass:
                    _run_pass()
                p_res, tot_s, tot_toks, steady_s, steady_s_toks = _run_pass()

            peak_mib = vmon.peak_mib
            peak_gb = peak_mib * 1024 * 1024 / 1e9
            result = {
                "name": name,
                "model_id": model_id,
                "use_dflash2": False,
                "cold_flush": cold_flush,
                "warm_second_pass": warm_second_pass,
                "vram_max_bytes": vram_max_bytes,
                "host_max_bytes": host_max_bytes,
                "load_s": round(load_s, 2),
                "peak_vram_mib": peak_mib,
                "peak_vram_gb": round(peak_gb, 3),
                "laptop8_vram_ok": bool(peak_gb <= 7.2),
                "real8gb_fits_gpu": bool(peak_mib <= 8188),
                "allocation": inst["lifecycle"].get("allocation"),
                "overall_decode_tok_s": round(tot_toks / max(1e-6, tot_s), 3),
                "steady_decode_tok_s": round(steady_s_toks / max(1e-6, steady_s), 3) if steady_s_toks else None,
                "total_completion_tokens": tot_toks,
                "prompts": p_res,
                "log_telemetry": None,
            }
            _assert_real_gpu(result)
            return result
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
            log_f.close()


def run_part_a(args: argparse.Namespace, engine_ver: str, hw: dict[str, Any]) -> list[dict[str, Any]]:
    hmax = args.host_max_bytes
    profiles = [
        dict(name="laptop8_plain_cold_ssd", vram_max_bytes=6_600_000_000, host_max_bytes=hmax, cold_flush=True, warm_second_pass=False),
        dict(name="laptop8_plain_warm_ram", vram_max_bytes=6_600_000_000, host_max_bytes=hmax, cold_flush=False, warm_second_pass=True),
        dict(name="real8gb_native_uncapped_warm", vram_max_bytes=None, host_max_bytes=hmax, cold_flush=False, warm_second_pass=True),
    ]
    if args.only_speed_profiles:
        sel = set(args.only_speed_profiles)
        profiles = [pr for pr in profiles if pr["name"] in sel]
    engine_str = args.engine_label or f"magnitudedev/magnitude {engine_ver} (real RTX 4060 Ti 8GB)"
    results: list[dict[str, Any]] = []
    for prof in profiles:
        print(f"\n=== [Part A] {prof['name']} ===", flush=True)
        res = _run_magnitude_once(
            prof["name"],
            model_dir=args.model_dir,
            mag_bin=args.binary,
            mag_inst=args.installation,
            mag_store=args.store,
            mag_cache=args.cache,
            log_dir=args.log_dir,
            context_tokens=8192,
            vram_max_bytes=prof["vram_max_bytes"],
            host_max_bytes=prof["host_max_bytes"],
            cold_flush=prof["cold_flush"],
            warm_second_pass=prof["warm_second_pass"],
            prompts=PROMPTS,
            max_tokens=args.max_tokens,
        )
        res["log_telemetry"] = parse_log_telemetry(args.log_dir / f"{prof['name']}.log")
        results.append(res)
        print(
            f"  overall={res['overall_decode_tok_s']:.2f} tok/s  "
            f"steady={res['steady_decode_tok_s']} tok/s  "
            f"peak_VRAM={res['peak_vram_gb']:.3f}GB ({res['peak_vram_mib']} MiB)  "
            f"load={res['load_s']}s",
            flush=True,
        )
        args.out_speed.write_text(json.dumps({
            "gpu": hw["gpu"],
            "host_hw": hw,
            "model": "OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF (UD-IQ4_XS, 32.04 GB)",
            "engine": engine_str,
            "results": results,
        }, indent=2) + "\n")
    return results


def _calibrate_tokens_per_line(args: argparse.Namespace) -> float:
    probe_lines = 40
    probe_prompt = _build_needle_prompt(probe_lines)
    res = _run_magnitude_once(
        "needle_probe_calibrate",
        model_dir=args.model_dir,
        mag_bin=args.binary,
        mag_inst=args.installation,
        mag_store=args.store,
        mag_cache=args.cache,
        log_dir=args.log_dir,
        context_tokens=8192,
        vram_max_bytes=6_600_000_000,
        host_max_bytes=args.host_max_bytes,
        cold_flush=False,
        warm_second_pass=False,
        prompts=[probe_prompt],
        max_tokens=16,
    )
    ptoks = int(res["prompts"][0]["prompt_tokens"])
    tpl = max(12.0, (ptoks - 45) / probe_lines)
    print(f"  Calibrated filler density: {ptoks} prompt tokens for {probe_lines} lines -> {tpl:.2f} tok/line", flush=True)
    return tpl


def _run_needle_tier(
    args: argparse.Namespace,
    name: str,
    ctx_win: int,
    target_toks: int,
    num_lines: int,
    prompt: str,
    vram_max_bytes: int | None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "name": name,
        "context_window_tokens": ctx_win,
        "target_prompt_tokens": target_toks,
        "num_filler_lines": num_lines,
        "vram_max_bytes": vram_max_bytes,
    }
    try:
        res = _run_magnitude_once(
            name,
            model_dir=args.model_dir,
            mag_bin=args.binary,
            mag_inst=args.installation,
            mag_store=args.store,
            mag_cache=args.cache,
            log_dir=args.log_dir,
            context_tokens=ctx_win,
            vram_max_bytes=vram_max_bytes,
            host_max_bytes=args.host_max_bytes,
            cold_flush=False,
            warm_second_pass=False,
            prompts=[prompt],
            max_tokens=32,
        )
        p0 = res["prompts"][0]
        ctx_bytes, gpu_slots = _extract_gpu_alloc(res.get("allocation"))
        text = p0["text_preview"]
        row.update({
            "actual_prompt_tokens": p0["prompt_tokens"],
            "completion_tokens": p0["completion_tokens"],
            "peak_vram_mib": res["peak_vram_mib"],
            "peak_vram_gb": res["peak_vram_gb"],
            "gpu_context_bytes": ctx_bytes,
            "gpu_slots": gpu_slots,
            "load_s": res["load_s"],
            "wall_s": p0["wall_s"],
            "prompt_per_second": p0["prompt_per_second"],
            "predicted_per_second": p0["predicted_per_second"],
            "needle_found": NEEDLE_CODE in text,
            "response_preview": text,
            "error": None,
        })
    except Exception as exc:
        row.update({
            "actual_prompt_tokens": None,
            "peak_vram_mib": None,
            "peak_vram_gb": None,
            "gpu_context_bytes": None,
            "gpu_slots": None,
            "prompt_per_second": None,
            "predicted_per_second": None,
            "wall_s": None,
            "needle_found": False,
            "response_preview": None,
            "error": f"{type(exc).__name__}: {exc}",
        })
    return row


def _upsert_needle_row(rows: list[dict[str, Any]], new_row: dict[str, Any]) -> None:
    for idx, existing in enumerate(rows):
        if existing.get("name") == new_row.get("name"):
            rows[idx] = new_row
            return
    rows.append(new_row)


def run_part_b(args: argparse.Namespace, engine_ver: str, hw: dict[str, Any]) -> list[dict[str, Any]]:
    print("\n=== [Part B] Calibrating token density ===", flush=True)
    tok_per_line = _calibrate_tokens_per_line(args)

    tiers = [
        ("needle_4k_in_8k", 8192, 4000),
        ("needle_12k_in_16k", 16384, 12000),
        ("needle_24k_in_32k", 32768, 24000),
        ("needle_48k_in_64k", 65536, 48000),
        ("needle_96k_in_128k", 131072, 96000),
        ("needle_192k_in_256k", 262144, 192000),
    ]
    selected = set(args.only_tiers) if args.only_tiers else None
    rows: list[dict[str, Any]] = []
    if args.append_needle and args.out_needle.exists():
        existing_payload = json.loads(args.out_needle.read_text(encoding="utf-8"))
        rows = list(existing_payload.get("results") or [])

    for name, ctx_win, target_toks in tiers:
        if selected is not None and name not in selected:
            continue
        num_lines = max(50, int((target_toks - 60) / tok_per_line))
        prompt = _build_needle_prompt(num_lines)
        print(f"\n=== [Part B] {name} (ctx={ctx_win}, target~{target_toks} tok, lines={num_lines}) ===", flush=True)
        row = _run_needle_tier(args, name, ctx_win, target_toks, num_lines, prompt, vram_max_bytes=6_600_000_000)
        _upsert_needle_row(rows, row)
        args.out_needle.write_text(json.dumps({
            "benchmark_type": "real8gb_needle_kv",
            "gpu": hw["gpu"],
            "host_hw": hw,
            "model": "OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF (UD-IQ4_XS, 32.04 GB)",
            "engine": args.engine_label or f"magnitudedev/magnitude {engine_ver} (real RTX 4060 Ti 8GB)",
            "vram_max_bytes": 6_600_000_000,
            "host_max_bytes": args.host_max_bytes,
            "results": rows,
        }, indent=2) + "\n")
        print(
            f"  prompt={row.get('actual_prompt_tokens')} tok | "
            f"peak_VRAM={row.get('peak_vram_gb')} GB | slots={row.get('gpu_slots')} | "
            f"prefill={row.get('prompt_per_second')} tok/s | decode={row.get('predicted_per_second')} tok/s | "
            f"needle={row.get('needle_found')} | err={row.get('error')}",
            flush=True,
        )
        if name == "needle_96k_in_128k" and row.get("error"):
            fallback_name = "needle_96k_in_128k_native"
            print(f"\n=== [Part B] {fallback_name} (native 8188 MiB fallback) ===", flush=True)
            fb_row = _run_needle_tier(args, fallback_name, ctx_win, target_toks, num_lines, prompt, vram_max_bytes=None)
            _upsert_needle_row(rows, fb_row)
            args.out_needle.write_text(json.dumps({
                "benchmark_type": "real8gb_needle_kv",
                "gpu": hw["gpu"],
                "host_hw": hw,
                "model": "OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF (UD-IQ4_XS, 32.04 GB)",
                "engine": args.engine_label or f"magnitudedev/magnitude {engine_ver} (real RTX 4060 Ti 8GB)",
                "vram_max_bytes": 6_600_000_000,
                "host_max_bytes": args.host_max_bytes,
                "results": rows,
            }, indent=2) + "\n")
            print(
                f"  prompt={fb_row.get('actual_prompt_tokens')} tok | "
                f"peak_VRAM={fb_row.get('peak_vram_gb')} GB | slots={fb_row.get('gpu_slots')} | "
                f"prefill={fb_row.get('prompt_per_second')} tok/s | decode={fb_row.get('predicted_per_second')} tok/s | "
                f"needle={fb_row.get('needle_found')} | err={fb_row.get('error')}",
                flush=True,
            )
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    p.add_argument("--binary", type=Path, default=DEFAULT_BIN)
    p.add_argument("--installation", type=Path, default=DEFAULT_INST)
    p.add_argument("--store", type=Path, default=DEFAULT_STORE)
    p.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    p.add_argument("--max-tokens", type=int, default=96)
    p.add_argument("--skip-part-a", action="store_true")
    p.add_argument("--skip-part-b", action="store_true")
    p.add_argument("--only-speed-profiles", nargs="*", default=None)
    p.add_argument("--only-tiers", nargs="*", default=None)
    p.add_argument("--append-needle", action="store_true")
    p.add_argument("--host-max-bytes", type=int, default=10_000_000_000)
    p.add_argument("--engine-label", type=str, default=None)
    p.add_argument("--out-speed", type=Path, default=Path("/workspace/work/vastai_rtx4060ti_8gb_real_magnitude.json"))
    p.add_argument("--out-needle", type=Path, default=Path("/workspace/work/vastai_rtx4060ti_8gb_needle_kv.json"))
    args = p.parse_args()

    ver_out = subprocess.check_output([str(args.binary), "version", "--json"], text=True).strip()
    ver_data = json.loads(ver_out)
    engine_ver = str(ver_data.get("version") or ver_data.get("native_build") or "official")
    hw = _host_hw_snapshot(args.model_dir.parent)
    print(f"Engine={engine_ver} | HW={hw}", flush=True)

    if not args.skip_part_a:
        run_part_a(args, engine_ver, hw)
    if not args.skip_part_b:
        run_part_b(args, engine_ver, hw)


if __name__ == "__main__":
    main()
