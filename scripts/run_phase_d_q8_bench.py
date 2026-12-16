#!/usr/bin/env python3
"""Phase D live benchmark: Qwen4-35B UD-Q8_K_XL (62.29 GB) @ 8k, 64k, 128k, 252k on 12GB VRAM / 32GB RAM."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
import urllib.error
from pathlib import Path
from typing import Any

sys.path.insert(0, "/root/work/openquantum")
sys.path.insert(0, "/root/work/openquantum/scripts")

from bench_phase_b_magnitude import (  # noqa: E402
    PROMPTS,
    VramMonitor,
    free_tcp_port,
    http_json,
    parse_log_telemetry,
)
from openquantum.kv_cache_opt import plan_q8_252k_harness2  # noqa: E402

Q8_MODEL_DIR = Path("/root/work/models/qwen4-heretic-v3-q8_0")
MAG_BIN = Path("/root/work/magnitude-custom-icn/bin/magnitude-inference")
MAG_INST = Path("/root/work/magnitude-custom-icn/installation.json")
MAG_STORE = Path("/root/work/mag_store")
MAG_CACHE = Path("/root/work/mag_cache")
LOG_DIR = Path("/root/work/mag_logs_phase_d")


def run_q8_context_profile(name: str, context_tokens: int, warm_second_pass: bool = True, max_tokens: int = 96) -> dict[str, Any]:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"{name}.log"
    vram_max = 10_800_000_000
    host_max = 24_000_000_000

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        local_cfg = tmp_dir / "local_models.json"
        local_cfg.write_text(json.dumps({
            "roots": [{"kind": "Folder", "path": str(Q8_MODEL_DIR), "enabled": True}],
            "added": [],
            "hidden": [],
            "drafters": [],
            "contexts": [],
        }))
        mem_cfg = tmp_dir / "mem_limits.json"
        mem_cfg.write_text(json.dumps({
            "host": {"maxBytes": host_max},
            "vram": {"maxBytes": vram_max},
        }))

        port = free_tcp_port()
        cmd = [
            str(MAG_BIN),
            "serve",
            "--installation", str(MAG_INST),
            "--model-store", str(MAG_STORE),
            "--cache-root", str(MAG_CACHE),
            "--local-models-config", str(local_cfg),
            "--memory-limits-config", str(mem_cfg),
            "--context-tokens", str(context_tokens),
            "--plain",
            "--bind", f"127.0.0.1:{port}",
        ]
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
                raise RuntimeError("No Q8_K_XL model discovered by Magnitude")

            with VramMonitor() as vmon:
                t_load0 = time.perf_counter()
                try:
                    inst = http_json(f"{base_url}/api/v1/instances", {"modelId": model_id}, timeout=900.0)
                except urllib.error.HTTPError as exc:
                    err_body = exc.read().decode("utf-8", errors="replace")
                    return {
                        "name": name,
                        "model_id": model_id,
                        "context_tokens": context_tokens,
                        "status": "rejected",
                        "http_status": exc.code,
                        "error_body": err_body[:1500],
                        "peak_vram_mib": vmon.peak_mib,
                        "peak_vram_gb": round(vmon.peak_mib * 1024 * 1024 / 1e9, 3),
                        "log_telemetry": parse_log_telemetry(log_path),
                    }
                if inst["lifecycle"].get("_tag") != "Ready":
                    for _ in range(450):
                        snaps = http_json(f"{base_url}/api/v1/instances", timeout=5.0)
                        match = [x for x in snaps.get("instances", []) if x["modelId"] == model_id]
                        if match and match[0]["lifecycle"].get("_tag") in ("Ready", "Failed"):
                            inst = match[0]
                            break
                        time.sleep(1.0)
                load_s = round(time.perf_counter() - t_load0, 2)
                if inst["lifecycle"].get("_tag") != "Ready":
                    return {
                        "name": name,
                        "model_id": model_id,
                        "context_tokens": context_tokens,
                        "status": "failed",
                        "lifecycle": inst["lifecycle"],
                        "load_s": load_s,
                        "peak_vram_mib": vmon.peak_mib,
                        "peak_vram_gb": round(vmon.peak_mib * 1024 * 1024 / 1e9, 3),
                    }

                def _eval_prompts() -> tuple[list[dict[str, Any]], float, int, float, int]:
                    p_res = []
                    tot_toks = 0
                    tot_s = 0.0
                    steady_toks = 0
                    steady_s = 0.0
                    for idx, prompt in enumerate(PROMPTS):
                        req_body: dict[str, Any] = {
                            "model": model_id,
                            "messages": [{"role": "user", "content": prompt}],
                            "max_tokens": max_tokens,
                            "temperature": 0.0,
                        }
                        if "reasoning_effort" in chat_props:
                            req_body["reasoning_effort"] = "none"
                        elif "reasoning" in chat_props:
                            req_body["reasoning"] = {"effort": "none"}

                        tp0 = time.perf_counter()
                        resp = http_json(f"{base_url}/v1/chat/completions", req_body, timeout=300.0)
                        wall_s = time.perf_counter() - tp0
                        usage = resp.get("usage", {})
                        timings = resp.get("timings", {})
                        comp_toks = int(usage.get("completion_tokens", 0))
                        prompt_toks = int(usage.get("prompt_tokens", 0))
                        msg = resp["choices"][0]["message"]
                        text = (msg.get("content") or msg.get("reasoning_content") or "").strip()
                        pred_tps = timings.get("predicted_per_second")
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
                            "text_preview": text[:160],
                        })
                    return p_res, tot_s, tot_toks, steady_s, steady_toks

                if warm_second_pass:
                    _eval_prompts()
                p_res, tot_s, tot_toks, steady_s, steady_toks = _eval_prompts()

            peak_mib = vmon.peak_mib
            peak_gb = round(peak_mib * 1024 * 1024 / 1e9, 3)
            alloc = inst["lifecycle"].get("allocation")
            return {
                "name": name,
                "model_id": model_id,
                "context_tokens": context_tokens,
                "status": "ok",
                "load_s": load_s,
                "peak_vram_mib": peak_mib,
                "peak_vram_gb": peak_gb,
                "desktop12_vram_ok": bool(peak_gb <= 11.2),
                "allocation": alloc,
                "overall_decode_tok_s": round(tot_toks / max(1e-6, tot_s), 3),
                "steady_decode_tok_s": round(steady_toks / max(1e-6, steady_s), 3) if steady_toks else None,
                "prompts": p_res,
                "log_telemetry": parse_log_telemetry(log_path),
            }
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
            log_f.close()


def main() -> None:
    plan = plan_q8_252k_harness2(context_tokens=258048, hardware="desktop12")
    rows = []
    for name, ctx, warm in (
        ("desktop12_q8_8k", 8192, True),
        ("desktop12_q8_64k", 65536, False),
        ("desktop12_q8_252k", 258048, False),
    ):
        print(f"\n=== Running {name} (ctx={ctx}) ===", flush=True)
        res = run_q8_context_profile(name, ctx, warm_second_pass=warm)
        rows.append(res)
        print(f"  status={res.get('status')} peak_VRAM={res.get('peak_vram_gb')}GB overall={res.get('overall_decode_tok_s')} steady={res.get('steady_decode_tok_s')}", flush=True)
        if res["status"] != "ok":
            print(f"  detail={res.get('error_body', res.get('lifecycle'))}", flush=True)

    # Probe 128k if 252k was rejected so we know the real ceiling under 12 GB VRAM
    if rows[-1]["status"] != "ok":
        print("\n=== Running desktop12_q8_128k (ctx=131072) ===", flush=True)
        res128 = run_q8_context_profile("desktop12_q8_128k", 131072, warm_second_pass=False)
        rows.append(res128)
        print(f"  status={res128.get('status')} peak_VRAM={res128.get('peak_vram_gb')}GB overall={res128.get('overall_decode_tok_s')}", flush=True)

    gpu_name = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip().splitlines()[0]
    out_path = Path("/root/work/results_phase_d_q8_252k.json")
    out_path.write_text(json.dumps({
        "benchmark_type": "q8_252k_12gb_eval",
        "gpu": gpu_name,
        "model": "OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF (UD-Q8_K_XL, 62.29 GB)",
        "engine_name": "magnitudedev/magnitude HEAD (56b0ae285) + magnitude_laptop8_optimizer.patch",
        "lean_harness2_plan": plan.to_dict(),
        "results": rows,
    }, indent=2) + "\n")
    print(f"\nSaved Phase D Q8_K_XL benchmark -> {out_path}")


if __name__ == "__main__":
    main()
