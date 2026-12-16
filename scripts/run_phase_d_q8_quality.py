#!/usr/bin/env python3
"""Phase D live quality eval: Qwen4-35B UD-Q8_K_XL under 12GB VRAM / 32GB RAM + Harness2."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, "/root/work/openquantum")
sys.path.insert(0, "/root/work/openquantum/scripts")
sys.path.insert(0, "/root/work")

from bench_phase_b_magnitude import VramMonitor, free_tcp_port, http_json  # noqa: E402
from openquantum.verify_assist import QualityHarnessLoop, export_quality_rlvr  # noqa: E402
from run_phase_c_live_quality import MagnitudeLocalClient  # noqa: E402

Q8_MODEL_DIR = Path("/root/work/models/qwen4-heretic-v3-q8_0")
MAG_BIN = Path("/root/work/magnitude-custom-icn/bin/magnitude-inference")
MAG_INST = Path("/root/work/magnitude-custom-icn/installation.json")
MAG_STORE = Path("/root/work/mag_store")
MAG_CACHE = Path("/root/work/mag_cache")


def main() -> None:
    log_path = Path("/root/work/mag_logs_phase_d/live_quality_q8_12gb.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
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
            "--context-tokens", "8192",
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
                raise RuntimeError("No Q8_K_XL model discovered")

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
                load_s = round(time.perf_counter() - t_load0, 2)
                if inst["lifecycle"].get("_tag") != "Ready":
                    raise RuntimeError(f"Instance failed to load: {inst}")

                t0 = time.perf_counter()
                client = MagnitudeLocalClient(base_url, model_id, chat_props, max_tokens=1024)
                summary = QualityHarnessLoop(
                    llm_client=client,
                    runs_dir=Path("/root/work/quality_runs_q8_12gb"),
                    max_attempts=3,
                ).run()
                wall_s = round(time.perf_counter() - t0, 2)

            peak_mib = vmon.peak_mib
            peak_gb = round(peak_mib * 1024 * 1024 / 1e9, 3)
            rlvr_path = Path("/root/work/quality_rlvr_qwen4_q8_12gb.jsonl")
            rlvr_written = export_quality_rlvr(summary, rlvr_path)
            gpu_name = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip().splitlines()[0]

            task_outcomes = []
            for res in summary.results:
                first_err = res.attempts[0].error_message if (res.attempts and not res.attempts[0].passed) else ""
                task_outcomes.append({
                    "task_id": res.task_id,
                    "domain": res.domain,
                    "title": res.title,
                    "oneshot_passed": res.oneshot_passed,
                    "verified_passed": res.verified_passed,
                    "attempts_used": res.attempts_used,
                    "elapsed_ms_total": round(sum(a.elapsed_ms for a in res.attempts), 2),
                    "prompt_tokens": res.prompt_tokens,
                    "completion_tokens": res.completion_tokens,
                    "first_error": first_err[:240],
                })

            out_path = Path("/root/work/results_phase_d_q8_live_quality_12gb.json")
            out_path.write_text(json.dumps({
                "benchmark_type": "live_quality_eval",
                "gpu": gpu_name,
                "model": "OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF (UD-Q8_K_XL, 62.29 GB)",
                "engine_name": "magnitudedev/magnitude HEAD (56b0ae285) + magnitude_laptop8_optimizer.patch",
                "vram_max_bytes": vram_max,
                "host_max_bytes": host_max,
                "load_s": load_s,
                "wall_s": wall_s,
                "peak_vram_mib": peak_mib,
                "peak_vram_gb": peak_gb,
                "desktop12_vram_ok": bool(peak_gb <= 11.2),
                "tasks_total": summary.tasks_total,
                "oneshot_passed": summary.oneshot_passed,
                "verified_passed": summary.verified_passed,
                "oneshot_pass_rate": summary.oneshot_pass_rate,
                "verified_pass_rate": summary.verified_pass_rate,
                "total_prompt_tokens": summary.total_prompt_tokens,
                "total_completion_tokens": summary.total_completion_tokens,
                "rlvr_exported": rlvr_written,
                "task_results": task_outcomes,
            }, indent=2) + "\n")
            print(f"Live Q8_K_XL Quality Eval: one-shot={summary.oneshot_passed}/{summary.tasks_total} -> Harness2={summary.verified_passed}/{summary.tasks_total} | peak_VRAM={peak_gb:.3f}GB")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
            log_f.close()


if __name__ == "__main__":
    main()
