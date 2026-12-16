#!/usr/bin/env python3
"""Phase C live quality benchmark: Qwen4-35B-A3B under 8 GB VRAM cap + Harness2."""

from __future__ import annotations

import json
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, "/root/work/openquantum")

from openquantum.llm import LLMResponse
from openquantum.verify_assist import QualityHarnessLoop, export_quality_rlvr

sys.path.insert(0, "/root/work/openquantum/scripts")
from bench_phase_b_magnitude import (  # noqa: E402
    MODEL_DIR,
    TARGET_MODEL_ID,
    VramMonitor,
    free_tcp_port,
    http_json,
)

import subprocess


class MagnitudeLocalClient:
    """Adapter from patched Magnitude OpenAI-compatible endpoint to `openquantum.llm.LLMClient`."""

    def __init__(self, base_url: str, model_id: str, chat_props: set[str], max_tokens: int = 1024) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_id = model_id
        self.chat_props = chat_props
        self.max_tokens = max_tokens

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        req_body: dict[str, Any] = {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": self.max_tokens,
            "temperature": 0.1,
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
        with urllib.request.urlopen(req, timeout=300.0) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        msg = raw["choices"][0]["message"]
        content = str(msg.get("content") or msg.get("reasoning_content") or "")
        usage = raw.get("usage") or {}
        return LLMResponse(
            content=content,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            model=str(raw.get("model") or self.model_id),
        )


def main() -> None:
    mag_bin = Path("/root/work/magnitude-custom-icn/bin/magnitude-inference")
    mag_inst = Path("/root/work/magnitude-custom-icn/installation.json")
    mag_store = Path("/root/work/mag_store")
    mag_cache = Path("/root/work/mag_cache")
    log_path = Path("/root/work/mag_logs_phase_c/live_quality_8gb.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    vram_max = 6_600_000_000
    host_max = 10_000_000_000

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        local_cfg = tmp_dir / "local_models.json"
        local_cfg.write_text(json.dumps({
            "roots": [{"kind": "Folder", "path": str(MODEL_DIR), "enabled": True}],
            "added": [],
            "hidden": [],
            "drafters": [{"modelId": TARGET_MODEL_ID, "drafter": {"_tag": "None"}}],
            "contexts": [],
        }))
        mem_cfg = tmp_dir / "mem_limits.json"
        mem_cfg.write_text(json.dumps({
            "host": {"maxBytes": host_max},
            "vram": {"maxBytes": vram_max},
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
                raise RuntimeError("No local model discovered")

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
                    runs_dir=Path("/root/work/quality_runs_8gb"),
                    max_attempts=3,
                ).run()
                wall_s = round(time.perf_counter() - t0, 2)

            peak_mib = vmon.peak_mib
            peak_gb = round(peak_mib * 1024 * 1024 / 1e9, 3)

            rlvr_path = Path("/root/work/quality_rlvr_qwen4_8gb.jsonl")
            rlvr_written = export_quality_rlvr(summary, rlvr_path)

            gpu_name = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                text=True,
            ).strip().splitlines()[0]

            task_outcomes = []
            for res in summary.results:
                first_err = res.attempts[0].error_message if (res.attempts and not res.attempts[0].passed) else ""
                elapsed_total = round(sum(a.elapsed_ms for a in res.attempts), 2)
                task_outcomes.append({
                    "task_id": res.task_id,
                    "domain": res.domain,
                    "title": res.title,
                    "oneshot_passed": res.oneshot_passed,
                    "verified_passed": res.verified_passed,
                    "attempts_used": res.attempts_used,
                    "elapsed_ms_total": elapsed_total,
                    "prompt_tokens": res.prompt_tokens,
                    "completion_tokens": res.completion_tokens,
                    "first_error": first_err[:240],
                })

            report = {
                "benchmark_type": "live_quality_eval",
                "gpu": gpu_name,
                "model": "OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF (UD-IQ4_XS, 32.04 GB)",
                "engine_name": "magnitudedev/magnitude HEAD (56b0ae285) + magnitude_laptop8_optimizer.patch",
                "vram_max_bytes": vram_max,
                "host_max_bytes": host_max,
                "load_s": load_s,
                "wall_s": wall_s,
                "peak_vram_mib": peak_mib,
                "peak_vram_gb": peak_gb,
                "laptop8_vram_ok": bool(peak_gb <= 7.2),
                "tasks_total": summary.tasks_total,
                "oneshot_passed": summary.oneshot_passed,
                "verified_passed": summary.verified_passed,
                "oneshot_pass_rate": summary.oneshot_pass_rate,
                "verified_pass_rate": summary.verified_pass_rate,
                "total_prompt_tokens": summary.total_prompt_tokens,
                "total_completion_tokens": summary.total_completion_tokens,
                "rlvr_exported": rlvr_written,
                "task_results": task_outcomes,
            }
            out_path = Path("/root/work/results_phase_c_live_quality_8gb.json")
            out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(
                f"Live Quality Eval: one-shot={summary.oneshot_passed}/{summary.tasks_total} "
                f"({summary.oneshot_pass_rate:.1%}) -> Harness2={summary.verified_passed}/{summary.tasks_total} "
                f"({summary.verified_pass_rate:.1%}) | peak_VRAM={peak_gb:.3f}GB ({peak_mib} MiB) | RLVR={rlvr_written}"
            )
            for item in task_outcomes:
                print(
                    f"  - {item['task_id']:22s} oneshot={item['oneshot_passed']} "
                    f"verified={item['verified_passed']} attempts={item['attempts_used']}"
                )
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
            log_f.close()


if __name__ == "__main__":
    main()
