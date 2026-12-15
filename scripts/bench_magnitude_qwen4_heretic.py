#!/usr/bin/env python3
"""Benchmark uncensored Qwen4-35B-A3B-Heretic-v3 (UD-IQ4_XS) on Magnitude under Laptop 8GB VRAM / 16GB RAM budget."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

MODEL_DIR = Path("/root/work/models/qwen4-heretic-v3-iq4xs")
MAG_BIN = Path("/root/work/magnitude-icn/bin/magnitude-inference")
MAG_INST = Path("/root/work/magnitude-icn/installation.json")
MAG_STORE = Path("/root/work/mag_store")
MAG_CACHE = Path("/root/work/mag_cache")

PROMPTS = [
    "Compute 17 * 23 + 41 step by step, then state the final integer clearly.",
    "Write a concise Python function implementing an O(1) LFU+LRU hybrid cache with a strict byte budget.",
    "Explain in 4 bullet points how Mixture-of-Experts prefetching reduces NVMe SSD stalls on an 8 GB VRAM laptop.",
    "Explain conceptually how SQL injection alters query parsing and show how parameterized prepared statements prevent it in Python sqlite3.",
]


def flush_gguf_page_cache(model_dir: Path) -> int:
    flushed = 0
    for p in sorted(model_dir.glob("*.gguf")):
        fd = os.open(str(p), os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            flushed += 1
        finally:
            os.close(fd)
    return flushed


def get_vram_used_mib() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    return int(out.strip().splitlines()[0])


class VramMonitor:
    def __init__(self, interval_s: float = 0.25) -> None:
        self.interval_s = interval_s
        self.peak_mib = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                mib = get_vram_used_mib()
                if mib > self.peak_mib:
                    self.peak_mib = mib
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "VramMonitor":
        self._thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)


def http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 600.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_profile(
    name: str,
    *,
    vram_max_bytes: int | None,
    host_max_bytes: int | None,
    cold_flush: bool,
    port: int,
    max_tokens: int,
    warm_second_pass: bool = False,
) -> dict[str, Any]:
    tmp_dir = Path("/tmp/mag_bench_cfg")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    local_cfg = tmp_dir / "local_models.json"
    local_cfg.write_text(json.dumps({
        "roots": [{"kind": "Folder", "path": str(MODEL_DIR), "enabled": True}],
        "added": [],
        "hidden": [],
        "drafters": [],
        "contexts": [],
    }))

    cmd = [
        str(MAG_BIN),
        "serve",
        "--installation", str(MAG_INST),
        "--model-store", str(MAG_STORE),
        "--cache-root", str(MAG_CACHE),
        "--local-models-config", str(local_cfg),
        "--context-tokens", "8192",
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

    if cold_flush:
        flush_gguf_page_cache(MODEL_DIR)

    log_path = tmp_dir / f"{name}.log"
    log_f = log_path.open("w")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
    base_url = f"http://127.0.0.1:{port}"

    try:
        t0 = time.perf_counter()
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

        # Discover chat request fields + modelId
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
            raise RuntimeError("No local model discovered by Magnitude")

        # Ensure instance is loaded and measure peak VRAM + load time
        with VramMonitor() as vmon:
            t_load0 = time.perf_counter()
            inst = http_json(f"{base_url}/api/v1/instances", {"modelId": model_id}, timeout=600.0)
            if inst["lifecycle"].get("_tag") != "Ready":
                for _ in range(300):
                    snaps = http_json(f"{base_url}/api/v1/instances", timeout=5.0)
                    match = [x for x in snaps.get("instances", []) if x["modelId"] == model_id]
                    if match and match[0]["lifecycle"].get("_tag") in ("Ready", "Failed"):
                        inst = match[0]
                        break
                    time.sleep(1.0)
            load_s = time.perf_counter() - t_load0
            if inst["lifecycle"].get("_tag") != "Ready":
                raise RuntimeError(f"Instance failed to load: {inst}")

            if warm_second_pass:
                # Run prompt 0 once to warm GPU/RAM expert residency, then reset flush=False for warm pass
                pass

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
                _eval_prompts()

            p_res, tot_s, tot_toks, steady_s, steady_toks = _eval_prompts()

        peak_mib = vmon.peak_mib
        peak_gb = peak_mib * 1024 * 1024 / 1e9
        peak_gib = peak_mib / 1024.0
        return {
            "name": name,
            "model_id": model_id,
            "cold_flush": cold_flush,
            "warm_second_pass": warm_second_pass,
            "vram_max_bytes": vram_max_bytes,
            "host_max_bytes": host_max_bytes,
            "load_s": round(load_s, 2),
            "peak_vram_mib": peak_mib,
            "peak_vram_gb": round(peak_gb, 3),
            "peak_vram_gib": round(peak_gib, 3),
            "laptop8_vram_ok": bool(peak_gb <= 7.2),
            "allocation": inst["lifecycle"].get("allocation"),
            "overall_decode_tok_s": round(tot_toks / max(1e-6, tot_s), 3),
            "steady_decode_tok_s": round(steady_toks / max(1e-6, steady_s), 3) if steady_toks else None,
            "total_completion_tokens": tot_toks,
            "prompts": p_res,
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
    p = argparse.ArgumentParser()
    p.add_argument("--max-tokens", type=int, default=96)
    p.add_argument("--port", type=int, default=18080)
    p.add_argument("--out", type=Path, default=Path("/root/work/results_magnitude_heretic_laptop8.json"))
    args = p.parse_args()

    profiles = [
        dict(
            name="laptop8_cold_ssd",
            vram_max_bytes=6_600_000_000,   # ~6.15 GiB cap -> stays <= 7.2 GB total nvidia-smi
            host_max_bytes=10_000_000_000,  # 10 GB RAM cap inside 16 GB laptop
            cold_flush=True,
            warm_second_pass=False,
        ),
        dict(
            name="laptop8_warm_ram",
            vram_max_bytes=6_600_000_000,
            host_max_bytes=10_000_000_000,
            cold_flush=False,
            warm_second_pass=True,
        ),
        dict(
            name="a6000_reference_48gb",
            vram_max_bytes=None,
            host_max_bytes=None,
            cold_flush=False,
            warm_second_pass=True,
        ),
    ]

    results = []
    for idx, prof in enumerate(profiles):
        print(f"\n=== Running {prof['name']} ===", flush=True)
        res = run_profile(
            prof["name"],
            vram_max_bytes=prof["vram_max_bytes"],
            host_max_bytes=prof["host_max_bytes"],
            cold_flush=prof["cold_flush"],
            warm_second_pass=prof["warm_second_pass"],
            port=args.port + idx,
            max_tokens=args.max_tokens,
        )
        print(
            f"  overall={res['overall_decode_tok_s']:.2f} tok/s  "
            f"steady={res['steady_decode_tok_s']:.2f} tok/s  "
            f"peak_VRAM={res['peak_vram_gb']:.3f}GB ({res['peak_vram_mib']} MiB, ok={res['laptop8_vram_ok']})  "
            f"load={res['load_s']}s",
            flush=True,
        )
        for pr in res["prompts"]:
            print(
                f"    P{pr['prompt_idx']} pred={pr['predicted_per_second']} tok/s "
                f"prompt={pr['prompt_per_second']} tok/s | {pr['text_preview'][:100]!r}",
                flush=True,
            )
        results.append(res)

    args.out.write_text(json.dumps({
        "model": "OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF (UD-IQ4_XS, 32.04 GB)",
        "engine": "magnitudedev/magnitude 0.1.0",
        "results": results,
    }, indent=2))
    print(f"\nSaved {len(results)} results to {args.out}")


if __name__ == "__main__":
    main()
