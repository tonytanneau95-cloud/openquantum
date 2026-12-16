#!/usr/bin/env python3
"""Phase B benchmark: Magnitude plain vs DFlash2 speculative decoding under Laptop 8GB VRAM / 16GB RAM budget."""

from __future__ import annotations

import argparse
import json
import os
import re
import socket
import subprocess
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

MODEL_DIR = Path("/root/work/models/qwen4-heretic-v3-iq4xs")
DRAFTER_FILE = Path("/root/work/models/qwen4-dflash2/Qwen4-35B-A3B-DFlash2-BF16.gguf")
TARGET_MODEL_ID = "local:qwen4-35b-a3b-iq4_xs:177c4638b254"

PROMPTS = [
    "Compute 17 * 23 + 41 step by step, then state the final integer clearly.",
    "Write a concise Python function implementing an O(1) LFU+LRU hybrid cache with a strict byte budget.",
    "Explain in 4 bullet points how Mixture-of-Experts prefetching reduces NVMe SSD stalls on an 8 GB VRAM laptop.",
    "Explain conceptually how SQL injection alters query parsing and show how parameterized prepared statements prevent it in Python sqlite3.",
]

_LANDING_RE = re.compile(r"demand\s+(\d+):\s+read\s+[0-9.]+\s+ms.*?;\s+hinted\s+(\d+):")
_PREFETCH_RE = re.compile(r"evicted=(\d+)\s+unused=\d+\s+evicted_reread=(\d+)\s+evicted_reread_bytes=(\d+)")
_DMA_RE = re.compile(r"b_wait_ms=([0-9.]+)\s+b_issue_ms=([0-9.]+)")
_TIMELINE_RE = re.compile(r"ce_tail_file_ms=([0-9.]+)\s+ce_tail_ram_ms=([0-9.]+).*?reactor_file=(\d+)\s+reactor_ram=(\d+)")


def parse_log_telemetry(log_path: Path) -> dict[str, Any]:
    demand = hinted = evicted = evicted_reread = evicted_reread_bytes = 0
    reactor_file = reactor_ram = matched = 0
    b_waits: list[float] = []
    ce_files: list[float] = []
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        hit = False
        if m := _LANDING_RE.search(line):
            demand += int(m.group(1))
            hinted += int(m.group(2))
            hit = True
        if m := _PREFETCH_RE.search(line):
            evicted += int(m.group(1))
            evicted_reread += int(m.group(2))
            evicted_reread_bytes += int(m.group(3))
            hit = True
        if m := _DMA_RE.search(line):
            b_waits.append(float(m.group(1)))
            hit = True
        if m := _TIMELINE_RE.search(line):
            ce_files.append(float(m.group(1)))
            reactor_file += int(m.group(3))
            reactor_ram += int(m.group(4))
            hit = True
        if hit:
            matched += 1
    return {
        "demand_landings": demand,
        "hinted_landings": hinted,
        "evicted": evicted,
        "evicted_reread": evicted_reread,
        "evicted_reread_bytes": evicted_reread_bytes,
        "b_wait_ms_mean": round(sum(b_waits) / len(b_waits), 3) if b_waits else 0.0,
        "ce_tail_file_ms_mean": round(sum(ce_files) / len(ce_files), 3) if ce_files else 0.0,
        "reactor_file_total": reactor_file,
        "reactor_ram_total": reactor_ram,
        "log_lines_matched": matched,
    }


def free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def flush_gguf_page_cache(model_dir: Path) -> int:
    if not hasattr(os, "posix_fadvise"):
        return 0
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
    def __init__(self, interval_s: float = 0.2) -> None:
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


def http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 900.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_profile(
    name: str,
    *,
    mag_bin: Path,
    mag_inst: Path,
    mag_store: Path,
    mag_cache: Path,
    log_dir: Path,
    use_dflash2: bool,
    vram_max_bytes: int | None,
    host_max_bytes: int | None,
    cold_flush: bool,
    warm_second_pass: bool,
    max_tokens: int,
) -> dict[str, Any]:
    tmp_dir = Path("/tmp/mag_phase_b_cfg")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    drafters = []
    if use_dflash2:
        drafters.append({
            "modelId": TARGET_MODEL_ID,
            "drafter": {
                "_tag": "Reference",
                "reference": {"_tag": "Local", "path": str(DRAFTER_FILE)},
            },
        })
    else:
        drafters.append({
            "modelId": TARGET_MODEL_ID,
            "drafter": {"_tag": "None"},
        })

    local_cfg = tmp_dir / "local_models.json"
    local_cfg.write_text(json.dumps({
        "roots": [{"kind": "Folder", "path": str(MODEL_DIR), "enabled": True}],
        "added": [],
        "hidden": [],
        "drafters": drafters,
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
        "--context-tokens", "8192",
        "--bind", f"127.0.0.1:{port}",
    ]
    if not use_dflash2:
        cmd.append("--plain")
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
        if use_dflash2:
            flush_gguf_page_cache(DRAFTER_FILE.parent)

    log_path = log_dir / f"{name}.log"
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
        model_entry: dict[str, Any] = {}
        for _ in range(120):
            lm = http_json(f"{base_url}/api/v1/local-models", timeout=5.0)
            if lm.get("models"):
                model_entry = lm["models"][0]
                model_id = model_entry["modelId"]
                if not use_dflash2 or (model_entry.get("drafter") and not model_entry.get("drafterPending")):
                    break
            time.sleep(0.5)
        if not model_id:
            raise RuntimeError("No local model discovered by Magnitude")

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
        return {
            "name": name,
            "model_id": model_id,
            "use_dflash2": use_dflash2,
            "drafter_state": model_entry.get("drafter"),
            "cold_flush": cold_flush,
            "warm_second_pass": warm_second_pass,
            "vram_max_bytes": vram_max_bytes,
            "host_max_bytes": host_max_bytes,
            "load_s": round(load_s, 2),
            "peak_vram_mib": peak_mib,
            "peak_vram_gb": round(peak_gb, 3),
            "laptop8_vram_ok": bool(peak_gb <= 7.2),
            "desktop12_vram_ok": bool(peak_gb <= 11.2),
            "allocation": inst["lifecycle"].get("allocation"),
            "overall_decode_tok_s": round(tot_toks / max(1e-6, tot_s), 3),
            "steady_decode_tok_s": round(steady_toks / max(1e-6, steady_s), 3) if steady_toks else None,
            "total_completion_tokens": tot_toks,
            "prompts": p_res,
            "log_telemetry": None,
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
    p.add_argument("--binary", type=Path, default=Path("/root/work/magnitude-icn/bin/magnitude-inference"))
    p.add_argument("--installation", type=Path, default=Path("/root/work/magnitude-icn/installation.json"))
    p.add_argument("--store", type=Path, default=Path("/root/work/mag_store"))
    p.add_argument("--cache", type=Path, default=Path("/root/work/mag_cache"))
    p.add_argument("--log-dir", type=Path, default=Path("/root/work/mag_logs"))
    p.add_argument("--max-tokens", type=int, default=96)
    p.add_argument("--profiles", nargs="*", default=None, help="Optional subset of profile names to run.")
    p.add_argument("--out", type=Path, default=Path("/root/work/results_phase_b_magnitude.json"))
    args = p.parse_args()

    all_profiles = [
        dict(name="laptop8_plain_cold_ssd", use_dflash2=False, vram_max_bytes=6_600_000_000, host_max_bytes=10_000_000_000, cold_flush=True, warm_second_pass=False),
        dict(name="laptop8_plain_warm_ram", use_dflash2=False, vram_max_bytes=6_600_000_000, host_max_bytes=10_000_000_000, cold_flush=False, warm_second_pass=True),
        dict(name="laptop8_dflash2_cold_ssd", use_dflash2=True, vram_max_bytes=6_600_000_000, host_max_bytes=10_000_000_000, cold_flush=True, warm_second_pass=False),
        dict(name="laptop8_dflash2_warm_ram", use_dflash2=True, vram_max_bytes=6_600_000_000, host_max_bytes=10_000_000_000, cold_flush=False, warm_second_pass=True),
        dict(name="desktop12_plain_warm_ram", use_dflash2=False, vram_max_bytes=10_800_000_000, host_max_bytes=24_000_000_000, cold_flush=False, warm_second_pass=True),
        dict(name="desktop12_dflash2_warm_ram", use_dflash2=True, vram_max_bytes=10_800_000_000, host_max_bytes=24_000_000_000, cold_flush=False, warm_second_pass=True),
        dict(name="a40_dflash2_reference_48gb", use_dflash2=True, vram_max_bytes=None, host_max_bytes=None, cold_flush=False, warm_second_pass=True),
    ]
    if args.profiles:
        selected = set(args.profiles)
        all_profiles = [pr for pr in all_profiles if pr["name"] in selected]

    results = []
    dflash_vram_override: int | None = None
    for prof in all_profiles:
        vmax = prof["vram_max_bytes"]
        if prof["use_dflash2"] and vmax is not None and dflash_vram_override is not None:
            vmax = dflash_vram_override

        print(f"\n=== Running {prof['name']} (dflash2={prof['use_dflash2']}) ===", flush=True)
        res = run_profile(
            prof["name"],
            mag_bin=args.binary,
            mag_inst=args.installation,
            mag_store=args.store,
            mag_cache=args.cache,
            log_dir=args.log_dir,
            use_dflash2=prof["use_dflash2"],
            vram_max_bytes=vmax,
            host_max_bytes=prof["host_max_bytes"],
            cold_flush=prof["cold_flush"],
            warm_second_pass=prof["warm_second_pass"],
            max_tokens=args.max_tokens,
        )
        # Enforce strict <= 7.2 GB on laptop profiles (or <= 11.2 GB on desktop12) if DFlash2 exceeded budget
        over_laptop = prof["name"].startswith("laptop8_") and not res["laptop8_vram_ok"]
        over_desktop12 = prof["name"].startswith("desktop12_") and not res["desktop12_vram_ok"]
        if (over_laptop or over_desktop12) and vmax is not None:
            retry_vram = 10_200_000_000 if over_desktop12 else 6_100_000_000
            limit_gb = 11.2 if over_desktop12 else 7.2
            print(
                f"  VRAM {res['peak_vram_gb']:.3f} GB > {limit_gb:.1f} GB, "
                f"tightening vram_max_bytes to {retry_vram / 1e9:.2f} GB and retrying...",
                flush=True,
            )
            dflash_vram_override = retry_vram
            res = run_profile(
                prof["name"],
                mag_bin=args.binary,
                mag_inst=args.installation,
                mag_store=args.store,
                mag_cache=args.cache,
                log_dir=args.log_dir,
                use_dflash2=prof["use_dflash2"],
                vram_max_bytes=dflash_vram_override,
                host_max_bytes=prof["host_max_bytes"],
                cold_flush=prof["cold_flush"],
                warm_second_pass=prof["warm_second_pass"],
                max_tokens=args.max_tokens,
            )

        res["log_telemetry"] = parse_log_telemetry(args.log_dir / f"{prof['name']}.log")
        print(
            f"  overall={res['overall_decode_tok_s']:.2f} tok/s  "
            f"steady={res['steady_decode_tok_s']:.2f} tok/s  "
            f"peak_VRAM={res['peak_vram_gb']:.3f}GB ({res['peak_vram_mib']} MiB, ok={res['laptop8_vram_ok']})  "
            f"load={res['load_s']}s\n"
            f"  telemetry={res['log_telemetry']}",
            flush=True,
        )
        for pr in res["prompts"]:
            print(
                f"    P{pr['prompt_idx']} pred={pr['predicted_per_second']} tok/s | {pr['text_preview'][:90]!r}",
                flush=True,
            )
        results.append(res)

    gpu_name = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
        text=True,
    ).strip().splitlines()[0]

    args.out.write_text(json.dumps({
        "gpu": gpu_name,
        "model": "OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF (UD-IQ4_XS, 32.04 GB)",
        "drafter": "magnitudedev/Qwen4-35B-A3B-GGUF (Qwen4-35B-A3B-DFlash2-BF16.gguf, 0.79 GB)",
        "engine": "magnitudedev/magnitude 0.1.0",
        "results": results,
    }, indent=2))
    print(f"\nSaved {len(results)} results to {args.out}")


if __name__ == "__main__":
    main()
