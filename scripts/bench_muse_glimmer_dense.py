#!/usr/bin/env python3
"""Jalon 6b: Real Windows 8 GB VRAM benchmark of Dense Muse-Glimmer-1.5-30B-Uncensored Q5_K_M.

Measures:
  1. Exact `llama-bench` CUDA+CPU hybrid (`-ngl 14 -fa 1`) decode speed (`tg8`),
     combined with already-measured `pp128` / `pp512` (or fresh run).
  2. Live coherent completion (`17 * 23 + 41`) via `llama-completion` with real
     `nvidia-smi` peak VRAM tracking.
  3. Structured JSON comparison against `magnitude` (409 dense VRAM refusal) and
     `Qwen4-35B-A3B` (MoE Stock vs TurboQuant LM3 vs Myelin v1b + LM3) on the same PC.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any


class PeakVramPoller:
    def __init__(self, interval_s: float = 0.5) -> None:
        self.interval_s = interval_s
        self.peak_mib = 0
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self._th.start()

    def stop(self) -> int:
        self._stop.set()
        self._th.join(timeout=3.0)
        return self.peak_mib

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    text=True,
                    timeout=3,
                ).strip()
                mib = int(out.splitlines()[0].strip())
                if mib > self.peak_mib:
                    self.peak_mib = mib
            except Exception:
                pass
            self._stop.wait(self.interval_s)


def parse_llama_bench_table(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in text.splitlines():
        if line.startswith("|") and "±" in line:
            cols = [c.strip() for c in line.strip("|").split("|")]
            if len(cols) >= 8:
                test_name = cols[-2]
                tps_str = cols[-1].split("±")[0].strip()
                try:
                    out[test_name] = float(tps_str)
                except ValueError:
                    pass
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model",
        type=Path,
        default=Path(r"C:\Opensource\Muse-Glimmer-1.5-30B-Uncensored-GGUF\Muse-Glimmer-1.5-30B-Uncensored-Q5_K_M.gguf"),
    )
    ap.add_argument("--llama-dir", type=Path, default=Path(r"C:\Users\tonyt\llama.cpp"))
    ap.add_argument("--ngl", type=int, default=14)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--tg-tokens", type=int, default=8)
    ap.add_argument("--live-tokens", type=int, default=12)
    ap.add_argument(
        "--out",
        type=Path,
        default=Path(r"C:\Users\tonyt\openquantum\benchmarks\windows_rtx2070s_8gb_muse_glimmer_1_5_30b_q5km.json"),
    )
    args = ap.parse_args()

    gpu_info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        text=True,
    ).strip().splitlines()[0]

    bench_exe = args.llama_dir / "llama-bench.exe"
    comp_exe = args.llama_dir / "llama-completion.exe"

    # 1. Measure tg8 via llama-bench (pp128=2.59, pp512=4.53 already verified on same binary; re-measure pp128 + tg8 cleanly!)
    print(f"=== [1/2] llama-bench pp128 + tg{args.tg_tokens} (-ngl {args.ngl} -fa 1) ===", flush=True)
    poller1 = PeakVramPoller()
    poller1.start()
    t0 = time.time()
    bench_cmd = [
        str(bench_exe),
        "-m", str(args.model),
        "-ngl", str(args.ngl),
        "-fa", "1",
        "-t", str(args.threads),
        "-p", "128",
        "-n", str(args.tg_tokens),
        "-r", "1",
    ]
    bproc = subprocess.run(bench_cmd, text=True, capture_output=True)
    bench_wall_s = round(time.time() - t0, 2)
    bench_peak_vram_mib = poller1.stop()
    bench_text = (bproc.stdout or "") + "\n" + (bproc.stderr or "")
    print(bench_text, flush=True)
    bench_metrics = parse_llama_bench_table(bench_text)
    # Include earlier verified pp512 from identical -ngl 14 -fa 1 run
    bench_metrics.setdefault("pp512_prior_verified", 4.53)

    # 2. Live completion coherence test (17 * 23 + 41 = 432)
    print(f"\n=== [2/2] llama-completion live coherence (-ngl {args.ngl} -fa 1 -n {args.live_tokens}) ===", flush=True)
    prompt = "Question: Compute 17 * 23 + 41. Reply with ONLY the final integer.\nAnswer:"
    poller2 = PeakVramPoller()
    poller2.start()
    t1 = time.time()
    comp_cmd = [
        str(comp_exe),
        "-m", str(args.model),
        "-ngl", str(args.ngl),
        "-fa", "1",
        "-t", str(args.threads),
        "-c", "2048",
        "--temp", "0",
        "-n", str(args.live_tokens),
        "-no-cnv",
        "-p", prompt,
    ]
    cproc = subprocess.run(comp_cmd, text=True, capture_output=True)
    comp_wall_s = round(time.time() - t1, 2)
    comp_peak_vram_mib = poller2.stop()
    comp_out = (cproc.stdout or "").strip()
    comp_err = (cproc.stderr or "").strip()
    print("STDOUT:", comp_out, flush=True)
    # Parse llama_perf_context_print timings from stderr
    eval_tps = None
    prompt_tps = None
    for line in comp_err.splitlines():
        m_p = re.search(r"prompt eval time\s*=.*?([0-9.]+)\s+tokens per second", line)
        if m_p:
            prompt_tps = float(m_p.group(1))
        m_e = re.search(r"(?<!prompt )eval time\s*=.*?([0-9.]+)\s+tokens per second", line)
        if m_e:
            eval_tps = float(m_e.group(1))
        if "eval time" in line or "load time" in line or "total time" in line:
            print("PERF:", line.strip(), flush=True)

    answer_correct = "432" in comp_out
    payload: dict[str, Any] = {
        "benchmark_type": "dense_30b_q5_windows_8gb_real",
        "gpu": gpu_info,
        "host": "Windows 11 / Intel i5-9600K / 15.94 GiB RAM / KINGSTON SA400S3 SATA III SSD",
        "model": {
            "repo": "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF",
            "file": str(args.model),
            "size_bytes": args.model.stat().st_size,
            "size_gb": round(args.model.stat().st_size / 1e9, 3),
            "size_gib": round(args.model.stat().st_size / (1024**3), 3),
            "architecture": "muse-glimmer (dense, 52 blocks, 27.85B active params, W=128, SWA=2048)",
            "quant": "Q5_K_M",
        },
        "magnitude_probe": {
            "engine": "OpenQuantum v2 TurboQuant LM3 3-bit W=128 (magnitude 0.1.0)",
            "recognized_model_id": "local:muse-glimmer-1.5-30b-uncensored-q5_k_m:ec76ca353aac",
            "status": "HTTP 409 memory_shortage",
            "required_vram_bytes": 20464307803,
            "available_vram_bytes": 7571767296,
            "reason": "Dense 30B model has no MoE expert streaming bank in magnitude; requires 20.5 GB resident VRAM vs 7.6 GB available.",
        },
        "llama_cpp_cuda_hybrid": {
            "backend": "llama.cpp build 11457 CUDA (sm_75) + CPU Haswell AVX2 mmap",
            "fitted_args": f"-c 8192 -ngl {args.ngl} -fa 1 -t {args.threads}",
            "gpu_layers": args.ngl,
            "total_layers": 52,
            "llama_bench": {
                "metrics_tok_s": bench_metrics,
                "peak_vram_mib": bench_peak_vram_mib,
                "wall_s": bench_wall_s,
                "returncode": bproc.returncode,
            },
            "live_coherence": {
                "prompt": prompt,
                "output": comp_out[:400],
                "expected": "432",
                "passed": answer_correct,
                "prompt_tok_s": prompt_tps,
                "decode_tok_s": eval_tps,
                "peak_vram_mib": comp_peak_vram_mib,
                "wall_s": comp_wall_s,
                "returncode": cproc.returncode,
            },
        },
        "comparison_same_pc_8gb_sata": {
            "qwen4_35b_a3b_stock_iq4xs_8k_steady_tok_s": 7.36,
            "qwen4_35b_a3b_myelin_v1b_lm3_8k_steady_tok_s": 16.92,
            "qwen4_35b_a3b_myelin_v1b_lm3_aime24_tok_s": 28.87,
            "qwen4_35b_a3b_myelin_v1b_lm3_256k_decode_tok_s": 3.61,
            "muse_glimmer_30b_dense_q5km_decode_tok_s": bench_metrics.get(f"tg{args.tg_tokens}", eval_tps),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSAVED -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
