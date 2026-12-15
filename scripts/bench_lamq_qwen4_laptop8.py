#!/usr/bin/env python3
"""Strict Laptop-8GB/16GB/NVMe real-GPU benchmark for Qwen4-35B-A3B LookAtMyQuant."""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
import time
from pathlib import Path
from typing import Any

import torch

from runtime_cuda.qwen4.model import (
    Qwen4CUDAModel,
    load_qwen4_cuda,
    load_qwen4_drafter_cuda,
    stream_qwen4_cuda,
)

MODEL_DIR = Path("/root/work/models/qwen4-lamq-3.5-10.6gb")
MTP_DIR = Path("/root/work/models/qwen4-mtp")

PROMPTS = [
    "Compute 17 * 23 + 41 step by step, then state the final integer clearly.",
    "Write a concise Python function implementing an O(1) LFU+LRU hybrid cache with a strict byte budget.",
    "Explain in 4 bullet points how Mixture-of-Experts prefetching reduces NVMe SSD stalls on an 8 GB VRAM laptop.",
]


def flush_os_page_cache(model_dir: Path) -> int:
    """Drop OS page cache for all cold binary files so host RAM does not mask SSD latency."""
    flushed = 0
    for pattern in ("layer_*_cold.bin", "ple_ngram*.bin"):
        for p in sorted(model_dir.glob(pattern)):
            fd = os.open(str(p), os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                flushed += 1
            finally:
                os.close(fd)
    return flushed


def build_prompt_ids(tok: Any, text: str) -> list[int]:
    msgs = [{"role": "user", "content": text}]
    if hasattr(tok, "apply_chat_template"):
        rendered = tok.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return list(tok.encode(rendered, add_special_tokens=False))
    return list(tok.encode(text))


def run_config(cfg: dict[str, Any], *, max_tokens: int = 64, cold_flush: bool = True) -> dict[str, Any]:
    name = cfg["name"]
    use_mtp = bool(cfg.get("use_mtp", False))
    if cold_flush:
        flush_os_page_cache(MODEL_DIR)

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    t_load0 = time.perf_counter()
    sig = inspect.signature(load_qwen4_cuda)
    supported_kwargs = set(sig.parameters.keys())
    load_kwargs: dict[str, Any] = {
        k: v for k, v in cfg["load_kwargs"].items() if k in supported_kwargs
    }
    if "cold_cache_mb" in cfg["load_kwargs"] and "cold_cache_mb" not in supported_kwargs:
        from transformers import AutoTokenizer

        q_sig = inspect.signature(Qwen4CUDAModel.__init__)
        q_kwargs = {k: v for k, v in cfg["load_kwargs"].items() if k in q_sig.parameters}
        model = Qwen4CUDAModel(MODEL_DIR, **q_kwargs)
        tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    else:
        model, tok = load_qwen4_cuda(MODEL_DIR, **load_kwargs)

    drafter = None
    if use_mtp:
        drafter = load_qwen4_drafter_cuda(MTP_DIR, model)

    torch.cuda.synchronize()
    load_s = time.perf_counter() - t_load0
    vram_after_load_gb = torch.cuda.memory_allocated() / 1e9

    cs = getattr(model, "cold_store", None)
    gc_cache = getattr(model, "gpu_cold_cache", None)

    def _cs_stats() -> dict[str, int]:
        if cs is None:
            return {}
        return {
            "ram_hits": int(getattr(cs, "hits", 0)),
            "ram_misses": int(getattr(cs, "misses", 0)),
            "bytes_read": int(getattr(cs, "bytes_read", 0)),
            "prefetch_submitted": int(getattr(cs, "prefetch_submitted", 0)),
            "prefetch_hits": int(getattr(cs, "prefetch_hits", 0)),
        }

    def _gpu_stats() -> dict[str, int]:
        if gc_cache is None:
            return {}
        return {
            "gpu_hits": int(getattr(gc_cache, "hits", 0)),
            "gpu_misses": int(getattr(gc_cache, "misses", 0)),
            "gpu_bytes": int(getattr(gc_cache, "cur_bytes", 0)),
        }

    cs_start = _cs_stats()
    gpu_start = _gpu_stats()
    torch.cuda.reset_peak_memory_stats()

    prompt_results: list[dict[str, Any]] = []
    all_token_ids: list[list[int]] = []
    total_gen_tokens = 0
    total_decode_s = 0.0
    total_prefill_tokens = 0
    total_prefill_s = 0.0
    steady_gen_tokens = 0
    steady_decode_s = 0.0
    accepted_means: list[float] = []

    for idx, prompt in enumerate(PROMPTS):
        if cold_flush and idx == 0:
            flush_os_page_cache(MODEL_DIR)
        pids = build_prompt_ids(tok, prompt)
        stats_out: dict[str, Any] = {}
        gen_ids: list[int] = []
        t_gen0 = time.perf_counter()
        first_tok_t: float | None = None
        for chunk_ids in stream_qwen4_cuda(
            model,
            pids,
            max_tokens=max_tokens,
            temp=0.0,
            drafter=drafter,
            use_cuda_graph=True,
            stats_out=stats_out,
        ):
            if first_tok_t is None:
                torch.cuda.synchronize()
                first_tok_t = time.perf_counter()
            gen_ids.extend(chunk_ids)
        torch.cuda.synchronize()
        t_gen1 = time.perf_counter()

        prefill_s = float(stats_out.get("prompt_s", (first_tok_t - t_gen0) if first_tok_t else 0.0))
        decode_s = max(1e-6, (t_gen1 - t_gen0) - prefill_s)
        n_gen = len(gen_ids)
        total_gen_tokens += n_gen
        total_decode_s += decode_s
        total_prefill_tokens += len(pids)
        total_prefill_s += max(1e-6, prefill_s)
        if idx >= 1:
            steady_gen_tokens += n_gen
            steady_decode_s += decode_s
        if "mean_accepted_tokens" in stats_out:
            accepted_means.append(float(stats_out["mean_accepted_tokens"]))
        elif "accepted_tokens" in stats_out and "verify_steps" in stats_out and stats_out["verify_steps"]:
            accepted_means.append(float(stats_out["accepted_tokens"]) / float(stats_out["verify_steps"]))

        all_token_ids.append(gen_ids)
        prompt_results.append({
            "prompt_idx": idx,
            "prompt_tokens": len(pids),
            "gen_tokens": n_gen,
            "prefill_s": round(prefill_s, 4),
            "decode_s": round(decode_s, 4),
            "tok_s": round(n_gen / decode_s, 3),
            "total_tok_s": round(n_gen / max(1e-6, t_gen1 - t_gen0), 3),
            "stats_keys": {k: v for k, v in stats_out.items() if isinstance(v, (int, float, str, bool))},
            "text_preview": tok.decode(gen_ids[:32], skip_special_tokens=True),
        })

    cs_end = _cs_stats()
    gpu_end = _gpu_stats()
    peak_alloc_gb = torch.cuda.max_memory_allocated() / 1e9
    peak_res_gb = torch.cuda.max_memory_reserved() / 1e9

    cs_delta = {k: cs_end.get(k, 0) - cs_start.get(k, 0) for k in cs_end}
    gpu_delta = {k: gpu_end.get(k, 0) - gpu_start.get(k, 0) for k in gpu_end}
    if "gpu_bytes" in gpu_end:
        gpu_delta["gpu_bytes"] = gpu_end["gpu_bytes"]

    drafter = None
    if hasattr(model, "cold_store") and model.cold_store is not None:
        model.cold_store.close()
    if hasattr(model, "ple_reader") and model.ple_reader is not None:
        model.ple_reader.close()
    if hasattr(model, "embed") and model.embed is not None:
        model.embed.close()
    del model
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "name": name,
        "use_mtp": use_mtp,
        "cold_flush": cold_flush,
        "load_kwargs": cfg["load_kwargs"],
        "load_s": round(load_s, 3),
        "vram_after_load_gb": round(vram_after_load_gb, 3),
        "peak_vram_allocated_gb": round(peak_alloc_gb, 3),
        "peak_vram_reserved_gb": round(peak_res_gb, 3),
        "laptop8_vram_ok": bool(peak_alloc_gb <= 7.2),
        "overall_decode_tok_s": round(total_gen_tokens / max(1e-6, total_decode_s), 3),
        "steady_decode_tok_s": round(steady_gen_tokens / max(1e-6, steady_decode_s), 3) if steady_gen_tokens else None,
        "e2e_tok_s": round(total_gen_tokens / max(1e-6, total_decode_s + total_prefill_s), 3),
        "prefill_tok_s": round(total_prefill_tokens / max(1e-6, total_prefill_s), 3),
        "mean_accepted_tokens": round(sum(accepted_means) / len(accepted_means), 3) if accepted_means else None,
        "total_gen_tokens": total_gen_tokens,
        "cold_store_delta": cs_delta,
        "gpu_cache_delta": gpu_delta,
        "token_ids": all_token_ids,
        "prompts": prompt_results,
    }


def first_token_diff(a: list[list[int]], b: list[list[int]]) -> str | None:
    for pi, (la, lb) in enumerate(zip(a, b)):
        for ti, (ta, tb) in enumerate(zip(la, lb)):
            if ta != tb:
                return f"prompt {pi} tok {ti}: {ta} vs {tb}"
        if len(la) != len(lb):
            return f"prompt {pi} len {len(la)} vs {len(lb)}"
    return None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--suite", choices=["baseline", "ablation"], default="ablation")
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--out", type=Path, default=Path("/root/work/results_ablation.json"))
    args = p.parse_args()

    if args.suite == "baseline":
        runs = [
            (True, {"name": "baseline_stock_256mb", "load_kwargs": {"cold_cache_mb": 256}}),
            (False, {"name": "baseline_stock_256mb", "load_kwargs": {"cold_cache_mb": 256}}),
        ]
    else:
        cold_cfgs = [
            {"name": "baseline_stock_256mb", "load_kwargs": {"cold_cache_mb": 256, "cold_eviction": "lru", "gpu_cold_cache_mb": 0, "cold_prefetch_workers": 0, "cold_pin_memory": False}},
            {"name": "opt_ram_4gb_lfu", "load_kwargs": {"cold_cache_mb": 4096, "cold_eviction": "lfu_lru", "gpu_cold_cache_mb": 0, "cold_prefetch_workers": 0, "cold_pin_memory": False}},
            {"name": "opt_gpu3gb_ram4gb_lfu", "load_kwargs": {"cold_cache_mb": 4096, "cold_eviction": "lfu_lru", "gpu_cold_cache_mb": 3072, "cold_prefetch_workers": 0, "cold_pin_memory": False}},
            {"name": "opt_gpu3gb_ram4gb_lfu_prefetch4", "load_kwargs": {"cold_cache_mb": 4096, "cold_eviction": "lfu_lru", "gpu_cold_cache_mb": 3072, "cold_prefetch_workers": 4, "cold_pin_memory": False}},
            {"name": "opt_laptop8_mtp_gpu2p6gb_ram4gb", "use_mtp": True, "load_kwargs": {"cold_cache_mb": 4096, "ple_ram_mb": 1024, "cold_eviction": "lfu_lru", "gpu_cold_cache_mb": 2600, "cold_prefetch_workers": 4, "cold_pin_memory": False}},
            {"name": "opt_laptop8_mtp_fast_router", "use_mtp": True, "load_kwargs": {"router_mode": "fast", "cold_cache_mb": 4096, "ple_ram_mb": 1024, "cold_eviction": "lfu_lru", "gpu_cold_cache_mb": 2600, "cold_prefetch_workers": 4, "cold_pin_memory": False}},
        ]
        warm_cfgs = [
            cold_cfgs[0],
            cold_cfgs[3],
            cold_cfgs[4],
            cold_cfgs[5],
        ]
        runs = [(True, c) for c in cold_cfgs] + [(False, c) for c in warm_cfgs]

    results = []
    baseline_tokens = None
    for cold_flush, cfg in runs:
        mode_tag = "cold_ssd" if cold_flush else "warm_os_cache"
        print(f"\n=== Running {cfg['name']} [{mode_tag}] ===", flush=True)
        res = run_config(cfg, max_tokens=args.max_tokens, cold_flush=cold_flush)
        res["os_cache_mode"] = mode_tag
        if cfg["name"].startswith("baseline_stock") and baseline_tokens is None:
            baseline_tokens = res["token_ids"]
        exact = (res["token_ids"] == baseline_tokens) if baseline_tokens is not None else True
        diff = None if exact or baseline_tokens is None else first_token_diff(baseline_tokens, res["token_ids"])
        res["bit_exact_vs_baseline"] = exact
        res["first_token_diff"] = diff
        if not res["use_mtp"] and cfg["load_kwargs"].get("router_mode") in (None, "stock"):
            assert exact, f"{cfg['name']} diverged from baseline_stock greedy token IDs: {diff}"
        print(
            f"  overall={res['overall_decode_tok_s']:.2f} tok/s  steady={res['steady_decode_tok_s']:.2f} tok/s  "
            f"e2e={res['e2e_tok_s']:.2f} tok/s  prefill={res['prefill_tok_s']:.2f} tok/s  "
            f"VRAM_alloc={res['peak_vram_allocated_gb']:.3f}GB (ok={res['laptop8_vram_ok']})  "
            f"exact={exact}  diff={diff}\n"
            f"  cold={res['cold_store_delta']}  gpu={res['gpu_cache_delta']}",
            flush=True,
        )
        results.append(res)

    args.out.write_text(json.dumps({"gpu": torch.cuda.get_device_name(0), "results": results}, indent=2))
    print(f"\nSaved {len(results)} results to {args.out}")


if __name__ == "__main__":
    main()
