"""Baseline LookAtMyQuant-style 3-tier bit allocator for 8 GB VRAM / 16 GB RAM / NVMe."""

from __future__ import annotations


def build_plan(profile_dict: dict[str, float], model_dict: dict[str, float]) -> dict[str, object]:
    """Conservative baseline mimicking a 5.3 GB split without MTP or CPU cold compute."""
    del profile_dict, model_dict
    return {
        "hot_fraction": 0.36,
        "warm_fraction": 0.25,
        "hot_bpw": 3.0,
        "warm_bpw": 3.0,
        "cold_bpw": 3.0,
        "use_mtp": False,
        "use_cpu_cold_compute": False,
        "kv_8bit": True,
    }
