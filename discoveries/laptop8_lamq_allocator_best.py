"""Tuned 3-tier allocator for 8 GB VRAM / 16 GB RAM / NVMe.

Changes vs. baseline:
  - Raise hot_fraction using measured VRAM headroom (reserve no longer
    double-counts MTP draft head + KV growth already reflected in vram_used).
  - Raise warm_fraction cap to 0.50 — RAM is 4.48/16 used, ~9.5 GB budget
    was being left idle by the old 0.40 cap.
  - Enable MTP speculative decoding (biggest expected tok/s lever).
  - Enable CPU cold compute (avoids PCIe copy for NVMe-resident weights).
  - Keep cold_fraction >= 0.10 so CPU cold compute is not a no-op.
  - Trust model_dict["total_gb"] when present; fallback only if missing.
"""

from __future__ import annotations


def build_plan(profile_dict: dict[str, float], model_dict: dict[str, float]) -> dict[str, object]:
    # --- Headroom signals (fall back to baseline-observed values) ---
    vram_total = profile_dict.get("vram_total_gb", 8.0)
    vram_used = profile_dict.get("vram_used_gb", 6.40)   # measured
    ram_total = profile_dict.get("ram_total_gb", 16.0)
    ram_used = profile_dict.get("ram_used_gb", 4.48)     # measured

    # Trust the real model size; the 20 GB fallback silently rescales every
    # fraction and is the usual cause of "why didn't my bump do anything".
    model_gb = max(float(model_dict.get("total_gb", 20.0)), 1.0)

    vram_free = max(0.0, vram_total - vram_used)
    ram_free = max(0.0, ram_total - ram_used)

    # --- Reservations ---
    # VRAM: KV growth + activations + safety.  MTP draft head and current KV
    # are already inside vram_used, so we only reserve for *growth* beyond
    # the measured point.  0.6 GB is enough for a few hundred tokens of KV
    # at 8-bit plus activation scratch.
    vram_reserve = 0.6
    vram_budget = max(0.0, vram_free - vram_reserve)

    # RAM: OS + scratch + KV spill growth.  Measured ram_used already
    # includes current spill, so reserve only for growth.
    ram_reserve = 1.5
    ram_budget = max(0.0, ram_free - ram_reserve)

    # --- Convert budget (GB) to fraction of model ---
    hot_bump = min(0.12, vram_budget / model_gb)
    warm_bump = min(0.20, ram_budget / model_gb)

    hot_fraction = min(0.45, 0.36 + hot_bump)
    warm_fraction = min(0.50, 0.25 + warm_bump)   # was 0.40

    # Keep cold tier meaningful so CPU cold compute actually helps.
    cold_fraction = max(0.10, 1.0 - hot_fraction - warm_fraction)

    # If the floor pushed us over 1.0, trim warm first (cheaper than hot).
    if hot_fraction + warm_fraction + cold_fraction > 1.0:
        warm_fraction = max(0.0, 1.0 - hot_fraction - cold_fraction)

    return {
        "hot_fraction": round(hot_fraction, 3),
        "warm_fraction": round(warm_fraction, 3),
        "cold_fraction": round(cold_fraction, 3),
        "hot_bpw": 3.0,
        "warm_bpw": 3.0,
        "cold_bpw": 3.0,
        "use_mtp": True,
        "use_cpu_cold_compute": True,
        "kv_8bit": True,
        # Pin the MTP draft head hot so it never lands in the CPU cold tier.
        # If the runtime ignores this key it's a no-op; if it honors it we
        # avoid the MTP-in-cold regression the critic flagged.
        "mtp_pin_hot": True,
    }
