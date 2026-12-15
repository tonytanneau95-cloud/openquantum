# Laptop 8 GB VRAM / 16 GB RAM / 500 GB NVMe Optimization Targets

These two benchmarks connect `openquantum`'s **Multi-Agent + `Harness²`** discovery engine to the real architectural bottlenecks of running **`Qwen4-35B-A3B` (abliterated)** on an everyday laptop (**8 GB VRAM, 16 GB RAM, 500 GB NVMe SSD**):

| Target | Inspired By | Source Baseline | What `Harness²` Optimizes |
|---|---|---|---|
| `allocator` | [`lookatmyquant`](https://github.com/ShinMegamiBoson/lookatmyquant) (`accuracy_quant.py`, `row_allocation.py`) | [lamq_allocator_baseline.py](lamq_allocator_baseline.py) | 3-tier `VRAM / RAM / NVMe` fractions, per-tier bit budgets (`bpw`), MTP 3-bit, and hybrid CPU cold compute under strict `≤ 7.2 GB VRAM` and `≤ 9.2 GB RAM` limits |
| `prefetch` | [`magnitude`](https://github.com/magnitudedev/magnitude) (`experts/bank/cache.rs`, `experts/watcher/prefetch.rs`) | [magnitude_prefetch_baseline.py](magnitude_prefetch_baseline.py) | MoE cache eviction (`choose_evict`), inter-layer co-activation prefetching (`predict_prefetch`), and CPU cold expert offloading (`should_compute_on_cpu`) |

## Quick Commands

```bash
# Measure both laptop baselines (< 1 second)
openquantum bench-laptop

# Run Harness² + multi-agent optimization offline (--dry-run) or live with .env
openquantum optimize-llm --target allocator --dry-run
openquantum optimize-llm --target prefetch --dry-run
```
