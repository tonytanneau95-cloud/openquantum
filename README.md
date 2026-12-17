# openquantum

This repository currently contains **two distinct technical tracks** kept cleanly documented while preparing standalone upstream patches:

1. **Track A — Low-VRAM MoE LLM Inference Patches for [`magnitudedev/magnitude`](https://github.com/magnitudedev/magnitude)** (`patches/`, `cuda_kernels/`, `benchmarks/`, `scripts/`):
   - Rust 2-layer staging prefetch optimization for SSD → RAM → VRAM MoE streaming ([patches/magnitude_laptop8_optimizer.patch](patches/magnitude_laptop8_optimizer.patch)).
   - CUDA/Seismic randomized Walsh-Hadamard KV-cache rotation & low-bit KV compression — `K4/V4` ([patches/magnitude_hadamard_rotated_k4v4.patch](patches/magnitude_hadamard_rotated_k4v4.patch)) and two-stage randomized Hadamard `K2/V4 Group-64` ([patches/magnitude_hadamard_clifford_k2v4.patch](patches/magnitude_hadamard_clifford_k2v4.patch)) — tested on real NVIDIA GPUs (`Qwen4-35B-A3B-Uncensored-Heretic-v3` `UD-IQ4_XS` 32.04 GB on 8 GB VRAM).
   - GitHub Actions Win64 build workflow ([build-windows-magnitude.yml](.github/workflows/build-windows-magnitude.yml)) and Windows runner script ([scripts/windows_openquantum_magnitude.ps1](scripts/windows_openquantum_magnitude.ps1)).
2. **Track B — Standalone Lean 4 Kernel Specs & Official `google-research/harness2` Bridge** (`formal_kernels/`, `openquantum/`, `vendor/harness2` gitignored):
   - Four standalone pure-Lean 4 (`Init` only, zero Mathlib) specifications in [formal_kernels/](formal_kernels/) compiled by the **real Lean 4.35.0 compiler in CI** (`.github/workflows/ci.yml` → `lean-verify`, matching `google-deepmind/formal-quantum-computation`'s `lean-toolchain`), plus verified `2,883`-job `lake build` of `google-deepmind/formal-quantum-computation` (`Toffoli` + `Arcsin`) on Lean 4.35.0 ([samehost_rtx4060ti_8gb_lean435_and_wikitext2_ppl.log](benchmarks/samehost_rtx4060ti_8gb_lean435_and_wikitext2_ppl.log)).
   - Minimal OpenAI-compatible workspace adapter ([openquantum/real_harness2_adapter.py](openquantum/real_harness2_adapter.py), [scripts/run_real_harness2_local.py](scripts/run_real_harness2_local.py)) targeting Google's official [`google-research/harness2`](https://github.com/google-research/harness2) cloned into `vendor/harness2` (Python 3.12/3.13).
   - Legacy exploration tooling inspired by [`google-deepmind/formal-quantum-computation`](https://github.com/google-deepmind/formal-quantum-computation) (`openquantum/loop.py`, `challenges/`, `leaderboard/`).

> **Note on terminology:** All CUDA/CPU kernels execute on standard classical hardware (no quantum processor). Our two-stage signed Walsh-Hadamard rotation (`D2 · H_256 · D1 · H_256`, historically named `clifford` in some filenames) is a classical **two-stage randomized Hadamard transform** in the FJLT / QuaRot family.

---

## Prior Work & Citations

This work builds directly on existing open-source engines and published quantization research:

- **MoE Streaming Engine:** [`magnitudedev/magnitude`](https://github.com/magnitudedev/magnitude) (Rust + CUDA + Seismic KV-cache engine); early baseline also tested on `lookatmyquant`.
- **Hadamard Rotation & Low-Bit KV-Cache Quantization:**
  - **QuaRot** — Ashkboos et al. (2024), *QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs* (Walsh-Hadamard outlier smoothing before quantization).
  - **SpinQuant** — Liu et al. (2024), *SpinQuant: LLM Quantization with Learned Rotations*.
  - **KIVI** — Liu et al. (2024), *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache*.
  - **FJLT / Randomized Hadamard Transform** — Ailon & Chazelle (2006).
- **Formal Verification & Agent Harnessing:**
  - [`google-deepmind/formal-quantum-computation`](https://github.com/google-deepmind/formal-quantum-computation) (Lean 4 quantum circuit verification).
  - [`google-research/harness2`](https://github.com/google-research/harness2) (*Harness²: Recursive Agent Harnessing for an Open World*, Apache-2.0).

---

## Real-GPU Measurements (`Qwen4-35B-A3B` 32.04 GB on Real RTX 4060 Ti 8 GB)

### 1. Same-Machine Paired A/B Comparisons (Valid Direct Deltas)

#### A. Multi-Context Sweep & Multi-Engine Reference (`magnitude ee92098` vs `LookAtMyQuant 0.8.7` vs `llama.cpp`)

Measured on a **single Vast.ai RTX 4060 Ti 8 GB host** (`16 vCPU`, `23.94 GB RAM`, `CUDA 13.2`, `temperature = 0.0`, `vram_max = 6.6 GB` cap unless noted):

| Engine / Context (Same Host) | Prefill (`tok/s`) | Decode (`tok/s`) | Peak VRAM | Needle / Notes | Reference |
| --- | ---: | ---: | ---: | --- | --- |
| `LookAtMyQuant 0.8.7` (`3.5-bit`, `cold=256 MB`, `8k`) | `2.7–6.7` | `1.948` steady | `3,781 MiB` | Default cold cache | [samehost_lamq.json](benchmarks/samehost_rtx4060ti_8gb_lamq.json) |
| `LookAtMyQuant 0.8.7` (`3.5-bit`, `cold=4096 MB`, `8k`) | `8.3–10.9` | `3.149` steady | `3,783 MiB` | 4 GB RAM cold cache | [samehost_lamq.json](benchmarks/samehost_rtx4060ti_8gb_lamq.json) |
| `Stock magnitude K8/V4` (`ee92098`, `8k` cap 6.6 GB / native 8 GB) | — | **`16.027`** / `17.430` | `6,496` / `7,795 MiB` | Unpatched baseline | [samehost_sweep.json](benchmarks/samehost_rtx4060ti_8gb_sweep.json) |
| `Hadamard K4/V4` + staging (`8k` cap 6.6 GB / native 8 GB) | — | `14.994` / `17.746` | `6,498` / `7,804 MiB` | `-6.4%` cap / `+1.8%` native | [samehost_sweep.json](benchmarks/samehost_rtx4060ti_8gb_sweep.json) |
| `Stock magnitude K8/V4` (`32k` / `64k` / `128k`) | `1411.8` / `1540.4` / `1174.4` | **`7.317`** / **`5.572`** / **`5.062`** | `6,477–6,490 MiB` | `100%` Needle | [samehost_sweep.json](benchmarks/samehost_rtx4060ti_8gb_sweep.json) |
| `Hadamard K4/V4` + staging (`32k` / `64k` / `128k`) | `1554.1` / `1508.9` / `1195.8` | `5.388` / `5.398` / `4.834` | `6,485–6,491 MiB` | `100%` Needle; slower decode | [samehost_sweep.json](benchmarks/samehost_rtx4060ti_8gb_sweep.json) |
| `Stock magnitude K8/V4` (`256k`, `185,476` tok) | `566.3` | **`4.494`** | `6,467 MiB` | `100%` Needle | [samehost_sweep.json](benchmarks/samehost_rtx4060ti_8gb_sweep.json) |
| **`Hadamard K4/V4` + staging (`256k`, `185,476` tok)** | **`769.0` (`+35.8%`)** | `3.956` (`-12.0%`) | `6,491 MiB` | `100%` Needle; prefill win | [samehost_sweep.json](benchmarks/samehost_rtx4060ti_8gb_sweep.json) |

**Key takeaway:** On current `magnitude` (`ee92098`), decode throughput on 8 GB VRAM is dominated by MoE expert PCIe/RAM streaming rather than KV-cache bandwidth — so `Hadamard K4/V4` does **not** beat Stock on decode (`8k–256k`), though it speeds up `256k` prefill by **`+35.8%`** (`566.3 → 769.0 tok/s`).

#### B. Real `llama.cpp` WikiText-2 Perplexity Reference (Same Host, `Qwen4-35B-A3B UD-IQ4_XS`, 12 chunks × 2048 = 24,576 tok)

Measured with `llama-perplexity` (`-ngl 99 -ot ".ffn_.*_exps.=CPU" -fa on`, `2,835 MiB` VRAM; [log](benchmarks/samehost_rtx4060ti_8gb_lean435_and_wikitext2_ppl.log)):
- **`KV = f16`:** `PPL = 6.6963 ± 0.1657`
- **`KV = q8_0`:** `PPL = 6.6750 ± 0.1650`
- **`KV = q4_0`:** `PPL = 6.6737 ± 0.1650`

#### C. Earlier Same-Host Paired A/B Quality (`magnitude 0.1.0` vs `2-Stage Hadamard K2/V4 G64`)

Only measurements taken on the **exact same Vast.ai RTX 4060 Ti 8 GB host** (`temperature = 0.0`, `vram_max = 6.6 GB`, `host_max = 10 GB`) are compared directly below:

| Benchmark (Same Host) | Stock `magnitude 0.1.0` (`K8/V4`) | Patched `2-Stage Hadamard K2/V4 G64` | Delta (Same Host) | Reference JSON |
| --- | ---: | ---: | ---: | --- |
| `8k` custom `code_eval` (6 tasks, decode) | `24.29 tok/s` (`4/6` 1-shot, `5/6` retry) | `23.60 tok/s` (`3/6` 1-shot, `5/6` retry) | `-2.8%` decode / `-1` 1-shot | [ab_agentic_quality.json](benchmarks/vastai_rtx4060ti_8gb_ab_agentic_quality.json) |
| `24k` custom agentic (4 tasks, `22.3k–23.4k` tok) | `10.22 tok/s` (`3/4`) | `10.07 tok/s` (`3/4`) | `-1.5%` decode / `0` quality delta | [ab_agentic_quality.json](benchmarks/vastai_rtx4060ti_8gb_ab_agentic_quality.json) |
| **`128k` custom agentic (4 tasks, `95.5k–100.4k` tok)** | `6.085 tok/s` (`3/4`, `1159.3` prefill) | **`6.618 tok/s`** (`3/4`, `1191.6` prefill) | **`+8.8%` decode**, `+2.8%` prefill, `0` delta | [ab_agentic_128k.json](benchmarks/vastai_rtx4060ti_8gb_ab_agentic_128k.json) |

### 2. Single-Host Operational Capabilities (Not Cross-Host Speedup Claims)

*(Older single-run JSONs across different Vast.ai hosts — e.g. Core i7-7700K 8 vCPU PCIe 3.0 vs 16 vCPU hosts — are archived in `benchmarks/` for traceability, NOT claimed as pure software speedups because host CPU/PCIe/RAM bandwidth differed.)*

- **256k Context on 8 GB VRAM (`vram_max = 6.6 GB`, `host_max = 10 GB`):** With `patches/magnitude_hadamard_clifford_k2v4.patch`, `Qwen4-35B-A3B (UD-IQ4_XS)` completed a single-needle retrieval (`OQ-7391-ALPHA`) at **`185,147` real tokens inside a `262,144` context window** at **`4.049 tok/s` decode / `885.7 tok/s` prefill** using **`6.800 GB` (`6,485 MiB`) peak VRAM** ([vastai_rtx4060ti_8gb_openquantum_clifford_k2v4_needle.json](benchmarks/vastai_rtx4060ti_8gb_openquantum_clifford_k2v4_needle.json)).
- **2-Layer Rust Staging Patch (Same-Host A40 A/B, `8k` ctx, 8 GB cap):** `magnitude HEAD` (`21.118 tok/s` steady) → `+2-layer staging patch` (**`25.602 tok/s` steady, `+21.2%`**) ([runpod_a40_magnitude_rust_opt_laptop8.json](benchmarks/runpod_a40_magnitude_rust_opt_laptop8.json)).
- **12 GB VRAM / 32 GB RAM Cap (`UD-Q8_K_XL` 62.29 GB, A6000):** `16.09 tok/s` at `8k` and `14.25 tok/s` at `252k` context (`11.13 GB` peak VRAM) ([runpod_a6000_qwen4_q8_252k_12gb.json](benchmarks/runpod_a6000_qwen4_q8_252k_12gb.json)).

### 3. KV-Cache Memory Reality Check (Per-Head vs Full-Model)

At `262,144` tokens (`256k`) with `256`-dim KV heads and `Group-64`:
- `K2/V4` uses **`224 B/tok/head`** (`80 B` Keys + `144 B` Values) vs stock `K8/V4` **`480 B/tok/head`** (`-53.3%` KV bytes, `4.57×` vs FP16 `1024 B/tok/head`).
- **L2 cache clarification:** `262,144 × 80 B = 20.97 MB (20.00 MiB) < 32 MB` applies strictly to **a single KV head of a single layer**. Even 2 KV heads of 1 layer (`41.94 MB` / `40.00 MiB`) and the full model's 2-bit keys (`~665 MiB` / `~697 MB` across all attention layers/heads) **exceed** a 32 MB GPU L2 cache.

---

## Honest Scope & Known Limitations (Pending Work)

1. **2-Bit KV-Cache Quality Is Not Yet Proven at Benchmark Scale:**
   - Current A/B quality data covers only 6 custom coding tasks, 4 custom agentic tasks (`24k` & `100k`), and single-needle retrieval up to `185k`.
   - **Still pending on a single controlled host:**
     - **WikiText-2 Perplexity** (comparing FP16 / `q8_0` / `q4_0` via `llama.cpp` and our rotated `K4/V4` & `K2/V4` kernels — `magnitude`'s OpenAI server does not currently expose prompt `logprobs`).
     - **Full GSM8K (`1,319` test problems)** and **Full HumanEval (`164` problems)** via [scripts/run_standard_benchmarks_ab.py](scripts/run_standard_benchmarks_ab.py) (`--gsm8k-limit 0`).
     - **Official `NVIDIA/RULER`** (note: the built-in long-context tasks in `run_standard_benchmarks_ab.py` are explicitly labeled **RULER-like** synthetic tasks).
     - Direct comparisons against published baselines (**KIVI**, **QuaRot**, **`llama.cpp` `q8_0` / `q4_0` KV**).
2. **Scope of Lean 4 Proofs ([formal_kernels/](formal_kernels/)):**
   - All 4 files (`Dequant3BitSpec.lean`, `HadamardQuantSpec.lean`, `KVCacheHadamardSpec.lean`, `KV252kBudgetSpec.lean`) compile standalone with the **real Lean 4.35.0 compiler** (`0 sorry`, `0` warnings, verified on every push by the `lean-verify` CI job, and also compatible with Lean 4.20.0).
   - They prove **exact integer linear-algebraic identities** (Walsh-Hadamard involution, Parseval conservation, inner-product invariance, bit-packing equivalence, integer overflow bounds, and byte-budget inequalities). They do **not** bound real floating-point 2-bit quantization error or LLM softmax/perplexity loss.
3. **Official `google-research/harness2` vs Legacy `openquantum/harness2.py`:**
   - `openquantum/harness2.py` is an earlier standalone reimplementation for Lean/simulator configs.
   - Google's official [`google-research/harness2`](https://github.com/google-research/harness2) (Apache-2.0, Linux/macOS, Python 3.12/3.13) targets **agentic workspace tasks** (`JobBench`, `LAB`, `WorkBuddy`) — not GSM8K/HumanEval. To test it locally, clone it into `vendor/harness2` (gitignored), install with `uv` + Python 3.12, and run:

```bash
# 1. Run Google's official local demo directly
vendor/harness2/.venv/bin/harness2-demo --output /tmp/oq_h2_demo --k 1 --mode parallel

# 2. Run our minimal workspace adapter dry-run (through Google's real run_domain)
vendor/harness2/.venv/bin/python scripts/run_real_harness2_local.py --dry-run --out /tmp/oq_h2_ws

# 3. Point Google's real run_domain at a live local OpenAI-compatible server (e.g. magnitude)
vendor/harness2/.venv/bin/python scripts/run_real_harness2_local.py \
  --base-url http://127.0.0.1:8080 --model <model_id> --k 1 --mode parallel
```

---

## Local Verification & Commands

```bash
# Run Python unit test suite (pure stdlib)
python3 -m unittest discover -s tests -v

# Compile all 4 standalone Lean 4.20.0 kernel specs directly (requires elan / lean 4.20.0)
for f in formal_kernels/*.lean; do lean "$f"; done

# Inspect per-head vs full-model 256k KV budget & two-stage Hadamard simulator
python3 -m openquantum verify-clifford --context 262144

# Dry-run standardized GSM8K / HumanEval / RULER-like A/B harness (0 GPU)
python3 scripts/run_standard_benchmarks_ab.py --dry-run --out /tmp/std_bench_dryrun.json
```

---

## License

Apache License 2.0 — see [LICENSE](LICENSE).
