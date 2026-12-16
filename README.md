# openquantum

An open-source evolutionary **AI discovery & formal-verification harness** built on top of Google DeepMind's [`formal-quantum-computation`](https://github.com/google-deepmind/formal-quantum-computation) (Lean 4.35.0).

`openquantum` closes the loop between multi-agent LLMs and the Lean 4 compiler (`lake build` + `lake comparator`) so models can **synthesize, repair, and cost-optimize formally verified quantum circuits** with zero hallucinations — while building a reusable **Lemma Wiki**, exporting **RLVR training datasets**, and tracking records on a **verified leaderboard**.

---

## Architecture

```text
  ChallengeJson + Spec (.lean)
              │
              ▼
   ┌──────────────────────────────────────────┐
   │  Multi-Agent Team (Critic → Architect →  │◄── Lemma Wiki + Evolutionary Archive
   │  Prover) via any OpenAI-compatible API   │
   └──────────────────┬───────────────────────┘
                      │ Candidate Lean 4 module
                      ▼
   ┌──────────────────────────────────────────┐
   │  Static Check + Lean 4 Verifier          │  • Rejects sorry / admit / axiom
   │  (`lake build` + `lake comparator`)      │  • Extracts verified Q·T cost bound
   └──────────────────┬───────────────────────┘
                      │
                      ▼
   ┌──────────────────────────────────────────┐
   │  Archive + RLVR Dataset + Leaderboard    │  • best.lean + lemma_wiki.json
   │                                          │  • trace.jsonl → rlvr.jsonl
   └──────────────────────────────────────────┘
```

---

## Ultra-Short Commands (Codespaces / Pods)

Avoid long wrapped commands — configure `.env` once (`.env` is loaded automatically) and run:

```bash
openquantum demo                # Instant offline 4-iter multi-agent demo (no API key needed)
openquantum evolve              # Run Harness² self-improvement (auto-falls back to dry-run if no key)
openquantum bench-laptop        # Measure baselines on 8GB/12GB VRAM presets
openquantum optimize-llm        # Optimize LookAtMyQuant & Magnitude MoE caching for 8GB/12GB VRAM
openquantum mine-gpu            # Summarize real-GPU RunPod/laptop telemetry
openquantum verify-dequant      # Verify Lean 4 3-bit dequant spec & emit CUDA/Rust kernels
openquantum verify-hadamard     # Verify Lean 4 Hadamard rotation & MoE router stability
openquantum verify-kv           # Verify Lean 4 Hadamard KV-cache attention & Needle recall
openquantum optimize-kv         # Find optimal 4x-5x compressed KV-cache policy via Harness²
openquantum plan-252k           # Verify Qwen4-35B Q8_0 @ 252k ctx plan on 12 GB VRAM / 32 GB RAM
openquantum eval-quality        # Benchmark one-shot vs Harness² verified quality (or --dry-run)
openquantum ui                  # Open live dashboard on port 8765 (0.0.0.0)
openquantum install-challenges  # Install MiniSBox4 & FixedPointReLU8 into vendor/
openquantum go                  # Run live multi-agent discovery on MiniSBox4 (reads .env)
openquantum go --target relu8   # Or target relu8 / grover / arcsin
```

---

## Quickstart: GitHub Codespaces or Cloud Pod

Because `formal-quantum-computation` depends on Mathlib4 + Physlib (~5–8 GB cache, 8–16 GB RAM recommended for `lake build`), GitHub Codespaces (free 16 GB RAM) or a Cloud Pod is the fastest setup. See [docs/CLOUD_PODS.md](docs/CLOUD_PODS.md) for sizing and GPU RL training pods.

1. Open this repository on GitHub and click **Code → Codespaces → New with options** (**4-core / 16 GB RAM**).
2. `.devcontainer/setup.sh` automatically installs `elan` / Lean 4, clones `google-deepmind/formal-quantum-computation` into `vendor/formal-quantum-computation`, fetches `lake exe cache get`, and installs `openquantum`.
3. Install `openquantum`'s fast-to-verify mini-challenges and launch a multi-agent run:

```bash
cp .env.example .env
# Edit .env with OPENAI_BASE_URL, OPENAI_API_KEY, and OPENQUANTUM_MODEL

openquantum install-challenges --fqc-dir vendor/formal-quantum-computation

openquantum run \
  --challenge vendor/formal-quantum-computation/QuantumComputationSpecs/ChallengeJsons/Primitives/MiniSBox4ConstCost.json \
  --fqc-dir vendor/formal-quantum-computation \
  --multi-agent \
  --use-comparator \
  --max-iters 10
```

---

## Quickstart: Local Machine (Dry-Run Mode)

Test the entire multi-agent loop, Lemma Wiki, RLVR exporter, and leaderboard on any Python 3.10+ machine (even with 4 GB RAM and no Lean installed):

```bash
python3 -m openquantum inspect --challenge challenges/crypto/MiniSBox4ConstCost.json

python3 -m openquantum run \
  --challenge challenges/crypto/MiniSBox4ConstCost.json \
  --dry-run \
  --multi-agent \
  --max-iters 4

python3 -m openquantum export-dataset --runs-dir runs --out runs/rlvr.jsonl
python3 -m openquantum leaderboard --runs-dir runs
python3 -m openquantum export-qasm --lean runs/<run_id>/best.lean --out circuit.qasm
python3 -m openquantum serve --runs-dir runs --open
```

---

## Avant-Garde Mini-Challenges (`challenges/`)

Fast-to-verify (< 30 s) Lean 4 benchmarks bridging quantum cryptanalysis and Quantum AI primitives — see [challenges/README.md](challenges/README.md):

- **Quantum Cryptanalysis:** [`MiniSBox4`](challenges/crypto/MiniSBox4.lean) — reversible PRESENT 4-bit cryptographic S-box lookup-addition.
- **Quantum AI Primitives:** [`FixedPointReLU8`](challenges/quantum_ai/FixedPointReLU8.lean) — reversible 8-bit signed two's-complement ReLU activation.

---

## CLI Reference

- `openquantum inspect --challenge <path.json>` — Display target modules, `sorry` holes, theorems, and permitted axioms.
- `openquantum install-challenges --fqc-dir <dir>` — Install `challenges/` specs & configs into `formal-quantum-computation`.
- `openquantum run --challenge <path.json> [options]` — Execute synthesis → verify → repair → optimize loop.
  - `--multi-agent` — Enable Critic + Architect + Prover coordination and `LemmaWiki` injection.
  - `--architect-model`, `--critic-model` — Route Architect/Critic roles to separate models.
  - `--wiki-path` — Persist and reuse lemmas across multiple runs.
  - `--use-comparator` — Also run `lake comparator --config` after `lake build`.
  - `--dry-run` — Use deterministic multi-role mock LLM and mock Lean verifier.
- `openquantum status --run-dir <runs/...>` — Print summary stats, best cost, and token usage.
- `openquantum export-dataset --runs-dir <dir> --out <file.jsonl>` — Export RLVR-ready training trajectories.
- `openquantum leaderboard --runs-dir <dir>` — Update [leaderboard/LEADERBOARD.md](leaderboard/LEADERBOARD.md).
- `openquantum export-qasm --lean <file.lean> [--out <file.qasm>]` — Export a verified Lean 4 circuit to OpenQASM 3.0.
- `openquantum serve --runs-dir runs [--port 8765]` — Launch the live web dashboard (cost curve, traces, Lemma Wiki, OpenQASM 3 preview).
- `openquantum evolve-harness [--generations 1] [--probe-iters 3]` — Run **Harness²** (`Weakness Mining → Propose → Probe → Compose`) to evolve `harness/active_harness.json`.

- `openquantum mine-gpu [--benchmarks-dir benchmarks]` — Mine real-GPU telemetry and optionally evolve GPU Harness² (`--hardware laptop8|desktop8|desktop12`).
- `openquantum verify-dequant [--emit-cuda] [--emit-rust]` — Exhaustively verify [Dequant3BitSpec.lean](formal_kernels/Dequant3BitSpec.lean) invariants.
- `openquantum verify-hadamard [--bits 3|4] [--emit-rust]` — Verify [HadamardQuantSpec.lean](formal_kernels/HadamardQuantSpec.lean) and MoE Top-K router preservation.
- `openquantum verify-kv [--context 65536] [--model-kind qwen4_35b|dense_32b] [--emit-rust]` — Verify [KVCacheHadamardSpec.lean](formal_kernels/KVCacheHadamardSpec.lean) rotated attention dot-product invariance and Needle recall.
- `openquantum optimize-kv [--context 65536] [--hardware laptop8|desktop12] [--max-ctx-gb 0.60]` — Search compressed Hadamard KV-cache policies preserving `>= 98%` Needle recall and recovering MoE VRAM slots.
- `openquantum plan-252k [--context 258048] [--hardware desktop12|laptop8]` — Prove [KV252kBudgetSpec.lean](formal_kernels/KV252kBudgetSpec.lean) invariants and compute exact `Q8_0` VRAM/RAM/SSD expert placement for 252k context (`12 GB VRAM / 32 GB RAM`), paired with [scripts/bench_phase_d_q8_252k.py](scripts/bench_phase_d_q8_252k.py).
- `openquantum eval-quality [--dry-run] [--export-rlvr runs/quality_rlvr.jsonl]` — Measure `one-shot` vs Harness² verified quality pass rates on any OpenAI-compatible local server (`magnitude`, Ollama) or `--dry-run`.

---

## Real-GPU Low-VRAM Benchmarks (`Qwen4-35B-A3B` 32.04 GB, `peak_VRAM <= 7.20 GB`)

All runs enforce a strict **8 GB laptop VRAM ceiling (`<= 7.20 GB`)** on `OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF (UD-IQ4_XS)` with 8192 context (plus 48 GB unconstrained references):

| Engine / Configuration | Cold SSD (tok/s) | Warm RAM (tok/s) | Steady (tok/s) | Peak VRAM | Reference JSON |
| --- | ---: | ---: | ---: | ---: | --- |
| `lookatmyquant` + [laptop8 patch](patches/lookatmyquant_qwen4_laptop8.patch) | — | 3.59 | — | 6.647 GB | [A6000 LAMQ](benchmarks/runpod_a6000_qwen4_35b_laptop8.json) |
| `magnitude 0.1.0` (`--plain`, A6000 run) | 9.86 | 10.54 | — | 7.190 GB | [A6000 Magnitude](benchmarks/runpod_a6000_magnitude_qwen4_heretic_laptop8.json) |
| `magnitude 0.1.0` (`--plain`, A40 run) | 13.635 | 16.466 | 16.674 | 6.920 GB | [A40 DFlash2 Ablation](benchmarks/runpod_a40_magnitude_dflash2_laptop8.json) |
| `magnitude 0.1.0` (`+DFlash2`, 8 GB cap) | 10.790 | 11.668 | 12.579 | 7.176 GB | [A40 DFlash2 Ablation](benchmarks/runpod_a40_magnitude_dflash2_laptop8.json) |
| `magnitude HEAD` (`bc17abec`, A40) | **16.731** | 20.040 | 21.118 | 6.922 GB | [A40 Rust Opt](benchmarks/runpod_a40_magnitude_rust_opt_laptop8.json) |
| `magnitude HEAD` + [2-layer Rust staging patch](patches/magnitude_laptop8_optimizer.patch) (A40) | 16.072 | 22.557 | 25.602 | 6.922 GB | [A40 Rust Opt](benchmarks/runpod_a40_magnitude_rust_opt_laptop8.json) |
| **`magnitude HEAD` (`56b0ae285`) + [patch](patches/magnitude_laptop8_optimizer.patch) (8 GB cap, A6000)** | — | **30.179** | **30.561** | **6.921 GB** | [A6000 12GB vs 8GB](benchmarks/runpod_a6000_magnitude_12gb_vs_8gb.json) |
| **`magnitude HEAD` (`56b0ae285`) + [patch](patches/magnitude_laptop8_optimizer.patch) (12 GB / 32 GB cap)** | — | **65.171** | **62.097** | **11.146 GB** | [A6000 12GB vs 8GB](benchmarks/runpod_a6000_magnitude_12gb_vs_8gb.json) |
| `magnitude HEAD` + patch + `+DFlash2` (12 GB / 32 GB cap) | — | 51.454 | 43.967 | 11.159 GB | [A6000 12GB vs 8GB](benchmarks/runpod_a6000_magnitude_12gb_vs_8gb.json) |
| `magnitude HEAD` + patch (`UD-Q8_K_XL` 62.29 GB, `8k` ctx, 12 GB / 32 GB) | — | 16.089 | 15.244 | 11.350 GB | [A6000 Q8 252k](benchmarks/runpod_a6000_qwen4_q8_252k_12gb.json) |
| `magnitude HEAD` + patch (`UD-Q8_K_XL`, `64k` ctx, 12 GB / 32 GB) | — | 13.576 | 13.875 | 11.148 GB | [A6000 Q8 252k](benchmarks/runpod_a6000_qwen4_q8_252k_12gb.json) |
| **`magnitude HEAD` + patch (`UD-Q8_K_XL`, `252k` ctx, 12 GB / 32 GB)** | — | **14.195** | **14.249** | **11.130 GB** | [A6000 Q8 252k](benchmarks/runpod_a6000_qwen4_q8_252k_12gb.json) |
| Unconstrained 48 GB reference (`+DFlash2`, A40) | — | 118.278 | 107.532 | 25.448 GB | [A40 DFlash2 Ablation](benchmarks/runpod_a40_magnitude_dflash2_laptop8.json) |

**Live Harness² Quality (`Qwen4-35B-A3B` `IQ4_XS` 8 GB vs `UD-Q8_K_XL` 12 GB):**
- **`IQ4_XS` (32.04 GB, 8 GB cap, `peak_VRAM = 6.931 GB`):** improved live verified pass rate from **`4/6 (66.7%)` one-shot** to **`5/6 (83.3%)` with Harness² repair** ([scripts/run_phase_c_live_quality.py](scripts/run_phase_c_live_quality.py), [RLVR dataset](benchmarks/quality_rlvr_qwen4_8gb.jsonl), [live quality report](benchmarks/runpod_a6000_qwen4_live_quality_8gb.json)).
- **`UD-Q8_K_XL` (62.29 GB, 12 GB / 32 GB cap, `peak_VRAM = 11.157 GB`):** scored **`5/6 (83.3%)` one-shot** (`5/6` Harness²), matching `IQ4_XS + Harness²` on `one-shot` ([scripts/run_phase_d_q8_quality.py](scripts/run_phase_d_q8_quality.py), [Q8 RLVR dataset](benchmarks/quality_rlvr_qwen4_q8_12gb.jsonl), [Q8 quality report](benchmarks/runpod_a6000_qwen4_q8_live_quality_12gb.json)).

To reproduce on an **8 GB / 16 GB** laptop or a **12 GB / 32 GB** desktop (`desktop12_plain_warm_ram`, `desktop12_dflash2_warm_ram`), apply [patches/magnitude_laptop8_optimizer.patch](patches/magnitude_laptop8_optimizer.patch) to `magnitudedev/magnitude`, rebuild `magnitude-inference --release`, and run [scripts/bench_phase_b_magnitude.py](scripts/bench_phase_b_magnitude.py).

---

## Implemented Stages (1–9)

- **Stage 1 — Verified Repair Loop:** Zero-dependency Python harness connecting any OpenAI-compatible LLM to `lake build` / `lake comparator` with safe file restoration.
- **Stage 2 — Evolutionary Multi-Agent + Lemma Wiki:** Critic/Architect/Prover team, population archive (`top_entries`), and automatic Lean declaration extraction (`openquantum/wiki.py`).
- **Stage 3 — Accessible Mini-Challenges:** Fast Lean 4 specs for `MiniSBox4` (crypto) and `FixedPointReLU8` (Quantum AI).
- **Stage 4 — RLVR Dataset, Leaderboard & Cloud Pods:** JSONL reward trajectory export (`export-dataset`), automated PR CI ([verify-submission.yml](.github/workflows/verify-submission.yml)), [LEADERBOARD.md](leaderboard/LEADERBOARD.md), and [CLOUD_PODS.md](docs/CLOUD_PODS.md).
- **Stage 5 — Hardware Export, Live Dashboard & RunPod 1-Click:** Lean 4 → OpenQASM 3.0 exporter (`export-qasm`), zero-dependency live dashboard (`openquantum serve`), and [scripts/runpod_bootstrap.sh](scripts/runpod_bootstrap.sh).
- **Stage 6 — Harness² Recursive Self-Improvement:** `Weakness Mining → Propose → Probe → Compose` scaffolding evolution + persistent `experience_library.json` + failure escalation routing (`openquantum/harness2.py`).
- **Stage 7 — Laptop 8 GB VRAM / 16 GB RAM / NVMe Inference Optimizer:** Hardware-calibrated simulator + AST-sandboxed `BenchmarkVerifier` for optimizing **`lookatmyquant`** bit-allocation (`allocator`) and **`magnitude`** MoE caching/prefetching (`prefetch`) on `Qwen4-35B-A3B` (`openquantum bench-laptop`, `openquantum optimize-llm`, `openquantum mine-gpu`).
- **Stage 8 — 12 GB / 32 GB Tier & Lean 4 Hadamard Quantization Spec:** Adds `desktop_12gb_32gb_nvme` presets plus [HadamardQuantSpec.lean](formal_kernels/HadamardQuantSpec.lean) & [openquantum/hadamard_quant.py](openquantum/hadamard_quant.py) proving Walsh-Hadamard involution, Parseval energy conservation, outlier spreading, and MoE Top-K router preservation (`openquantum verify-hadamard`).
- **Stage 9 — Local Harness² Quality Verification Engine:** Closed-loop `Verify -> Repair -> RLVR Export` engine (`openquantum/quality_bench.py`, `openquantum/verify_assist.py`, `openquantum eval-quality`) boosting small/quantized local models beyond one-shot accuracy on code, fixed-point math, security, and MoE routing.
- **Stage 10 — Formal Hadamard KV-Cache Compression & Context Optimizer:** Lean 4 proof of `(H q)·(H k) = n(q·k)` + attention argmax bounds ([KVCacheHadamardSpec.lean](formal_kernels/KVCacheHadamardSpec.lean)) paired with [openquantum/kv_cache_opt.py](openquantum/kv_cache_opt.py) (`openquantum verify-kv`, `openquantum optimize-kv`) to cut long-context KV-cache VRAM by 4×+ while protecting sinks, recent window, and heavy hitters.
- **Stage 11 — Qwen4 `Q8_0` @ `252k` Context Planner (`12 GB VRAM / 32 GB RAM`):** Formal proof in [KV252kBudgetSpec.lean](formal_kernels/KV252kBudgetSpec.lean) that uncompressed `FP16` 252k context overflows 12 GB VRAM while Hadamard `>= 4x` compression unlocks `40+` `Q8_0` MoE slots (`openquantum plan-252k` + [scripts/bench_phase_d_q8_252k.py](scripts/bench_phase_d_q8_252k.py)).

---

## License

Apache License 2.0 — see [LICENSE](LICENSE).
