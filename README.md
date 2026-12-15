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
openquantum bench-laptop        # Measure Qwen4-35B baselines on 8GB VRAM / 16GB RAM / NVMe laptop
openquantum optimize-llm        # Optimize LookAtMyQuant & Magnitude MoE caching for 8GB VRAM laptop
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

---

## Implemented Stages (1–6)

- **Stage 1 — Verified Repair Loop:** Zero-dependency Python harness connecting any OpenAI-compatible LLM to `lake build` / `lake comparator` with safe file restoration.
- **Stage 2 — Evolutionary Multi-Agent + Lemma Wiki:** Critic/Architect/Prover team, population archive (`top_entries`), and automatic Lean declaration extraction (`openquantum/wiki.py`).
- **Stage 3 — Accessible Mini-Challenges:** Fast Lean 4 specs for `MiniSBox4` (crypto) and `FixedPointReLU8` (Quantum AI).
- **Stage 4 — RLVR Dataset, Leaderboard & Cloud Pods:** JSONL reward trajectory export (`export-dataset`), automated PR CI ([verify-submission.yml](.github/workflows/verify-submission.yml)), [LEADERBOARD.md](leaderboard/LEADERBOARD.md), and [CLOUD_PODS.md](docs/CLOUD_PODS.md).
- **Stage 5 — Hardware Export, Live Dashboard & RunPod 1-Click:** Lean 4 → OpenQASM 3.0 exporter (`export-qasm`), zero-dependency live dashboard (`openquantum serve`), and [scripts/runpod_bootstrap.sh](scripts/runpod_bootstrap.sh).
- **Stage 6 — Harness² Recursive Self-Improvement:** `Weakness Mining → Propose → Probe → Compose` scaffolding evolution + persistent `experience_library.json` + failure escalation routing (`openquantum/harness2.py`).
- **Stage 7 — Laptop 8 GB VRAM / 16 GB RAM / NVMe Inference Optimizer:** Hardware-calibrated simulator + AST-sandboxed `BenchmarkVerifier` for optimizing **`lookatmyquant`** bit-allocation (`allocator`) and **`magnitude`** MoE caching/prefetching (`prefetch`) on `Qwen4-35B-A3B` (`openquantum bench-laptop`, `openquantum optimize-llm`).

---

## License

Apache License 2.0 — see [LICENSE](LICENSE).
