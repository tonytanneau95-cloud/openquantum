# openquantum

An open-source evolutionary **AI discovery & formal-verification harness** built on top of Google DeepMind's [`formal-quantum-computation`](https://github.com/google-deepmind/formal-quantum-computation) (Lean 4.35.0).

`openquantum` closes the loop between any OpenAI-compatible LLM and the Lean 4 compiler (`lake build` + `lake comparator`) so models can **synthesize, repair, and cost-optimize formally verified quantum circuits** with zero hallucinations — while logging every attempt into an RLVR-ready `trace.jsonl` dataset.

---

## Architecture

```text
  ChallengeJson + Spec (.lean)
              │
              ▼
   ┌──────────────────────┐
   │  LLM Agent (OpenAI   │◄─── Compiler diagnostics & best-cost feedback
   │  compatible API)     │
   └──────────┬───────────┘
              │ Candidate Lean 4 module
              ▼
   ┌──────────────────────┐
   │  Static Check +      │  • Rejects sorry / admit / axiom
   │  Lean 4 Verifier     │  • Runs `lake build` (+ optional `lake comparator`)
   │                      │  • Extracts verified cost bound (e.g. Q·T)
   └──────────┬───────────┘
              │
              ▼
   ┌──────────────────────┐
   │  Evolutionary Archive│  • Stores verified candidates & best.lean
   │  + RLVR Trace Log    │  • Appends step-by-step traces to trace.jsonl
   └──────────────────────┘
```

---

## Quickstart: GitHub Codespaces (Recommended)

Because `formal-quantum-computation` depends on Mathlib4 + Physlib (~5–8 GB cache, 8–16 GB RAM recommended for `lake build`), GitHub Codespaces is the easiest zero-setup environment:

1. Push/open this repository on GitHub and click **Code → Codespaces → New with options** (choose **4-core / 16 GB RAM**).
2. The devcontainer automatically runs `.devcontainer/setup.sh`, which:
   - installs `elan` / Lean 4,
   - clones `google-deepmind/formal-quantum-computation` into `vendor/formal-quantum-computation`,
   - runs `lake exe cache get`,
   - installs `openquantum` in editable mode.
3. Configure your API key and launch a discovery run:

```bash
cp .env.example .env
# Edit .env with your OPENAI_BASE_URL, OPENAI_API_KEY, and OPENQUANTUM_MODEL

openquantum inspect --challenge examples/arcsin_k25.json
openquantum run \
  --challenge vendor/formal-quantum-computation/QuantumComputationSpecs/ChallengeJsons/Primitives/ArcsinK25ConstCost.json \
  --fqc-dir vendor/formal-quantum-computation \
  --max-iters 8
```

---

## Quickstart: Local Machine (or Dry-Run Mode)

You can test the full discovery loop, static verifier, and archive on any Python 3.10+ machine (even with 4 GB RAM and no Lean installed) using `--dry-run`:

```bash
git clone <your-fork-url> openquantum
cd openquantum

# Inspect a DeepMind ChallengeJson
python3 -m openquantum inspect --challenge examples/arcsin_k25.json

# Run the offline 3-iteration mock loop (error -> repair -> cost optimization)
python3 -m openquantum run --challenge examples/arcsin_k25.json --dry-run --max-iters 3

# View summary of a run directory
python3 -m openquantum status --run-dir runs/<run_id>
```

When pointing to a real local clone of `formal-quantum-computation` with any OpenAI-compatible provider (OpenAI, DeepSeek, Qwen, Gemini proxy, local vLLM/Ollama, etc.):

```bash
export OPENAI_BASE_URL="https://api.openai.com/v1"
export OPENAI_API_KEY="sk-..."
export OPENQUANTUM_MODEL="gpt-4.1"

python3 -m openquantum run \
  --challenge /path/to/formal-quantum-computation/QuantumComputationSpecs/ChallengeJsons/Primitives/ArcsinK25ConstCost.json \
  --fqc-dir /path/to/formal-quantum-computation \
  --use-comparator \
  --max-iters 10
```

---

## CLI Commands

- `openquantum inspect --challenge <path.json>` — Display target modules, `sorry` holes, theorems, and permitted axioms.
- `openquantum run --challenge <path.json> [options]` — Execute the synthesis → verify → repair → optimize loop.
  - `--fqc-dir` — Path to `formal-quantum-computation` clone (default: `$OPENQUANTUM_FQC_DIR` or `vendor/formal-quantum-computation`).
  - `--model`, `--base-url`, `--api-key` — OpenAI-compatible endpoint settings.
  - `--max-iters` — Maximum loop iterations (default: `6`).
  - `--use-comparator` — Also run `lake comparator --config <challenge.json>` after `lake build`.
  - `--cost-def` — Override the Lean `ℕ` cost constant name to extract.
  - `--dry-run` — Use built-in deterministic mock LLM and mock Lean verifier.
- `openquantum status --run-dir <runs/...>` — Print statistics, best cost, and token usage for a run.

---

## Roadmap (4 Stages)

1. **Stage 1 — Verified Repair Loop (Current):** Zero-dependency Python harness connecting any OpenAI-compatible LLM to `lake build` / `lake comparator` with safe file restoration and `trace.jsonl` logging.
2. **Stage 2 — Evolutionary Lemma Wiki:** Multi-candidate archive + automatic extraction of proven sub-circuits and helper lemmas fed back into subsequent prompts.
3. **Stage 3 — Accessible Mini-Challenges:** Fast-to-verify (< 30 s) Lean 4 ChallengeJsons bridging beginner and research tasks (e.g., 4-bit reversible S-box, 8-bit fixed-point `ReLU`/`sigmoid`, dynamic ancilla recycling).
4. **Stage 4 — RLVR Dataset & Public Leaderboard:** Export curated `(spec, error, verified_proof, cost)` trajectories to Hugging Face and validate community PRs automatically via GitHub Actions.

---

## License

Apache License 2.0 — see [LICENSE](LICENSE).
