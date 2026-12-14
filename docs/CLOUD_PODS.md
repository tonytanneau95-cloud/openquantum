# Cloud Pods & Open-Source Quantum Ecosystem Guide

`openquantum` is lightweight enough to develop and dry-run on a 4 GB RAM laptop, while scaling seamlessly to **Cloud Pods / High-RAM VMs / GPU Pods** when compiling large Lean 4 proofs or training RLVR models.

---

## 1. Hardware Sizing Guide

| Workload | Recommended Machine | Typical Cost | What You Can Run |
|---|---|---|---|
| **Python Dev & Dry-Runs** | Local laptop (4 GB+ RAM) | Free | `openquantum inspect`, `--dry-run`, `export-dataset`, unit tests |
| **Mini-Challenges & `Arcsin` / `GroverFindAny`** | **GitHub Codespaces** (4 vCPU, 16 GB RAM) | Free (60 h/mo) | `MiniSBox4`, `FixedPointReLU8`, `GroverFindAny`, `Arcsin` (`lake build` + `comparator`) |
| **24/7 Evolutionary Multi-Agent Swarm** | **CPU Cloud VPS / Pod** (8–16 vCPU, 32–64 GB RAM, 80 GB NVMe) | ~15–35 €/mo | Continuous multi-agent runs + `GroverFindAll` (28 GB sharded comparator) |
| **DeepMind Heavy Science Benchmarks** | **On-Demand High-RAM VM** (32+ vCPU, **256 GB RAM**) | ~1.5–2.5 $/hr | `P450`, `Photochemistry`, `StoppingPower` (~230 GB peak comparator RAM) |
| **RLVR / GRPO Fine-Tuning** | **GPU Pod** (RunPod / Vast.ai: 1× A100 80 GB or H100) | ~1.2–2.5 $/hr | Fine-tuning 7B–32B open-weight models on `openquantum export-dataset` JSONL |

### Quick Cloud Pod / RunPod 1-Click Bootstrap (Ubuntu 22.04 / 24.04)

Run [scripts/runpod_bootstrap.sh](../scripts/runpod_bootstrap.sh) directly on a fresh pod:

```bash
curl -sSL https://raw.githubusercontent.com/tonytanneau95-cloud/openquantum/main/scripts/runpod_bootstrap.sh | bash
```

To also auto-start a local open-weight **vLLM** server on a GPU pod (zero per-token API fees):

```bash
USE_LOCAL_VLLM=1 VLLM_MODEL=Qwen/Qwen2.5-Coder-32B-Instruct \
  curl -sSL https://raw.githubusercontent.com/tonytanneau95-cloud/openquantum/main/scripts/runpod_bootstrap.sh | bash
```

Or run manually step-by-step:

```bash
git clone https://github.com/tonytanneau95-cloud/openquantum.git
cd openquantum
bash .devcontainer/setup.sh
source ~/.elan/env

# Install openquantum's mini-challenges into DeepMind's checkout
openquantum install-challenges --fqc-dir vendor/formal-quantum-computation

# Launch an evolutionary multi-agent run
export OPENAI_BASE_URL="https://api.openai.com/v1"
export OPENAI_API_KEY="sk-..."
export OPENQUANTUM_MODEL="gpt-4.1"

openquantum run \
  --challenge vendor/formal-quantum-computation/QuantumComputationSpecs/ChallengeJsons/Primitives/MiniSBox4ConstCost.json \
  --fqc-dir vendor/formal-quantum-computation \
  --multi-agent \
  --use-comparator \
  --max-iters 15
```

---

## 2. Pairing with Other Open-Source Quantum & AI Tools

`openquantum` + `google-deepmind/formal-quantum-computation` sit at the **formal specification & proof** layer and pair naturally with the broader open-source stack:

- **Google Qualtran** (`quantumlib/Qualtran`): Design & estimate high-level fault-tolerant quantum algorithms (block encodings, QROM, adders) in Python, then formalize and prove their optimized Clifford+T implementations in Lean 4.
- **Google Stim** (`quantumlib/Stim`): Fast stabilizer simulation for Quantum Error Correction (QEC) and surface/qLDPC codes — ideal for estimating physical overhead alongside Lean's logical $Q \cdot T$ cost.
- **Qiskit / OpenQASM 3**: Export discovered `DynamicCircuit` constructions toward real hardware backends and pulse/transpilation pipelines.
- **Physlib + Mathlib4**: Reuse community Lean 4 formalizations of physics, linear algebra, and quantum information (`QuantumInfo`).
- **TRL / Verl / Unsloth (RLVR Training)**: Feed `openquantum export-dataset --runs-dir runs --out rlvr.jsonl` directly into GRPO or rejection-sampling fine-tuning loops on a GPU pod.
