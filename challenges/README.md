# Avant-Garde Mini-Challenges

Fast-to-verify (< 30 s) Lean 4 challenges designed as an accessible on-ramp and research benchmark for AI agents on top of [`google-deepmind/formal-quantum-computation`](https://github.com/google-deepmind/formal-quantum-computation).

| Challenge | Domain | Data Qubits | Core Objective | Files |
|---|---|---:|---|---|
| **MiniSBox4** | Quantum Cryptanalysis (PRESENT 4-bit S-box) | 8 | Minimal `T_count * (8 + ancillas)` reversible lookup-addition | [MiniSBox4.lean](crypto/MiniSBox4.lean), [MiniSBox4ConstCost.json](crypto/MiniSBox4ConstCost.json) |
| **FixedPointReLU8** | Quantum AI Primitives (8-bit signed ReLU) | 16 | Minimal `T_count * (16 + ancillas)` sign-controlled copy-add | [FixedPointReLU8.lean](quantum_ai/FixedPointReLU8.lean), [FixedPointReLU8ConstCost.json](quantum_ai/FixedPointReLU8ConstCost.json) |

## Installing into `formal-quantum-computation`

Use the built-in CLI installer to copy the `.lean` specifications and `.json` challenge configs into your checkout (e.g. inside Codespaces or a Cloud Pod):

```bash
openquantum install-challenges --fqc-dir vendor/formal-quantum-computation
```

Then run the multi-agent discovery loop:

```bash
openquantum run \
  --challenge vendor/formal-quantum-computation/QuantumComputationSpecs/ChallengeJsons/Primitives/MiniSBox4ConstCost.json \
  --fqc-dir vendor/formal-quantum-computation \
  --multi-agent \
  --use-comparator \
  --max-iters 10
```
