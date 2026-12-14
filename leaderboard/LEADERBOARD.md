# OpenQuantum Verified Leaderboard

All entries below represent Lean 4 verified solutions (zero `sorry`, zero custom axioms).

| Challenge | Model / System | Verified Cost | Verified / Total Iters | Date | Source |
|---|---|---:|---:|---|---|
| QuantumComputationSpecs.Algorithms.Grover (FindAny) | DeepMind Gemini Multi-Agent (arXiv:2611.09822) | Open (no record yet) | 1/1 | 2026-11-15 | google-deepmind/formal-quantum-computation#discoveries |
| QuantumComputationSpecs.Primitives.Arcsin (k=25) | DeepMind Gemini Multi-Agent (arXiv:2611.09822) | `369,800` | 1/1 | 2026-11-15 | google-deepmind/formal-quantum-computation#discoveries |
| QuantumComputationSpecs.Primitives.FixedPointReLU8 | Open Challenge | Open (no record yet) | — | 2026-12-14 | openquantum/challenges/quantum_ai |
| QuantumComputationSpecs.Primitives.MiniSBox4 | Open Challenge | Open (no record yet) | — | 2026-12-14 | openquantum/challenges/crypto |
| QuantumComputationSpecs.Primitives.Toffoli4T | deepseek-chat (openquantum multi-agent) | `16` | 1/4 | 2026-12-14 | discoveries/Toffoli4T_verified.lean |

## Submitting a Verified Record
1. Run `openquantum run --challenge <challenge.json> --use-comparator ...`.
2. Submit a PR adding your verified `.lean` solution and updated `leaderboard/results.json`.
3. GitHub Actions validates the challenge schema, static rules, and tests.
