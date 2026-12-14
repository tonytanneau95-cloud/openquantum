# Starter Challenges

Each JSON file in `examples/` follows the [Comparator](https://github.com/leanprover/comparator) `ChallengeJson` schema used by `google-deepmind/formal-quantum-computation`:

- `challenge_module`: Lean module containing the specification and `sorry` holes.
- `solution_module`: Lean module where the candidate implementation & proofs live.
- `theorem_names`: Fully qualified theorems that must be proven without `sorry`.
- `definition_names`: Holes that the solution must define (`arcsinAncillas`, `arcsinProgram`, `arcsinK25ConstCost`, etc.).
- `permitted_axioms`: Allowed Lean axioms (typically `["propext", "Quot.sound", "Classical.choice"]`).
- `allow_disproofs`: Must be `false`.

## Running against DeepMind's full repository

Once `google-deepmind/formal-quantum-computation` is cloned (for instance in `vendor/formal-quantum-computation`), you can pass any challenge file from `QuantumComputationSpecs/ChallengeJsons/`:

```bash
python3 -m openquantum inspect \
  --challenge vendor/formal-quantum-computation/QuantumComputationSpecs/ChallengeJsons/Algorithms/GroverFindAnyRelCost.json

python3 -m openquantum run \
  --challenge vendor/formal-quantum-computation/QuantumComputationSpecs/ChallengeJsons/Primitives/ArcsinK25ConstCost.json \
  --fqc-dir vendor/formal-quantum-computation \
  --use-comparator \
  --max-iters 8
```
