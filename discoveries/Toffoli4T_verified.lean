/-
Copyright 2026 openquantum contributors

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-/
module

public import QuantumComputation.Circuits.Toffoli
public import QuantumComputation.Circuits.ResourceCounting

/-!
# Level-1 Warmup: 4-`T` Measurement-Assisted Toffoli (`Toffoli4T`)

Warmup formal verification challenge: implement a dynamic Clifford + `T` + measurement circuit
realizing a 3-qubit Toffoli gate using `1` clean ancilla wire (`0` primitive `TOFF` gates)
with minimal `T_count * 4` spacetime cost.
-/

@[expose] public section

namespace QuantumComputation.Specs

open Operator

/-- Classical scratch variable for mid-circuit measurement. -/
inductive Toffoli4T.Var where | v deriving DecidableEq, Inhabited

/-- Dynamic Clifford + `T` + measurement circuit realizing `TOFF` on `(c₁, c₂, t)` with `anc`. -/
def toffoli4TProgram {n : ℕ}
    (c₁ c₂ t anc : Wire n)
    (h₁₂ : c₁ ≠ c₂) (h₁a : c₁ ≠ anc) (h₂a : c₂ ≠ anc) (hta : t ≠ anc) :
    DynamicCircuit Toffoli4T.Var n :=
  DynamicCircuit.jonesToffoli Toffoli4T.Var.v c₁ c₂ t anc h₁₂ h₁a h₂a hta

/-- Correctness theorem: `toffoli4TProgram` realizes `PrimitiveGate.toffoli.eval` cleanly. -/
theorem toffoli4T_correctness {n : ℕ}
    (c₁ c₂ t anc : Wire n)
    (h₁₂ : c₁ ≠ c₂) (h₁t : c₁ ≠ t) (h₂t : c₂ ≠ t)
    (h₁a : c₁ ≠ anc) (h₂a : c₂ ≠ anc) (hta : t ≠ anc)
    (hdisj : (QRegister.triple c₁ c₂ t h₁₂ h₁t h₂t).DisjointWires
      (QRegister.singleton anc)) :
    RealizesCleanSubroutine
      (QRegister.triple c₁ c₂ t h₁₂ h₁t h₂t)
      (QRegister.singleton anc)
      hdisj
      PrimitiveGate.toffoli.eval
      (toffoli4TProgram c₁ c₂ t anc h₁₂ h₁a h₂a hta).compile := by
  exact DynamicCircuit.realizesCleanSubroutine_jonesToffoli
    Toffoli4T.Var.v c₁ c₂ t anc h₁₂ h₁t h₂t h₁a h₂a hta hdisj

/-- Claimed spacetime cost bound `T_count * 4` (for `3` data + `1` clean ancilla qubits). -/
def toffoli4TConstCost : ℕ := 16

theorem toffoli4T_const_cost {n : ℕ}
    (c₁ c₂ t anc : Wire n)
    (h₁₂ : c₁ ≠ c₂) (h₁a : c₁ ≠ anc) (h₂a : c₂ ≠ anc) (hta : t ≠ anc) :
    (toffoli4TProgram c₁ c₂ t anc h₁₂ h₁a h₂a hta).count PrimitiveGate.TOFF = 0 ∧
      (toffoli4TProgram c₁ c₂ t anc h₁₂ h₁a h₂a hta).count PrimitiveGate.T * 4 ≤
        toffoli4TConstCost := by
  refine ⟨?_, ?_⟩
  · exact DynamicCircuit.count_jonesToffoli_toff
      Toffoli4T.Var.v c₁ c₂ t anc h₁₂ h₁a h₂a hta
  · show (DynamicCircuit.jonesToffoli Toffoli4T.Var.v c₁ c₂ t anc h₁₂ h₁a h₂a hta).count
        PrimitiveGate.T * 4 ≤ toffoli4TConstCost
    rw [DynamicCircuit.count_jonesToffoli_t
      Toffoli4T.Var.v c₁ c₂ t anc h₁₂ h₁a h₂a hta]
    decide

end QuantumComputation.Specs
