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

public import QuantumComputation.Circuits.DynamicCircuit
public import QuantumComputation.Circuits.ResourceCounting
public import QuantumComputation.QuantumHoareLogic.CleanAncilla

/-!
# Reversible 4-Bit Cryptographic S-Box (`MiniSBox4`) Specification

Formal benchmark for reversible lookup-addition of the PRESENT 4-bit cryptographic S-box
`S = [12, 5, 6, 11, 9, 0, 10, 13, 3, 14, 15, 8, 4, 7, 1, 2]`:
`|x⟩|b⟩|0⟩^⊗m ↦ |x⟩|(b + S(x)) mod 16⟩|0⟩^⊗m`.

The resource metric is spacetime (`T count * total_qubits`) over Clifford + `T` with
measurements, where `total_qubits = 2 * 4 + sbox4Ancillas` and primitive `TOFF` gates are
forbidden (`count TOFF = 0`).
-/

@[expose] public section

namespace QuantumComputation.Specs

open Operator

/-- PRESENT 4-bit S-box substitution table on `Fin (2 ^ 4)`. -/
def presentSBox4Table (x : Fin (2 ^ 4)) : Fin (2 ^ 4) :=
  match x.val with
  | 0  => 12 | 1  => 5  | 2  => 6  | 3  => 11
  | 4  => 9  | 5  => 0  | 6  => 10 | 7  => 13
  | 8  => 3  | 9  => 14 | 10 => 15 | 11 => 8
  | 12 => 4  | 13 => 7  | 14 => 1  | _  => 2

/-- Ideal 8-qubit unitary `|x⟩|b⟩ ↦ |x⟩|(b + S(x)) mod 16⟩`. -/
noncomputable abbrev sbox4Unitary : Unitary (2 ^ (2 * 4)) :=
  permutationUnitary (equalTableAddPerm presentSBox4Table)

inductive MiniSBox4.Var where | v deriving DecidableEq, Inhabited

/-- Number of clean ancilla qubits used by `sbox4Program`. -/
def sbox4Ancillas : ℕ := sorry

/-- Reversible Clifford + `T` + measurement circuit for `MiniSBox4`. -/
def sbox4Program {n : ℕ}
    (rData : QRegister (2 * 4) n)
    (rAnc : QRegister sbox4Ancillas n) : DynamicCircuit MiniSBox4.Var n :=
  sorry

/-- Exact clean-subroutine correctness theorem for `sbox4Program`. -/
theorem sbox4_correctness :
    ∀ {n : ℕ}
      (rData : QRegister (2 * 4) n)
      (rAnc : QRegister sbox4Ancillas n)
      (hdisj : rData.DisjointWires rAnc),
      RealizesCleanSubroutine rData rAnc hdisj sbox4Unitary
        (sbox4Program rData rAnc).compile := by sorry

/-- Claimed spacetime cost bound `T_count * (2 * 4 + sbox4Ancillas)` for `sbox4Program`. -/
def sbox4ConstCost : ℕ := sorry

theorem sbox4_const_cost :
    ∀ {n : ℕ}
      (rData : QRegister (2 * 4) n)
      (rAnc : QRegister sbox4Ancillas n),
      (sbox4Program rData rAnc).count PrimitiveGate.TOFF = 0 ∧
        (sbox4Program rData rAnc).count PrimitiveGate.T * (2 * 4 + sbox4Ancillas) ≤
          sbox4ConstCost := by
  sorry

end QuantumComputation.Specs
