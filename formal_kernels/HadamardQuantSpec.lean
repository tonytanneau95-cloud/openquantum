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

/-!
# Formal Walsh-Hadamard Quantization & MoE Router Stability Spec (`HadamardQuantSpec`)

Standalone pure-Lean 4 specification bridging `google-deepmind/formal-quantum-computation`
Hadamard orthogonal transform reasoning with outlier-smoothing MoE weight/activation
quantization (QuaRot / SpinQuant style) and deterministic Top-K expert routing guarantees.
-/

namespace OpenQuantum.Kernels

/-- Unnormalized 4-point Walsh-Hadamard transform (`H_4 x`) over exact integers. -/
def fwht4 (x : Fin 4 → Int) (i : Fin 4) : Int :=
  match i.val with
  | 0 => x 0 + x 1 + x 2 + x 3
  | 1 => x 0 - x 1 + x 2 - x 3
  | 2 => x 0 + x 1 - x 2 - x 3
  | _ => x 0 - x 1 - x 2 + x 3

/-- Unnormalized 8-point Walsh-Hadamard transform (`H_8 = H_2 ⊗ H_4`) over exact integers. -/
def fwht8 (x : Fin 8 → Int) (i : Fin 8) : Int :=
  let lo : Fin 4 → Int := fun j => x ⟨j.val, by omega⟩
  let hi : Fin 4 → Int := fun j => x ⟨j.val + 4, by omega⟩
  let a := fwht4 lo ⟨i.val % 4, Nat.mod_lt _ (by decide)⟩
  let b := fwht4 hi ⟨i.val % 4, Nat.mod_lt _ (by decide)⟩
  if i.val < 4 then a + b else a - b

/-- Squared L2 energy of a 4-element block. -/
def sumSq4 (x : Fin 4 → Int) : Int :=
  x 0 * x 0 + x 1 * x 1 + x 2 * x 2 + x 3 * x 3

/-- Squared L2 energy of an 8-element block. -/
def sumSq8 (x : Fin 8 → Int) : Int :=
  x 0 * x 0 + x 1 * x 1 + x 2 * x 2 + x 3 * x 3 +
  x 4 * x 4 + x 5 * x 5 + x 6 * x 6 + x 7 * x 7

/-- Involution law for `H_4`: applying `fwht4` twice scales identically by `4`. -/
theorem fwht4_involution (x : Fin 4 → Int) (i : Fin 4) :
    fwht4 (fwht4 x) i = 4 * x i := by
  fin_cases i <;> simp [fwht4] <;> ring

/-- Involution law for `H_8`: applying `fwht8` twice scales identically by `8`. -/
theorem fwht8_involution (x : Fin 8 → Int) (i : Fin 8) :
    fwht8 (fwht8 x) i = 8 * x i := by
  fin_cases i <;> simp [fwht8, fwht4] <;> ring

/-- Parseval / orthogonal energy conservation for `H_4` (`‖H_4 x‖² = 4 ‖x‖²`). -/
theorem fwht4_parseval (x : Fin 4 → Int) :
    sumSq4 (fwht4 x) = 4 * sumSq4 x := by
  simp [sumSq4, fwht4]
  ring

/-- Parseval / orthogonal energy conservation for `H_8` (`‖H_8 x‖² = 8 ‖x‖²`). -/
theorem fwht8_parseval (x : Fin 8 → Int) :
    sumSq8 (fwht8 x) = 8 * sumSq8 x := by
  simp [sumSq8, fwht8, fwht4]
  ring

/-- Outlier spreading: a single coordinate spike `(M, 0, 0, 0)` spreads uniformly across all 4 lanes. -/
theorem hadamard_spreads_spike4 (M : Int) (i : Fin 4) :
    fwht4 (fun j => if j.val = 0 then M else 0) i = M := by
  fin_cases i <;> simp [fwht4]

/--
MoE Top-K router pair stability: if full-precision gate logits satisfy margin
`s_hi - s_lo > 2 * eps` and both quantized logits stay within `[-eps, eps]`,
then quantization preserves the routing order (`q_hi > q_lo`) with zero drift.
-/
theorem router_pair_order_preserved
    (s_hi s_lo q_hi q_lo eps : Int)
    (hmargin : s_hi - s_lo > 2 * eps)
    (hhi : -eps ≤ q_hi - s_hi ∧ q_hi - s_hi ≤ eps)
    (hlo : -eps ≤ q_lo - s_lo ∧ q_lo - s_lo ≤ eps) :
    q_hi > q_lo := by
  omega

end OpenQuantum.Kernels
