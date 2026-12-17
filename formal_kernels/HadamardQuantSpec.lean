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

Standalone pure-Lean 4 (`Init` only, zero Mathlib) specification of standard
Walsh-Hadamard orthogonal transform identities (involution, Parseval energy
conservation, single-spike spreading — foundational to QuaRot / SpinQuant / FJLT)
and a simple additive margin check for Top-K router order preservation.

Note: these theorems verify exact integer linear-algebraic identities only; they do
not prove end-to-end LLM quantization quality or softmax stability.
-/

namespace OpenQuantum.Kernels

private theorem sq_add_sub (a b : Int) :
    (a + b) * (a + b) + (a - b) * (a - b) = 2 * (a * a + b * b) := by
  have hcomm : b * a = a * b := Int.mul_comm b a
  simp only [Int.mul_add, Int.add_mul, Int.mul_sub, Int.sub_mul, hcomm]
  omega

/-- Unnormalized 4-point Walsh-Hadamard transform (`H_4 x`) over exact integers. -/
def fwht4 (x : Fin 4 → Int) (i : Fin 4) : Int :=
  match i.val with
  | 0 => x 0 + x 1 + x 2 + x 3
  | 1 => x 0 - x 1 + x 2 - x 3
  | 2 => x 0 + x 1 - x 2 - x 3
  | _ => x 0 - x 1 - x 2 + x 3

private theorem fwht4_0 (x : Fin 4 → Int) : fwht4 x 0 = x 0 + x 1 + x 2 + x 3 := rfl
private theorem fwht4_1 (x : Fin 4 → Int) : fwht4 x 1 = x 0 - x 1 + x 2 - x 3 := rfl
private theorem fwht4_2 (x : Fin 4 → Int) : fwht4 x 2 = x 0 + x 1 - x 2 - x 3 := rfl
private theorem fwht4_3 (x : Fin 4 → Int) : fwht4 x 3 = x 0 - x 1 - x 2 + x 3 := rfl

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
  match i with
  | ⟨0, _⟩ => simp [fwht4]; omega
  | ⟨1, _⟩ => simp [fwht4]; omega
  | ⟨2, _⟩ => simp [fwht4]; omega
  | ⟨3, _⟩ => simp [fwht4]; omega

/-- Involution law for `H_8`: applying `fwht8` twice scales identically by `8`. -/
theorem fwht8_involution (x : Fin 8 → Int) (i : Fin 8) :
    fwht8 (fwht8 x) i = 8 * x i := by
  let lo : Fin 4 → Int := fun j => x ⟨j.val, by omega⟩
  let hi : Fin 4 → Int := fun j => x ⟨j.val + 4, by omega⟩
  have l0 : lo 0 = x 0 := rfl
  have l1 : lo 1 = x 1 := rfl
  have l2 : lo 2 = x 2 := rfl
  have l3 : lo 3 = x 3 := rfl
  have r0 : hi 0 = x 4 := rfl
  have r1 : hi 1 = x 5 := rfl
  have r2 : hi 2 = x 6 := rfl
  have r3 : hi 3 = x 7 := rfl
  have e0 : fwht8 x 0 = fwht4 lo 0 + fwht4 hi 0 := rfl
  have e1 : fwht8 x 1 = fwht4 lo 1 + fwht4 hi 1 := rfl
  have e2 : fwht8 x 2 = fwht4 lo 2 + fwht4 hi 2 := rfl
  have e3 : fwht8 x 3 = fwht4 lo 3 + fwht4 hi 3 := rfl
  have e4 : fwht8 x 4 = fwht4 lo 0 - fwht4 hi 0 := rfl
  have e5 : fwht8 x 5 = fwht4 lo 1 - fwht4 hi 1 := rfl
  have e6 : fwht8 x 6 = fwht4 lo 2 - fwht4 hi 2 := rfl
  have e7 : fwht8 x 7 = fwht4 lo 3 - fwht4 hi 3 := rfl
  match i with
  | ⟨0, _⟩ =>
    change fwht8 (fwht8 x) 0 = 8 * x 0
    have h0 : fwht8 (fwht8 x) 0 =
        (fwht8 x 0 + fwht8 x 1 + fwht8 x 2 + fwht8 x 3) +
        (fwht8 x 4 + fwht8 x 5 + fwht8 x 6 + fwht8 x 7) := rfl
    rw [h0, e0, e1, e2, e3, e4, e5, e6, e7]; simp only [fwht4_0, fwht4_1, fwht4_2, fwht4_3, l0, l1, l2, l3, r0, r1, r2, r3]; omega
  | ⟨1, _⟩ =>
    change fwht8 (fwht8 x) 1 = 8 * x 1
    have h1 : fwht8 (fwht8 x) 1 =
        (fwht8 x 0 - fwht8 x 1 + fwht8 x 2 - fwht8 x 3) +
        (fwht8 x 4 - fwht8 x 5 + fwht8 x 6 - fwht8 x 7) := rfl
    rw [h1, e0, e1, e2, e3, e4, e5, e6, e7]; simp only [fwht4_0, fwht4_1, fwht4_2, fwht4_3, l0, l1, l2, l3, r0, r1, r2, r3]; omega
  | ⟨2, _⟩ =>
    change fwht8 (fwht8 x) 2 = 8 * x 2
    have h2 : fwht8 (fwht8 x) 2 =
        (fwht8 x 0 + fwht8 x 1 - fwht8 x 2 - fwht8 x 3) +
        (fwht8 x 4 + fwht8 x 5 - fwht8 x 6 - fwht8 x 7) := rfl
    rw [h2, e0, e1, e2, e3, e4, e5, e6, e7]; simp only [fwht4_0, fwht4_1, fwht4_2, fwht4_3, l0, l1, l2, l3, r0, r1, r2, r3]; omega
  | ⟨3, _⟩ =>
    change fwht8 (fwht8 x) 3 = 8 * x 3
    have h3 : fwht8 (fwht8 x) 3 =
        (fwht8 x 0 - fwht8 x 1 - fwht8 x 2 + fwht8 x 3) +
        (fwht8 x 4 - fwht8 x 5 - fwht8 x 6 + fwht8 x 7) := rfl
    rw [h3, e0, e1, e2, e3, e4, e5, e6, e7]; simp only [fwht4_0, fwht4_1, fwht4_2, fwht4_3, l0, l1, l2, l3, r0, r1, r2, r3]; omega
  | ⟨4, _⟩ =>
    change fwht8 (fwht8 x) 4 = 8 * x 4
    have h4 : fwht8 (fwht8 x) 4 =
        (fwht8 x 0 + fwht8 x 1 + fwht8 x 2 + fwht8 x 3) -
        (fwht8 x 4 + fwht8 x 5 + fwht8 x 6 + fwht8 x 7) := rfl
    rw [h4, e0, e1, e2, e3, e4, e5, e6, e7]; simp only [fwht4_0, fwht4_1, fwht4_2, fwht4_3, l0, l1, l2, l3, r0, r1, r2, r3]; omega
  | ⟨5, _⟩ =>
    change fwht8 (fwht8 x) 5 = 8 * x 5
    have h5 : fwht8 (fwht8 x) 5 =
        (fwht8 x 0 - fwht8 x 1 + fwht8 x 2 - fwht8 x 3) -
        (fwht8 x 4 - fwht8 x 5 + fwht8 x 6 - fwht8 x 7) := rfl
    rw [h5, e0, e1, e2, e3, e4, e5, e6, e7]; simp only [fwht4_0, fwht4_1, fwht4_2, fwht4_3, l0, l1, l2, l3, r0, r1, r2, r3]; omega
  | ⟨6, _⟩ =>
    change fwht8 (fwht8 x) 6 = 8 * x 6
    have h6 : fwht8 (fwht8 x) 6 =
        (fwht8 x 0 + fwht8 x 1 - fwht8 x 2 - fwht8 x 3) -
        (fwht8 x 4 + fwht8 x 5 - fwht8 x 6 - fwht8 x 7) := rfl
    rw [h6, e0, e1, e2, e3, e4, e5, e6, e7]; simp only [fwht4_0, fwht4_1, fwht4_2, fwht4_3, l0, l1, l2, l3, r0, r1, r2, r3]; omega
  | ⟨7, _⟩ =>
    change fwht8 (fwht8 x) 7 = 8 * x 7
    have h7 : fwht8 (fwht8 x) 7 =
        (fwht8 x 0 - fwht8 x 1 - fwht8 x 2 + fwht8 x 3) -
        (fwht8 x 4 - fwht8 x 5 - fwht8 x 6 + fwht8 x 7) := rfl
    rw [h7, e0, e1, e2, e3, e4, e5, e6, e7]; simp only [fwht4_0, fwht4_1, fwht4_2, fwht4_3, l0, l1, l2, l3, r0, r1, r2, r3]; omega

/-- Parseval / orthogonal energy conservation for `H_4` (`‖H_4 x‖² = 4 ‖x‖²`). -/
theorem fwht4_parseval (x : Fin 4 → Int) :
    sumSq4 (fwht4 x) = 4 * sumSq4 x := by
  simp only [sumSq4, fwht4_0, fwht4_1, fwht4_2, fwht4_3]
  have h02 := sq_add_sub (x 0 + x 1) (x 2 + x 3)
  have h13 := sq_add_sub (x 0 - x 1) (x 2 - x 3)
  have h01 := sq_add_sub (x 0) (x 1)
  have h23 := sq_add_sub (x 2) (x 3)
  have heq0 : x 0 + x 1 + x 2 + x 3 = (x 0 + x 1) + (x 2 + x 3) := by omega
  have heq2 : x 0 + x 1 - x 2 - x 3 = (x 0 + x 1) - (x 2 + x 3) := by omega
  have heq1 : x 0 - x 1 + x 2 - x 3 = (x 0 - x 1) + (x 2 - x 3) := by omega
  have heq3 : x 0 - x 1 - x 2 + x 3 = (x 0 - x 1) - (x 2 - x 3) := by omega
  rw [heq0, heq1, heq2, heq3]
  omega

/-- Parseval / orthogonal energy conservation for `H_8` (`‖H_8 x‖² = 8 ‖x‖²`). -/
theorem fwht8_parseval (x : Fin 8 → Int) :
    sumSq8 (fwht8 x) = 8 * sumSq8 x := by
  let lo : Fin 4 → Int := fun j => x ⟨j.val, by omega⟩
  let hi : Fin 4 → Int := fun j => x ⟨j.val + 4, by omega⟩
  have hlo : sumSq4 (fwht4 lo) = 4 * sumSq4 lo := fwht4_parseval lo
  have hhi : sumSq4 (fwht4 hi) = 4 * sumSq4 hi := fwht4_parseval hi
  have e0 : fwht8 x 0 = fwht4 lo 0 + fwht4 hi 0 := rfl
  have e1 : fwht8 x 1 = fwht4 lo 1 + fwht4 hi 1 := rfl
  have e2 : fwht8 x 2 = fwht4 lo 2 + fwht4 hi 2 := rfl
  have e3 : fwht8 x 3 = fwht4 lo 3 + fwht4 hi 3 := rfl
  have e4 : fwht8 x 4 = fwht4 lo 0 - fwht4 hi 0 := rfl
  have e5 : fwht8 x 5 = fwht4 lo 1 - fwht4 hi 1 := rfl
  have e6 : fwht8 x 6 = fwht4 lo 2 - fwht4 hi 2 := rfl
  have e7 : fwht8 x 7 = fwht4 lo 3 - fwht4 hi 3 := rfl
  have l0 : lo 0 = x 0 := rfl
  have l1 : lo 1 = x 1 := rfl
  have l2 : lo 2 = x 2 := rfl
  have l3 : lo 3 = x 3 := rfl
  have r0 : hi 0 = x 4 := rfl
  have r1 : hi 1 = x 5 := rfl
  have r2 : hi 2 = x 6 := rfl
  have r3 : hi 3 = x 7 := rfl
  have hp0 := sq_add_sub (fwht4 lo 0) (fwht4 hi 0)
  have hp1 := sq_add_sub (fwht4 lo 1) (fwht4 hi 1)
  have hp2 := sq_add_sub (fwht4 lo 2) (fwht4 hi 2)
  have hp3 := sq_add_sub (fwht4 lo 3) (fwht4 hi 3)
  simp only [sumSq8, e0, e1, e2, e3, e4, e5, e6, e7]
  simp only [sumSq4, l0, l1, l2, l3, r0, r1, r2, r3] at hlo hhi
  omega

/-- Outlier spreading: a single coordinate spike `(M, 0, 0, 0)` spreads uniformly across all 4 lanes. -/
theorem hadamard_spreads_spike4 (M : Int) (i : Fin 4) :
    fwht4 (fun j => if j.val = 0 then M else 0) i = M := by
  match i with
  | ⟨0, _⟩ => simp only [fwht4]; omega
  | ⟨1, _⟩ => simp only [fwht4]; omega
  | ⟨2, _⟩ => simp only [fwht4]; omega
  | ⟨3, _⟩ => simp only [fwht4]; omega

/--
MoE Top-K router pair stability: if full-precision gate logits satisfy margin
`s_hi - s_lo > 2 * eps` and both quantized logits stay within `[-eps, eps]`,
then quantization preserves the routing order (`q_hi > q_lo`).
-/
theorem router_pair_order_preserved
    (s_hi s_lo q_hi q_lo eps : Int)
    (hmargin : s_hi - s_lo > 2 * eps)
    (hhi : -eps ≤ q_hi - s_hi ∧ q_hi - s_hi ≤ eps)
    (hlo : -eps ≤ q_lo - s_lo ∧ q_lo - s_lo ≤ eps) :
    q_hi > q_lo := by
  omega

end OpenQuantum.Kernels
