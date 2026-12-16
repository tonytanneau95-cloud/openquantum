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
# Formal 252k Context + Q8_0 Budget & Bilinear Error Spec (`KV252kBudgetSpec`)

Standalone pure-Lean 4 (`Init` only, zero Mathlib) arithmetic budget specification proving:
1. Uncompressed `FP16` 252k KV-cache (`~8780 MB`) + `Q8_0` dense weights (`~3800 MB`)
   mathematically overflows a 12 GB VRAM budget (`11200 MB`) with zero MoE expert slots.
2. `>= 4x` KV-cache compression recovers enough VRAM headroom to guarantee at least
   `40` `Q8_0` MoE expert slots (`<= 130 MB` each) inside the same 12 GB budget.
3. Exact bilinear integer error bound `(qw * qk - w * k)` and token partition conservation.
-/

namespace OpenQuantum.Kernels

private theorem int_mul_bounds {x y A B : Int}
    (hB : 0 ≤ B)
    (hx : -A ≤ x ∧ x ≤ A) (hy : -B ≤ y ∧ y ≤ B) :
    -(A * B) ≤ x * y ∧ x * y ≤ A * B := by
  have hx1 := hx.1
  have hx2 := hx.2
  have hy1 := hy.1
  have hy2 := hy.2
  by_cases hxp : 0 ≤ x
  · have h1 : x * (-B) ≤ x * y := Int.mul_le_mul_of_nonneg_left hy1 hxp
    have h2 : x * y ≤ x * B := Int.mul_le_mul_of_nonneg_left hy2 hxp
    have h3 : x * B ≤ A * B := Int.mul_le_mul_of_nonneg_right hx2 hB
    have hmul1 : x * (-B) = -(x * B) := Int.mul_neg x B
    omega
  · have hxn : 0 ≤ -x := by omega
    have h1 : (-x) * (-B) ≤ (-x) * y := Int.mul_le_mul_of_nonneg_left hy1 hxn
    have h2 : (-x) * y ≤ (-x) * B := Int.mul_le_mul_of_nonneg_left hy2 hxn
    have h3 : (-x) * B ≤ A * B := by
      have hle : -x ≤ A := by omega
      exact Int.mul_le_mul_of_nonneg_right hle hB
    have hmul1 : (-x) * (-B) = x * B := Int.neg_mul_neg x B
    have hmul2 : (-x) * y = -(x * y) := Int.neg_mul x y
    have hmul3 : (-x) * B = -(x * B) := Int.neg_mul x B
    omega

/-- Total tokens accounted for across the 5 hybrid KV tiers. -/
def totalCtxPartition (sink recent heavy middle evicted : Nat) : Nat :=
  sink + recent + heavy + middle + evicted

/-- Total VRAM footprint in MB for fixed dense weights, KV-cache, and MoE expert slots. -/
def totalVramMb (denseMb kvMb expertSlots slotMb : Nat) : Nat :=
  denseMb + kvMb + expertSlots * slotMb

/-- Proof that FP16 252k context + Q8_0 dense weights overflows 12 GB VRAM even with 0 MoE experts. -/
theorem fp16_252k_q8_overflows_12gb :
    totalVramMb 3800 8780 0 130 > 11200 := by
  decide

/--
Proof that `>= 4x` KV compression (`4 * kvCompMb ≤ kvFp16Mb`) recovers enough
VRAM headroom inside 12 GB (`11200 MB`) for at least `40` `Q8_0` MoE expert slots.
-/
theorem hadamard_kv_unlocks_q8_experts
    (denseMb kvFp16Mb kvCompMb vramCapMb slotMb : Nat)
    (hd : denseMb ≤ 3800)
    (hkf : kvFp16Mb ≤ 8800)
    (hcomp : 4 * kvCompMb ≤ kvFp16Mb)
    (hcap : 11200 ≤ vramCapMb)
    (hslot : slotMb ≤ 130) :
    totalVramMb denseMb kvCompMb 40 slotMb ≤ vramCapMb := by
  have hk : kvCompMb ≤ 2200 := by omega
  have hs : 40 * slotMb ≤ 5200 := by omega
  simp only [totalVramMb]
  omega

/--
Exact bilinear integer error bound when combining perturbed weights (`|qw - w| ≤ ew`)
with perturbed KV entries (`|qk - k| ≤ ek`).
-/
theorem q8_weights_plus_hadamard_kv_error_bound
    (w qw k qk ew ek Wmax Kmax : Int)
    (hw_b : -Wmax ≤ w ∧ w ≤ Wmax)
    (hk_b : -Kmax ≤ k ∧ k ≤ Kmax)
    (hew_nonneg : 0 ≤ ew)
    (hek_nonneg : 0 ≤ ek)
    (hew : -ew ≤ qw - w ∧ qw - w ≤ ew)
    (hek : -ek ≤ qk - k ∧ qk - k ≤ ek) :
    -(Wmax * ek + Kmax * ew + ew * ek) ≤ qw * qk - w * k ∧
      qw * qk - w * k ≤ Wmax * ek + Kmax * ew + ew * ek := by
  have h1 := int_mul_bounds hek_nonneg hw_b hek
  have h2 := int_mul_bounds hew_nonneg hk_b hew
  have h3 := int_mul_bounds hek_nonneg hew hek
  have hcomm1 : (qw - w) * k = k * (qw - w) := Int.mul_comm (qw - w) k
  have hsplit : qw * qk - w * k = w * (qk - k) + k * (qw - w) + (qw - w) * (qk - k) := by
    rw [← hcomm1]
    simp only [Int.mul_sub, Int.sub_mul]
    omega
  rw [hsplit]
  omega

/-- Token conservation across `sink`, `recent`, `heavy`, `middle`, and `evicted` sets. -/
theorem paged_kv_252k_conservation
    (sink recent heavy middle evicted total : Nat)
    (h : sink + recent + heavy + middle + evicted = total) :
    totalCtxPartition sink recent heavy middle evicted = total := by
  unfold totalCtxPartition
  exact h

end OpenQuantum.Kernels
