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
# Formal 3-Bit Dequantization Kernel Specification (`Dequant3BitSpec`)

Standalone pure-Lean 4 (`Init` only, zero Mathlib) fixed-point / `BitVec` specification
proving bit-packing equivalence and integer overflow bounds for compact 3-bit weight
unpacking kernels.

Each 32-bit word packs 8 biased 3-bit lanes (`0..7` representing signed `w ∈ [-4, 3]`)
into bits `[0..23]`, paired with an 8-bit group scale (`scale ∈ [0, 255]`) and sign bit.
Note: these theorems prove exact integer bit-manipulation and accumulator bounds only;
model quality under low-bit quantization must be evaluated empirically.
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

/-- Pack 8 biased 3-bit weights (`0..7`) into the low 24 bits of a `BitVec 32`. -/
def pack8U3 (lanes : Fin 8 → Fin 8) : BitVec 32 :=
  (BitVec.ofNat 32 (lanes 0).val) |||
  ((BitVec.ofNat 32 (lanes 1).val) <<< 3) |||
  ((BitVec.ofNat 32 (lanes 2).val) <<< 6) |||
  ((BitVec.ofNat 32 (lanes 3).val) <<< 9) |||
  ((BitVec.ofNat 32 (lanes 4).val) <<< 12) |||
  ((BitVec.ofNat 32 (lanes 5).val) <<< 15) |||
  ((BitVec.ofNat 32 (lanes 6).val) <<< 18) |||
  ((BitVec.ofNat 32 (lanes 7).val) <<< 21)

/-- Reference mathematical specification for unpacking 3-bit biased lane `lane`. -/
def decodeLaneRef (word : BitVec 32) (lane : Fin 8) : Int :=
  (((word.toNat >>> (3 * lane.val)) % 8 : Nat) : Int) - 4

/-- Fast bitmask-and-shift hardware kernel matching CUDA `(word >> (3 * lane)) & 7`. -/
def decodeLaneFast (word : BitVec 32) (lane : Fin 8) : Int :=
  (((word >>> (3 * lane.val)) &&& 7#32).toNat : Int) - 4

/-- Apply packed sign-rotation bit (`true` negates the decoded integer). -/
def applySign (signBit : Bool) (x : Int) : Int :=
  if signBit then -x else x

/-- Signed scaled integer dequantization (no float rounding ambiguity). -/
def dequantScaled (word : BitVec 32) (lane : Fin 8) (scale : Fin 256) (signBit : Bool) : Int :=
  applySign signBit (decodeLaneFast word lane * (scale.val : Int))

/-- 8-lane integer dot product with `int8` activations (`a ∈ [-128, 127]`). -/
def dot8Scaled
    (word : BitVec 32)
    (scale : Fin 256)
    (signBits : Fin 8 → Bool)
    (acts : Fin 8 → Int) : Int :=
  (dequantScaled word 0 scale (signBits 0)) * (acts 0) +
  (dequantScaled word 1 scale (signBits 1)) * (acts 1) +
  (dequantScaled word 2 scale (signBits 2)) * (acts 2) +
  (dequantScaled word 3 scale (signBits 3)) * (acts 3) +
  (dequantScaled word 4 scale (signBits 4)) * (acts 4) +
  (dequantScaled word 5 scale (signBits 5)) * (acts 5) +
  (dequantScaled word 6 scale (signBits 6)) * (acts 6) +
  (dequantScaled word 7 scale (signBits 7)) * (acts 7)

theorem decodeLaneFast_eq_ref (word : BitVec 32) (lane : Fin 8) :
    decodeLaneFast word lane = decodeLaneRef word lane := by
  simp only [decodeLaneFast, decodeLaneRef]
  have hmask : ((word >>> (3 * lane.val)) &&& 7#32).toNat = (word.toNat >>> (3 * lane.val)) % 8 := by
    rw [BitVec.toNat_and, BitVec.toNat_ushiftRight]
    have h7 : (7#32).toNat = 2 ^ 3 - 1 := by decide
    rw [h7, Nat.and_two_pow_sub_one_eq_mod]
  rw [hmask]

theorem decodeLaneFast_bounds (word : BitVec 32) (lane : Fin 8) :
    -4 ≤ decodeLaneFast word lane ∧ decodeLaneFast word lane ≤ 3 := by
  rw [decodeLaneFast_eq_ref, decodeLaneRef]
  have hlt : (word.toNat >>> (3 * lane.val)) % 8 < 8 := Nat.mod_lt _ (by decide)
  omega

theorem dequantScaled_bounds (word : BitVec 32) (lane : Fin 8) (scale : Fin 256) (signBit : Bool) :
    -1020 ≤ dequantScaled word lane scale signBit ∧
      dequantScaled word lane scale signBit ≤ 1020 := by
  have ⟨hw_lo, hw_hi⟩ := decodeLaneFast_bounds word lane
  have hs_lo : (0 : Int) ≤ scale.val := Int.natCast_nonneg _
  have hs_hi : (scale.val : Int) ≤ 255 := by
    have : scale.val < 256 := scale.isLt
    omega
  have hprod_lo : (-4 : Int) * (scale.val : Int) ≤ decodeLaneFast word lane * (scale.val : Int) :=
    Int.mul_le_mul_of_nonneg_right hw_lo hs_lo
  have hprod_hi : decodeLaneFast word lane * (scale.val : Int) ≤ (3 : Int) * (scale.val : Int) :=
    Int.mul_le_mul_of_nonneg_right hw_hi hs_lo
  cases signBit <;> simp [dequantScaled, applySign] <;> omega

theorem dequantScaled_no_int16_overflow
    (word : BitVec 32) (lane : Fin 8) (scale : Fin 256) (signBit : Bool) :
    -32768 ≤ dequantScaled word lane scale signBit ∧
      dequantScaled word lane scale signBit ≤ 32767 := by
  have ⟨hlo, hhi⟩ := dequantScaled_bounds word lane scale signBit
  omega

theorem dot8_no_int32_overflow
    (word : BitVec 32)
    (scale : Fin 256)
    (signBits : Fin 8 → Bool)
    (acts : Fin 8 → Int)
    (hacts : ∀ i : Fin 8, -128 ≤ acts i ∧ acts i ≤ 127) :
    -2147483648 ≤ dot8Scaled word scale signBits acts ∧
      dot8Scaled word scale signBits acts ≤ 2147483647 := by
  have hterm : ∀ i : Fin 8,
      -130560 ≤ dequantScaled word i scale (signBits i) * acts i ∧
        dequantScaled word i scale (signBits i) * acts i ≤ 130560 := by
    intro i
    have hd := dequantScaled_bounds word i scale (signBits i)
    have ⟨ha_lo, ha_hi⟩ := hacts i
    have ha : (-128 : Int) ≤ acts i ∧ acts i ≤ 128 := by omega
    exact int_mul_bounds (A := 1020) (B := 128) (by omega) hd ha
  have h0 := hterm 0
  have h1 := hterm 1
  have h2 := hterm 2
  have h3 := hterm 3
  have h4 := hterm 4
  have h5 := hterm 5
  have h6 := hterm 6
  have h7 := hterm 7
  simp only [dot8Scaled]
  omega

end OpenQuantum.Kernels
