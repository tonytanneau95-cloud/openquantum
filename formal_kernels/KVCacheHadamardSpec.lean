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
# Formal Hadamard KV-Cache Attention Inner-Product Spec (`KVCacheHadamardSpec`)

Standalone pure-Lean 4 (`Init` only, zero Mathlib) specification of standard orthogonal
inner-product invariance for Walsh-Hadamard and two-stage randomized Hadamard transforms
(QuaRot / SpinQuant / FJLT family), additive integer dot-product error bounds, and
byte-size inequalities for Group-64 K2/V4 vs K8/V4 KV layouts.

Scope note:
- These theorems verify exact integer linear-algebraic invariants and byte arithmetic only.
- They do **not** bound real floating-point 2-bit quantization distortion or softmax/perplexity
  degradation on an LLM, which must be measured empirically (e.g., WikiText-2 perplexity,
  GSM8K, HumanEval, and long-context retrieval).
- `clifford_k2_256k_fits_l2_32mb` applies strictly to a **single KV head of a single layer**
  (`262144 * 80 = 20.97 MB < 32 MB`); `clifford_k2_256k_two_kv_heads_exceeds_l2_32mb`
  explicitly records that even 2 KV heads of 1 layer (`41.94 MB`) already exceed a 32 MB L2 cache.
-/

namespace OpenQuantum.Kernels

private theorem dot_add_sub (a b c d : Int) :
    (a + b) * (c + d) + (a - b) * (c - d) = 2 * (a * c + b * d) := by
  simp only [Int.mul_add, Int.add_mul, Int.mul_sub, Int.sub_mul]
  omega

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

private theorem sign_prod_eq (s q k : Int) (hs : s * s = 1) :
    (s * q) * (s * k) = q * k := by
  calc
    (s * q) * (s * k) = s * (q * (s * k)) := Int.mul_assoc s q (s * k)
    _ = s * ((s * k) * q) := by rw [Int.mul_comm q (s * k)]
    _ = s * (s * (k * q)) := by rw [Int.mul_assoc s k q]
    _ = (s * s) * (k * q) := (Int.mul_assoc s s (k * q)).symm
    _ = 1 * (k * q) := by rw [hs]
    _ = k * q := Int.one_mul (k * q)
    _ = q * k := Int.mul_comm k q

/-- Unnormalized 4-point Walsh-Hadamard transform (`H_4 x`) for KV-cache blocks. -/
def fwht4Kv (x : Fin 4 → Int) (i : Fin 4) : Int :=
  match i.val with
  | 0 => x 0 + x 1 + x 2 + x 3
  | 1 => x 0 - x 1 + x 2 - x 3
  | 2 => x 0 + x 1 - x 2 - x 3
  | _ => x 0 - x 1 - x 2 + x 3

private theorem fwht4Kv_0 (x : Fin 4 → Int) : fwht4Kv x 0 = x 0 + x 1 + x 2 + x 3 := rfl
private theorem fwht4Kv_1 (x : Fin 4 → Int) : fwht4Kv x 1 = x 0 - x 1 + x 2 - x 3 := rfl
private theorem fwht4Kv_2 (x : Fin 4 → Int) : fwht4Kv x 2 = x 0 + x 1 - x 2 - x 3 := rfl
private theorem fwht4Kv_3 (x : Fin 4 → Int) : fwht4Kv x 3 = x 0 - x 1 - x 2 + x 3 := rfl

/-- Unnormalized 8-point Walsh-Hadamard transform (`H_8 = H_2 ⊗ H_4`) for KV-cache blocks. -/
def fwht8Kv (x : Fin 8 → Int) (i : Fin 8) : Int :=
  let lo : Fin 4 → Int := fun j => x ⟨j.val, by omega⟩
  let hi : Fin 4 → Int := fun j => x ⟨j.val + 4, by omega⟩
  let a := fwht4Kv lo ⟨i.val % 4, Nat.mod_lt _ (by decide)⟩
  let b := fwht4Kv hi ⟨i.val % 4, Nat.mod_lt _ (by decide)⟩
  if i.val < 4 then a + b else a - b

/-- 4-lane exact integer attention inner product. -/
def dot4 (q k : Fin 4 → Int) : Int :=
  q 0 * k 0 + q 1 * k 1 + q 2 * k 2 + q 3 * k 3

/-- 8-lane exact integer attention inner product. -/
def dot8 (q k : Fin 8 → Int) : Int :=
  q 0 * k 0 + q 1 * k 1 + q 2 * k 2 + q 3 * k 3 +
  q 4 * k 4 + q 5 * k 5 + q 6 * k 6 + q 7 * k 7

/--
Attention dot-product invariance under 4-point Hadamard rotation:
computing `(H_4 q) · (H_4 k)` in the rotated domain yields `4 * (q · k)` without inverse transforms.
-/
theorem dot4_fwht4_invariant (q k : Fin 4 → Int) :
    dot4 (fwht4Kv q) (fwht4Kv k) = 4 * dot4 q k := by
  simp only [dot4, fwht4Kv_0, fwht4Kv_1, fwht4Kv_2, fwht4Kv_3]
  have h02 := dot_add_sub (q 0 + q 1) (q 2 + q 3) (k 0 + k 1) (k 2 + k 3)
  have h13 := dot_add_sub (q 0 - q 1) (q 2 - q 3) (k 0 - k 1) (k 2 - k 3)
  have h01 := dot_add_sub (q 0) (q 1) (k 0) (k 1)
  have h23 := dot_add_sub (q 2) (q 3) (k 2) (k 3)
  have hq0 : q 0 + q 1 + q 2 + q 3 = (q 0 + q 1) + (q 2 + q 3) := by omega
  have hq2 : q 0 + q 1 - q 2 - q 3 = (q 0 + q 1) - (q 2 + q 3) := by omega
  have hq1 : q 0 - q 1 + q 2 - q 3 = (q 0 - q 1) + (q 2 - q 3) := by omega
  have hq3 : q 0 - q 1 - q 2 + q 3 = (q 0 - q 1) - (q 2 - q 3) := by omega
  have hk0 : k 0 + k 1 + k 2 + k 3 = (k 0 + k 1) + (k 2 + k 3) := by omega
  have hk2 : k 0 + k 1 - k 2 - k 3 = (k 0 + k 1) - (k 2 + k 3) := by omega
  have hk1 : k 0 - k 1 + k 2 - k 3 = (k 0 - k 1) + (k 2 - k 3) := by omega
  have hk3 : k 0 - k 1 - k 2 + k 3 = (k 0 - k 1) - (k 2 - k 3) := by omega
  rw [hq0, hq1, hq2, hq3, hk0, hk1, hk2, hk3]
  omega

/--
Attention dot-product invariance under 8-point Hadamard rotation:
computing `(H_8 q) · (H_8 k)` yields `8 * (q · k)`, eliminating runtime inverse FWHT on KV-cache keys.
-/
theorem dot8_fwht8_invariant (q k : Fin 8 → Int) :
    dot8 (fwht8Kv q) (fwht8Kv k) = 8 * dot8 q k := by
  let qlo : Fin 4 → Int := fun j => q ⟨j.val, by omega⟩
  let qhi : Fin 4 → Int := fun j => q ⟨j.val + 4, by omega⟩
  let klo : Fin 4 → Int := fun j => k ⟨j.val, by omega⟩
  let khi : Fin 4 → Int := fun j => k ⟨j.val + 4, by omega⟩
  have hlo : dot4 (fwht4Kv qlo) (fwht4Kv klo) = 4 * dot4 qlo klo := dot4_fwht4_invariant qlo klo
  have hhi : dot4 (fwht4Kv qhi) (fwht4Kv khi) = 4 * dot4 qhi khi := dot4_fwht4_invariant qhi khi
  have qe0 : fwht8Kv q 0 = fwht4Kv qlo 0 + fwht4Kv qhi 0 := rfl
  have qe1 : fwht8Kv q 1 = fwht4Kv qlo 1 + fwht4Kv qhi 1 := rfl
  have qe2 : fwht8Kv q 2 = fwht4Kv qlo 2 + fwht4Kv qhi 2 := rfl
  have qe3 : fwht8Kv q 3 = fwht4Kv qlo 3 + fwht4Kv qhi 3 := rfl
  have qe4 : fwht8Kv q 4 = fwht4Kv qlo 0 - fwht4Kv qhi 0 := rfl
  have qe5 : fwht8Kv q 5 = fwht4Kv qlo 1 - fwht4Kv qhi 1 := rfl
  have qe6 : fwht8Kv q 6 = fwht4Kv qlo 2 - fwht4Kv qhi 2 := rfl
  have qe7 : fwht8Kv q 7 = fwht4Kv qlo 3 - fwht4Kv qhi 3 := rfl
  have ke0 : fwht8Kv k 0 = fwht4Kv klo 0 + fwht4Kv khi 0 := rfl
  have ke1 : fwht8Kv k 1 = fwht4Kv klo 1 + fwht4Kv khi 1 := rfl
  have ke2 : fwht8Kv k 2 = fwht4Kv klo 2 + fwht4Kv khi 2 := rfl
  have ke3 : fwht8Kv k 3 = fwht4Kv klo 3 + fwht4Kv khi 3 := rfl
  have ke4 : fwht8Kv k 4 = fwht4Kv klo 0 - fwht4Kv khi 0 := rfl
  have ke5 : fwht8Kv k 5 = fwht4Kv klo 1 - fwht4Kv khi 1 := rfl
  have ke6 : fwht8Kv k 6 = fwht4Kv klo 2 - fwht4Kv khi 2 := rfl
  have ke7 : fwht8Kv k 7 = fwht4Kv klo 3 - fwht4Kv khi 3 := rfl
  have ql0 : qlo 0 = q 0 := rfl
  have ql1 : qlo 1 = q 1 := rfl
  have ql2 : qlo 2 = q 2 := rfl
  have ql3 : qlo 3 = q 3 := rfl
  have qh0 : qhi 0 = q 4 := rfl
  have qh1 : qhi 1 = q 5 := rfl
  have qh2 : qhi 2 = q 6 := rfl
  have qh3 : qhi 3 = q 7 := rfl
  have kl0 : klo 0 = k 0 := rfl
  have kl1 : klo 1 = k 1 := rfl
  have kl2 : klo 2 = k 2 := rfl
  have kl3 : klo 3 = k 3 := rfl
  have kh0 : khi 0 = k 4 := rfl
  have kh1 : khi 1 = k 5 := rfl
  have kh2 : khi 2 = k 6 := rfl
  have kh3 : khi 3 = k 7 := rfl
  have hp0 := dot_add_sub (fwht4Kv qlo 0) (fwht4Kv qhi 0) (fwht4Kv klo 0) (fwht4Kv khi 0)
  have hp1 := dot_add_sub (fwht4Kv qlo 1) (fwht4Kv qhi 1) (fwht4Kv klo 1) (fwht4Kv khi 1)
  have hp2 := dot_add_sub (fwht4Kv qlo 2) (fwht4Kv qhi 2) (fwht4Kv klo 2) (fwht4Kv khi 2)
  have hp3 := dot_add_sub (fwht4Kv qlo 3) (fwht4Kv qhi 3) (fwht4Kv klo 3) (fwht4Kv khi 3)
  simp only [dot8, qe0, qe1, qe2, qe3, qe4, qe5, qe6, qe7, ke0, ke1, ke2, ke3, ke4, ke5, ke6, ke7]
  simp only [dot4, ql0, ql1, ql2, ql3, qh0, qh1, qh2, qh3, kl0, kl1, kl2, kl3, kh0, kh1, kh2, kh3] at hlo hhi
  omega

/--
Worst-case additive integer dot-product error bound after per-coordinate key perturbation `±eps`
when query coordinates stay within `[-Qmax, Qmax]`.
-/
theorem dot4_quant_error_bound
    (q k dq : Fin 4 → Int)
    (Qmax eps : Int)
    (hQ : 0 ≤ Qmax)
    (hE : 0 ≤ eps)
    (hq : ∀ i : Fin 4, -Qmax ≤ q i ∧ q i ≤ Qmax)
    (he : ∀ i : Fin 4, -eps ≤ dq i - k i ∧ dq i - k i ≤ eps) :
    -(4 * Qmax * eps) ≤ dot4 q dq - dot4 q k ∧
      dot4 q dq - dot4 q k ≤ 4 * Qmax * eps := by
  have hterm : ∀ i : Fin 4,
      -(Qmax * eps) ≤ q i * (dq i - k i) ∧ q i * (dq i - k i) ≤ Qmax * eps := by
    intro i
    have _ := hQ
    exact int_mul_bounds hE (hq i) (he i)
  have h0 := hterm 0
  have h1 := hterm 1
  have h2 := hterm 2
  have h3 := hterm 3
  have hdiff : dot4 q dq - dot4 q k =
      q 0 * (dq 0 - k 0) + q 1 * (dq 1 - k 1) +
      q 2 * (dq 2 - k 2) + q 3 * (dq 3 - k 3) := by
    simp only [dot4, Int.mul_sub]
    omega
  have hassoc : 4 * Qmax * eps = 4 * (Qmax * eps) := Int.mul_assoc 4 Qmax eps
  rw [hdiff, hassoc]
  omega

/--
Simple additive margin check: if a target score outscores a competitor by `> 2 * bound`
and both perturbed scores stay within `±bound`, top-1 ordering is preserved.
-/
theorem attention_argmax_preserved
    (s_best s_other q_best q_other bound : Int)
    (hmargin : s_best - s_other > 2 * bound)
    (hb : -bound ≤ q_best - s_best ∧ q_best - s_best ≤ bound)
    (ho : -bound ≤ q_other - s_other ∧ q_other - s_other ≤ bound) :
    q_best > q_other := by
  omega

/-- Diagonal `±1` Rademacher sign flip `s i * x i` on 4 lanes. -/
def signDiag4 (s x : Fin 4 → Int) (i : Fin 4) : Int :=
  s i * x i

/--
Diagonal sign flips preserve the 4-lane dot product whenever `s i * s i = 1` (`s i ∈ {-1, 1}`).
-/
theorem dot4_signDiag4_invariant
    (s q k : Fin 4 → Int)
    (hs : ∀ i : Fin 4, s i * s i = 1) :
    dot4 (signDiag4 s q) (signDiag4 s k) = dot4 q k := by
  simp only [dot4, signDiag4]
  rw [sign_prod_eq (s 0) (q 0) (k 0) (hs 0)]
  rw [sign_prod_eq (s 1) (q 1) (k 1) (hs 1)]
  rw [sign_prod_eq (s 2) (q 2) (k 2) (hs 2)]
  rw [sign_prod_eq (s 3) (q 3) (k 3) (hs 3)]

/--
Two-stage randomized Walsh-Hadamard rotation `H_4 ∘ D_2 ∘ H_4 ∘ D_1` (QuaRot/FJLT family).
-/
def doubleClifford4 (s1 s2 x : Fin 4 → Int) : Fin 4 → Int :=
  fwht4Kv (signDiag4 s2 (fwht4Kv (signDiag4 s1 x)))

/--
Exact integer inner-product invariance of two-stage signed Walsh-Hadamard composition:
`(H_4 · D_2 · H_4 · D_1 q) · (H_4 · D_2 · H_4 · D_1 k) = 16 * (q · k)`.
-/
theorem dot4_double_clifford_invariant
    (s1 s2 q k : Fin 4 → Int)
    (hs1 : ∀ i : Fin 4, s1 i * s1 i = 1)
    (hs2 : ∀ i : Fin 4, s2 i * s2 i = 1) :
    dot4 (doubleClifford4 s1 s2 q) (doubleClifford4 s1 s2 k) = 16 * dot4 q k := by
  unfold doubleClifford4
  rw [dot4_fwht4_invariant]
  rw [dot4_signDiag4_invariant s2 _ _ hs2]
  rw [dot4_fwht4_invariant]
  rw [dot4_signDiag4_invariant s1 _ _ hs1]
  omega

/-- Byte budget comparison per 256-dim KV head: Group-64 K2/V4 (224 B) < stock K8/V4 (480 B) and K2/V2 (160 B) < K2/V4 (224 B). -/
theorem clifford_k2v4_bytes_strictly_smaller :
    80 + 144 < 288 + 192 ∧ 80 + 80 < 80 + 144 := by
  decide

/--
Per single KV head of a single attention layer at 256k tokens (`262144`), 2-bit Group-64 keys
(`80 B/head`) occupy `20.97 MB < 32 MB`.
WARNING: This is strictly per 1 KV head of 1 layer — NOT the whole model.
-/
theorem clifford_k2_256k_fits_l2_32mb :
    262144 * 80 < 33554432 := by
  decide

/--
Explicit multi-head reality check: even 2 KV heads of a single layer at 256k tokens
(`41.94 MB`) already exceed a 32 MB GPU L2 cache.
-/
theorem clifford_k2_256k_two_kv_heads_exceeds_l2_32mb :
    262144 * 80 * 2 > 33554432 := by
  decide

end OpenQuantum.Kernels
