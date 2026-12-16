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

Standalone pure-Lean 4 specification bridging `google-deepmind/formal-quantum-computation`
Hadamard orthogonal transform reasoning with low-bit (3-bit / 4-bit) rotated KV-cache
attention (`Q · Kᵀ`), quantized dot-product error bounds, and Needle-in-a-Haystack
attention argmax preservation.
-/

namespace OpenQuantum.Kernels

/-- Unnormalized 4-point Walsh-Hadamard transform (`H_4 x`) for KV-cache blocks. -/
def fwht4Kv (x : Fin 4 → Int) (i : Fin 4) : Int :=
  match i.val with
  | 0 => x 0 + x 1 + x 2 + x 3
  | 1 => x 0 - x 1 + x 2 - x 3
  | 2 => x 0 + x 1 - x 2 - x 3
  | _ => x 0 - x 1 - x 2 + x 3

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
  simp [dot4, fwht4Kv]
  ring

/--
Attention dot-product invariance under 8-point Hadamard rotation:
computing `(H_8 q) · (H_8 k)` yields `8 * (q · k)`, eliminating runtime inverse FWHT on KV-cache keys.
-/
theorem dot8_fwht8_invariant (q k : Fin 8 → Int) :
    dot8 (fwht8Kv q) (fwht8Kv k) = 8 * dot8 q k := by
  simp [dot8, fwht8Kv, fwht4Kv]
  ring

/--
Strict worst-case attention score error bound after per-coordinate key quantization by `±eps`
when rotated query coordinates stay within `[-Qmax, Qmax]`.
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
    have ⟨hq_lo, hq_hi⟩ := hq i
    have ⟨he_lo, he_hi⟩ := he i
    constructor <;> nlinarith
  have h0 := hterm 0
  have h1 := hterm 1
  have h2 := hterm 2
  have h3 := hterm 3
  have hdiff : dot4 q dq - dot4 q k =
      q 0 * (dq 0 - k 0) + q 1 * (dq 1 - k 1) +
      q 2 * (dq 2 - k 2) + q 3 * (dq 3 - k 3) := by
    simp only [dot4]
    ring
  rw [hdiff]
  omega

/--
Needle-in-a-Haystack attention argmax preservation: if the true needle token outscores
competing tokens by `s_best - s_other > 2 * bound`, quantized KV attention retains the exact top-1 token.
-/
theorem attention_argmax_preserved
    (s_best s_other q_best q_other bound : Int)
    (hmargin : s_best - s_other > 2 * bound)
    (hb : -bound ≤ q_best - s_best ∧ q_best - s_best ≤ bound)
    (ho : -bound ≤ q_other - s_other ∧ q_other - s_other ≤ bound) :
    q_best > q_other := by
  omega

/-- Diagonal `±1` Rademacher/Clifford sign flip `s i * x i` on 4 lanes. -/
def signDiag4 (s x : Fin 4 → Int) (i : Fin 4) : Int :=
  s i * x i

/--
Diagonal sign flips preserve the 4-lane dot product whenever `s i * s i = 1` (`s i ∈ {-1, 1}`).
-/
theorem dot4_signDiag4_invariant
    (s q k : Fin 4 → Int)
    (hs : ∀ i : Fin 4, s i * s i = 1) :
    dot4 (signDiag4 s q) (signDiag4 s k) = dot4 q k := by
  have h0 := hs 0
  have h1 := hs 1
  have h2 := hs 2
  have h3 := hs 3
  simp only [dot4, signDiag4]
  calc
    s 0 * q 0 * (s 0 * k 0) + s 1 * q 1 * (s 1 * k 1) +
        s 2 * q 2 * (s 2 * k 2) + s 3 * q 3 * (s 3 * k 3)
      = (s 0 * s 0) * (q 0 * k 0) + (s 1 * s 1) * (q 1 * k 1) +
        (s 2 * s 2) * (q 2 * k 2) + (s 3 * s 3) * (q 3 * k 3) := by ring
    _ = 1 * (q 0 * k 0) + 1 * (q 1 * k 1) + 1 * (q 2 * k 2) + 1 * (q 3 * k 3) := by
        rw [h0, h1, h2, h3]
    _ = q 0 * k 0 + q 1 * k 1 + q 2 * k 2 + q 3 * k 3 := by ring

/--
Two-stage Clifford orthogonal rotation `H_4 ∘ D_2 ∘ H_4 ∘ D_1` eliminating
single-Hadamard Walsh-aligned outliers prior to 2-bit Group-64 quantization.
-/
def doubleClifford4 (s1 s2 x : Fin 4 → Int) : Fin 4 → Int :=
  fwht4Kv (signDiag4 s2 (fwht4Kv (signDiag4 s1 x)))

/--
Exact inner-product invariance of Double-Hadamard Clifford composition:
`(D_1 · H_4 · D_2 · H_4 q) · (D_1 · H_4 · D_2 · H_4 k) = 16 * (q · k)`.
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
  ring

/-- Byte budget comparison per 256-dim KV head: Group-64 K2/V4 (224 B) < stock K8/V4 (480 B) and K2/V2 (160 B) < K2/V4 (224 B). -/
theorem clifford_k2v4_bytes_strictly_smaller :
    80 + 144 < 288 + 192 ∧ 80 + 80 < 80 + 144 := by
  decide

/-- At 256k context tokens (`262144`), 2-bit Group-64 keys (`80 B/head`) occupy `20.97 MB < 32 MB` L2 cache. -/
theorem clifford_k2_256k_fits_l2_32mb :
    262144 * 80 < 33554432 := by
  decide

end OpenQuantum.Kernels
