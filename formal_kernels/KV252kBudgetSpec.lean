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

Standalone pure-Lean 4 specification proving:
1. Uncompressed `FP16` 252k KV-cache (`~8780 MB`) + `Q8_0` dense weights (`~3800 MB`)
   mathematically overflows a 12 GB VRAM budget (`11200 MB`) with zero MoE expert slots.
2. `>= 4x` Hadamard KV-cache compression recovers enough VRAM to guarantee at least
   `40` `Q8_0` MoE expert slots (`<= 130 MB` each) inside the same 12 GB budget.
3. Exact bilinear error bound `(qw * qk - w * k)` for `Q8_0` weights paired with
   Hadamard-quantized keys/values, plus token partition conservation.
-/

namespace OpenQuantum.Kernels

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
Proof that `>= 4x` Hadamard KV compression (`4 * kvCompMb ≤ kvFp16Mb`) recovers enough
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
Exact bilinear quantization error bound when combining `Q8_0` weights (`|qw - w| ≤ ew`)
with Hadamard-compressed KV entries (`|qk - k| ≤ ek`).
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
  have h1 : -(Wmax * ek) ≤ w * (qk - k) ∧ w * (qk - k) ≤ Wmax * ek := by
    constructor <;> nlinarith
  have h2 : -(Kmax * ew) ≤ k * (qw - w) ∧ k * (qw - w) ≤ Kmax * ew := by
    constructor <;> nlinarith
  have h3 : -(ew * ek) ≤ (qw - w) * (qk - k) ∧ (qw - w) * (qk - k) ≤ ew * ek := by
    constructor <;> nlinarith
  have hsplit : qw * qk - w * k = w * (qk - k) + k * (qw - w) + (qw - w) * (qk - k) := by
    ring
  rw [hsplit]
  omega

/-- Token conservation across `sink`, `recent`, `heavy`, `middle`, and `evicted` sets. -/
theorem paged_kv_252k_conservation
    (sink recent heavy middle evicted total : Nat)
    (h : sink + recent + heavy + middle + evicted = total) :
    totalCtxPartition sink recent heavy middle evicted = total := by
  simpa [totalCtxPartition] using h

end OpenQuantum.Kernels
