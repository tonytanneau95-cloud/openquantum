"""Stage 19 tests: OpenQuantum v2 Biomimetic Phase 0 (WDDM headroom), Phase 1 (TurboQuant LM3 + Lean 4), Phase 2a (MoE entropy audit)."""

from __future__ import annotations

import json
import random
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import profile_moe_entropy as pme  # noqa: E402


class TestStage19V2Biomimetic(unittest.TestCase):
    def test_lean_turboquant_lloyd3_spec_has_no_sorry_or_axiom(self) -> None:
        lean_path = REPO_ROOT / "formal_kernels" / "TurboQuantLloyd3Spec.lean"
        json_path = REPO_ROOT / "formal_kernels" / "TurboQuantLloyd3Spec.json"
        self.assertTrue(lean_path.is_file())
        self.assertTrue(json_path.is_file())
        src = lean_path.read_text(encoding="utf-8")
        meta = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertNotIn("sorry", src)
        self.assertNotIn("\naxiom ", src)
        self.assertEqual(meta["transform"]["key_bytes_per_head_w256"], 104)
        for thm in meta["theorems"]:
            short = thm.split(".")[-1]
            self.assertIn(f"theorem {short}", src, f"Missing theorem {short}")

    def test_phase0_wddm_and_phase1_turboquant_patches_and_workflow(self) -> None:
        p0 = (REPO_ROOT / "patches" / "magnitude_wddm_8gb_headroom.patch").read_text(encoding="utf-8")
        self.assertIn("OPENQUANTUM_WDDM_RESERVE_MIB", p0)
        self.assertIn("OPENQUANTUM_PREFIX_CACHE_MAX_MIB", p0)
        self.assertIn("wddm_local_cache_reserve(6 * GIB), 512 * MIB", p0)

        p1 = (REPO_ROOT / "patches" / "magnitude_turboquant_lloyd3_sinks.patch").read_text(encoding="utf-8")
        for needle in (
            "AFFINE_KEY_BITS = 3",
            "AFFINE_GROUP = 64",
            "OQ_LM3_C",
            "history_lm3_centroid",
            "history_keywise_group_lm3",
            "chunk_lm3_24",
            "rht_fwht_256_warp",
            "rht_fwht_128_warp",
            "fwht_128_warp",
            "oq_maybe_clifford",
        ):
            self.assertIn(needle, p1, f"Missing {needle} in TurboQuant LM3 patch")

        wf = (REPO_ROOT / ".github" / "workflows" / "build-windows-magnitude.yml").read_text(encoding="utf-8")
        self.assertIn("enable_turboquant_lm3", wf)
        self.assertIn("enable_wddm_8gb_headroom", wf)
        self.assertIn("magnitude_turboquant_lloyd3_sinks.patch", wf)
        self.assertIn("magnitude_wddm_8gb_headroom.patch", wf)
        self.assertIn("openquantum-magnitude-win64-patched-turboquant-lm3", wf)
        self.assertIn("model-planner-inputs.bundle", wf)

    def test_3bit_block_packing_bit_exact_w128_w256_w512(self) -> None:
        rng = random.Random(2026)
        for W in (128, 256, 512):
            E = W // 32
            codes_ref = [rng.randrange(8) for _ in range(W)]
            lane_w0 = []
            lane_w1 = []
            for lane in range(32):
                w0, w1 = 0, 0
                for i in range(E):
                    bit = 3 * i
                    wi, sh = bit // 32, bit % 32
                    c = codes_ref[lane * E + i]
                    if wi == 0:
                        w0 |= (c << sh) & 0xFFFFFFFF
                        if sh > 29:
                            w1 |= c >> (32 - sh)
                    else:
                        w1 |= (c << sh) & 0xFFFFFFFF
                lane_w0.append(w0)
                lane_w1.append(w1)
            row = [0] * (W * 3 // 32)
            for lane in range(32):
                first = lane * E * 3 // 32
                if E == 16:
                    base, sub = lane & ~1, lane & 1
                    a0, a1 = lane_w0[base], lane_w1[base] & 0xFFFF
                    b0, b1 = lane_w0[base + 1], lane_w1[base + 1] & 0xFFFF
                    if sub == 0:
                        row[first] = a0
                    else:
                        row[first] = (a1 | (b0 << 16)) & 0xFFFFFFFF
                        row[first + 1] = ((b0 >> 16) | (b1 << 16)) & 0xFFFFFFFF
                elif E == 8:
                    base, sub = lane & ~3, lane & 3
                    v0, v1, v2, v3 = lane_w0[base : base + 4]
                    if sub == 0:
                        row[first] = (v0 | (v1 << 24)) & 0xFFFFFFFF
                    elif sub == 2:
                        row[first] = ((v1 >> 8) | (v2 << 16)) & 0xFFFFFFFF
                    elif sub == 3:
                        row[first] = ((v2 >> 16) | (v3 << 8)) & 0xFFFFFFFF
                else:
                    base, sub = lane & ~7, lane & 7
                    a0 = lane_w0[base] | (lane_w0[base + 1] << 12)
                    a1 = lane_w0[base + 2] | (lane_w0[base + 3] << 12)
                    a2 = lane_w0[base + 4] | (lane_w0[base + 5] << 12)
                    a3 = lane_w0[base + 6] | (lane_w0[base + 7] << 12)
                    if sub == 0:
                        row[first] = (a0 | (a1 << 24)) & 0xFFFFFFFF
                    elif sub == 3:
                        row[first] = ((a1 >> 8) | (a2 << 16)) & 0xFFFFFFFF
                    elif sub == 6:
                        row[first] = ((a2 >> 16) | (a3 << 8)) & 0xFFFFFFFF

            for g in range(W // 64):
                for half in range(2):
                    w0, w1, w2 = row[6 * g + 3 * half : 6 * g + 3 * half + 3]
                    blks = [
                        w0 & 0xFFFFFF,
                        ((w0 >> 24) | ((w1 & 0xFFFF) << 8)) & 0xFFFFFF,
                        ((w1 >> 16) | ((w2 & 0xFF) << 16)) & 0xFFFFFF,
                        (w2 >> 8) & 0xFFFFFF,
                    ]
                    for bi, bx in enumerate(blks):
                        for i in range(8):
                            self.assertEqual((bx >> (3 * i)) & 7, codes_ref[64 * g + 32 * half + 8 * bi + i])

    def test_fwht_128_double_clifford_is_orthogonal(self) -> None:
        import math

        def fwht_128(vec: list[float], signs: list[float]) -> list[float]:
            v = [x * s for x, s in zip(vec, signs)]
            h = 1
            while h < 128:
                for i in range(0, 128, h * 2):
                    for j in range(i, i + h):
                        a, b = v[j], v[j + h]
                        v[j] = a + b
                        v[j + h] = a - b
                h *= 2
            scale = 1.0 / math.sqrt(128.0)
            return [x * scale for x in v]

        rng = random.Random(128)
        q = [rng.gauss(0.0, 1.0) for _ in range(128)]
        k = [rng.gauss(0.0, 1.0) for _ in range(128)]
        k[7] += 18.0  # outlier channel
        d1 = [1.0 if rng.random() < 0.5 else -1.0 for _ in range(128)]
        d2 = [1.0 if rng.random() < 0.5 else -1.0 for _ in range(128)]
        q_rot = fwht_128(fwht_128(q, d1), d2)
        k_rot = fwht_128(fwht_128(k, d1), d2)
        dot_orig = sum(a * b for a, b in zip(q, k))
        dot_rot = sum(a * b for a, b in zip(q_rot, k_rot))
        self.assertAlmostEqual(dot_orig, dot_rot, places=5)
        self.assertLess(max(abs(x) for x in k_rot), max(abs(x) for x in k) / 3.0)

    def test_branchless_lm3_centroid_matches_table(self) -> None:
        ref = [-2.1519457, -1.3439093, -0.7560053, -0.2450942, 0.2450942, 0.7560053, 1.3439093, 2.1519457]
        for code in range(8):
            pos = (code & 4) != 0
            mag = (code & 3) if pos else (3 - code)
            lo = 0.2450942 if mag == 0 else 0.7560053
            hi = 1.3439093 if mag == 2 else 2.1519457
            a = lo if mag < 2 else hi
            val = a if pos else -a
            self.assertEqual(val, ref[code])

    def test_phase2a_entropy_profiler_and_real_audit_json(self) -> None:
        zeros = bytes(4096)
        self.assertAlmostEqual(pme.shannon_entropy_bytes(zeros), 0.0, places=6)
        self.assertLess(pme.simulated_rans_ratio(zeros), 0.25)

        uniform = bytes(range(256)) * 32
        self.assertAlmostEqual(pme.shannon_entropy_bytes(uniform), 8.0, places=4)
        self.assertGreater(pme.simulated_rans_ratio(uniform), 1.0)

        # IQ4_XS super-block stream splitter (8B header + 128B payload = 136B)
        fake_iq4 = (b"\x01" * 8 + b"\xab" * 128) * 4
        streams = pme.split_superblock_streams(fake_iq4, 23)
        self.assertEqual(len(streams["headers_scales"]), 32)
        self.assertEqual(len(streams["quant_payload"]), 512)

        audit_path = REPO_ROOT / "benchmarks" / "qwen4_iq4xs_moe_entropy_audit.json"
        self.assertTrue(audit_path.is_file())
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        self.assertEqual(audit["audit_type"], "phase2a_moe_entropy_audit")
        self.assertIn(audit["summary"]["verdict"], ("GO_GPU_RANS", "NO_GO_RAW_IQ4XS_SKIP_TO_MYELIN_2B_AND_VQ"))
        self.assertGreater(audit["total_moe_experts_gb"], 10.0)

    def test_stage3_myelin_moe_ple_profile_and_stage4_hippocampus_ablation(self) -> None:
        from openquantum.real_harness2_adapter import parse_file_edits

        edits = parse_file_edits(
            '<file path="context/harness/scripts/summarize.py">print(1)</file>\n'
            '<file path="harness/systemprompt.md">...</file>\n'
            '<file path="harness/systemprompt.md">Keep signed totals.</file>'
        )
        self.assertEqual(edits["scripts/summarize.py"], "print(1)")
        self.assertEqual(edits["systemprompt.md"], "Keep signed totals.")

        myelin_path = REPO_ROOT / "benchmarks" / "qwen4_myelin_moe_ple_profile.json"
        self.assertTrue(myelin_path.is_file())
        myelin = json.loads(myelin_path.read_text(encoding="utf-8"))
        self.assertEqual(myelin["profile_type"], "phase2b_biomimetic_myelin_moe_ple_profile")
        self.assertGreater(myelin["footprint_gib"]["per_layer_token_embd_gib"], 10.0)
        self.assertGreater(myelin["router_pareto_summary"]["mean_session_top20_pct_expert_hits"], 50.0)
        self.assertLess(
            myelin["myelin_scenarios"]["profiles"]["myelin_v1b_layer_asym_compact"]["total_gib"],
            20.0,
        )

        hippo_path = REPO_ROOT / "benchmarks" / "openquantum_v2_hippocampus_kv_ablation.json"
        self.assertTrue(hippo_path.is_file())
        hippo = json.loads(hippo_path.read_text(encoding="utf-8"))
        self.assertEqual(hippo["ablation_type"], "openquantum_v2_hippocampus_and_turboquant_lm3")
        # TurboQuant LM3 must strictly beat Clifford K2 on KL divergence on both W=256 and W=128
        self.assertLess(
            hippo["codec_fidelity_w256_qwen4"]["turboquant_lm3_g64"]["mean_attn_kl"],
            hippo["codec_fidelity_w256_qwen4"]["clifford_k2_g64"]["mean_attn_kl"],
        )
        self.assertLess(
            hippo["codec_fidelity_w128_muse_glimmer"]["turboquant_lm3_g64"]["mean_attn_kl"],
            hippo["codec_fidelity_w128_muse_glimmer"]["clifford_k2_g64"]["mean_attn_kl"],
        )
        self.assertEqual(hippo["hippocampus_page_recall"]["ctx_256k_top64_pages"]["q4_index_needle_recall_pct"], 100.0)
        self.assertLess(
            hippo["memory_budget_matrix"]["qwen4_35b_a3b"]["contexts"]["1048576"]["hippocampus_vram_mb"],
            200.0,
        )


if __name__ == "__main__":
    unittest.main()
