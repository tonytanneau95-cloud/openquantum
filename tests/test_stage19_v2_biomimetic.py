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
            "history_keywise_group_lm3",
            "chunk_lm3_24",
            "rht_fwht_256_warp",
            "oq_maybe_clifford256",
        ):
            self.assertIn(needle, p1, f"Missing {needle} in TurboQuant LM3 patch")

        wf = (REPO_ROOT / ".github" / "workflows" / "build-windows-magnitude.yml").read_text(encoding="utf-8")
        self.assertIn("enable_turboquant_lm3", wf)
        self.assertIn("enable_wddm_8gb_headroom", wf)
        self.assertIn("magnitude_turboquant_lloyd3_sinks.patch", wf)
        self.assertIn("magnitude_wddm_8gb_headroom.patch", wf)
        self.assertIn("openquantum-magnitude-win64-patched-turboquant-lm3", wf)
        self.assertIn("model-planner-inputs.bundle", wf)

    def test_3bit_block_packing_bit_exact_w256_and_w128(self) -> None:
        rng = random.Random(2026)
        for W in (256, 128):
            E = W // 32
            codes_ref = [rng.randrange(8) for _ in range(W)]
            lane_w0 = []
            for lane in range(32):
                p = 0
                for i in range(E):
                    p |= codes_ref[lane * E + i] << (3 * i)
                lane_w0.append(p)
            row = [0] * (W * 3 // 32)
            for lane in range(32):
                first = lane * E * 3 // 32
                if E == 8:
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


if __name__ == "__main__":
    unittest.main()
