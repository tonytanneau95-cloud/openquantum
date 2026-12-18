"""Stage 17 tests: portable Vulkan (sm_75/AMD/Intel) + CUDA (sm_80+) Hadamard/Clifford KV patches."""

from __future__ import annotations

import random
import struct
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _uint_bits_to_float(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def _vulkan_unpack_u4_lo(word: int) -> list[float]:
    return [
        _uint_bits_to_float((((word >> shift) & 0x0F) | 0x4B000000)) - 8388608.0
        for shift in (0, 4, 8, 12)
    ]


def _vulkan_unpack_u4_hi(word: int) -> list[float]:
    return [
        _uint_bits_to_float((((word >> shift) & 0x0F) | 0x4B000000)) - 8388608.0
        for shift in (16, 20, 24, 28)
    ]


def _vulkan_unpack_u2_quad(word: int, bit_shift: int) -> list[float]:
    return [
        _uint_bits_to_float((((word >> (bit_shift + off)) & 0x03) | 0x4B000000)) - 8388608.0
        for off in (0, 2, 4, 6)
    ]


def _vulkan_piece_affine_2bit(words: list[int], c: int) -> list[float]:
    """Simulate Vulkan history_piece_affine(b=2) for 8 columns [c, c+8)."""
    word_idx = (c * 2) // 32
    h16 = (words[word_idx] >> ((c * 2) & 31)) & 0xFFFF
    even = [
        _uint_bits_to_float((((h16 >> shift) & 0x03) | 0x4B000000)) - 8388608.0
        for shift in (0, 4, 8, 12)
    ]
    odd = [
        _uint_bits_to_float((((h16 >> shift) & 0x03) | 0x4B000000)) - 8388608.0
        for shift in (2, 6, 10, 14)
    ]
    out: list[float] = []
    for e, o in zip(even, odd):
        out.extend([e, o])
    return out


class TestStage17PortableVulkanCudaPatches(unittest.TestCase):
    def test_k4v4_patch_preserves_cuda_and_adds_vulkan(self) -> None:
        patch = (REPO_ROOT / "patches" / "magnitude_hadamard_rotated_k4v4.patch").read_text(encoding="utf-8")
        # Preserved CUDA sm_80+ support
        for needle in (
            "a/inference/engine/kernels/kernels/attention.seismic",
            "const AFFINE_KEY_BITS = 4",
            "a/inference/engine/kernels/kernels/cuda/lib/attention/attention.cuh",
            "oq_maybe_rht256",
            "rht::fwht_256_warp(v, 42ull, 0u, 0u, 0u, static_cast<unsigned int>(lane));",
            "a/inference/engine/kernels/kernels/cuda/lib/attention/history.cuh",
            "if constexpr (KEY_BITS == 4)",
        ):
            self.assertIn(needle, patch)

        # Added portable Vulkan (sm_75/AMD/Intel) support with exact matching seed
        for needle in (
            "a/inference/engine/kernels/kernels/vulkan/lib/attention/attention.glsl",
            '#include "../core/rht.glsl"',
            "rht_fwht_256_warp(v, 42ul, 0u, 0u, 0u, lane);",
            "a/inference/engine/kernels/kernels/vulkan/lib/attention/history.glsl",
            "SEISMIC_CONST_AFFINE_KEY_BITS == 4 && SEISMIC_CONST_AFFINE_GROUP == 32",
            "history_unpack_u4_lo",
            "history_unpack_u4_hi",
            "HISTORY_STAGE_BYTES",
        ):
            self.assertIn(needle, patch)

    def test_clifford_k2v4_patch_preserves_cuda_cpu_and_adds_vulkan(self) -> None:
        patch = (REPO_ROOT / "patches" / "magnitude_hadamard_clifford_k2v4.patch").read_text(encoding="utf-8")
        # Preserved CUDA sm_80+ and CPU support
        for needle in (
            "const AFFINE_GROUP = 64",
            "const AFFINE_KEY_BITS = 2",
            "a/inference/engine/kernels/kernels/cpu/lib/attention/history.rs",
            "a/inference/engine/kernels/kernels/cuda/lib/attention/attention.cuh",
            "oq_maybe_clifford256",
            "rht::fwht_256_warp(v, 42ull, 0u, 0u, 0u, static_cast<unsigned int>(lane));",
            "rht::fwht_256_warp(v, 1337ull, 1u, 0u, 0u, static_cast<unsigned int>(lane));",
            "a/inference/engine/kernels/kernels/cuda/lib/attention/history.cuh",
            "chunk_2bit_half",
        ):
            self.assertIn(needle, patch)

        # Added portable Vulkan (sm_75/AMD/Intel) Double-Hadamard Clifford support
        for needle in (
            "a/inference/engine/kernels/kernels/vulkan/lib/attention/attention.glsl",
            "rht_fwht_256_warp(v, 42ul, 0u, 0u, 0u, lane);",
            "rht_fwht_256_warp(v, 1337ul, 1u, 0u, 0u, lane);",
            "a/inference/engine/kernels/kernels/vulkan/lib/attention/history.glsl",
            "SEISMIC_CONST_AFFINE_KEY_BITS == 2 && SEISMIC_CONST_AFFINE_GROUP == 64",
            "history_unpack_u2_quad",
            "HISTORY_KEY_BYTES_PER_GROUP",
        ):
            self.assertIn(needle, patch)

    def test_vulkan_bit_unpacking_matches_seismic_pack_layout_exact(self) -> None:
        rng = random.Random(2026)

        # Verify K4/G32: 32 4-bit codes packed into 4 u32 words (1 uvec4)
        codes_4 = [rng.randint(0, 15) for _ in range(32)]
        words_4 = [0, 0, 0, 0]
        for i, c in enumerate(codes_4):
            words_4[i // 8] |= c << ((i % 8) * 4)
        unpacked_4: list[float] = []
        for w in words_4:
            unpacked_4.extend(_vulkan_unpack_u4_lo(w))
            unpacked_4.extend(_vulkan_unpack_u4_hi(w))
        self.assertEqual(unpacked_4, [float(c) for c in codes_4])

        # Verify K2/G64: 64 2-bit codes packed into 4 u32 words (1 uvec4)
        codes_2 = [rng.randint(0, 3) for _ in range(64)]
        words_2 = [0, 0, 0, 0]
        for i, c in enumerate(codes_2):
            words_2[i // 16] |= c << ((i % 16) * 2)
        unpacked_2_keywise: list[float] = []
        for w in words_2:
            for s in range(4):
                unpacked_2_keywise.extend(_vulkan_unpack_u2_quad(w, s * 8))
        self.assertEqual(unpacked_2_keywise, [float(c) for c in codes_2])

        # Verify history_piece_affine(b=2) for every 8-column slice of a 64-col group
        unpacked_2_piece: list[float] = []
        for c in range(0, 64, 8):
            unpacked_2_piece.extend(_vulkan_piece_affine_2bit(words_2, c))
        self.assertEqual(unpacked_2_piece, [float(c) for c in codes_2])

    def test_win64_workflow_and_vulkan_formation_harness_wired(self) -> None:
        wf = (REPO_ROOT / ".github" / "workflows" / "build-windows-magnitude.yml").read_text(encoding="utf-8")
        for needle in (
            "openquantum_vulkan_kv_formation.rs",
            "magnitude_laptop8_optimizer.patch",
            "magnitude_hadamard_rotated_k4v4.patch",
            "magnitude_hadamard_clifford_k2v4.patch",
            "CUDA sm_80+ & Vulkan",
        ):
            self.assertIn(needle, wf)

        rs = (REPO_ROOT / "scripts" / "openquantum_vulkan_kv_formation.rs").read_text(encoding="utf-8")
        for needle in (
            "form_requests_on_bases",
            "attention_append_k8v4",
            "attention_decode_k8v4",
            "attention_prefill_k8v4",
            "AFFINE_KEY_BITS",
            "AFFINE_GROUP",
        ):
            self.assertIn(needle, rs)


if __name__ == "__main__":
    unittest.main()
