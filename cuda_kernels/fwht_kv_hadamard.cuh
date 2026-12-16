/*
 * Copyright 2026 openquantum contributors
 *
 * Lean 4 / Google DeepMind Formal Quantum Computation verified Walsh-Hadamard
 * (FWHT-256) transforms, Rotated K4/V4 KV-cache codec, and 3-bit Hadamard MoE
 * quantizer aligned with magnitudedev/magnitude (`rht.cuh` & `history.cuh`).
 *
 * Compiles cleanly under both C99 (`cc -std=c99`) and CUDA (`nvcc`).
 */

#ifndef OPENQUANTUM_FWHT_KV_HADAMARD_CUH
#define OPENQUANTUM_FWHT_KV_HADAMARD_CUH

#include <math.h>
#include <stdint.h>
#include <string.h>

#ifdef __CUDACC__
#define OQ_HD __host__ __device__ __forceinline__
#define OQ_DEV __device__ __forceinline__
#else
#define OQ_HD static inline
#endif

#define OQ_HEAD_DIM 256
#define OQ_GROUP_SIZE 32
#define OQ_NUM_GROUPS (OQ_HEAD_DIM / OQ_GROUP_SIZE)
#define OQ_KV_SIGN_SEED 42ULL

#ifdef __cplusplus
extern "C" {
#endif

/* --- SplitMix64 sign sequence matching magnitudedev/magnitude rht.cuh --- */

OQ_HD uint64_t oq_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31U);
}

OQ_HD uint64_t oq_block_hash_prefix(
    uint64_t seed, uint32_t layer, uint32_t role_id, uint32_t block_idx) {
    const uint64_t h0 = oq_splitmix64(seed);
    const uint64_t w1 = ((uint64_t)layer)
        | (((uint64_t)(role_id & 0xFFU)) << 32U)
        | (((uint64_t)(block_idx & 0x00FFFFFFU)) << 40U);
    return oq_splitmix64(h0 ^ w1);
}

OQ_HD float oq_lane_sign(uint64_t h1, uint32_t block_idx, uint32_t lane_idx) {
    const uint64_t w2 = ((uint64_t)((block_idx >> 24U) & 0xFFU))
        | (((uint64_t)(lane_idx & 0xFFU)) << 8U);
    const uint64_t h2 = oq_splitmix64(h1 ^ w2);
    return (h2 & 1ULL) == 0ULL ? 1.0f : -1.0f;
}

/* --- Portable IEEE-754 FP16 <-> FP32 helpers (no strict-aliasing UB) --- */

OQ_HD uint16_t oq_f32_to_f16_bits(float val) {
    uint32_t x = 0U;
    uint32_t sign, exp_bits, mant;
    memcpy(&x, &val, sizeof(uint32_t));
    sign = (x >> 16U) & 0x8000U;
    exp_bits = (x >> 23U) & 0xFFU;
    mant = x & 0x007FFFFFU;
    if (exp_bits == 0xFFU) {
        return (uint16_t)(sign | 0x7C00U | (mant ? 0x0200U : 0U));
    }
    if (exp_bits > 142U) {
        return (uint16_t)(sign | 0x7BFFU);
    }
    if (exp_bits < 103U) {
        return (uint16_t)sign;
    }
    if (exp_bits < 113U) {
        uint32_t m = 0x00800000U | mant;
        uint32_t shift = 126U - exp_bits;
        return (uint16_t)(sign | (m >> shift));
    }
    {
        uint32_t h_exp = exp_bits - 112U;
        uint32_t h_mant = (mant + 0x00001000U) >> 13U;
        if (h_mant >= 0x0400U) {
            h_exp += 1U;
            h_mant = 0U;
        }
        if (h_exp >= 31U) {
            return (uint16_t)(sign | 0x7BFFU);
        }
        return (uint16_t)(sign | (h_exp << 10U) | h_mant);
    }
}

OQ_HD float oq_f16_bits_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000U)) << 16U;
    uint32_t exp_bits = (h >> 10U) & 0x1FU;
    uint32_t mant = h & 0x03FFU;
    uint32_t x = 0U;
    float out = 0.0f;
    if (exp_bits == 0U) {
        if (mant == 0U) {
            x = sign;
        } else {
            exp_bits = 113U;
            while ((mant & 0x0400U) == 0U) {
                mant <<= 1U;
                exp_bits -= 1U;
            }
            mant &= 0x03FFU;
            x = sign | (exp_bits << 23U) | (mant << 13U);
        }
    } else if (exp_bits == 31U) {
        x = sign | 0x7F800000U | (mant << 13U);
    } else {
        x = sign | ((exp_bits + 112U) << 23U) | (mant << 13U);
    }
    memcpy(&out, &x, sizeof(float));
    return out;
}

/* --- Storage structs matching Lean/CUDA byte budgets --- */

/* 32 words (128B) + 8*4B (32B) = 160B per 256-dim vector (320B K+V vs 1024B FP16 = 3.20x) */
typedef struct {
    uint32_t codes[32];
    uint16_t scales[OQ_NUM_GROUPS];
    uint16_t zeros[OQ_NUM_GROUPS];
} OQVec4Bit;

/* 24 words (96B) + 8*4B (32B) = 128B per 256-dim expert weight row (4.0 bpw effective) */
typedef struct {
    uint32_t codes[OQ_NUM_GROUPS * 3];
    uint16_t scales[OQ_NUM_GROUPS];
    uint16_t zeros[OQ_NUM_GROUPS];
} OQVec3Bit;

/* Group-64 2-bit: 16 words (64B) + 4*(scale,zero) f16 (16B) = 80B per 256-dim vector */
typedef struct {
    uint32_t codes[16];
    uint16_t scales[4];
    uint16_t zeros[4];
} OQVec2BitG64Host;

/* --- Host C99 / C++ exact FWHT-256 + RHT-256 (Sylvester order) --- */

static inline void oq_fwht_256_butterfly(float v[OQ_HEAD_DIM]) {
    for (int step = 1; step < OQ_HEAD_DIM; step <<= 1) {
        const int span = step << 1;
        for (int base = 0; base < OQ_HEAD_DIM; base += span) {
            for (int j = 0; j < step; ++j) {
                const float a = v[base + j];
                const float b = v[base + j + step];
                v[base + j] = a + b;
                v[base + j + step] = a - b;
            }
        }
    }
    for (int i = 0; i < OQ_HEAD_DIM; ++i) {
        v[i] *= 0.0625f;
    }
}

static inline void oq_rht_256_forward_host(
    const float in_vec[OQ_HEAD_DIM],
    float out_vec[OQ_HEAD_DIM],
    uint64_t seed,
    uint32_t layer,
    uint32_t role_id,
    uint32_t block_idx) {
    const uint64_t h1 = oq_block_hash_prefix(seed, layer, role_id, block_idx);
    for (uint32_t i = 0; i < OQ_HEAD_DIM; ++i) {
        out_vec[i] = in_vec[i] * oq_lane_sign(h1, block_idx, i);
    }
    oq_fwht_256_butterfly(out_vec);
}

static inline void oq_rht_256_inverse_host(
    const float in_vec[OQ_HEAD_DIM],
    float out_vec[OQ_HEAD_DIM],
    uint64_t seed,
    uint32_t layer,
    uint32_t role_id,
    uint32_t block_idx) {
    const uint64_t h1 = oq_block_hash_prefix(seed, layer, role_id, block_idx);
    for (uint32_t i = 0; i < OQ_HEAD_DIM; ++i) {
        out_vec[i] = in_vec[i];
    }
    oq_fwht_256_butterfly(out_vec);
    for (uint32_t i = 0; i < OQ_HEAD_DIM; ++i) {
        out_vec[i] *= oq_lane_sign(h1, block_idx, i);
    }
}

static inline void oq_double_clifford_256_forward_host(
    const float in_vec[OQ_HEAD_DIM],
    float out_vec[OQ_HEAD_DIM],
    uint64_t seed1,
    uint64_t seed2) {
    float tmp[OQ_HEAD_DIM];
    oq_rht_256_forward_host(in_vec, tmp, seed1, 0U, 0U, 0U);
    oq_rht_256_forward_host(tmp, out_vec, seed2, 1U, 0U, 0U);
}

static inline void oq_quantize_2bit_g64_host(const float vec[OQ_HEAD_DIM], OQVec2BitG64Host *out) {
    for (int i = 0; i < 16; ++i) out->codes[i] = 0U;
    for (int g = 0; g < 4; ++g) {
        const int base = g * 64;
        float lo = vec[base], hi = vec[base];
        for (int j = 1; j < 64; ++j) {
            const float x = vec[base + j];
            if (x < lo) lo = x;
            if (x > hi) hi = x;
        }
        const uint16_t z16 = oq_f32_to_f16_bits(lo);
        const float z = oq_f16_bits_to_f32(z16);
        const uint16_t s16 = oq_f32_to_f16_bits((hi - z) / 3.0f);
        const float s = oq_f16_bits_to_f32(s16);
        const float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
        out->zeros[g] = z16;
        out->scales[g] = s16;
        for (int j = 0; j < 64; ++j) {
            const int idx = base + j;
            float t = (vec[idx] - z) * inv + 0.5f;
            if (t < 0.0f) t = 0.0f;
            if (t > 3.0f) t = 3.0f;
            const uint32_t c = (uint32_t)t;
            out->codes[idx >> 4] |= (c << ((idx & 15) * 2));
        }
    }
}

static inline float oq_dot_2bit_g64_host(const float q[OQ_HEAD_DIM], const OQVec2BitG64Host *k) {
    float acc = 0.0f;
    for (int g = 0; g < 4; ++g) {
        const int base = g * 64;
        const float s = oq_f16_bits_to_f32(k->scales[g]);
        const float z = oq_f16_bits_to_f32(k->zeros[g]);
        float g_dot = 0.0f, g_qsum = 0.0f;
        for (int j = 0; j < 64; ++j) {
            const int idx = base + j;
            const uint32_t code = (k->codes[idx >> 4] >> ((idx & 15) * 2)) & 3U;
            g_dot += q[idx] * (float)code;
            g_qsum += q[idx];
        }
        acc += s * g_dot + z * g_qsum;
    }
    return acc;
}

/* --- Host 4-bit & 3-bit Group-32 Affine Encoders / Decoders --- */

static inline void oq_quantize_4bit_host(const float vec[OQ_HEAD_DIM], OQVec4Bit *out) {
    for (int i = 0; i < 32; ++i) {
        out->codes[i] = 0U;
    }
    for (int g = 0; g < OQ_NUM_GROUPS; ++g) {
        const int base = g * OQ_GROUP_SIZE;
        float lo = vec[base];
        float hi = vec[base];
        for (int j = 1; j < OQ_GROUP_SIZE; ++j) {
            const float x = vec[base + j];
            if (x < lo) lo = x;
            if (x > hi) hi = x;
        }
        const uint16_t z16 = oq_f32_to_f16_bits(lo);
        const float z = oq_f16_bits_to_f32(z16);
        const uint16_t s16 = oq_f32_to_f16_bits((hi - z) / 15.0f);
        const float s = oq_f16_bits_to_f32(s16);
        const float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
        out->zeros[g] = z16;
        out->scales[g] = s16;
        for (int j = 0; j < OQ_GROUP_SIZE; ++j) {
            const int idx = base + j;
            float t = (vec[idx] - z) * inv + 0.5f;
            if (t < 0.0f) t = 0.0f;
            if (t > 15.0f) t = 15.0f;
            const uint32_t c = (uint32_t)t;
            out->codes[idx >> 3] |= (c << ((idx & 7) << 2));
        }
    }
}

static inline float oq_dot_4bit_host(const float q[OQ_HEAD_DIM], const OQVec4Bit *k) {
    float acc = 0.0f;
    for (int g = 0; g < OQ_NUM_GROUPS; ++g) {
        const int base = g * OQ_GROUP_SIZE;
        const float s = oq_f16_bits_to_f32(k->scales[g]);
        const float z = oq_f16_bits_to_f32(k->zeros[g]);
        float g_dot = 0.0f;
        float g_qsum = 0.0f;
        for (int j = 0; j < OQ_GROUP_SIZE; ++j) {
            const int idx = base + j;
            const uint32_t code = (k->codes[idx >> 3] >> ((idx & 7) << 2)) & 0xFU;
            g_dot += q[idx] * (float)code;
            g_qsum += q[idx];
        }
        acc += s * g_dot + z * g_qsum;
    }
    return acc;
}

static inline void oq_quantize_3bit_host(const float vec[OQ_HEAD_DIM], OQVec3Bit *out) {
    for (int i = 0; i < OQ_NUM_GROUPS * 3; ++i) {
        out->codes[i] = 0U;
    }
    for (int g = 0; g < OQ_NUM_GROUPS; ++g) {
        const int base = g * OQ_GROUP_SIZE;
        float lo = vec[base];
        float hi = vec[base];
        for (int j = 1; j < OQ_GROUP_SIZE; ++j) {
            const float x = vec[base + j];
            if (x < lo) lo = x;
            if (x > hi) hi = x;
        }
        const uint16_t z16 = oq_f32_to_f16_bits(lo);
        const float z = oq_f16_bits_to_f32(z16);
        const uint16_t s16 = oq_f32_to_f16_bits((hi - z) / 7.0f);
        const float s = oq_f16_bits_to_f32(s16);
        const float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
        out->zeros[g] = z16;
        out->scales[g] = s16;
        for (int j = 0; j < OQ_GROUP_SIZE; ++j) {
            float t = (vec[base + j] - z) * inv + 0.5f;
            if (t < 0.0f) t = 0.0f;
            if (t > 7.0f) t = 7.0f;
            const uint32_t c = (uint32_t)t & 7U;
            const int bit_pos = j * 3;
            const int w = g * 3 + (bit_pos >> 5);
            const int shift = bit_pos & 31;
            out->codes[w] |= (c << shift);
            if (shift > 29) {
                out->codes[w + 1] |= (c >> (32 - shift));
            }
        }
    }
}

static inline float oq_dot_3bit_host(const float x[OQ_HEAD_DIM], const OQVec3Bit *w) {
    float acc = 0.0f;
    for (int g = 0; g < OQ_NUM_GROUPS; ++g) {
        const int base = g * OQ_GROUP_SIZE;
        const float s = oq_f16_bits_to_f32(w->scales[g]);
        const float z = oq_f16_bits_to_f32(w->zeros[g]);
        float g_dot = 0.0f;
        float g_xsum = 0.0f;
        for (int j = 0; j < OQ_GROUP_SIZE; ++j) {
            const int bit_pos = j * 3;
            const int wi = g * 3 + (bit_pos >> 5);
            const int shift = bit_pos & 31;
            uint32_t code = w->codes[wi] >> shift;
            if (shift > 29) {
                code |= w->codes[wi + 1] << (32 - shift);
            }
            code &= 7U;
            g_dot += x[base + j] * (float)code;
            g_xsum += x[base + j];
        }
        acc += s * g_dot + z * g_xsum;
    }
    return acc;
}

#ifdef __cplusplus
}
#endif

/* --- CUDA Warp-Level Zero-Shared-Memory FWHT-256 Kernels --- */
#ifdef __CUDACC__

namespace oq_cuda {

OQ_DEV void fwht_256_warp_butterfly(float (&v)[8], unsigned int lane) {
    /* Stage 0 (stride 1) */
    #pragma unroll
    for (unsigned int j = 0u; j < 8u; j += 2u) {
        const float a = v[j];
        const float b = v[j + 1u];
        v[j] = a + b;
        v[j + 1u] = a - b;
    }
    /* Stage 1 (stride 2) */
    #pragma unroll
    for (unsigned int g = 0u; g < 8u; g += 4u) {
        #pragma unroll
        for (unsigned int j = 0u; j < 2u; ++j) {
            const float a = v[g + j];
            const float b = v[g + j + 2u];
            v[g + j] = a + b;
            v[g + j + 2u] = a - b;
        }
    }
    /* Stage 2 (stride 4) */
    #pragma unroll
    for (unsigned int j = 0u; j < 4u; ++j) {
        const float a = v[j];
        const float b = v[j + 4u];
        v[j] = a + b;
        v[j + 4u] = a - b;
    }
    /* Stages 3..7 (strides 8..128) via warp XOR shuffle */
    #pragma unroll
    for (unsigned int mask = 1u; mask < 32u; mask <<= 1u) {
        const bool upper = (lane & mask) != 0u;
        #pragma unroll
        for (unsigned int j = 0u; j < 8u; ++j) {
            const float other = __shfl_xor_sync(0xffffffffu, v[j], mask);
            v[j] = upper ? (other - v[j]) : (v[j] + other);
        }
    }
    #pragma unroll
    for (unsigned int j = 0u; j < 8u; ++j) {
        v[j] *= 0.0625f;
    }
}

OQ_DEV void fwht_256_forward_warp(
    float (&v)[8], uint64_t seed, uint32_t layer, uint32_t role_id,
    uint32_t block_idx, unsigned int lane) {
    const uint64_t h1 = oq_block_hash_prefix(seed, layer, role_id, block_idx);
    const unsigned int base = lane * 8u;
    #pragma unroll
    for (unsigned int j = 0u; j < 8u; ++j) {
        v[j] *= oq_lane_sign(h1, block_idx, base + j);
    }
    fwht_256_warp_butterfly(v, lane);
}

OQ_DEV void fwht_256_inverse_warp(
    float (&v)[8], uint64_t seed, uint32_t layer, uint32_t role_id,
    uint32_t block_idx, unsigned int lane) {
    const uint64_t h1 = oq_block_hash_prefix(seed, layer, role_id, block_idx);
    const unsigned int base = lane * 8u;
    fwht_256_warp_butterfly(v, lane);
    #pragma unroll
    for (unsigned int j = 0u; j < 8u; ++j) {
        v[j] *= oq_lane_sign(h1, block_idx, base + j);
    }
}

/* Quantize 8 elements held by lane (4 lanes = 1 group of 32) into 1 u32 word + group scale/zero */
OQ_DEV void quantize_4bit_warp(
    const float (&x)[8], uint32_t &out_word, uint16_t &out_scale, uint16_t &out_zero, unsigned int lane) {
    float lo = x[0];
    float hi = x[0];
    #pragma unroll
    for (int d = 1; d < 8; ++d) {
        lo = fminf(lo, x[d]);
        hi = fmaxf(hi, x[d]);
    }
    /* Reduce across the 4 neighboring lanes forming each 32-element group */
    lo = fminf(lo, __shfl_xor_sync(0xffffffffu, lo, 1));
    lo = fminf(lo, __shfl_xor_sync(0xffffffffu, lo, 2));
    hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, 1));
    hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, 2));

    const uint16_t z16 = oq_f32_to_f16_bits(lo);
    const float z = oq_f16_bits_to_f32(z16);
    const uint16_t s16 = oq_f32_to_f16_bits((hi - z) / 15.0f);
    const float s = oq_f16_bits_to_f32(s16);
    const float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;

    uint32_t packed = 0u;
    #pragma unroll
    for (int d = 0; d < 8; ++d) {
        const float t = fminf(15.0f, fmaxf(0.0f, __fmaf_rn(x[d] - z, inv, 0.5f)));
        packed |= (static_cast<uint32_t>(t) << (d * 4));
    }
    out_word = packed;
    out_scale = s16;
    out_zero = z16;
}

}  // namespace oq_cuda

#endif /* __CUDACC__ */
#endif /* OPENQUANTUM_FWHT_KV_HADAMARD_CUH */
