/*
 * Copyright 2026 openquantum contributors
 *
 * Standalone CUDA kernels & micro-benchmark comparing:
 *   1. Dense FP16 KV attention (reference, 1024 B/tok/head)
 *   2. Unrotated Affine K8/V4 KV attention (Magnitude baseline, 480 B/tok/head)
 *   3. Lean-verified Hadamard Rotated K4/V4 (320 B/tok/head, 3.20x vs FP16, -33.3% vs K8/V4)
 *   4. L2-resident Hadamard Rotated K3/V3 G64 (224 B/tok/head, 4.57x vs FP16, 29.4 MB @ 128k)
 *   5. Ultra-compressed L2-resident Hadamard K2/V2 G64 (160 B/tok/head, 6.40x vs FP16, 21.0 MB @ 128k)
 *   6. 3-bit Hadamard Protected MoE GEMV kernel (`moe_gemv_had3_kernel`)
 *
 * Build on Windows / Linux CUDA:
 *   nvcc -O3 -std=c++17 -arch=native -I cuda_kernels cuda_kernels/fwht_kv_hadamard.cu -o /tmp/bench_fwht_kv
 *   /tmp/bench_fwht_kv --json-out benchmarks/vastai_rtx4060ti_8gb_cuda_fwht_kv_bench.json
 */

#include "fwht_kv_hadamard.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,   \
                    cudaGetErrorString(err__));                                \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

struct AffineK8V4Block {
    uint32_t k_codes[64];
    uint16_t k_scales[OQ_NUM_GROUPS];
    uint16_t k_zeros[OQ_NUM_GROUPS];
    uint32_t v_codes[32];
    uint16_t v_scales[OQ_NUM_GROUPS];
    uint16_t v_zeros[OQ_NUM_GROUPS];
};

/* Group-64 (4 groups per 256-dim head): 24 words (96B) + 16B scale/zero = 112B (224B/tok/head = 4.57x) */
struct OQVec3BitG64 {
    uint32_t codes[24];
    uint16_t scales[4];
    uint16_t zeros[4];
};

/* Group-64 (4 groups per 256-dim head): 32 uint16_t (64B) + 16B scale/zero = 80B (160B/tok/head = 6.40x) */
struct OQVec2BitG64 {
    uint16_t codes[32];
    uint16_t scales[4];
    uint16_t zeros[4];
};

__device__ __forceinline__ float warp_sum_32(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ void quantize_g64_range(
    const float (&x)[8], float &out_scale, float &out_zero, uint16_t &s16, uint16_t &z16, float levels) {
    float lo = x[0], hi = x[0];
    #pragma unroll
    for (int d = 1; d < 8; ++d) {
        lo = fminf(lo, x[d]);
        hi = fmaxf(hi, x[d]);
    }
    #pragma unroll
    for (int mask = 1; mask <= 4; mask <<= 1) {
        lo = fminf(lo, __shfl_xor_sync(0xffffffffu, lo, mask));
        hi = fmaxf(hi, __shfl_xor_sync(0xffffffffu, hi, mask));
    }
    z16 = oq_f32_to_f16_bits(lo);
    out_zero = oq_f16_bits_to_f32(z16);
    s16 = oq_f32_to_f16_bits((hi - out_zero) / levels);
    out_scale = oq_f16_bits_to_f32(s16);
}

__global__ void kv_append_rotated_k4v4_kernel(
    const float *__restrict__ k_in,
    const float *__restrict__ v_in,
    OQVec4Bit *__restrict__ k_out,
    OQVec4Bit *__restrict__ v_out,
    int seq_len,
    uint32_t layer_idx) {
    const int tok = blockIdx.x;
    const int lane = threadIdx.x & 31;
    if (tok >= seq_len) return;

    float k[8], v[8];
    const int base = tok * OQ_HEAD_DIM + lane * 8;
    #pragma unroll
    for (int d = 0; d < 8; ++d) {
        k[d] = k_in[base + d];
        v[d] = v_in[base + d];
    }
    oq_cuda::fwht_256_forward_warp(k, OQ_KV_SIGN_SEED, layer_idx, 0u, 0u, (unsigned int)lane);
    oq_cuda::fwht_256_forward_warp(v, OQ_KV_SIGN_SEED, layer_idx, 1u, 0u, (unsigned int)lane);

    uint32_t kw = 0u, vw = 0u;
    uint16_t ks = 0u, kz = 0u, vs = 0u, vz = 0u;
    oq_cuda::quantize_4bit_warp(k, kw, ks, kz, (unsigned int)lane);
    oq_cuda::quantize_4bit_warp(v, vw, vs, vz, (unsigned int)lane);

    k_out[tok].codes[lane] = kw;
    v_out[tok].codes[lane] = vw;
    if ((lane & 3) == 0) {
        const int g = lane >> 2;
        k_out[tok].scales[g] = ks;
        k_out[tok].zeros[g] = kz;
        v_out[tok].scales[g] = vs;
        v_out[tok].zeros[g] = vz;
    }
}

__global__ void kv_append_rotated_k3v3_g64_kernel(
    const float *__restrict__ k_in,
    const float *__restrict__ v_in,
    OQVec3BitG64 *__restrict__ k_out,
    OQVec3BitG64 *__restrict__ v_out,
    int seq_len,
    uint32_t layer_idx) {
    const int tok = blockIdx.x;
    const int lane = threadIdx.x & 31;
    if (tok >= seq_len) return;

    float k[8], v[8];
    const int base = tok * OQ_HEAD_DIM + lane * 8;
    #pragma unroll
    for (int d = 0; d < 8; ++d) {
        k[d] = k_in[base + d];
        v[d] = v_in[base + d];
    }
    oq_cuda::fwht_256_forward_warp(k, OQ_KV_SIGN_SEED, layer_idx, 0u, 0u, (unsigned int)lane);
    oq_cuda::fwht_256_forward_warp(v, OQ_KV_SIGN_SEED, layer_idx, 1u, 0u, (unsigned int)lane);

    float ks, kz, vs, vz;
    uint16_t ks16, kz16, vs16, vz16;
    quantize_g64_range(k, ks, kz, ks16, kz16, 7.0f);
    quantize_g64_range(v, vs, vz, vs16, vz16, 7.0f);

    const float kinv = (ks > 0.0f) ? (1.0f / ks) : 0.0f;
    const float vinv = (vs > 0.0f) ? (1.0f / vs) : 0.0f;
    uint32_t kc24 = 0u, vc24 = 0u;
    #pragma unroll
    for (int d = 0; d < 8; ++d) {
        const uint32_t kc = static_cast<uint32_t>(fminf(7.0f, fmaxf(0.0f, __fmaf_rn(k[d] - kz, kinv, 0.5f))));
        const uint32_t vc = static_cast<uint32_t>(fminf(7.0f, fmaxf(0.0f, __fmaf_rn(v[d] - vz, vinv, 0.5f))));
        kc24 |= (kc << (d * 3));
        vc24 |= (vc << (d * 3));
    }

    const int sub = lane & 3;
    const int q4 = lane >> 2;
    const uint32_t kc0 = __shfl_sync(0xffffffffu, kc24, q4 * 4 + 0);
    const uint32_t kc1 = __shfl_sync(0xffffffffu, kc24, q4 * 4 + 1);
    const uint32_t kc2 = __shfl_sync(0xffffffffu, kc24, q4 * 4 + 2);
    const uint32_t kc3 = __shfl_sync(0xffffffffu, kc24, q4 * 4 + 3);
    const uint32_t vc0 = __shfl_sync(0xffffffffu, vc24, q4 * 4 + 0);
    const uint32_t vc1 = __shfl_sync(0xffffffffu, vc24, q4 * 4 + 1);
    const uint32_t vc2 = __shfl_sync(0xffffffffu, vc24, q4 * 4 + 2);
    const uint32_t vc3 = __shfl_sync(0xffffffffu, vc24, q4 * 4 + 3);

    if (sub == 0) {
        k_out[tok].codes[q4 * 3 + 0] = kc0 | (kc1 << 24);
        k_out[tok].codes[q4 * 3 + 1] = (kc1 >> 8) | (kc2 << 16);
        k_out[tok].codes[q4 * 3 + 2] = (kc2 >> 16) | (kc3 << 8);
        v_out[tok].codes[q4 * 3 + 0] = vc0 | (vc1 << 24);
        v_out[tok].codes[q4 * 3 + 1] = (vc1 >> 8) | (vc2 << 16);
        v_out[tok].codes[q4 * 3 + 2] = (vc2 >> 16) | (vc3 << 8);
    }
    if ((lane & 7) == 0) {
        const int g = lane >> 3;
        k_out[tok].scales[g] = ks16;
        k_out[tok].zeros[g] = kz16;
        v_out[tok].scales[g] = vs16;
        v_out[tok].zeros[g] = vz16;
    }
}

__global__ void kv_append_rotated_k2v2_g64_kernel(
    const float *__restrict__ k_in,
    const float *__restrict__ v_in,
    OQVec2BitG64 *__restrict__ k_out,
    OQVec2BitG64 *__restrict__ v_out,
    int seq_len,
    uint32_t layer_idx) {
    const int tok = blockIdx.x;
    const int lane = threadIdx.x & 31;
    if (tok >= seq_len) return;

    float k[8], v[8];
    const int base = tok * OQ_HEAD_DIM + lane * 8;
    #pragma unroll
    for (int d = 0; d < 8; ++d) {
        k[d] = k_in[base + d];
        v[d] = v_in[base + d];
    }
    oq_cuda::fwht_256_forward_warp(k, OQ_KV_SIGN_SEED, layer_idx, 0u, 0u, (unsigned int)lane);
    oq_cuda::fwht_256_forward_warp(v, OQ_KV_SIGN_SEED, layer_idx, 1u, 0u, (unsigned int)lane);

    float ks, kz, vs, vz;
    uint16_t ks16, kz16, vs16, vz16;
    quantize_g64_range(k, ks, kz, ks16, kz16, 3.0f);
    quantize_g64_range(v, vs, vz, vs16, vz16, 3.0f);

    const float kinv = (ks > 0.0f) ? (1.0f / ks) : 0.0f;
    const float vinv = (vs > 0.0f) ? (1.0f / vs) : 0.0f;
    uint16_t kc16 = 0u, vc16 = 0u;
    #pragma unroll
    for (int d = 0; d < 8; ++d) {
        const uint32_t kc = static_cast<uint32_t>(fminf(3.0f, fmaxf(0.0f, __fmaf_rn(k[d] - kz, kinv, 0.5f))));
        const uint32_t vc = static_cast<uint32_t>(fminf(3.0f, fmaxf(0.0f, __fmaf_rn(v[d] - vz, vinv, 0.5f))));
        kc16 |= static_cast<uint16_t>(kc << (d * 2));
        vc16 |= static_cast<uint16_t>(vc << (d * 2));
    }
    k_out[tok].codes[lane] = kc16;
    v_out[tok].codes[lane] = vc16;
    if ((lane & 7) == 0) {
        const int g = lane >> 3;
        k_out[tok].scales[g] = ks16;
        k_out[tok].zeros[g] = kz16;
        v_out[tok].scales[g] = vs16;
        v_out[tok].zeros[g] = vz16;
    }
}

__global__ void kv_decode_rotated_k4v4_kernel(
    const float *__restrict__ q_in,
    const OQVec4Bit *__restrict__ k_hist,
    const OQVec4Bit *__restrict__ v_hist,
    float *__restrict__ partial_m,
    float *__restrict__ partial_l,
    float *__restrict__ partial_acc,
    int *__restrict__ partial_argmax,
    int seq_len,
    uint32_t layer_idx,
    float inv_sqrt_d) {
    const int part = blockIdx.x;
    const int num_parts = gridDim.x;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;

    float q[8];
    #pragma unroll
    for (int d = 0; d < 8; ++d) q[d] = q_in[lane * 8 + d];
    oq_cuda::fwht_256_forward_warp(q, OQ_KV_SIGN_SEED, layer_idx, 0u, 0u, (unsigned int)lane);

    float q_group_sum = 0.0f;
    #pragma unroll
    for (int d = 0; d < 8; ++d) q_group_sum += q[d];

    const int chunk = (seq_len + num_parts - 1) / num_parts;
    const int t0 = part * chunk;
    const int t1 = min(seq_len, t0 + chunk);

    float m = -1e30f;
    float l = 0.0f;
    int best_t = t0;
    float acc[8];
    #pragma unroll
    for (int d = 0; d < 8; ++d) acc[d] = 0.0f;

    for (int t = t0; t < t1; ++t) {
        const uint32_t kw = k_hist[t].codes[lane];
        const float ks = oq_f16_bits_to_f32(k_hist[t].scales[g]);
        const float kz = oq_f16_bits_to_f32(k_hist[t].zeros[g]);

        float lane_dot = 0.0f;
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            const float code = __uint_as_float(0x4B000000u | ((kw >> (d * 4)) & 0xFu)) - 8388608.0f;
            lane_dot = __fmaf_rn(q[d], code, lane_dot);
        }
        const float score = warp_sum_32(__fmaf_rn(ks, lane_dot, kz * q_group_sum)) * inv_sqrt_d;
        if (score > m) best_t = t;
        const float next_m = fmaxf(m, score);
        const float p = expf(score - next_m);
        const float carry = expf(m - next_m);
        l = __fmaf_rn(l, carry, p);

        const uint32_t vw = v_hist[t].codes[lane];
        const float vs = oq_f16_bits_to_f32(v_hist[t].scales[g]);
        const float vz = oq_f16_bits_to_f32(v_hist[t].zeros[g]);
        const float p_scale = p * vs;
        const float p_zero = p * vz;
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            const float vcode = __uint_as_float(0x4B000000u | ((vw >> (d * 4)) & 0xFu)) - 8388608.0f;
            acc[d] = __fmaf_rn(p_scale, vcode, __fmaf_rn(acc[d], carry, p_zero));
        }
        m = next_m;
    }

    if (lane == 0) {
        partial_m[part] = m;
        partial_l[part] = l;
        if (partial_argmax) partial_argmax[part] = best_t;
    }
    #pragma unroll
    for (int d = 0; d < 8; ++d) partial_acc[part * OQ_HEAD_DIM + lane * 8 + d] = acc[d];
}

__global__ void kv_decode_rotated_k3v3_g64_kernel(
    const float *__restrict__ q_in,
    const OQVec3BitG64 *__restrict__ k_hist,
    const OQVec3BitG64 *__restrict__ v_hist,
    float *__restrict__ partial_m,
    float *__restrict__ partial_l,
    float *__restrict__ partial_acc,
    int *__restrict__ partial_argmax,
    int seq_len,
    uint32_t layer_idx,
    float inv_sqrt_d) {
    const int part = blockIdx.x;
    const int num_parts = gridDim.x;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int q4 = lane >> 2;
    const int sub = lane & 3;

    float q[8];
    #pragma unroll
    for (int d = 0; d < 8; ++d) q[d] = q_in[lane * 8 + d];
    oq_cuda::fwht_256_forward_warp(q, OQ_KV_SIGN_SEED, layer_idx, 0u, 0u, (unsigned int)lane);

    float q_group_sum = 0.0f;
    #pragma unroll
    for (int d = 0; d < 8; ++d) q_group_sum += q[d];

    const int chunk = (seq_len + num_parts - 1) / num_parts;
    const int t0 = part * chunk;
    const int t1 = min(seq_len, t0 + chunk);

    float m = -1e30f;
    float l = 0.0f;
    int best_t = t0;
    float acc[8];
    #pragma unroll
    for (int d = 0; d < 8; ++d) acc[d] = 0.0f;

    for (int t = t0; t < t1; ++t) {
        uint32_t kc24;
        if (sub == 0) {
            kc24 = k_hist[t].codes[q4 * 3 + 0];
        } else if (sub == 1) {
            kc24 = (k_hist[t].codes[q4 * 3 + 0] >> 24) | (k_hist[t].codes[q4 * 3 + 1] << 8);
        } else if (sub == 2) {
            kc24 = (k_hist[t].codes[q4 * 3 + 1] >> 16) | (k_hist[t].codes[q4 * 3 + 2] << 16);
        } else {
            kc24 = k_hist[t].codes[q4 * 3 + 2] >> 8;
        }
        const float ks = oq_f16_bits_to_f32(k_hist[t].scales[g]);
        const float kz = oq_f16_bits_to_f32(k_hist[t].zeros[g]);

        float lane_dot = 0.0f;
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            const float code = __uint_as_float(0x4B000000u | ((kc24 >> (d * 3)) & 7u)) - 8388608.0f;
            lane_dot = __fmaf_rn(q[d], code, lane_dot);
        }
        const float score = warp_sum_32(__fmaf_rn(ks, lane_dot, kz * q_group_sum)) * inv_sqrt_d;
        if (score > m) best_t = t;
        const float next_m = fmaxf(m, score);
        const float p = expf(score - next_m);
        const float carry = expf(m - next_m);
        l = __fmaf_rn(l, carry, p);

        uint32_t vc24;
        if (sub == 0) {
            vc24 = v_hist[t].codes[q4 * 3 + 0];
        } else if (sub == 1) {
            vc24 = (v_hist[t].codes[q4 * 3 + 0] >> 24) | (v_hist[t].codes[q4 * 3 + 1] << 8);
        } else if (sub == 2) {
            vc24 = (v_hist[t].codes[q4 * 3 + 1] >> 16) | (v_hist[t].codes[q4 * 3 + 2] << 16);
        } else {
            vc24 = v_hist[t].codes[q4 * 3 + 2] >> 8;
        }
        const float vs = oq_f16_bits_to_f32(v_hist[t].scales[g]);
        const float vz = oq_f16_bits_to_f32(v_hist[t].zeros[g]);
        const float p_scale = p * vs;
        const float p_zero = p * vz;
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            const float vcode = __uint_as_float(0x4B000000u | ((vc24 >> (d * 3)) & 7u)) - 8388608.0f;
            acc[d] = __fmaf_rn(p_scale, vcode, __fmaf_rn(acc[d], carry, p_zero));
        }
        m = next_m;
    }

    if (lane == 0) {
        partial_m[part] = m;
        partial_l[part] = l;
        if (partial_argmax) partial_argmax[part] = best_t;
    }
    #pragma unroll
    for (int d = 0; d < 8; ++d) partial_acc[part * OQ_HEAD_DIM + lane * 8 + d] = acc[d];
}

__global__ void kv_decode_rotated_k2v2_g64_kernel(
    const float *__restrict__ q_in,
    const OQVec2BitG64 *__restrict__ k_hist,
    const OQVec2BitG64 *__restrict__ v_hist,
    float *__restrict__ partial_m,
    float *__restrict__ partial_l,
    float *__restrict__ partial_acc,
    int *__restrict__ partial_argmax,
    int seq_len,
    uint32_t layer_idx,
    float inv_sqrt_d) {
    const int part = blockIdx.x;
    const int num_parts = gridDim.x;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;

    float q[8];
    #pragma unroll
    for (int d = 0; d < 8; ++d) q[d] = q_in[lane * 8 + d];
    oq_cuda::fwht_256_forward_warp(q, OQ_KV_SIGN_SEED, layer_idx, 0u, 0u, (unsigned int)lane);

    float q_group_sum = 0.0f;
    #pragma unroll
    for (int d = 0; d < 8; ++d) q_group_sum += q[d];

    const int chunk = (seq_len + num_parts - 1) / num_parts;
    const int t0 = part * chunk;
    const int t1 = min(seq_len, t0 + chunk);

    float m = -1e30f;
    float l = 0.0f;
    int best_t = t0;
    float acc[8];
    #pragma unroll
    for (int d = 0; d < 8; ++d) acc[d] = 0.0f;

    for (int t = t0; t < t1; ++t) {
        const uint32_t kc16 = k_hist[t].codes[lane];
        const float ks = oq_f16_bits_to_f32(k_hist[t].scales[g]);
        const float kz = oq_f16_bits_to_f32(k_hist[t].zeros[g]);

        float lane_dot = 0.0f;
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            const float code = __uint_as_float(0x4B000000u | ((kc16 >> (d * 2)) & 3u)) - 8388608.0f;
            lane_dot = __fmaf_rn(q[d], code, lane_dot);
        }
        const float score = warp_sum_32(__fmaf_rn(ks, lane_dot, kz * q_group_sum)) * inv_sqrt_d;
        if (score > m) best_t = t;
        const float next_m = fmaxf(m, score);
        const float p = expf(score - next_m);
        const float carry = expf(m - next_m);
        l = __fmaf_rn(l, carry, p);

        const uint32_t vc16 = v_hist[t].codes[lane];
        const float vs = oq_f16_bits_to_f32(v_hist[t].scales[g]);
        const float vz = oq_f16_bits_to_f32(v_hist[t].zeros[g]);
        const float p_scale = p * vs;
        const float p_zero = p * vz;
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            const float vcode = __uint_as_float(0x4B000000u | ((vc16 >> (d * 2)) & 3u)) - 8388608.0f;
            acc[d] = __fmaf_rn(p_scale, vcode, __fmaf_rn(acc[d], carry, p_zero));
        }
        m = next_m;
    }

    if (lane == 0) {
        partial_m[part] = m;
        partial_l[part] = l;
        if (partial_argmax) partial_argmax[part] = best_t;
    }
    #pragma unroll
    for (int d = 0; d < 8; ++d) partial_acc[part * OQ_HEAD_DIM + lane * 8 + d] = acc[d];
}

__global__ void kv_merge_rotated_kernel(
    const float *__restrict__ partial_m,
    const float *__restrict__ partial_l,
    const float *__restrict__ partial_acc,
    float *__restrict__ out_vec,
    int num_parts,
    uint32_t layer_idx) {
    const int lane = threadIdx.x & 31;
    float m_max = -1e30f;
    for (int p = 0; p < num_parts; ++p) m_max = fmaxf(m_max, partial_m[p]);
    float denom = 0.0f;
    float out[8];
    #pragma unroll
    for (int d = 0; d < 8; ++d) out[d] = 0.0f;

    for (int p = 0; p < num_parts; ++p) {
        const float w = expf(partial_m[p] - m_max);
        denom += partial_l[p] * w;
        const int base = p * OQ_HEAD_DIM + lane * 8;
        #pragma unroll
        for (int d = 0; d < 8; ++d) out[d] = __fmaf_rn(w, partial_acc[base + d], out[d]);
    }
    const float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    #pragma unroll
    for (int d = 0; d < 8; ++d) out[d] *= inv_denom;
    oq_cuda::fwht_256_inverse_warp(out, OQ_KV_SIGN_SEED, layer_idx, 1u, 0u, (unsigned int)lane);
    #pragma unroll
    for (int d = 0; d < 8; ++d) out_vec[lane * 8 + d] = out[d];
}

__global__ void kv_decode_dense_fp16_ref_kernel(
    const __half *__restrict__ q_in,
    const __half *__restrict__ k_hist,
    const __half *__restrict__ v_hist,
    float *__restrict__ partial_m,
    float *__restrict__ partial_l,
    float *__restrict__ partial_acc,
    int seq_len,
    float inv_sqrt_d) {
    const int part = blockIdx.x;
    const int num_parts = gridDim.x;
    const int lane = threadIdx.x & 31;
    float q[8];
    #pragma unroll
    for (int d = 0; d < 8; ++d) q[d] = __half2float(q_in[lane * 8 + d]);

    const int chunk = (seq_len + num_parts - 1) / num_parts;
    const int t0 = part * chunk;
    const int t1 = min(seq_len, t0 + chunk);

    float m = -1e30f;
    float l = 0.0f;
    float acc[8];
    #pragma unroll
    for (int d = 0; d < 8; ++d) acc[d] = 0.0f;

    for (int t = t0; t < t1; ++t) {
        const int base = t * OQ_HEAD_DIM + lane * 8;
        float lane_dot = 0.0f;
        #pragma unroll
        for (int d = 0; d < 8; ++d) lane_dot = __fmaf_rn(q[d], __half2float(k_hist[base + d]), lane_dot);
        const float score = warp_sum_32(lane_dot) * inv_sqrt_d;
        const float next_m = fmaxf(m, score);
        const float p = expf(score - next_m);
        const float carry = expf(m - next_m);
        l = __fmaf_rn(l, carry, p);
        #pragma unroll
        for (int d = 0; d < 8; ++d) acc[d] = __fmaf_rn(p, __half2float(v_hist[base + d]), acc[d] * carry);
        m = next_m;
    }
    if (lane == 0) {
        partial_m[part] = m;
        partial_l[part] = l;
    }
    #pragma unroll
    for (int d = 0; d < 8; ++d) partial_acc[part * OQ_HEAD_DIM + lane * 8 + d] = acc[d];
}

__global__ void kv_decode_affine_k8v4_ref_kernel(
    const float *__restrict__ q_in,
    const AffineK8V4Block *__restrict__ kv_hist,
    float *__restrict__ partial_m,
    float *__restrict__ partial_l,
    float *__restrict__ partial_acc,
    int seq_len,
    float inv_sqrt_d) {
    const int part = blockIdx.x;
    const int num_parts = gridDim.x;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;

    float q[8];
    float q_group_sum = 0.0f;
    #pragma unroll
    for (int d = 0; d < 8; ++d) {
        q[d] = q_in[lane * 8 + d];
        q_group_sum += q[d];
    }
    const int chunk = (seq_len + num_parts - 1) / num_parts;
    const int t0 = part * chunk;
    const int t1 = min(seq_len, t0 + chunk);

    float m = -1e30f;
    float l = 0.0f;
    float acc[8];
    #pragma unroll
    for (int d = 0; d < 8; ++d) acc[d] = 0.0f;

    for (int t = t0; t < t1; ++t) {
        const uint32_t k0 = kv_hist[t].k_codes[lane * 2];
        const uint32_t k1 = kv_hist[t].k_codes[lane * 2 + 1];
        const float ks = oq_f16_bits_to_f32(kv_hist[t].k_scales[g]);
        const float kz = oq_f16_bits_to_f32(kv_hist[t].k_zeros[g]);
        float lane_dot = 0.0f;
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
            const float c0 = __uint_as_float(0x4B000000u | ((k0 >> (d * 8)) & 0xFFu)) - 8388608.0f;
            const float c1 = __uint_as_float(0x4B000000u | ((k1 >> (d * 8)) & 0xFFu)) - 8388608.0f;
            lane_dot = __fmaf_rn(q[d], c0, lane_dot);
            lane_dot = __fmaf_rn(q[d + 4], c1, lane_dot);
        }
        const float score = warp_sum_32(__fmaf_rn(ks, lane_dot, kz * q_group_sum)) * inv_sqrt_d;
        const float next_m = fmaxf(m, score);
        const float p = expf(score - next_m);
        const float carry = expf(m - next_m);
        l = __fmaf_rn(l, carry, p);

        const uint32_t vw = kv_hist[t].v_codes[lane];
        const float vs = oq_f16_bits_to_f32(kv_hist[t].v_scales[g]);
        const float vz = oq_f16_bits_to_f32(kv_hist[t].v_zeros[g]);
        const float p_scale = p * vs;
        const float p_zero = p * vz;
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            const float vc = __uint_as_float(0x4B000000u | ((vw >> (d * 4)) & 0xFu)) - 8388608.0f;
            acc[d] = __fmaf_rn(p_scale, vc, __fmaf_rn(acc[d], carry, p_zero));
        }
        m = next_m;
    }
    if (lane == 0) {
        partial_m[part] = m;
        partial_l[part] = l;
    }
    #pragma unroll
    for (int d = 0; d < 8; ++d) partial_acc[part * OQ_HEAD_DIM + lane * 8 + d] = acc[d];
}

__global__ void moe_gemv_had3_kernel(
    const float *__restrict__ x_in,
    const OQVec3Bit *__restrict__ w_rows,
    float *__restrict__ y_out,
    int out_rows,
    uint32_t layer_idx) {
    const int row = blockIdx.x;
    const int lane = threadIdx.x & 31;
    if (row >= out_rows) return;

    float x[8];
    #pragma unroll
    for (int d = 0; d < 8; ++d) x[d] = x_in[lane * 8 + d];
    oq_cuda::fwht_256_forward_warp(x, OQ_KV_SIGN_SEED, layer_idx, 2u, 0u, (unsigned int)lane);

    const int g = lane >> 2;
    const int j_base = (lane & 3) * 8;
    const float s = oq_f16_bits_to_f32(w_rows[row].scales[g]);
    const float z = oq_f16_bits_to_f32(w_rows[row].zeros[g]);
    float lane_dot = 0.0f;
    float lane_xsum = 0.0f;
    #pragma unroll
    for (int d = 0; d < 8; ++d) {
        const int j = j_base + d;
        const int bit_pos = j * 3;
        const int wi = g * 3 + (bit_pos >> 5);
        const int shift = bit_pos & 31;
        uint32_t code = w_rows[row].codes[wi] >> shift;
        if (shift > 29) code |= (w_rows[row].codes[wi + 1] << (32 - shift));
        code &= 7u;
        lane_dot = __fmaf_rn(x[d], (float)code, lane_dot);
        lane_xsum += x[d];
    }
    const float total = warp_sum_32(__fmaf_rn(s, lane_dot, z * lane_xsum));
    if (lane == 0) y_out[row] = total;
}

static float deterministic_rand(uint64_t *state) {
    *state = oq_splitmix64(*state);
    return (float)((double)(*state >> 11) * (1.0 / 9007199254740992.0)) * 2.0f - 1.0f;
}

static int find_global_argmax(const float *d_pm, const int *d_parg, int parts) {
    float h_pm[128];
    int h_parg[128];
    CUDA_CHECK(cudaMemcpy(h_pm, d_pm, sizeof(float) * parts, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_parg, d_parg, sizeof(int) * parts, cudaMemcpyDeviceToHost));
    int best_idx = h_parg[0];
    float best_val = h_pm[0];
    for (int i = 1; i < parts; ++i) {
        if (h_pm[i] > best_val) {
            best_val = h_pm[i];
            best_idx = h_parg[i];
        }
    }
    return best_idx;
}

int main(int argc, char **argv) {
    const char *json_out = NULL;
    for (int i = 1; i + 1 < argc; ++i) {
        if (strcmp(argv[i], "--json-out") == 0) json_out = argv[i + 1];
    }

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    const int seqs[] = {4096, 16384, 32768, 65536, 98304, 131072, 262144};
    const int n_seqs = (int)(sizeof(seqs) / sizeof(seqs[0]));
    const int max_seq = 262144;
    const int parts = 64;
    const float inv_sqrt_d = 1.0f / sqrtf((float)OQ_HEAD_DIM);

    float *h_q = (float *)malloc(sizeof(float) * OQ_HEAD_DIM);
    __half *h_q16 = (__half *)malloc(sizeof(__half) * OQ_HEAD_DIM);
    float *h_k = (float *)malloc(sizeof(float) * max_seq * OQ_HEAD_DIM);
    float *h_v = (float *)malloc(sizeof(float) * max_seq * OQ_HEAD_DIM);
    __half *h_k16 = (__half *)malloc(sizeof(__half) * max_seq * OQ_HEAD_DIM);
    __half *h_v16 = (__half *)malloc(sizeof(__half) * max_seq * OQ_HEAD_DIM);
    AffineK8V4Block *h_k8v4 = (AffineK8V4Block *)malloc(sizeof(AffineK8V4Block) * max_seq);

    uint64_t rng = 0x123456789ABCDEF0ULL;
    for (int d = 0; d < OQ_HEAD_DIM; ++d) {
        h_q[d] = deterministic_rand(&rng);
        h_q16[d] = __float2half(h_q[d]);
    }
    const int needle_pos = 1234;
    for (int t = 0; t < max_seq; ++t) {
        for (int d = 0; d < OQ_HEAD_DIM; ++d) {
            float kv = deterministic_rand(&rng) * 0.45f;
            float vv = deterministic_rand(&rng) * 0.45f;
            if (d == 0) kv = (t & 1) ? 18.0f : -18.0f;
            if (d == 128) kv = (t & 2) ? -16.0f : 16.0f;
            if (t == needle_pos) kv += h_q[d] * 1.15f;
            h_k[t * OQ_HEAD_DIM + d] = kv;
            h_v[t * OQ_HEAD_DIM + d] = vv;
            h_k16[t * OQ_HEAD_DIM + d] = __float2half(kv);
            h_v16[t * OQ_HEAD_DIM + d] = __float2half(vv);
        }
        OQVec4Bit v4;
        oq_quantize_4bit_host(&h_v[t * OQ_HEAD_DIM], &v4);
        memcpy(h_k8v4[t].v_codes, v4.codes, sizeof(v4.codes));
        memcpy(h_k8v4[t].v_scales, v4.scales, sizeof(v4.scales));
        memcpy(h_k8v4[t].v_zeros, v4.zeros, sizeof(v4.zeros));
        memset(h_k8v4[t].k_codes, 0, sizeof(h_k8v4[t].k_codes));
        for (int g = 0; g < OQ_NUM_GROUPS; ++g) {
            h_k8v4[t].k_scales[g] = oq_f32_to_f16_bits(0.1f);
            h_k8v4[t].k_zeros[g] = oq_f32_to_f16_bits(-10.0f);
        }
    }

    float *d_q = NULL, *d_k = NULL, *d_v = NULL, *d_out = NULL;
    __half *d_q16 = NULL, *d_k16 = NULL, *d_v16 = NULL;
    OQVec4Bit *d_k4 = NULL, *d_v4 = NULL;
    OQVec3BitG64 *d_k3 = NULL, *d_v3 = NULL;
    OQVec2BitG64 *d_k2 = NULL, *d_v2 = NULL;
    AffineK8V4Block *d_k8v4 = NULL;
    float *d_pm = NULL, *d_pl = NULL, *d_pacc = NULL;
    int *d_parg = NULL;

    CUDA_CHECK(cudaMalloc(&d_q, sizeof(float) * OQ_HEAD_DIM));
    CUDA_CHECK(cudaMalloc(&d_k, sizeof(float) * max_seq * OQ_HEAD_DIM));
    CUDA_CHECK(cudaMalloc(&d_v, sizeof(float) * max_seq * OQ_HEAD_DIM));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(float) * OQ_HEAD_DIM));
    CUDA_CHECK(cudaMalloc(&d_q16, sizeof(__half) * OQ_HEAD_DIM));
    CUDA_CHECK(cudaMalloc(&d_k16, sizeof(__half) * max_seq * OQ_HEAD_DIM));
    CUDA_CHECK(cudaMalloc(&d_v16, sizeof(__half) * max_seq * OQ_HEAD_DIM));
    CUDA_CHECK(cudaMalloc(&d_k4, sizeof(OQVec4Bit) * max_seq));
    CUDA_CHECK(cudaMalloc(&d_v4, sizeof(OQVec4Bit) * max_seq));
    CUDA_CHECK(cudaMalloc(&d_k3, sizeof(OQVec3BitG64) * max_seq));
    CUDA_CHECK(cudaMalloc(&d_v3, sizeof(OQVec3BitG64) * max_seq));
    CUDA_CHECK(cudaMalloc(&d_k2, sizeof(OQVec2BitG64) * max_seq));
    CUDA_CHECK(cudaMalloc(&d_v2, sizeof(OQVec2BitG64) * max_seq));
    CUDA_CHECK(cudaMalloc(&d_k8v4, sizeof(AffineK8V4Block) * max_seq));
    CUDA_CHECK(cudaMalloc(&d_pm, sizeof(float) * parts));
    CUDA_CHECK(cudaMalloc(&d_pl, sizeof(float) * parts));
    CUDA_CHECK(cudaMalloc(&d_pacc, sizeof(float) * parts * OQ_HEAD_DIM));
    CUDA_CHECK(cudaMalloc(&d_parg, sizeof(int) * parts));

    CUDA_CHECK(cudaMemcpy(d_q, h_q, sizeof(float) * OQ_HEAD_DIM, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k, sizeof(float) * max_seq * OQ_HEAD_DIM, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v, sizeof(float) * max_seq * OQ_HEAD_DIM, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q16, h_q16, sizeof(__half) * OQ_HEAD_DIM, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k16, h_k16, sizeof(__half) * max_seq * OQ_HEAD_DIM, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v16, h_v16, sizeof(__half) * max_seq * OQ_HEAD_DIM, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k8v4, h_k8v4, sizeof(AffineK8V4Block) * max_seq, cudaMemcpyHostToDevice));

    kv_append_rotated_k4v4_kernel<<<max_seq, 32>>>(d_k, d_v, d_k4, d_v4, max_seq, 0u);
    kv_append_rotated_k3v3_g64_kernel<<<max_seq, 32>>>(d_k, d_v, d_k3, d_v3, max_seq, 0u);
    kv_append_rotated_k2v2_g64_kernel<<<max_seq, 32>>>(d_k, d_v, d_k2, d_v2, max_seq, 0u);
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    const int iters = 100;

    FILE *jf = json_out ? fopen(json_out, "w") : NULL;
    if (jf) {
        fprintf(jf,
                "{\n"
                "  \"benchmark_type\": \"real8gb_cuda_fwht_microbench\",\n"
                "  \"gpu\": \"%s\",\n"
                "  \"l2_cache_bytes\": %d,\n"
                "  \"kv_bytes_per_tok_head\": {\"fp16\": 1024, \"affine_k8v4\": 480, \"rotated_k4v4\": 320, \"rotated_k3v3_g64\": 224, \"rotated_k2v2_g64\": 160},\n"
                "  \"compression_vs_fp16\": {\"rotated_k4v4\": 3.20, \"rotated_k3v3_g64\": 4.57, \"rotated_k2v2_g64\": 6.40},\n"
                "  \"results\": [\n",
                prop.name, prop.l2CacheSize);
    }

    printf("GPU: %s (L2 Cache: %.1f MB)\n", prop.name, prop.l2CacheSize / (1024.0 * 1024.0));
    for (int s_idx = 0; s_idx < n_seqs; ++s_idx) {
        const int T = seqs[s_idx];

        kv_decode_dense_fp16_ref_kernel<<<parts, 32>>>(d_q16, d_k16, d_v16, d_pm, d_pl, d_pacc, T, inv_sqrt_d);
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int it = 0; it < iters; ++it) kv_decode_dense_fp16_ref_kernel<<<parts, 32>>>(d_q16, d_k16, d_v16, d_pm, d_pl, d_pacc, T, inv_sqrt_d);
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float fp16_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&fp16_ms, ev0, ev1));
        const float fp16_us = (fp16_ms * 1000.0f) / (float)iters;

        kv_decode_affine_k8v4_ref_kernel<<<parts, 32>>>(d_q, d_k8v4, d_pm, d_pl, d_pacc, T, inv_sqrt_d);
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int it = 0; it < iters; ++it) kv_decode_affine_k8v4_ref_kernel<<<parts, 32>>>(d_q, d_k8v4, d_pm, d_pl, d_pacc, T, inv_sqrt_d);
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float k8v4_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&k8v4_ms, ev0, ev1));
        const float k8v4_us = (k8v4_ms * 1000.0f) / (float)iters;

        kv_decode_rotated_k4v4_kernel<<<parts, 32>>>(d_q, d_k4, d_v4, d_pm, d_pl, d_pacc, d_parg, T, 0u, inv_sqrt_d);
        kv_merge_rotated_kernel<<<1, 32>>>(d_pm, d_pl, d_pacc, d_out, parts, 0u);
        const int arg_k4 = find_global_argmax(d_pm, d_parg, parts);
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int it = 0; it < iters; ++it) {
            kv_decode_rotated_k4v4_kernel<<<parts, 32>>>(d_q, d_k4, d_v4, d_pm, d_pl, d_pacc, NULL, T, 0u, inv_sqrt_d);
            kv_merge_rotated_kernel<<<1, 32>>>(d_pm, d_pl, d_pacc, d_out, parts, 0u);
        }
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float rot4_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&rot4_ms, ev0, ev1));
        const float rot4_us = (rot4_ms * 1000.0f) / (float)iters;

        kv_decode_rotated_k3v3_g64_kernel<<<parts, 32>>>(d_q, d_k3, d_v3, d_pm, d_pl, d_pacc, d_parg, T, 0u, inv_sqrt_d);
        kv_merge_rotated_kernel<<<1, 32>>>(d_pm, d_pl, d_pacc, d_out, parts, 0u);
        const int arg_k3 = find_global_argmax(d_pm, d_parg, parts);
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int it = 0; it < iters; ++it) {
            kv_decode_rotated_k3v3_g64_kernel<<<parts, 32>>>(d_q, d_k3, d_v3, d_pm, d_pl, d_pacc, NULL, T, 0u, inv_sqrt_d);
            kv_merge_rotated_kernel<<<1, 32>>>(d_pm, d_pl, d_pacc, d_out, parts, 0u);
        }
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float rot3_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&rot3_ms, ev0, ev1));
        const float rot3_us = (rot3_ms * 1000.0f) / (float)iters;

        kv_decode_rotated_k2v2_g64_kernel<<<parts, 32>>>(d_q, d_k2, d_v2, d_pm, d_pl, d_pacc, d_parg, T, 0u, inv_sqrt_d);
        kv_merge_rotated_kernel<<<1, 32>>>(d_pm, d_pl, d_pacc, d_out, parts, 0u);
        const int arg_k2 = find_global_argmax(d_pm, d_parg, parts);
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int it = 0; it < iters; ++it) {
            kv_decode_rotated_k2v2_g64_kernel<<<parts, 32>>>(d_q, d_k2, d_v2, d_pm, d_pl, d_pacc, NULL, T, 0u, inv_sqrt_d);
            kv_merge_rotated_kernel<<<1, 32>>>(d_pm, d_pl, d_pacc, d_out, parts, 0u);
        }
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float rot2_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&rot2_ms, ev0, ev1));
        const float rot2_us = (rot2_ms * 1000.0f) / (float)iters;

        printf("  T=%6d | fp16=%7.1fus | k8v4=%7.1fus | k4v4(3.2x)=%6.1fus(%d) | k3v3(4.6x)=%6.1fus(%d,%.2fx) | k2v2(6.4x)=%6.1fus(%d,%.2fx)\n",
               T, fp16_us, k8v4_us,
               rot4_us, arg_k4 == needle_pos,
               rot3_us, arg_k3 == needle_pos, fp16_us / rot3_us,
               rot2_us, arg_k2 == needle_pos, fp16_us / rot2_us);
        if (jf) {
            fprintf(jf,
                    "    {\"seq_len\": %d, \"fp16_us\": %.3f, \"k8v4_us\": %.3f, "
                    "\"rotated_k4v4_us\": %.3f, \"rotated_k3v3_g64_us\": %.3f, \"rotated_k2v2_g64_us\": %.3f, "
                    "\"speedup_k4v4_vs_fp16\": %.3f, \"speedup_k3v3_vs_fp16\": %.3f, \"speedup_k2v2_vs_fp16\": %.3f, "
                    "\"speedup_k3v3_vs_k8v4\": %.3f, \"speedup_k2v2_vs_k8v4\": %.3f, "
                    "\"needle_k4v4\": %s, \"needle_k3v3\": %s, \"needle_k2v2\": %s}%s\n",
                    T, fp16_us, k8v4_us,
                    rot4_us, rot3_us, rot2_us,
                    fp16_us / rot4_us, fp16_us / rot3_us, fp16_us / rot2_us,
                    k8v4_us / rot3_us, k8v4_us / rot2_us,
                    (arg_k4 == needle_pos) ? "true" : "false",
                    (arg_k3 == needle_pos) ? "true" : "false",
                    (arg_k2 == needle_pos) ? "true" : "false",
                    (s_idx + 1 < n_seqs) ? "," : "");
        }
    }

    if (jf) {
        fprintf(jf, "  ]\n}\n");
        fclose(jf);
    }

    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_k));
    CUDA_CHECK(cudaFree(d_v));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_q16));
    CUDA_CHECK(cudaFree(d_k16));
    CUDA_CHECK(cudaFree(d_v16));
    CUDA_CHECK(cudaFree(d_k4));
    CUDA_CHECK(cudaFree(d_v4));
    CUDA_CHECK(cudaFree(d_k3));
    CUDA_CHECK(cudaFree(d_v3));
    CUDA_CHECK(cudaFree(d_k2));
    CUDA_CHECK(cudaFree(d_v2));
    CUDA_CHECK(cudaFree(d_k8v4));
    CUDA_CHECK(cudaFree(d_pm));
    CUDA_CHECK(cudaFree(d_pl));
    CUDA_CHECK(cudaFree(d_pacc));
    CUDA_CHECK(cudaFree(d_parg));
    free(h_q);
    free(h_q16);
    free(h_k);
    free(h_v);
    free(h_k16);
    free(h_v16);
    free(h_k8v4);
    return 0;
}
