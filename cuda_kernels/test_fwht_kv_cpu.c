/*
 * Copyright 2026 openquantum contributors
 *
 * Pure C99 standalone numerical oracle for cuda_kernels/fwht_kv_hadamard.cuh.
 * Verifies Lean 4 invariants (involution, Parseval, inner-product invariance),
 * outlier-spike Needle-in-a-Haystack K4/V4 recall, and 3-bit Hadamard MoE accuracy.
 */

#include "fwht_kv_hadamard.cuh"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static float next_uniform(uint64_t *rng) {
    *rng = oq_splitmix64(*rng);
    return (float)((double)(*rng >> 11) * (1.0 / 9007199254740992.0)) * 2.0f - 1.0f;
}

static float dot256(const float a[OQ_HEAD_DIM], const float b[OQ_HEAD_DIM]) {
    double acc = 0.0;
    for (int i = 0; i < OQ_HEAD_DIM; ++i) {
        acc += (double)a[i] * (double)b[i];
    }
    return (float)acc;
}

static float energy256(const float a[OQ_HEAD_DIM]) {
    return dot256(a, a);
}

int main(void) {
    uint64_t rng = 0xCAFEBABE20261216ULL;
    double max_inv_err = 0.0;
    double max_parseval_rel = 0.0;
    double max_dot_rel = 0.0;

    float q[OQ_HEAD_DIM], k[OQ_HEAD_DIM];
    float q_rot[OQ_HEAD_DIM], k_rot[OQ_HEAD_DIM], q_rec[OQ_HEAD_DIM];

    for (int trial = 0; trial < 64; ++trial) {
        for (int i = 0; i < OQ_HEAD_DIM; ++i) {
            q[i] = next_uniform(&rng);
            k[i] = next_uniform(&rng);
        }
        if ((trial % 8) == 0) {
            q[trial & 255] = 24.0f;
            k[(trial * 7) & 255] = -18.0f;
        }
        oq_rht_256_forward_host(q, q_rot, OQ_KV_SIGN_SEED, 0U, 0U, 0U);
        oq_rht_256_inverse_host(q_rot, q_rec, OQ_KV_SIGN_SEED, 0U, 0U, 0U);
        oq_rht_256_forward_host(k, k_rot, OQ_KV_SIGN_SEED, 0U, 0U, 0U);

        for (int i = 0; i < OQ_HEAD_DIM; ++i) {
            const double err = fabs((double)q_rec[i] - (double)q[i]);
            if (err > max_inv_err) max_inv_err = err;
        }
        const double e_in = (double)energy256(q);
        const double e_rot = (double)energy256(q_rot);
        const double p_rel = fabs(e_rot - e_in) / (e_in > 1e-6 ? e_in : 1.0);
        if (p_rel > max_parseval_rel) max_parseval_rel = p_rel;

        const double d_ref = (double)dot256(q, k);
        const double d_rot = (double)dot256(q_rot, k_rot);
        const double d_rel = fabs(d_rot - d_ref) / (fabs(d_ref) + 1.0);
        if (d_rel > max_dot_rel) max_dot_rel = d_rel;
    }

    /* Outlier-spike KV Needle-in-a-Haystack simulation */
    const int n_queries = 16;
    const int seq_len = 256;
    int naive_hits = 0;
    int rot_hits = 0;
    double naive_mae_sum = 0.0;
    double rot_mae_sum = 0.0;

    for (int qi = 0; qi < n_queries; ++qi) {
        for (int i = 0; i < OQ_HEAD_DIM; ++i) q[i] = next_uniform(&rng);
        oq_rht_256_forward_host(q, q_rot, OQ_KV_SIGN_SEED, 1U, 0U, 0U);

        const int needle_pos = (qi * 13 + 7) % seq_len;
        int ref_best = 0, naive_best = 0, rot_best = 0;
        float ref_max = -1e30f, naive_max = -1e30f, rot_max = -1e30f;

        for (int t = 0; t < seq_len; ++t) {
            for (int i = 0; i < OQ_HEAD_DIM; ++i) {
                k[i] = next_uniform(&rng) * 0.45f;
            }
            /* Inject persistent transformer outlier channels matching attention K-channel behavior */
            k[0] = (t & 1) ? 18.0f : -18.0f;
            k[128] = (t & 2) ? -16.0f : 16.0f;
            if (t == needle_pos) {
                for (int i = 0; i < OQ_HEAD_DIM; ++i) k[i] += 1.15f * q[i];
            }

            const float ref_score = dot256(q, k);
            OQVec4Bit q_naive, q_rot_k;
            oq_quantize_4bit_host(k, &q_naive);
            oq_rht_256_forward_host(k, k_rot, OQ_KV_SIGN_SEED, 1U, 0U, 0U);
            oq_quantize_4bit_host(k_rot, &q_rot_k);

            const float n_score = oq_dot_4bit_host(q, &q_naive);
            const float r_score = oq_dot_4bit_host(q_rot, &q_rot_k);

            naive_mae_sum += fabs((double)n_score - (double)ref_score);
            rot_mae_sum += fabs((double)r_score - (double)ref_score);

            if (ref_score > ref_max) { ref_max = ref_score; ref_best = t; }
            if (n_score > naive_max) { naive_max = n_score; naive_best = t; }
            if (r_score > rot_max) { rot_max = r_score; rot_best = t; }
        }
        if (naive_best == ref_best) naive_hits++;
        if (rot_best == ref_best) rot_hits++;
    }

    /* 3-bit Hadamard MoE expert GEMV comparison */
    const int moe_rows = 64;
    double moe_sq_ref = 0.0;
    double moe_sq_naive = 0.0;
    double moe_sq_had = 0.0;
    for (int i = 0; i < OQ_HEAD_DIM; ++i) q[i] = next_uniform(&rng);
    oq_rht_256_forward_host(q, q_rot, OQ_KV_SIGN_SEED, 2U, 2U, 0U);

    for (int r = 0; r < moe_rows; ++r) {
        for (int i = 0; i < OQ_HEAD_DIM; ++i) k[i] = next_uniform(&rng) * 0.5f;
        k[(r * 11) & 255] = (r & 1) ? 14.0f : -14.0f;
        k[(r * 29 + 3) & 255] = (r & 2) ? -11.5f : 11.5f;

        const double ref_y = (double)dot256(q, k);
        OQVec3Bit w_naive, w_had;
        oq_quantize_3bit_host(k, &w_naive);
        oq_rht_256_forward_host(k, k_rot, OQ_KV_SIGN_SEED, 2U, 2U, 0U);
        oq_quantize_3bit_host(k_rot, &w_had);

        const double y_naive = (double)oq_dot_3bit_host(q, &w_naive);
        const double y_had = (double)oq_dot_3bit_host(q_rot, &w_had);

        moe_sq_ref += ref_y * ref_y;
        moe_sq_naive += (y_naive - ref_y) * (y_naive - ref_y);
        moe_sq_had += (y_had - ref_y) * (y_had - ref_y);
    }

    const double naive_mae = naive_mae_sum / (double)(n_queries * seq_len);
    const double rot_mae = rot_mae_sum / (double)(n_queries * seq_len);
    const double moe_naive_l2 = sqrt(moe_sq_naive / moe_sq_ref);
    const double moe_had_l2 = sqrt(moe_sq_had / moe_sq_ref);
    const int k4v4_bytes = (int)(sizeof(OQVec4Bit) * 2);
    const double kv_comp_vs_fp16 = 1024.0 / (double)k4v4_bytes;
    const double kv_saved_vs_k8v4 = (480.0 - (double)k4v4_bytes) / 480.0;

    /* Double-Hadamard Clifford (D_2 * H_256 * D_1 * H_256) + 2-bit Group-64 oracle */
    double clifford_dot_rel = 0.0;
    double naive2_mae_sum = 0.0;
    double cliff2_mae_sum = 0.0;
    int cliff2_hits = 0;
    for (int qi = 0; qi < n_queries; ++qi) {
        for (int i = 0; i < OQ_HEAD_DIM; ++i) q[i] = next_uniform(&rng);
        oq_double_clifford_256_forward_host(q, q_rot, 42ULL, 1337ULL);
        const int needle_pos = (qi * 19 + 3) % seq_len;
        int ref_best = 0, cliff2_best = 0;
        float ref_max = -1e30f, cliff2_max = -1e30f;
        for (int t = 0; t < seq_len; ++t) {
            for (int i = 0; i < OQ_HEAD_DIM; ++i) k[i] = next_uniform(&rng) * 0.45f;
            k[0] = (t & 1) ? 18.0f : -18.0f;
            k[32] = (t & 2) ? 16.0f : -16.0f;
            k[128] = (t & 2) ? -15.0f : 15.0f;
            k[160] = (t & 1) ? -14.0f : 14.0f;
            if (t == needle_pos) {
                for (int i = 0; i < OQ_HEAD_DIM; ++i) k[i] += 1.20f * q[i];
            }
            const double d_ref = (double)dot256(q, k);
            oq_double_clifford_256_forward_host(k, k_rot, 42ULL, 1337ULL);
            const double d_cl = (double)dot256(q_rot, k_rot);
            const double dr = fabs(d_cl - d_ref) / (fabs(d_ref) + 1.0);
            if (dr > clifford_dot_rel) clifford_dot_rel = dr;

            OQVec2BitG64Host k2_naive, k2_cliff;
            oq_quantize_2bit_g64_host(k, &k2_naive);
            oq_quantize_2bit_g64_host(k_rot, &k2_cliff);
            const float n2_score = oq_dot_2bit_g64_host(q, &k2_naive);
            const float c2_score = oq_dot_2bit_g64_host(q_rot, &k2_cliff);
            naive2_mae_sum += fabs((double)n2_score - d_ref);
            cliff2_mae_sum += fabs((double)c2_score - d_ref);
            if ((float)d_ref > ref_max) { ref_max = (float)d_ref; ref_best = t; }
            if (c2_score > cliff2_max) { cliff2_max = c2_score; cliff2_best = t; }
        }
        if (cliff2_best == ref_best) cliff2_hits++;
    }
    const double naive2_mae = naive2_mae_sum / (double)(n_queries * seq_len);
    const double cliff2_mae = cliff2_mae_sum / (double)(n_queries * seq_len);
    const double cliff2_mae_red_pct = (naive2_mae > 0.0) ? ((naive2_mae - cliff2_mae) / naive2_mae) * 100.0 : 0.0;

    printf(
        "{\n"
        "  \"involution_max_err\": %.8f,\n"
        "  \"parseval_max_rel_err\": %.8f,\n"
        "  \"dot_invariance_max_rel_err\": %.8f,\n"
        "  \"naive_k4v4_needle_recall\": %.4f,\n"
        "  \"rotated_k4v4_needle_recall\": %.4f,\n"
        "  \"naive_k4v4_mae\": %.6f,\n"
        "  \"rotated_k4v4_mae\": %.6f,\n"
        "  \"moe_naive_3bit_rel_l2\": %.6f,\n"
        "  \"moe_hadamard_3bit_rel_l2\": %.6f,\n"
        "  \"rotated_k4v4_bytes_per_tok_head\": %d,\n"
        "  \"moe_had3_bytes_per_256\": %d,\n"
        "  \"kv_compression_vs_fp16\": %.4f,\n"
        "  \"kv_bandwidth_saved_vs_k8v4\": %.4f,\n"
        "  \"clifford_dot_err\": %.8f,\n"
        "  \"clifford_k2_needle_recall\": %.4f,\n"
        "  \"clifford_k2_mae_reduction_pct\": %.2f\n"
        "}\n",
        max_inv_err,
        max_parseval_rel,
        max_dot_rel,
        (double)naive_hits / (double)n_queries,
        (double)rot_hits / (double)n_queries,
        naive_mae,
        rot_mae,
        moe_naive_l2,
        moe_had_l2,
        k4v4_bytes,
        (int)sizeof(OQVec3Bit),
        kv_comp_vs_fp16,
        kv_saved_vs_k8v4,
        clifford_dot_rel,
        (double)cliff2_hits / (double)n_queries,
        cliff2_mae_red_pct
    );

    if (max_inv_err >= 1e-4 || max_parseval_rel >= 1e-4 || max_dot_rel >= 1e-4 || clifford_dot_rel >= 1e-4) {
        return 2;
    }
    if (rot_hits < n_queries || rot_mae >= naive_mae || cliff2_hits < n_queries || cliff2_mae >= naive2_mae) {
        return 3;
    }
    if (moe_had_l2 >= moe_naive_l2) {
        return 4;
    }
    return 0;
}
