// Strided zero-copy FLASH_ATTN specialized for the vision tower (dk=64).
// Bidirectional, NO mask: the host planner selects this kernel only when
// dk==64, has_mask==0, n_head==n_head_kv and K/V are F16 (see the
// d3d12-fa-tower.txt gate in ggml_d3d12.cpp); every other FLASH_ATTN_EXT
// shape keeps the generic kernel (ggml_d3d12_flash_attn_f16.hlsl). The mask
// SRV (t4) is bound by the host as usual but is never loaded here.
//
// Derived from the dk=256 sibling shape (ggml_d3d12_flash_attn_f16_d256.hlsl:
// one flat K/V LDS backing store, reused views) retuned for dk=64, where the
// generic 16x16 tiling spends its time on barriers and on the one-thread-
// per-row online softmax. This variant:
//   - QT=32 query rows x KVSTEP=32 KV positions per workgroup per step
//     (the generic kernel is 16x16; half the steps, half the barrier count
//     and half the global K/V re-reads per query tile);
//   - QK as a 2x2 register tile: each thread owns rows {2*rp, 2*rp+1} and
//     slots {2*sp, 2*sp+1} (rp=tid>>4, sp=tid&15) and sweeps d once, loading
//     2 Q + 2 K values per 4 FMAs (the generic kernel loads 2 per FMA);
//   - online softmax parallel over all 256 threads: 8 threads per query row
//     (sub=tid&7), each owns 4 scores, local max/sum combined through
//     partMax/partSum instead of one serial thread per row;
//   - PV with 8 named accumulators: tid&63 is the output dim, tid>>6 the
//     row group, acc_j owns row (tid>>6) + j*4 (stride NUM_THREADS/DIM=4),
//     so each V LDS load feeds 8 FMAs (generic dk64: 4);
//   - K and V tiles share one flat backing store (K view [64][33] = 2112
//     floats, V view [32][65] = 2080): the K view is dead after QK, so the
//     V load overwrites it after the post-QK barrier, in the same segment
//     as the softmax phase-1 reads (disjoint LDS arrays).
// LDS budget: q 32*65*4=8320 B + kv union 2112*4=8448 B + p 32*33*4=4224 B
// + partMax/partSum 2*1024 B + mrow/lrow/alpha 384 B = 23424 B (~22.9 KiB),
// under the 32 KiB groupshared budget. Strides 65/33 (elem+1) keep the
// load-store patterns conflict-free (see the index simulation in
// Plano/Agentes/TTFT/heavy/h23-fa-tower-kernel.md).
//
// b0 is byte-identical to the generic kernel (same 16 dwords; the host
// planner needs no tower-specific constants):
//   c[0]=n_kv c[1]=N c[2]=n_head c[3]=n_head_kv c[4]=dk=64 c[5]=scale bits
//   c[6]=q_nb1 c[7]=q_nb2 c[8]=k_nb1 c[9]=k_nb2 c[10]=v_nb1 c[11]=v_nb2
//   c[12]=mask_nb1 c[13]=has_mask c[14]=kv_step_pad c[15]=flags
// c[12..15] are unused by this kernel (no mask path exists here).
// Q is [dk, n_tokens, n_head] F32 with the planner strides, K/V are F16
// with their production strides (contiguous after the tower CAST), and Y
// is F32 [dk, n_head, N] contiguous, exactly as the generic kernel.
// Dispatch(n_head, ceil(N/32), 1). 256 threads.
// Tails: N and n_kv need not be multiples of 32. Query rows >= N load
// zeros, have their scores forced to -inf, keep lrow==0 and are never
// stored; KV slots >= n_kv stage zeros and are forced to -inf. The tower
// shape (1024) is an exact multiple, so the fast path has no tail work
// beyond the predicated stores.
// F16 is a load format only; QK/softmax/AV stay in F32.

#ifndef NUM_THREADS
#define NUM_THREADS 256
#endif

cbuffer Params : register(b0) {
    uint n_kv;
    uint N;
    uint n_head;
    uint n_head_kv;
    uint dk;
    uint scale_bits;
    uint q_nb1;
    uint q_nb2;
    uint k_nb1;
    uint k_nb2;
    uint v_nb1;
    uint v_nb2;
    uint m_nb1;
    uint has_mask;
    uint kv_step_pad;
    uint flags;
};

ByteAddressBuffer Q : register(t1);
ByteAddressBuffer K : register(t2);
ByteAddressBuffer V : register(t3);
ByteAddressBuffer Mask : register(t4); // bound by host, never loaded (no-mask gate)
RWStructuredBuffer<float> Y : register(u0);

#define DIM 64u
#define QT 32u
#define KVSTEP 32u
#define QSTRIDE (DIM + 1u)     // qLds view is [QT][QSTRIDE]
#define KSTRIDE (KVSTEP + 1u)  // K view is [DIM][KSTRIDE]
#define VSTRIDE (DIM + 1u)     // V view is [KVSTEP][VSTRIDE]
#define PSTRIDE (KVSTEP + 1u)  // p view is [QT][PSTRIDE]
#define SSUB 8u                // softmax threads per query row (256/QT)
#define SSLOTS (KVSTEP / SSUB) // scores per softmax thread (4)

groupshared float qLds[QT][QSTRIDE];          // 8320 B
groupshared float kvTile[DIM * KSTRIDE];       // 8448 B, K then V view
groupshared float p[QT][PSTRIDE];              // 4224 B, scores then weights
groupshared float partMax[QT][SSUB];           // 1024 B
groupshared float partSum[QT][SSUB];           // 1024 B
groupshared float mrow[QT];
groupshared float lrow[QT];
groupshared float alpha[QT];

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint head = gid.x;
    const uint tile = gid.y;
    const uint kv_head = n_head_kv > 0u ? (head * n_head_kv) / n_head : 0u;
    const float scale = asfloat(scale_bits);

    // Q tile: QT rows x DIM dims. 256 threads as 32 rows x 8 chunks, each
    // thread loading two Load4 groups of 4 dims (d and d+32).
    {
        const uint qrow = tid >> 3;
        const uint chunk = tid & 7u;
        const uint token = tile * QT + qrow;
        const uint q_base = head * q_nb2 + min(token, N - 1u) * q_nb1;
        [unroll]
        for (uint g = 0u; g < 2u; ++g) {
            const uint d = chunk * 4u + g * 32u;
            const uint4 qv =
                token < N ? Q.Load4(q_base + d * 4u) : uint4(0u, 0u, 0u, 0u);
            qLds[qrow][d + 0u] = asfloat(qv.x);
            qLds[qrow][d + 1u] = asfloat(qv.y);
            qLds[qrow][d + 2u] = asfloat(qv.z);
            qLds[qrow][d + 3u] = asfloat(qv.w);
        }
    }
    if (tid < QT) {
        mrow[tid] = -1.0e30f;
        lrow[tid] = 0.0f;
        alpha[tid] = 1.0f;
    }
    GroupMemoryBarrierWithGroupSync();

    // QK register tile: rows {2*rp, 2*rp+1}, slots {2*sp, 2*sp+1}. The 16x16
    // (rp, sp) grid covers the 32x32 dot tile exactly once.
    const uint rp = tid >> 4;
    const uint sp = tid & 15u;
    const uint qrow0 = 2u * rp;
    const uint qrow1 = qrow0 + 1u;
    const uint slot0 = 2u * sp;
    const uint slot1 = slot0 + 1u;
    const uint token0 = tile * QT + qrow0;
    const uint token1 = token0 + 1u;

    // PV remap: odim = tid&63, row_j = (tid>>6) + j*(NUM_THREADS/DIM).
    const uint odim = tid & 63u;
    const uint ogroup = tid >> 6;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

    // K/V staging mapping (both loads): kv_local = tid>>3 (32 KV rows),
    // chunk = tid&7 loading two groups of 4 dims (d and d+32), one Load2
    // (4 x F16) per group. With these strides every store of a warp hits
    // distinct banks (simulation in the H23 report).
    const uint ld_kv = tid >> 3;
    const uint ld_chunk = tid & 7u;

    for (uint kv0 = 0u; kv0 < n_kv; kv0 += KVSTEP) {
        // K load into the flat tile, K view [d][kv_local].
        {
            const uint kv = kv0 + ld_kv;
            const bool valid_kv = kv < n_kv;
            const uint safe_kv = min(kv, n_kv - 1u);
            const uint k_off = kv_head * k_nb2 + safe_kv * k_nb1;
            [unroll]
            for (uint g = 0u; g < 2u; ++g) {
                const uint d = ld_chunk * 4u + g * 32u;
                const uint2 kpair = K.Load2(k_off + d * 2u);
                const uint kb = d * KSTRIDE + ld_kv;
                kvTile[kb + 0u * KSTRIDE] =
                    valid_kv ? f16tof32(kpair.x & 0xffffu) : 0.0f;
                kvTile[kb + 1u * KSTRIDE] =
                    valid_kv ? f16tof32(kpair.x >> 16) : 0.0f;
                kvTile[kb + 2u * KSTRIDE] =
                    valid_kv ? f16tof32(kpair.y & 0xffffu) : 0.0f;
                kvTile[kb + 3u * KSTRIDE] =
                    valid_kv ? f16tof32(kpair.y >> 16) : 0.0f;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // QK register tile: one d-sweep feeds all four dots. Invalid
        // (token, kv) pairs are forced to -inf at the p[] store below.
        {
            float dot00 = 0.0f, dot01 = 0.0f, dot10 = 0.0f, dot11 = 0.0f;
            [unroll]
            for (uint d = 0u; d < DIM; ++d) {
                const float q0 = qLds[qrow0][d];
                const float q1 = qLds[qrow1][d];
                const float k0 = kvTile[d * KSTRIDE + slot0];
                const float k1 = kvTile[d * KSTRIDE + slot1];
                dot00 += q0 * k0;
                dot01 += q0 * k1;
                dot10 += q1 * k0;
                dot11 += q1 * k1;
            }
            const bool kv0_ok = (kv0 + slot0) < n_kv;
            const bool kv1_ok = (kv0 + slot1) < n_kv;
            p[qrow0][slot0] = (token0 < N && kv0_ok) ? dot00 * scale : -1.0e30f;
            p[qrow0][slot1] = (token0 < N && kv1_ok) ? dot01 * scale : -1.0e30f;
            p[qrow1][slot0] = (token1 < N && kv0_ok) ? dot10 * scale : -1.0e30f;
            p[qrow1][slot1] = (token1 < N && kv1_ok) ? dot11 * scale : -1.0e30f;
        }
        GroupMemoryBarrierWithGroupSync();

        // One segment, disjoint LDS: V load over the dead K view
        // ([kv_local][d] view) plus softmax phase 1 (per-subthread local
        // max of its 4 scores). The barrier above proves every QK read of
        // the K view and every p[] write is done.
        {
            const uint kv = kv0 + ld_kv;
            const bool valid_kv = kv < n_kv;
            const uint safe_kv = min(kv, n_kv - 1u);
            const uint v_off = kv_head * v_nb2 + safe_kv * v_nb1;
            const uint vb = ld_kv * VSTRIDE;
            [unroll]
            for (uint g = 0u; g < 2u; ++g) {
                const uint d = ld_chunk * 4u + g * 32u;
                const uint2 vpair = V.Load2(v_off + d * 2u);
                kvTile[vb + d + 0u] = valid_kv ? f16tof32(vpair.x & 0xffffu) : 0.0f;
                kvTile[vb + d + 1u] = valid_kv ? f16tof32(vpair.x >> 16) : 0.0f;
                kvTile[vb + d + 2u] = valid_kv ? f16tof32(vpair.y & 0xffffu) : 0.0f;
                kvTile[vb + d + 3u] = valid_kv ? f16tof32(vpair.y >> 16) : 0.0f;
            }
        }
        // Softmax phase 1: row = tid>>3, sub = tid&7, slots sub*4..sub*4+3.
        const uint srow = tid >> 3;
        const uint ssub = tid & 7u;
        const uint sbase = ssub * SSLOTS;
        const bool row_valid = (tile * QT + srow) < N;
        float rmax;
        float corr;
        {
            float local_max = -1.0e30f;
            [unroll]
            for (uint i = 0u; i < SSLOTS; ++i) {
                const uint s = sbase + i;
                if (row_valid && (kv0 + s) < n_kv)
                    local_max = max(local_max, p[srow][s]);
            }
            partMax[srow][ssub] = local_max;
        }
        GroupMemoryBarrierWithGroupSync();

        // Softmax phase 2: row max = max of the 8 partMax values (the same
        // reduction in every subthread of the row), weights replace the
        // scores in p[], each thread sums its 4 weights into partSum.
        {
            rmax = partMax[srow][0];
            [unroll]
            for (uint sub = 1u; sub < SSUB; ++sub)
                rmax = max(rmax, partMax[srow][sub]);
            const float old_max = mrow[srow];
            corr = (old_max > -1.0e29f && rmax > -1.0e29f) ? exp(old_max - rmax) : 0.0f;
            float local_sum = 0.0f;
            [unroll]
            for (uint i = 0u; i < SSLOTS; ++i) {
                const uint s = sbase + i;
                float w = 0.0f;
                if (row_valid && (kv0 + s) < n_kv && p[srow][s] > -1.0e29f)
                    w = exp(p[srow][s] - rmax);
                p[srow][s] = w;
                local_sum += w;
            }
            partSum[srow][ssub] = local_sum;
        }
        GroupMemoryBarrierWithGroupSync();

        // Online-softmax state update: one thread per row owns the write;
        // alpha/mrow/lrow are read by every thread in PV below, after B5.
        if (ssub == 0u) {
            float total = 0.0f;
            [unroll]
            for (uint sub = 0u; sub < SSUB; ++sub)
                total += partSum[srow][sub];
            lrow[srow] = lrow[srow] * corr + total;
            mrow[srow] = rmax;
            alpha[srow] = corr;
        }
        GroupMemoryBarrierWithGroupSync();

        // PV: one V load feeds the 8 accumulators of this thread.
        acc0 *= alpha[ogroup + 0u * (NUM_THREADS / DIM)];
        acc1 *= alpha[ogroup + 1u * (NUM_THREADS / DIM)];
        acc2 *= alpha[ogroup + 2u * (NUM_THREADS / DIM)];
        acc3 *= alpha[ogroup + 3u * (NUM_THREADS / DIM)];
        acc4 *= alpha[ogroup + 4u * (NUM_THREADS / DIM)];
        acc5 *= alpha[ogroup + 5u * (NUM_THREADS / DIM)];
        acc6 *= alpha[ogroup + 6u * (NUM_THREADS / DIM)];
        acc7 *= alpha[ogroup + 7u * (NUM_THREADS / DIM)];
        [unroll]
        for (uint s3 = 0u; s3 < KVSTEP; ++s3) {
            const float vf = kvTile[s3 * VSTRIDE + odim];
            acc0 += p[ogroup + 0u * (NUM_THREADS / DIM)][s3] * vf;
            acc1 += p[ogroup + 1u * (NUM_THREADS / DIM)][s3] * vf;
            acc2 += p[ogroup + 2u * (NUM_THREADS / DIM)][s3] * vf;
            acc3 += p[ogroup + 3u * (NUM_THREADS / DIM)][s3] * vf;
            acc4 += p[ogroup + 4u * (NUM_THREADS / DIM)][s3] * vf;
            acc5 += p[ogroup + 5u * (NUM_THREADS / DIM)][s3] * vf;
            acc6 += p[ogroup + 6u * (NUM_THREADS / DIM)][s3] * vf;
            acc7 += p[ogroup + 7u * (NUM_THREADS / DIM)][s3] * vf;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    // Epilogue: acc_j owns (token = tile*QT + ogroup + j*4, dim = odim).
    {
        const uint r0 = ogroup + 0u * (NUM_THREADS / DIM);
        const uint r1 = ogroup + 1u * (NUM_THREADS / DIM);
        const uint r2 = ogroup + 2u * (NUM_THREADS / DIM);
        const uint r3 = ogroup + 3u * (NUM_THREADS / DIM);
        const uint r4 = ogroup + 4u * (NUM_THREADS / DIM);
        const uint r5 = ogroup + 5u * (NUM_THREADS / DIM);
        const uint r6 = ogroup + 6u * (NUM_THREADS / DIM);
        const uint r7 = ogroup + 7u * (NUM_THREADS / DIM);
        if (tile * QT + r0 < N) {
            const uint tok = tile * QT + r0;
            const float inv = lrow[r0] > 0.0f ? (1.0f / lrow[r0]) : 0.0f;
            Y[(tok * n_head + head) * DIM + odim] = acc0 * inv;
        }
        if (tile * QT + r1 < N) {
            const uint tok = tile * QT + r1;
            const float inv = lrow[r1] > 0.0f ? (1.0f / lrow[r1]) : 0.0f;
            Y[(tok * n_head + head) * DIM + odim] = acc1 * inv;
        }
        if (tile * QT + r2 < N) {
            const uint tok = tile * QT + r2;
            const float inv = lrow[r2] > 0.0f ? (1.0f / lrow[r2]) : 0.0f;
            Y[(tok * n_head + head) * DIM + odim] = acc2 * inv;
        }
        if (tile * QT + r3 < N) {
            const uint tok = tile * QT + r3;
            const float inv = lrow[r3] > 0.0f ? (1.0f / lrow[r3]) : 0.0f;
            Y[(tok * n_head + head) * DIM + odim] = acc3 * inv;
        }
        if (tile * QT + r4 < N) {
            const uint tok = tile * QT + r4;
            const float inv = lrow[r4] > 0.0f ? (1.0f / lrow[r4]) : 0.0f;
            Y[(tok * n_head + head) * DIM + odim] = acc4 * inv;
        }
        if (tile * QT + r5 < N) {
            const uint tok = tile * QT + r5;
            const float inv = lrow[r5] > 0.0f ? (1.0f / lrow[r5]) : 0.0f;
            Y[(tok * n_head + head) * DIM + odim] = acc5 * inv;
        }
        if (tile * QT + r6 < N) {
            const uint tok = tile * QT + r6;
            const float inv = lrow[r6] > 0.0f ? (1.0f / lrow[r6]) : 0.0f;
            Y[(tok * n_head + head) * DIM + odim] = acc6 * inv;
        }
        if (tile * QT + r7 < N) {
            const uint tok = tile * QT + r7;
            const float inv = lrow[r7] > 0.0f ? (1.0f / lrow[r7]) : 0.0f;
            Y[(tok * n_head + head) * DIM + odim] = acc7 * inv;
        }
    }
}
