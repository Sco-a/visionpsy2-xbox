// Strided zero-copy FLASH_ATTN specialized for the vision tower (dk=64),
// transposed QT=48 variant of ggml_d3d12_flash_attn_f16_tower.hlsl. The
// host planner selects this kernel only under the same shape predicate as
// the tower kernel (dk==64, has_mask==0, n_head==n_head_kv, K/V F16) plus
// the opt-in d3d12-fa-tower48.txt knob (see ggml_d3d12.cpp); every other
// FLASH_ATTN_EXT shape keeps the tower32 or generic kernel. The mask SRV
// (t4) is bound by the host as usual but is never loaded here.
//
// Design: Plano/Agentes/TTFT/heavy/h48-fa-tower-pass2.md sec.5 (variant
// S1). Same structure and barrier discipline as the tower kernel (one
// flat K/V LDS backing store, V load fused into the softmax phase-1
// segment, 6 barriers per KV step), retuned geometry:
//   - QT=48 query rows x KVSTEP=32 KV positions per workgroup per step
//     (tower32 is 32x32): with 256 threads the dots per thread rise from
//     4 to 6 and staging/barriers per FLOP fall by a third;
//   - Q load flat over 768 groups of 4 dims (3 Load4 per thread);
//   - QK as a 3x2 register tile: each thread owns rows {3*rp, 3*rp+1,
//     3*rp+2} and slots {2*sp, 2*sp+1} (rp=tid>>4, sp=tid&15) and sweeps
//     d once, loading 3 Q + 2 K values per 6 FMAs (tower32: 2+2 per 4);
//   - online softmax parallel over the first 192 threads: 4 threads per
//     query row (srow=tid>>2, sub=tid&3), each owns 8 scores, combined
//     through partMax/partSum[48][4]; threads 192..255 skip the SM work
//     between the unconditional barriers (they still stage V);
//   - PV with 12 named accumulators: rg=tid>>4 owns rows {3*rg+j} and
//     dg=tid&15 owns dims {dg, dg+16, dg+32, dg+48} (interleaved by 16,
//     which keeps the V LDS loads conflict-free); one V load feeds 3
//     FMAs and one p[] load feeds 4 (7 loads per 12 FMAs, tower32 PV:
//     9 loads per 8 FMAs);
//   - dispatch transposed vs the tower kernel: gid.x is the query tile
//     and gid.y the head, so the resident window works one head at a
//     time and the head's K/V stays in L2 across its 32 tiles.
// LDS budget: q 48*65*4=12480 B + kv union 2112*4=8448 B + p 48*33*4=6336 B
// + partMax/partSum 2*768 B + mrow/lrow/alpha 576 B = 29376 B (~28.7 KiB),
// under the 32 KiB groupshared budget. Strides 65/33 (elem+1) keep the
// load-store patterns conflict-free (see the index simulation in
// Plano/Agentes/TTFT/heavy/h63-fa-tower48.md).
//
// b0 is byte-identical to the generic/tower kernels (same 16 dwords; the
// host planner needs no tower48-specific constants):
//   c[0]=n_kv c[1]=N c[2]=n_head c[3]=n_head_kv c[4]=dk=64 c[5]=scale bits
//   c[6]=q_nb1 c[7]=q_nb2 c[8]=k_nb1 c[9]=k_nb2 c[10]=v_nb1 c[11]=v_nb2
//   c[12]=mask_nb1 c[13]=has_mask c[14]=kv_step_pad c[15]=flags
// c[12..15] are unused by this kernel (no mask path exists here).
// Q is [dk, n_tokens, n_head] F32 with the planner strides, K/V are F16
// with their production strides (contiguous after the tower CAST), and Y
// is F32 [dk, n_head, N] contiguous, exactly as the tower kernel.
// Dispatch(ceil(N/48), n_head, 1). 256 threads.
// Tails: N and n_kv need not be multiples of 48/32. Query rows >= N load
// zeros, have their scores forced to -inf, keep lrow==0 and are never
// stored; KV slots >= n_kv stage zeros and are forced to -inf. The tower
// shape (1024 = 21*48 + 16) has a predicated last tile; the fast path has
// no tail work beyond the predicated loads/stores.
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
#define QT 48u
#define KVSTEP 32u
#define QSTRIDE (DIM + 1u)     // qLds view is [QT][QSTRIDE]
#define KSTRIDE (KVSTEP + 1u)  // K view is [DIM][KSTRIDE]
#define VSTRIDE (DIM + 1u)     // V view is [KVSTEP][VSTRIDE]
#define PSTRIDE (KVSTEP + 1u)  // p view is [QT][PSTRIDE]
#define SSUB 4u                // softmax threads per query row (192 active)
#define SSLOTS (KVSTEP / SSUB) // scores per softmax thread (8)

groupshared float qLds[QT][QSTRIDE];    // 12480 B
groupshared float kvTile[DIM * KSTRIDE]; // 8448 B, K then V view
groupshared float p[QT][PSTRIDE];        // 6336 B, scores then weights
groupshared float partMax[QT][SSUB];     // 768 B
groupshared float partSum[QT][SSUB];     // 768 B
groupshared float mrow[QT];
groupshared float lrow[QT];
groupshared float alpha[QT];

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    // Transposed dispatch (tower48 only): tiles first, heads second.
    const uint tile = gid.x;
    const uint head = gid.y;
    const uint kv_head = n_head_kv > 0u ? (head * n_head_kv) / n_head : 0u;
    const float scale = asfloat(scale_bits);

    // Q tile: QT rows x DIM dims, flat over 768 groups of 4 dims
    // (i4 = tid + 256*it, row = i4>>4, d = (i4&15)*4): 3 Load4 per thread.
    {
        [unroll]
        for (uint it = 0u; it < 3u; ++it) {
            const uint i4 = tid + it * 256u;
            const uint qrow = i4 >> 4;
            const uint d = (i4 & 15u) * 4u;
            const uint token = tile * QT + qrow;
            const uint q_base = head * q_nb2 + min(token, N - 1u) * q_nb1;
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

    // QK register tile: rows {3*rp, 3*rp+1, 3*rp+2}, slots {2*sp, 2*sp+1}.
    // The 16x16 (rp, sp) grid covers the 48x32 dot tile exactly once.
    const uint rp = tid >> 4;
    const uint sp = tid & 15u;
    const uint qrow0 = 3u * rp;
    const uint qrow1 = qrow0 + 1u;
    const uint qrow2 = qrow0 + 2u;
    const uint slot0 = 2u * sp;
    const uint slot1 = slot0 + 1u;
    const uint token0 = tile * QT + qrow0;
    const uint token1 = token0 + 1u;
    const uint token2 = token0 + 2u;

    // PV remap: rows {3*rg+j}, dims {dg, dg+16, dg+32, dg+48}; the 12
    // accumulators below are named acc<row j><dim c>.
    const uint rg = tid >> 4;
    const uint dg = tid & 15u;
    const uint prow0 = 3u * rg;
    const uint prow1 = prow0 + 1u;
    const uint prow2 = prow0 + 2u;
    const uint dim0 = dg;
    const uint dim1 = dg + 16u;
    const uint dim2 = dg + 32u;
    const uint dim3 = dg + 48u;
    float acc00 = 0.0f, acc01 = 0.0f, acc02 = 0.0f, acc03 = 0.0f;
    float acc10 = 0.0f, acc11 = 0.0f, acc12 = 0.0f, acc13 = 0.0f;
    float acc20 = 0.0f, acc21 = 0.0f, acc22 = 0.0f, acc23 = 0.0f;

    // K/V staging mapping (both loads): kv_local = tid>>3 (32 KV rows),
    // chunk = tid&7 loading two groups of 4 dims (d and d+32), one Load2
    // (4 x F16) per group. Identical to the tower kernel.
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

        // QK register tile: one d-sweep feeds all six dots. Invalid
        // (token, kv) pairs are forced to -inf at the p[] store below.
        {
            float dot00 = 0.0f, dot01 = 0.0f;
            float dot10 = 0.0f, dot11 = 0.0f;
            float dot20 = 0.0f, dot21 = 0.0f;
            [unroll]
            for (uint d = 0u; d < DIM; ++d) {
                const float q0 = qLds[qrow0][d];
                const float q1 = qLds[qrow1][d];
                const float q2 = qLds[qrow2][d];
                const float k0 = kvTile[d * KSTRIDE + slot0];
                const float k1 = kvTile[d * KSTRIDE + slot1];
                dot00 += q0 * k0;
                dot01 += q0 * k1;
                dot10 += q1 * k0;
                dot11 += q1 * k1;
                dot20 += q2 * k0;
                dot21 += q2 * k1;
            }
            const bool kv0_ok = (kv0 + slot0) < n_kv;
            const bool kv1_ok = (kv0 + slot1) < n_kv;
            p[qrow0][slot0] = (token0 < N && kv0_ok) ? dot00 * scale : -1.0e30f;
            p[qrow0][slot1] = (token0 < N && kv1_ok) ? dot01 * scale : -1.0e30f;
            p[qrow1][slot0] = (token1 < N && kv0_ok) ? dot10 * scale : -1.0e30f;
            p[qrow1][slot1] = (token1 < N && kv1_ok) ? dot11 * scale : -1.0e30f;
            p[qrow2][slot0] = (token2 < N && kv0_ok) ? dot20 * scale : -1.0e30f;
            p[qrow2][slot1] = (token2 < N && kv1_ok) ? dot21 * scale : -1.0e30f;
        }
        GroupMemoryBarrierWithGroupSync();

        // One segment, disjoint LDS: V load over the dead K view
        // ([kv_local][d] view) plus softmax phase 1 (per-subthread local
        // max of its 8 scores). The barrier above proves every QK read of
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
        // Softmax phase 1: row = tid>>2, sub = tid&3, slots sub*8..sub*8+7.
        // Threads 192..255 (srow >= QT) are idle here and below; every LDS
        // access of theirs is predicated off by sm_active. partMax/partSum
        // entries for srow >= QT are never written and never read.
        const uint srow = tid >> 2;
        const uint ssub = tid & 3u;
        const uint sbase = ssub * SSLOTS;
        const bool sm_active = srow < QT;
        const bool row_valid = sm_active && (tile * QT + srow) < N;
        float rmax = -1.0e30f;
        float corr = 0.0f;
        if (sm_active) {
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

        // Softmax phase 2: row max = max of the 4 partMax values (the same
        // reduction in every subthread of the row), weights replace the
        // scores in p[], each thread sums its 8 weights into partSum.
        if (sm_active) {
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
        if (sm_active && ssub == 0u) {
            float total = 0.0f;
            [unroll]
            for (uint sub = 0u; sub < SSUB; ++sub)
                total += partSum[srow][sub];
            lrow[srow] = lrow[srow] * corr + total;
            mrow[srow] = rmax;
            alpha[srow] = corr;
        }
        GroupMemoryBarrierWithGroupSync();

        // PV: 4 V loads + 3 p[] loads feed the 12 accumulators per slot.
        const float al0 = alpha[prow0];
        const float al1 = alpha[prow1];
        const float al2 = alpha[prow2];
        acc00 *= al0;
        acc01 *= al0;
        acc02 *= al0;
        acc03 *= al0;
        acc10 *= al1;
        acc11 *= al1;
        acc12 *= al1;
        acc13 *= al1;
        acc20 *= al2;
        acc21 *= al2;
        acc22 *= al2;
        acc23 *= al2;
        [unroll]
        for (uint s3 = 0u; s3 < KVSTEP; ++s3) {
            const float vf0 = kvTile[s3 * VSTRIDE + dim0];
            const float vf1 = kvTile[s3 * VSTRIDE + dim1];
            const float vf2 = kvTile[s3 * VSTRIDE + dim2];
            const float vf3 = kvTile[s3 * VSTRIDE + dim3];
            const float p0 = p[prow0][s3];
            const float p1 = p[prow1][s3];
            const float p2 = p[prow2][s3];
            acc00 += p0 * vf0;
            acc01 += p0 * vf1;
            acc02 += p0 * vf2;
            acc03 += p0 * vf3;
            acc10 += p1 * vf0;
            acc11 += p1 * vf1;
            acc12 += p1 * vf2;
            acc13 += p1 * vf3;
            acc20 += p2 * vf0;
            acc21 += p2 * vf1;
            acc22 += p2 * vf2;
            acc23 += p2 * vf3;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    // Epilogue: acc<row j><dim c> owns (token = tile*QT + prow_j,
    // dim = dim_c); inv is per row, reused across the 4 dims.
    {
        const uint tok0 = tile * QT + prow0;
        const uint tok1 = tile * QT + prow1;
        const uint tok2 = tile * QT + prow2;
        if (tok0 < N) {
            const float inv = lrow[prow0] > 0.0f ? (1.0f / lrow[prow0]) : 0.0f;
            const uint yb = (tok0 * n_head + head) * DIM;
            Y[yb + dim0] = acc00 * inv;
            Y[yb + dim1] = acc01 * inv;
            Y[yb + dim2] = acc02 * inv;
            Y[yb + dim3] = acc03 * inv;
        }
        if (tok1 < N) {
            const float inv = lrow[prow1] > 0.0f ? (1.0f / lrow[prow1]) : 0.0f;
            const uint yb = (tok1 * n_head + head) * DIM;
            Y[yb + dim0] = acc10 * inv;
            Y[yb + dim1] = acc11 * inv;
            Y[yb + dim2] = acc12 * inv;
            Y[yb + dim3] = acc13 * inv;
        }
        if (tok2 < N) {
            const float inv = lrow[prow2] > 0.0f ? (1.0f / lrow[prow2]) : 0.0f;
            const uint yb = (tok2 * n_head + head) * DIM;
            Y[yb + dim0] = acc20 * inv;
            Y[yb + dim1] = acc21 * inv;
            Y[yb + dim2] = acc22 * inv;
            Y[yb + dim3] = acc23 * inv;
        }
    }
}
