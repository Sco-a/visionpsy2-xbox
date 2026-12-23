// Strided zero-copy FLASH_ATTN specialized for the vision tower (dk=64),
// KVSTEP=64 successor of ggml_d3d12_flash_attn_f16_tower48.hlsl. The host
// planner selects this kernel only under the same shape predicate as the
// tower kernels (dk==64, has_mask==0, n_head==n_head_kv, K/V F16) plus its
// own opt-in d3d12-fa-tower64.txt knob (see ggml_d3d12.cpp); every other
// FLASH_ATTN_EXT shape keeps tower48/tower32/the generic kernel. The mask
// SRV (t4) is bound by the host as usual but is never loaded here.
//
// Design: Plano/Agentes/Perf2/20-RELATORIOS/r3-tower-fa.md (Perf2 A3).
// Same structure and barrier discipline as tower48 (one flat K/V LDS
// backing store, V load fused into the softmax phase-1 segment, 6 barriers
// per KV step, online softmax), retuned for half the steps and vector LDS:
//   - QT=32 query rows x KVSTEP=64 KV positions per workgroup per step
//     (tower48 is 48x32): 16 steps instead of 32, so the barrier count and
//     the K/V staging per FLOP halve;
//   - K and V are stored in LDS as packed F16 (uint2 = four halves), the
//     format they already have in memory. The F16->F32 conversion moves
//     from the staging (once per element) to the consumers (once per use):
//     that is the price of fitting KV=64 in 32 KiB, and it keeps the math
//     in F32 (the dot products, softmax and PV accumulation never leave
//     F32; only the storage is F16);
//   - Q is F32 in LDS, read as float4 (one LDS instruction per four dims);
//   - QK as a 2x4 register tile: each thread owns rows {2*rp, 2*rp+1} and
//     slots {4*sp .. 4*sp+3} (rp=tid>>4, sp=tid&15) and sweeps d once,
//     reading one uint2 of K (four halves) per d for eight FMAs;
//   - PV with 8 named accumulators: rg=tid>>4 owns rows {2*rg, 2*rg+1} and
//     dg=tid&15 owns dims {4*dg .. 4*dg+3}, read as one uint2 of V per slot
//     (four halves) feeding eight FMAs;
//   - K for the NEXT KV step is prefetched into registers while the current
//     step's QK/softmax/PV run, then stored to LDS at the top of the next
//     step: the first global-latency window of the step is hidden without
//     any extra LDS;
//   - the online softmax keeps the parallel 8-threads-per-row scheme and
//     uses exp2 with the log2(e) factor folded into the QK scale.
// LDS budget: q 32*17*16=8704 B + kv union 1088*8=8704 B + p 32*65*4=8320 B
// + partMax/partSum 2*32*8*4=2048 B + mrow/lrow/alpha 384 B = 28160 B
// (~27.5 KiB), under the 32 KiB groupshared budget (2 workgroups/CU). The
// K/V strides (17 uint2 = 16 used + 1 pad) keep every vector LDS access
// conflict-free (see the index simulation in the report).
//
// b0 is byte-identical to the generic/tower kernels (same 16 dwords; the
// host planner needs no tower64-specific constants):
//   c[0]=n_kv c[1]=N c[2]=n_head c[3]=n_head_kv c[4]=dk=64 c[5]=scale bits
//   c[6]=q_nb1 c[7]=q_nb2 c[8]=k_nb1 c[9]=k_nb2 c[10]=v_nb1 c[11]=v_nb2
//   c[12]=mask_nb1 c[13]=has_mask c[14]=kv_step_pad c[15]=flags
// c[12..15] are unused by this kernel (no mask path exists here).
// Q is [dk, n_tokens, n_head] F32 with the planner strides, K/V are F16
// with their production strides (contiguous after the tower CAST), and Y
// is F32 [dk, n_head, N] contiguous, exactly as the tower kernels.
// Dispatch(ceil(N/32), n_head, 1). 256 threads.
// Tails: N and n_kv need not be multiples of 32/64. Query rows >= N load
// zeros, have their scores forced to -inf, keep lrow==0 and are never
// stored; KV slots >= n_kv stage zeros and are forced to -inf. The tower
// shape (N=n_kv=1024 = 16*64) has no tail in the fast path.
// F16 is a storage/load format only; QK/softmax/AV stay in F32.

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
#define KVSTEP 64u
#define QV4 (DIM / 4u + 1u)      // qVec view is [QT][QV4] float4 (17)
#define KV2 (KVSTEP / 4u + 1u)   // K view [DIM][KV2] and V view [KVSTEP][KV2] uint2 (17)
#define PSTRIDE (KVSTEP + 1u)   // p view is [QT][PSTRIDE]
#define SSUB 8u                 // softmax threads per query row (256/QT)
#define SSLOTS (KVSTEP / SSUB)  // scores per softmax thread (8)

#define LOG2E 1.44269504f

groupshared float4 qVec[QT][QV4];        // 8704 B, Q F32 read as float4
groupshared uint2 kvTile[DIM * KV2];     // 8704 B, F16 halves: K view then V view
groupshared float p[QT][PSTRIDE];        // 8320 B, scores then weights (F32)
groupshared float partMax[QT][SSUB];     // 1024 B
groupshared float partSum[QT][SSUB];     // 1024 B
groupshared float mrow[QT];
groupshared float lrow[QT];
groupshared float alpha[QT];

// Four F16 halves packed in a uint2 -> four F32 values (exact, lossless).
#define UNPACK4(kk, o0, o1, o2, o3)                                                        \
    const float o0 = f16tof32((kk).x & 0xffffu);                                           \
    const float o1 = f16tof32((kk).x >> 16u);                                              \
    const float o2 = f16tof32((kk).y & 0xffffu);                                           \
    const float o3 = f16tof32((kk).y >> 16u)

// QK accumulation: one Q scalar against four K values.
#define QK4(qs, k0, k1, k2, k3, d0, d1, d2, d3)                                            \
    d0 += (qs) * (k0);                                                                    \
    d1 += (qs) * (k1);                                                                    \
    d2 += (qs) * (k2);                                                                    \
    d3 += (qs) * (k3)

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    // Transposed dispatch (tower48 style): tiles first, heads second.
    const uint tile = gid.x;
    const uint head = gid.y;
    const uint kv_head = n_head_kv > 0u ? (head * n_head_kv) / n_head : 0u;
    // exp2 in the softmax: fold log2(e) into the score scale once.
    const float scale = asfloat(scale_bits) * LOG2E;

    // Q tile: QT rows x DIM dims as float4 groups (i4 = tid + 256*it,
    // row = i4>>4, c = i4&15): 2 float4 per thread.
    {
        [unroll]
        for (uint it = 0u; it < 2u; ++it) {
            const uint i4 = tid + it * 256u;
            const uint qrow = i4 >> 4;
            const uint c = i4 & 15u;
            const uint token = tile * QT + qrow;
            const uint q_base = head * q_nb2 + min(token, N - 1u) * q_nb1;
            const uint4 qv = token < N ? Q.Load4(q_base + c * 16u) : uint4(0u, 0u, 0u, 0u);
            qVec[qrow][c] = asfloat(qv);
        }
    }
    if (tid < QT) {
        mrow[tid] = -1.0e30f;
        lrow[tid] = 0.0f;
        alpha[tid] = 1.0f;
    }
    GroupMemoryBarrierWithGroupSync();

    // K/V staging: kv group {4*i..4*i+3} (i = tid&15) and d range
    // {4*dc..4*dc+3} (dc = tid>>4). K is packed two KV rows per uint; V is
    // stored as it arrives (four dims per uint2, no repack).
    const uint ld_i = tid & 15u;
    const uint ld_kv4 = ld_i * 4u;
    const uint ld_d4 = (tid >> 4) * 4u;
    const uint ld_vs = tid >> 2;       // V staging: one KV row per thread
    const uint ld_vc = (tid & 3u) * 4u; // and four uint2 (16 dims) per thread

    // Prefetch registers for the K tile of the next KV step (4 KV rows x
    // 4 dims = 16 halves = 8 dwords). Loaded after B1 and stored at the top
    // of the next step, so the global latency overlaps the whole step.
    uint kp00, kp01, kp02, kp03, kp10, kp11, kp12, kp13;
    {
        const uint a0 = kv_head * k_nb2 + min(ld_kv4 + 0u, n_kv - 1u) * k_nb1 + ld_d4 * 2u;
        const uint a1 = kv_head * k_nb2 + min(ld_kv4 + 1u, n_kv - 1u) * k_nb1 + ld_d4 * 2u;
        const uint a2 = kv_head * k_nb2 + min(ld_kv4 + 2u, n_kv - 1u) * k_nb1 + ld_d4 * 2u;
        const uint a3 = kv_head * k_nb2 + min(ld_kv4 + 3u, n_kv - 1u) * k_nb1 + ld_d4 * 2u;
        kp00 = K.Load(a0);
        kp01 = K.Load(a1);
        kp02 = K.Load(a2);
        kp03 = K.Load(a3);
        kp10 = K.Load(a0 + 4u);
        kp11 = K.Load(a1 + 4u);
        kp12 = K.Load(a2 + 4u);
        kp13 = K.Load(a3 + 4u);
    }

    // QK register tile: rows {2*rp, 2*rp+1}, slots {4*sp..4*sp+3}.
    // The 16x16 (rp, sp) grid covers the 32x64 dot tile exactly once.
    const uint rp = tid >> 4;
    const uint sp = tid & 15u;
    const uint qrow0 = 2u * rp;
    const uint qrow1 = qrow0 + 1u;
    const uint slot0 = 4u * sp;
    const uint token0 = tile * QT + qrow0;
    const uint token1 = token0 + 1u;

    // PV remap: rows {2*rg, 2*rg+1}, dims {4*dg..4*dg+3}.
    const uint rg = tid >> 4;
    const uint dg = tid & 15u;
    const uint prow0 = 2u * rg;
    const uint prow1 = prow0 + 1u;
    float acc00 = 0.0f, acc01 = 0.0f, acc02 = 0.0f, acc03 = 0.0f;
    float acc10 = 0.0f, acc11 = 0.0f, acc12 = 0.0f, acc13 = 0.0f;

    for (uint kv0 = 0u; kv0 < n_kv; kv0 += KVSTEP) {
        // K store: pack the prefetched halves two KV rows per uint and
        // write the K view [d][sp] (uint2 = slots 4*sp..4*sp+3).
        {
            const uint2 m01 =
                uint2((kv0 + ld_kv4 + 0u < n_kv ? 0xffffu : 0u) |
                          ((kv0 + ld_kv4 + 1u) < n_kv ? 0xffff0000u : 0u),
                      ((kv0 + ld_kv4 + 2u) < n_kv ? 0xffffu : 0u) |
                          ((kv0 + ld_kv4 + 3u) < n_kv ? 0xffff0000u : 0u));
            uint2 w;
            w.x = (kp00 & 0xffffu) | (kp01 << 16u);
            w.y = (kp02 & 0xffffu) | (kp03 << 16u);
            kvTile[(ld_d4 + 0u) * KV2 + ld_i] = w & m01;
            w.x = (kp00 >> 16u) | (kp01 & 0xffff0000u);
            w.y = (kp02 >> 16u) | (kp03 & 0xffff0000u);
            kvTile[(ld_d4 + 1u) * KV2 + ld_i] = w & m01;
            w.x = (kp10 & 0xffffu) | (kp11 << 16u);
            w.y = (kp12 & 0xffffu) | (kp13 << 16u);
            kvTile[(ld_d4 + 2u) * KV2 + ld_i] = w & m01;
            w.x = (kp10 >> 16u) | (kp11 & 0xffff0000u);
            w.y = (kp12 >> 16u) | (kp13 & 0xffff0000u);
            kvTile[(ld_d4 + 3u) * KV2 + ld_i] = w & m01;
        }
        GroupMemoryBarrierWithGroupSync();

        // Prefetch the next K tile now: the latency hides behind QK,
        // softmax and PV. kp* are consumed at the top of the next step.
        if (kv0 + KVSTEP < n_kv) {
            const uint nk = kv0 + KVSTEP;
            const uint a0 = kv_head * k_nb2 + min(nk + ld_kv4 + 0u, n_kv - 1u) * k_nb1 + ld_d4 * 2u;
            const uint a1 = kv_head * k_nb2 + min(nk + ld_kv4 + 1u, n_kv - 1u) * k_nb1 + ld_d4 * 2u;
            const uint a2 = kv_head * k_nb2 + min(nk + ld_kv4 + 2u, n_kv - 1u) * k_nb1 + ld_d4 * 2u;
            const uint a3 = kv_head * k_nb2 + min(nk + ld_kv4 + 3u, n_kv - 1u) * k_nb1 + ld_d4 * 2u;
            kp00 = K.Load(a0);
            kp01 = K.Load(a1);
            kp02 = K.Load(a2);
            kp03 = K.Load(a3);
            kp10 = K.Load(a0 + 4u);
            kp11 = K.Load(a1 + 4u);
            kp12 = K.Load(a2 + 4u);
            kp13 = K.Load(a3 + 4u);
        }

        // QK register tile: one d-sweep feeds all eight dots. Invalid
        // (token, kv) pairs are forced to -inf at the p[] store below.
        {
            float dot00 = 0.0f, dot01 = 0.0f, dot02 = 0.0f, dot03 = 0.0f;
            float dot10 = 0.0f, dot11 = 0.0f, dot12 = 0.0f, dot13 = 0.0f;
            [unroll]
            for (uint c = 0u; c < DIM / 4u; ++c) {
                const float4 q0 = qVec[qrow0][c];
                const float4 q1 = qVec[qrow1][c];
                const uint d0 = c * 4u;
                {
                    const uint2 kk = kvTile[(d0 + 0u) * KV2 + sp];
                    UNPACK4(kk, k0, k1, k2, k3);
                    QK4(q0.x, k0, k1, k2, k3, dot00, dot01, dot02, dot03);
                    QK4(q1.x, k0, k1, k2, k3, dot10, dot11, dot12, dot13);
                }
                {
                    const uint2 kk = kvTile[(d0 + 1u) * KV2 + sp];
                    UNPACK4(kk, k0, k1, k2, k3);
                    QK4(q0.y, k0, k1, k2, k3, dot00, dot01, dot02, dot03);
                    QK4(q1.y, k0, k1, k2, k3, dot10, dot11, dot12, dot13);
                }
                {
                    const uint2 kk = kvTile[(d0 + 2u) * KV2 + sp];
                    UNPACK4(kk, k0, k1, k2, k3);
                    QK4(q0.z, k0, k1, k2, k3, dot00, dot01, dot02, dot03);
                    QK4(q1.z, k0, k1, k2, k3, dot10, dot11, dot12, dot13);
                }
                {
                    const uint2 kk = kvTile[(d0 + 3u) * KV2 + sp];
                    UNPACK4(kk, k0, k1, k2, k3);
                    QK4(q0.w, k0, k1, k2, k3, dot00, dot01, dot02, dot03);
                    QK4(q1.w, k0, k1, k2, k3, dot10, dot11, dot12, dot13);
                }
            }
            const bool kv0_ok = (kv0 + slot0 + 0u) < n_kv;
            const bool kv1_ok = (kv0 + slot0 + 1u) < n_kv;
            const bool kv2_ok = (kv0 + slot0 + 2u) < n_kv;
            const bool kv3_ok = (kv0 + slot0 + 3u) < n_kv;
            const bool tok0_ok = token0 < N;
            const bool tok1_ok = token1 < N;
            p[qrow0][slot0 + 0u] = (tok0_ok && kv0_ok) ? dot00 * scale : -1.0e30f;
            p[qrow0][slot0 + 1u] = (tok0_ok && kv1_ok) ? dot01 * scale : -1.0e30f;
            p[qrow0][slot0 + 2u] = (tok0_ok && kv2_ok) ? dot02 * scale : -1.0e30f;
            p[qrow0][slot0 + 3u] = (tok0_ok && kv3_ok) ? dot03 * scale : -1.0e30f;
            p[qrow1][slot0 + 0u] = (tok1_ok && kv0_ok) ? dot10 * scale : -1.0e30f;
            p[qrow1][slot0 + 1u] = (tok1_ok && kv1_ok) ? dot11 * scale : -1.0e30f;
            p[qrow1][slot0 + 2u] = (tok1_ok && kv2_ok) ? dot12 * scale : -1.0e30f;
            p[qrow1][slot0 + 3u] = (tok1_ok && kv3_ok) ? dot13 * scale : -1.0e30f;
        }
        GroupMemoryBarrierWithGroupSync();

        // One segment, disjoint LDS: V load over the dead K view
        // ([kv][dim] view, four dims per uint2 per thread) plus softmax
        // phase 1 (per-subthread local max of its 8 scores). The barrier
        // above proves every QK read of the K view and every p[] write is
        // done.
        {
            const uint kv = kv0 + ld_vs;
            const bool valid_kv = kv < n_kv;
            const uint safe_kv = min(kv, n_kv - 1u);
            const uint v_off = kv_head * v_nb2 + safe_kv * v_nb1;
            const uint vb = ld_vs * KV2;
            [unroll]
            for (uint c = 0u; c < 4u; ++c) {
                const uint vdg = ld_vc + c;
                const uint2 vpair = V.Load2(v_off + vdg * 8u);
                kvTile[vb + vdg] = valid_kv ? vpair : uint2(0u, 0u);
            }
        }
        // Softmax phase 1: row = tid>>3, sub = tid&7, slots sub*8..sub*8+7.
        const uint srow = tid >> 3;
        const uint ssub = tid & 7u;
        const uint sbase = ssub * SSLOTS;
        const bool row_valid = (tile * QT + srow) < N;
        float rmax = -1.0e30f;
        float corr = 0.0f;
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
        // scores in p[], each thread sums its 8 weights into partSum.
        // QT*SSUB == NUM_THREADS here, so every thread owns a valid row.
        {
            rmax = partMax[srow][0];
            [unroll]
            for (uint sub = 1u; sub < SSUB; ++sub)
                rmax = max(rmax, partMax[srow][sub]);
            const float old_max = mrow[srow];
            corr = (old_max > -1.0e29f && rmax > -1.0e29f) ? exp2(old_max - rmax) : 0.0f;
            float local_sum = 0.0f;
            [unroll]
            for (uint i = 0u; i < SSLOTS; ++i) {
                const uint s = sbase + i;
                float w = 0.0f;
                if (row_valid && (kv0 + s) < n_kv && p[srow][s] > -1.0e29f)
                    w = exp2(p[srow][s] - rmax);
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

        // PV: one V uint2 load and two p[] loads feed the eight
        // accumulators per slot.
        const float al0 = alpha[prow0];
        const float al1 = alpha[prow1];
        acc00 *= al0;
        acc01 *= al0;
        acc02 *= al0;
        acc03 *= al0;
        acc10 *= al1;
        acc11 *= al1;
        acc12 *= al1;
        acc13 *= al1;
        [unroll]
        for (uint s3 = 0u; s3 < KVSTEP; ++s3) {
            const uint2 vv = kvTile[s3 * KV2 + dg];
            UNPACK4(vv, v0, v1, v2, v3);
            const float p0 = p[prow0][s3];
            const float p1 = p[prow1][s3];
            acc00 += p0 * v0;
            acc01 += p0 * v1;
            acc02 += p0 * v2;
            acc03 += p0 * v3;
            acc10 += p1 * v0;
            acc11 += p1 * v1;
            acc12 += p1 * v2;
            acc13 += p1 * v3;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    // Epilogue: acc<row j><dim c> owns (token = tile*QT + prow_j,
    // dim = 4*dg + c); inv is per row, reused across the four dims.
    {
        const uint tok0 = tile * QT + prow0;
        const uint tok1 = tile * QT + prow1;
        if (tok0 < N) {
            const float inv = lrow[prow0] > 0.0f ? (1.0f / lrow[prow0]) : 0.0f;
            const uint yb = (tok0 * n_head + head) * DIM + dg * 4u;
            Y[yb + 0u] = acc00 * inv;
            Y[yb + 1u] = acc01 * inv;
            Y[yb + 2u] = acc02 * inv;
            Y[yb + 3u] = acc03 * inv;
        }
        if (tok1 < N) {
            const float inv = lrow[prow1] > 0.0f ? (1.0f / lrow[prow1]) : 0.0f;
            const uint yb = (tok1 * n_head + head) * DIM + dg * 4u;
            Y[yb + 0u] = acc10 * inv;
            Y[yb + 1u] = acc11 * inv;
            Y[yb + 2u] = acc12 * inv;
            Y[yb + 3u] = acc13 * inv;
        }
    }
}
