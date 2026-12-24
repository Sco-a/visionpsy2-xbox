// Strided zero-copy FLASH_ATTN for the vision tower (dk=64), v3.
//
// Same contract, root constants, bindings, dispatch(ceil(N/48), n_head, 1),
// 256 threads, QT=48, KVSTEP=32 and float4 LDS rows as tower_v2. The change
// is the softmax schedule: one thread per query row (tid < 48) owns all 32
// scores, so the two partMax/partSum reduction barriers disappear and the V
// fill overlaps the softmax in the same segment. Barriers per KV step drop
// from 6 to 4 (K fill, QK, V+softmax, PV), and partMax/partSum LDS (1536 B)
// is removed (LDS 28,672 B).
//
// QK and PV are unchanged from v2: QK sweeps d in 16 float4 steps with the
// 3x2 register tile and {sp, sp+16} slot map; PV reads one V float4 plus
// three p scalars per KV slot for 12 FMA. The softmax sum order is the
// natural slot order 0..31 instead of the four 8-slot partial sums; the
// selftest tolerance is 1e-4.

#ifndef NUM_THREADS
#define NUM_THREADS 256
#endif
#if NUM_THREADS != 256
#error this tower attention variant requires 256 threads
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
RWStructuredBuffer<float4> Y : register(u0);

#define DIM 64u
#define QT 48u
#define KVSTEP 32u
#define D4STRIDE 17u // 68 floats per row, 16-byte aligned
#define PSTRIDE (KVSTEP + 1u)

groupshared float4 qLds[QT][D4STRIDE];       // 13056 B
groupshared float4 kvTile[KVSTEP][D4STRIDE]; // 8704 B, K view then V view
groupshared float p[QT][PSTRIDE];            // 6336 B
groupshared float mrow[QT];
groupshared float lrow[QT];
groupshared float alpha[QT];

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint tile = gid.x;
    const uint head = gid.y;
    const uint kv_head = n_head_kv > 0u ? (head * n_head_kv) / n_head : 0u;
    const float scale = asfloat(scale_bits);

    {
        [unroll]
        for (uint it = 0u; it < 3u; ++it) {
            const uint i4 = tid + it * 256u;
            const uint qrow = i4 >> 4;
            const uint d4 = i4 & 15u;
            const uint token = tile * QT + qrow;
            const uint q_base = head * q_nb2 + min(token, N - 1u) * q_nb1;
            const uint4 qv = token < N ? Q.Load4(q_base + d4 * 16u) : uint4(0u, 0u, 0u, 0u);
            qLds[qrow][d4] = float4(asfloat(qv.x), asfloat(qv.y), asfloat(qv.z), asfloat(qv.w));
        }
    }
    if (tid < QT) {
        mrow[tid] = -1.0e30f;
        lrow[tid] = 0.0f;
        alpha[tid] = 1.0f;
    }
    GroupMemoryBarrierWithGroupSync();

    const uint rp = tid >> 4;
    const uint sp = tid & 15u;
    const uint qrow0 = 3u * rp;
    const uint qrow1 = qrow0 + 1u;
    const uint qrow2 = qrow0 + 2u;
    const uint slot0 = sp;
    const uint slot1 = sp + 16u;
    const uint token0 = tile * QT + qrow0;
    const uint token1 = token0 + 1u;
    const uint token2 = token0 + 2u;

    const uint rg = tid >> 4;
    const uint dg = tid & 15u;
    const uint prow0 = 3u * rg;
    const uint prow1 = prow0 + 1u;
    const uint prow2 = prow0 + 2u;
    const uint dim0 = 4u * dg;
    float acc00 = 0.0f, acc01 = 0.0f, acc02 = 0.0f, acc03 = 0.0f;
    float acc10 = 0.0f, acc11 = 0.0f, acc12 = 0.0f, acc13 = 0.0f;
    float acc20 = 0.0f, acc21 = 0.0f, acc22 = 0.0f, acc23 = 0.0f;

    const uint ld_kv = tid >> 3;
    const uint ld_chunk = tid & 7u;

    for (uint kv0 = 0u; kv0 < n_kv; kv0 += KVSTEP) {
        {
            const uint kv = kv0 + ld_kv;
            const bool valid_kv = kv < n_kv;
            const uint safe_kv = min(kv, n_kv - 1u);
            const uint k_off = kv_head * k_nb2 + safe_kv * k_nb1;
            [unroll]
            for (uint g = 0u; g < 2u; ++g) {
                const uint d = ld_chunk * 4u + g * 32u;
                const uint2 kpair = K.Load2(k_off + d * 2u);
                const float f0 = valid_kv ? f16tof32(kpair.x & 0xffffu) : 0.0f;
                const float f1 = valid_kv ? f16tof32(kpair.x >> 16) : 0.0f;
                const float f2 = valid_kv ? f16tof32(kpair.y & 0xffffu) : 0.0f;
                const float f3 = valid_kv ? f16tof32(kpair.y >> 16) : 0.0f;
                kvTile[ld_kv][ld_chunk + g * 8u] = float4(f0, f1, f2, f3);
            }
        }
        GroupMemoryBarrierWithGroupSync();

        {
            float dot00 = 0.0f, dot01 = 0.0f;
            float dot10 = 0.0f, dot11 = 0.0f;
            float dot20 = 0.0f, dot21 = 0.0f;
            [unroll]
            for (uint d4 = 0u; d4 < 16u; ++d4) {
                const float4 q0 = qLds[qrow0][d4];
                const float4 q1 = qLds[qrow1][d4];
                const float4 q2 = qLds[qrow2][d4];
                const float4 k0 = kvTile[slot0][d4];
                const float4 k1 = kvTile[slot1][d4];
                dot00 += q0.x * k0.x;
                dot00 += q0.y * k0.y;
                dot00 += q0.z * k0.z;
                dot00 += q0.w * k0.w;
                dot01 += q0.x * k1.x;
                dot01 += q0.y * k1.y;
                dot01 += q0.z * k1.z;
                dot01 += q0.w * k1.w;
                dot10 += q1.x * k0.x;
                dot10 += q1.y * k0.y;
                dot10 += q1.z * k0.z;
                dot10 += q1.w * k0.w;
                dot11 += q1.x * k1.x;
                dot11 += q1.y * k1.y;
                dot11 += q1.z * k1.z;
                dot11 += q1.w * k1.w;
                dot20 += q2.x * k0.x;
                dot20 += q2.y * k0.y;
                dot20 += q2.z * k0.z;
                dot20 += q2.w * k0.w;
                dot21 += q2.x * k1.x;
                dot21 += q2.y * k1.y;
                dot21 += q2.z * k1.z;
                dot21 += q2.w * k1.w;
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

        // V fill over the dead K view, then one-thread-per-row softmax in the
        // same segment (disjoint LDS: kvTile vs p/state).
        {
            const uint kv = kv0 + ld_kv;
            const bool valid_kv = kv < n_kv;
            const uint safe_kv = min(kv, n_kv - 1u);
            const uint v_off = kv_head * v_nb2 + safe_kv * v_nb1;
            [unroll]
            for (uint g = 0u; g < 2u; ++g) {
                const uint d = ld_chunk * 4u + g * 32u;
                const uint2 vpair = V.Load2(v_off + d * 2u);
                const float f0 = valid_kv ? f16tof32(vpair.x & 0xffffu) : 0.0f;
                const float f1 = valid_kv ? f16tof32(vpair.x >> 16) : 0.0f;
                const float f2 = valid_kv ? f16tof32(vpair.y & 0xffffu) : 0.0f;
                const float f3 = valid_kv ? f16tof32(vpair.y >> 16) : 0.0f;
                kvTile[ld_kv][ld_chunk + g * 8u] = float4(f0, f1, f2, f3);
            }
        }
        if (tid < QT) {
            const uint srow = tid;
            const bool row_valid = (tile * QT + srow) < N;
            float rmax = -1.0e30f;
            if (row_valid) {
                [unroll]
                for (uint s = 0u; s < KVSTEP; ++s) {
                    if ((kv0 + s) < n_kv)
                        rmax = max(rmax, p[srow][s]);
                }
            }
            const float old_max = mrow[srow];
            const float corr =
                (old_max > -1.0e29f && rmax > -1.0e29f) ? exp(old_max - rmax) : 0.0f;
            float total = 0.0f;
            [unroll]
            for (uint s = 0u; s < KVSTEP; ++s) {
                float w = 0.0f;
                if (row_valid && (kv0 + s) < n_kv && p[srow][s] > -1.0e29f)
                    w = exp(p[srow][s] - rmax);
                p[srow][s] = w;
                total += w;
            }
            lrow[srow] = lrow[srow] * corr + total;
            mrow[srow] = rmax;
            alpha[srow] = corr;
        }
        GroupMemoryBarrierWithGroupSync();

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
            const float4 vf = kvTile[s3][dg];
            const float p0 = p[prow0][s3];
            const float p1 = p[prow1][s3];
            const float p2 = p[prow2][s3];
            acc00 += p0 * vf.x;
            acc01 += p0 * vf.y;
            acc02 += p0 * vf.z;
            acc03 += p0 * vf.w;
            acc10 += p1 * vf.x;
            acc11 += p1 * vf.y;
            acc12 += p1 * vf.z;
            acc13 += p1 * vf.w;
            acc20 += p2 * vf.x;
            acc21 += p2 * vf.y;
            acc22 += p2 * vf.z;
            acc23 += p2 * vf.w;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    {
        const uint tok0 = tile * QT + prow0;
        const uint tok1 = tile * QT + prow1;
        const uint tok2 = tile * QT + prow2;
        const uint d4 = dim0 >> 2;
        if (tok0 < N) {
            const float inv = lrow[prow0] > 0.0f ? (1.0f / lrow[prow0]) : 0.0f;
            Y[(tok0 * n_head + head) * 16u + d4] =
                float4(acc00 * inv, acc01 * inv, acc02 * inv, acc03 * inv);
        }
        if (tok1 < N) {
            const float inv = lrow[prow1] > 0.0f ? (1.0f / lrow[prow1]) : 0.0f;
            Y[(tok1 * n_head + head) * 16u + d4] =
                float4(acc10 * inv, acc11 * inv, acc12 * inv, acc13 * inv);
        }
        if (tok2 < N) {
            const float inv = lrow[prow2] > 0.0f ? (1.0f / lrow[prow2]) : 0.0f;
            Y[(tok2 * n_head + head) * 16u + d4] =
                float4(acc20 * inv, acc21 * inv, acc22 * inv, acc23 * inv);
        }
    }
}
