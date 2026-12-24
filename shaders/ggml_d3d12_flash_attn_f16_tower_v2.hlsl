// Strided zero-copy FLASH_ATTN for the vision tower (dk=64), vectorized-LDS
// successor of ggml_d3d12_flash_attn_f16_tower48.hlsl.
//
// Same contract, root constants (b0, 16 dwords), bindings (Q F32 t1, K/V F16
// t2/t3, unused Mask t4, Y F32 u0), dispatch(ceil(N/48), n_head, 1), 256
// threads, QT=48 query rows, KVSTEP=32 KV positions, 6 barriers per KV step
// and identical online-softmax update order.
//
// What changes: the LDS tiles are stored row-major along the head dimension
// as float4 (68-float stride), so QK and PV read full 128-bit vectors instead
// of scalar elements.
//   - QK keeps the 3x2 register tile (rows {3*rp+j}, KV slots {sp, sp+16}),
//     but sweeps d in 16 float4 steps: per step 3 Q float4 + 2 K float4 feed
//     24 FMA (29 instructions per 4 d, vs 22 scalar loads for 24 FMA before).
//     Slot map {sp, sp+16} keeps the 16 lane addresses on distinct bank quads
//     under the 17-float4 stride (the old {2*sp, 2*sp+1} map would collapse
//     to 4 quads).
//   - K/V fill stores one float4 per 4 dims (same global Load2 pattern,
//     just no transpose into [d][kv]).
//   - PV owns 3 rows x 4 contiguous dims (4*dg + 0..3) and reads one V float4
//     + 3 p scalars per KV slot: 4 loads for 12 FMA (was 7 loads for 12 FMA).
// LDS budget: q 48*68*4=13056 B + kv 32*68*4=8704 B + p 48*33*4=6336 B
// + partMax/partSum 2*768 B + mrow/lrow/alpha 576 B = 30208 B (< 32 KiB).
// Precision: QK dot and PV accumulation keep d/slot ascending order in F32;
// F16 is a load format only.
//
// b0 layout (identical to the other tower kernels):
//   c[0]=n_kv c[1]=N c[2]=n_head c[3]=n_head_kv c[4]=dk=64 c[5]=scale bits
//   c[6]=q_nb1 c[7]=q_nb2 c[8]=k_nb1 c[9]=k_nb2 c[10]=v_nb1 c[11]=v_nb2
//   c[12]=mask_nb1 c[13]=has_mask c[14]=kv_step_pad c[15]=flags
// Q is [dk, n_tokens, n_head] F32 with the planner strides, K/V are F16 with
// their production strides, Y is F32 [dk, n_head, N] contiguous.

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
#define SSUB 4u
#define SSLOTS (KVSTEP / SSUB)

groupshared float4 qLds[QT][D4STRIDE];            // 13056 B
groupshared float4 kvTile[KVSTEP][D4STRIDE];      // 8704 B, K view then V view
groupshared float p[QT][PSTRIDE];                 // 6336 B
groupshared float partMax[QT][SSUB];              // 768 B
groupshared float partSum[QT][SSUB];              // 768 B
groupshared float mrow[QT];
groupshared float lrow[QT];
groupshared float alpha[QT];

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint tile = gid.x;
    const uint head = gid.y;
    const uint kv_head = n_head_kv > 0u ? (head * n_head_kv) / n_head : 0u;
    const float scale = asfloat(scale_bits);

    // Q tile: 48 rows x 64 dims as 768 float4 groups (3 per thread).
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

    // QK tile: rows {3*rp+j}, slots {sp, sp+16}.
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

    // PV tile: rows {3*rg+j}, dims {4*dg + 0..3}.
    const uint rg = tid >> 4;
    const uint dg = tid & 15u;
    const uint prow0 = 3u * rg;
    const uint prow1 = prow0 + 1u;
    const uint prow2 = prow0 + 2u;
    const uint dim0 = 4u * dg;
    float acc00 = 0.0f, acc01 = 0.0f, acc02 = 0.0f, acc03 = 0.0f;
    float acc10 = 0.0f, acc11 = 0.0f, acc12 = 0.0f, acc13 = 0.0f;
    float acc20 = 0.0f, acc21 = 0.0f, acc22 = 0.0f, acc23 = 0.0f;

    // KV staging: 32 rows x 16 float4 groups; each thread fills two groups
    // (chunk and chunk+8) from two Load2 windows (dims d..d+3 and d+32..d+35).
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

        // V fill over the dead K view plus softmax phase 1.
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

        // PV: one V float4 + three p scalars per KV slot for 12 FMA.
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
