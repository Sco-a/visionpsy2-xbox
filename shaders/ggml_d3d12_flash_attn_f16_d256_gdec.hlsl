// Decode-specialized FLASH_ATTN for dk=256, GQA 4:1, N == 1, F16 K/V.
// One workgroup per (KV head, KV split): it reads K/V once for the four Q
// heads sharing that KV head (4x less KV traffic than one workgroup per Q
// head), streams 16 KV slots per step into LDS, and writes per-Q-head
// partials [split][head][dk O | m | l] that ggml_d3d12_flash_attn_reduce
// combines. Dispatch(n_head_kv, n_splits, 1), 256 threads.
//
// b0: c[0]=n_kv c[1]=N c[2]=n_head c[3]=n_head_kv c[4]=dk=256 c[5]=scale bits
//     c[6]=q_nb1 c[7]=q_nb2 c[8]=k_nb1 c[9]=k_nb2 c[10]=v_nb1 c[11]=v_nb2
//     c[12]=mask_nb1 c[13]=has_mask c[14]=n_splits c[15]=flags.
// F16 is a load format only; QK/softmax/AV stay in F32.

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
    uint n_splits;
    uint flags;
};

ByteAddressBuffer Q : register(t1);
ByteAddressBuffer K : register(t2);
ByteAddressBuffer V : register(t3);
ByteAddressBuffer Mask : register(t4);
RWStructuredBuffer<float> P : register(u0);

#define DIM 256u
#define KVS 16u
#define SUBS 16u
#define RATIO 4u

groupshared float qL[4][DIM];
groupshared float qkPart[KVS][SUBS][RATIO];
groupshared float pL[RATIO][KVS];
groupshared uint vTile[KVS][DIM / 2u];
groupshared float mrow[4];
groupshared float lrow[4];
groupshared float alphaS[4];

float ldf16_byte(ByteAddressBuffer B, uint byte_off) {
    const uint w = B.Load(byte_off & ~3u);
    const uint h = (byte_off & 2u) != 0u ? (w >> 16) : (w & 0xffffu);
    return f16tof32(h);
}

float f16lo(uint w) {
    return f16tof32(w & 0xffffu);
}

float f16hi(uint w) {
    return f16tof32(w >> 16);
}

[numthreads(256, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint kv_head = gid.x;
    const uint split = gid.y;
    const uint splits = max(1u, n_splits);
    const uint chunk = (n_kv + splits - 1u) / splits;
    const uint kv_begin = split * chunk;
    const uint kv_end = min(n_kv, kv_begin + chunk);
    const float scale = asfloat(scale_bits);
    const uint head0 = kv_head * RATIO;
    const uint slot = tid >> 4;
    const uint sub = tid & 15u;
    const uint d0 = sub * 16u;
    const uint k_off_base = kv_head * k_nb2 + d0 * 2u;
    const uint v_off_base = kv_head * v_nb2 + d0 * 2u;
    const uint wb = sub * 8u;
    const uint stride = DIM + 2u;

    [unroll]
    for (uint h = 0u; h < RATIO; ++h)
        qL[h][tid] = asfloat(Q.Load((head0 + h) * q_nb2 + tid * 4u));
    if (tid < RATIO) {
        mrow[tid] = -1.0e30f;
        lrow[tid] = 0.0f;
        alphaS[tid] = 1.0f;
    }
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    GroupMemoryBarrierWithGroupSync();

    for (uint kv0 = kv_begin; kv0 < kv_end; kv0 += KVS) {
        const uint kv = kv0 + slot;
        const bool okv = kv < kv_end;
        const uint safe_kv = okv ? kv : kv_end - 1u;

        // K slice (16 dims) used by all four Q heads.
        const uint k_off = k_off_base + safe_kv * k_nb1;
        const uint4 k0 = K.Load4(k_off);
        const uint4 k1 = K.Load4(k_off + 16u);
        const float f0 = f16lo(k0.x), f1 = f16hi(k0.x), f2 = f16lo(k0.y), f3 = f16hi(k0.y);
        const float f4 = f16lo(k0.z), f5 = f16hi(k0.z), f6 = f16lo(k0.w), f7 = f16hi(k0.w);
        const float f8 = f16lo(k1.x), f9 = f16hi(k1.x), f10 = f16lo(k1.y), f11 = f16hi(k1.y);
        const float f12 = f16lo(k1.z), f13 = f16hi(k1.z), f14 = f16lo(k1.w), f15 = f16hi(k1.w);
        [unroll]
        for (uint h = 0u; h < RATIO; ++h) {
            const float d =
                qL[h][d0 + 0u] * f0 + qL[h][d0 + 1u] * f1 + qL[h][d0 + 2u] * f2 +
                qL[h][d0 + 3u] * f3 + qL[h][d0 + 4u] * f4 + qL[h][d0 + 5u] * f5 +
                qL[h][d0 + 6u] * f6 + qL[h][d0 + 7u] * f7 + qL[h][d0 + 8u] * f8 +
                qL[h][d0 + 9u] * f9 + qL[h][d0 + 10u] * f10 + qL[h][d0 + 11u] * f11 +
                qL[h][d0 + 12u] * f12 + qL[h][d0 + 13u] * f13 + qL[h][d0 + 14u] * f14 +
                qL[h][d0 + 15u] * f15;
            qkPart[slot][sub][h] = d;
        }

        // V slice (16 dims) staged packed F16 in LDS.
        const uint v_off = v_off_base + safe_kv * v_nb1;
        const uint4 v0 = V.Load4(v_off);
        const uint4 v1 = V.Load4(v_off + 16u);
        vTile[slot][wb + 0u] = v0.x;
        vTile[slot][wb + 1u] = v0.y;
        vTile[slot][wb + 2u] = v0.z;
        vTile[slot][wb + 3u] = v0.w;
        vTile[slot][wb + 4u] = v1.x;
        vTile[slot][wb + 5u] = v1.y;
        vTile[slot][wb + 6u] = v1.z;
        vTile[slot][wb + 7u] = v1.w;
        GroupMemoryBarrierWithGroupSync();

        // Per (slot, head) score: 16-way reduce over the dim slices.
        if (tid < KVS * RATIO) {
            const uint hh = tid >> 4;
            const uint sl = tid & 15u;
            float ssum = 0.0f;
            [unroll]
            for (uint j = 0u; j < SUBS; ++j)
                ssum += qkPart[sl][j][hh];
            const uint kvi = kv0 + sl;
            const bool ok = kvi < kv_end;
            float bias = -1.0e30f;
            if (ok)
                bias = has_mask != 0u ? ldf16_byte(Mask, kvi * 2u) : 0.0f;
            pL[hh][sl] = ok ? (ssum * scale + bias) : -1.0e30f;
        }
        GroupMemoryBarrierWithGroupSync();

        // Online softmax per head (four heads updated in parallel).
        if (tid < RATIO) {
            const uint hh = tid;
            float m = -1.0e30f;
            [loop]
            for (uint s = 0u; s < KVS; ++s)
                m = max(m, pL[hh][s]);
            const float m_old = mrow[hh];
            const float m_new = max(m_old, m);
            const float a = (m_old > -1.0e29f) ? exp(m_old - m_new) : 0.0f;
            float l = 0.0f;
            [loop]
            for (uint s2 = 0u; s2 < KVS; ++s2) {
                const float e = pL[hh][s2] > -1.0e29f ? exp(pL[hh][s2] - m_new) : 0.0f;
                pL[hh][s2] = e;
                l += e;
            }
            mrow[hh] = m_new;
            lrow[hh] = lrow[hh] * a + l;
            alphaS[hh] = a;
        }
        GroupMemoryBarrierWithGroupSync();

        // PV: thread tid owns output dim |tid| for all four heads.
        const uint word = tid >> 1;
        const bool hi = (tid & 1u) != 0u;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        [loop]
        for (uint s3 = 0u; s3 < KVS; ++s3) {
            const float vf = hi ? f16hi(vTile[s3][word]) : f16lo(vTile[s3][word]);
            a0 += pL[0][s3] * vf;
            a1 += pL[1][s3] * vf;
            a2 += pL[2][s3] * vf;
            a3 += pL[3][s3] * vf;
        }
        acc0 = acc0 * alphaS[0] + a0;
        acc1 = acc1 * alphaS[1] + a1;
        acc2 = acc2 * alphaS[2] + a2;
        acc3 = acc3 * alphaS[3] + a3;
        GroupMemoryBarrierWithGroupSync();
    }

    // Partials: [split][head][DIM floats O | m | l].
    const uint base0 = (split * n_head + head0) * stride;
    P[base0 + tid] = acc0;
    P[base0 + stride + tid] = acc1;
    P[base0 + 2u * stride + tid] = acc2;
    P[base0 + 3u * stride + tid] = acc3;
    if (tid < RATIO) {
        const uint b = base0 + tid * stride;
        P[b + DIM] = mrow[tid];
        P[b + DIM + 1u] = lrow[tid];
    }
}
