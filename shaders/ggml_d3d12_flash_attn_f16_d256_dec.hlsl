// Decode-specialized FLASH_ATTN for dk=256 (GQA, N == 1, F16 K/V + F32 Q).
// Same b0 constants, root SRV binds and Y layout as ggml_d3d12_flash_attn_f16
// _d256.hlsl; Dispatch(n_head, 1, 1) with 512 threads: one workgroup per Q
// head (kv_head = head*n_head_kv/n_head). Only the single decode row exists,
// so 64-wide KV steps fill 16 warps per workgroup for latency hiding while
// each thread owns one output dimension (two threads split the 64-slot PV
// range, combined at the end in LDS). Q stays in LDS (1 KiB), the V step is
// staged packed F16 in 32 KiB of LDS, and the QK dot splits over 8 dim slices
// per KV slot with an 8-way LDS reduction.
//
// b0: c[0]=n_kv c[1]=N c[2]=n_head c[3]=n_head_kv c[4]=dk=256 c[5]=scale bits
//     c[6]=q_nb1 c[7]=q_nb2 c[8]=k_nb1 c[9]=k_nb2 c[10]=v_nb1 c[11]=v_nb2
//     c[12]=mask_nb1 c[13]=has_mask c[14..15] unused.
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
    uint kv_step_pad;
    uint flags;
};

ByteAddressBuffer Q : register(t1);
ByteAddressBuffer K : register(t2);
ByteAddressBuffer V : register(t3);
ByteAddressBuffer Mask : register(t4);
RWStructuredBuffer<float> Y : register(u0);

#define DIM 256u
#define KVS 64u

groupshared float qL[DIM];
groupshared float qkPart[KVS][8];
groupshared float pL[KVS];
groupshared uint vTile[KVS][DIM / 2u];
groupshared float accL[DIM];
groupshared float sMrow;
groupshared float sLrow;
groupshared float sAlpha;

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

[numthreads(512, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint head = gid.x;
    const uint kv_head = n_head_kv > 0u ? (head * n_head_kv) / n_head : 0u;
    const float scale = asfloat(scale_bits);
    const uint slot = tid >> 3; // KV position inside the 64-wide step
    const uint sub = tid & 7u;  // dim slice: 32 dims per thread
    const uint d0 = sub * 32u;
    const uint k_off_base = kv_head * k_nb2 + d0 * 2u;
    const uint v_off_base = kv_head * v_nb2 + d0 * 2u;

    if (tid < DIM)
        qL[tid] = asfloat(Q.Load(head * q_nb2 + tid * 4u));
    if (tid == 0u) {
        sMrow = -1.0e30f;
        sLrow = 0.0f;
        sAlpha = 1.0f;
    }
    float acc = 0.0f;
    GroupMemoryBarrierWithGroupSync();

    for (uint kv0 = 0u; kv0 < n_kv; kv0 += KVS) {
        if (has_mask != 0u && ldf16_byte(Mask, kv0 * 2u) < -60000.0f)
            break;

        const uint kv = kv0 + slot;
        const bool valid_kv = kv < n_kv;
        const uint safe_kv = min(kv, n_kv - 1u);

        // K slice (32 dims = 4 x uint4 of f16) and dot partial.
        const uint k_off = k_off_base + safe_kv * k_nb1;
        float dot = 0.0f;
        [unroll]
        for (uint u = 0u; u < 4u; ++u) {
            const uint4 kv4 = K.Load4(k_off + u * 16u);
            const uint db = d0 + u * 8u;
            dot += qL[db + 0u] * f16lo(kv4.x) + qL[db + 1u] * f16hi(kv4.x) +
                   qL[db + 2u] * f16lo(kv4.y) + qL[db + 3u] * f16hi(kv4.y) +
                   qL[db + 4u] * f16lo(kv4.z) + qL[db + 5u] * f16hi(kv4.z) +
                   qL[db + 6u] * f16lo(kv4.w) + qL[db + 7u] * f16hi(kv4.w);
        }
        qkPart[slot][sub] = dot;

        // V slice (32 dims) staged packed in LDS for the PV phase.
        const uint v_off = v_off_base + safe_kv * v_nb1;
        [unroll]
        for (uint u2 = 0u; u2 < 4u; ++u2) {
            const uint4 vv = V.Load4(v_off + u2 * 16u);
            const uint wb = sub * 16u + u2 * 4u;
            vTile[slot][wb + 0u] = vv.x;
            vTile[slot][wb + 1u] = vv.y;
            vTile[slot][wb + 2u] = vv.z;
            vTile[slot][wb + 3u] = vv.w;
        }
        GroupMemoryBarrierWithGroupSync();

        // Per-slot score (8-way reduce) into pL, then the online softmax.
        if (tid < KVS) {
            const float ssum = qkPart[tid][0] + qkPart[tid][1] + qkPart[tid][2] +
                               qkPart[tid][3] + qkPart[tid][4] + qkPart[tid][5] +
                               qkPart[tid][6] + qkPart[tid][7];
            const uint kvi = kv0 + tid;
            const bool okv = kvi < n_kv;
            float bias = -1.0e30f;
            if (okv) {
                bias = has_mask != 0u ? ldf16_byte(Mask, kvi * 2u) : 0.0f;
            }
            pL[tid] = okv ? (ssum * scale + bias) : -1.0e30f;
        }
        GroupMemoryBarrierWithGroupSync();

        if (tid == 0u) {
            float m = -1.0e30f;
            [loop]
            for (uint s = 0u; s < KVS; ++s)
                m = max(m, pL[s]);
            const float m_old = sMrow;
            const float m_new = max(m_old, m);
            const float a = (m_old > -1.0e29f) ? exp(m_old - m_new) : 0.0f;
            float l = 0.0f;
            [loop]
            for (uint s2 = 0u; s2 < KVS; ++s2) {
                const float e =
                    pL[s2] > -1.0e29f ? exp(pL[s2] - m_new) : 0.0f;
                pL[s2] = e;
                l += e;
            }
            sMrow = m_new;
            sLrow = sLrow * a + l;
            sAlpha = a;
        }
        GroupMemoryBarrierWithGroupSync();

        // PV: threads 0..255 own dim |tid| over slots 0..31, threads
        // 256..511 own dim |tid-256| over slots 32..63.
        const uint dim = tid & (DIM - 1u);
        const uint sbeg = (tid >= DIM) ? (KVS / 2u) : 0u;
        const uint word = dim >> 1;
        const bool hi = (dim & 1u) != 0u;
        float acc_new = 0.0f;
        [loop]
        for (uint s3 = sbeg; s3 < sbeg + KVS / 2u; ++s3) {
            const float vf = hi ? f16hi(vTile[s3][word]) : f16lo(vTile[s3][word]);
            acc_new += pL[s3] * vf;
        }
        acc = acc * sAlpha + acc_new;
        GroupMemoryBarrierWithGroupSync();
    }

    if (tid >= DIM)
        accL[tid - DIM] = acc;
    GroupMemoryBarrierWithGroupSync();
    if (tid < DIM) {
        acc += accL[tid];
        const float inv = sLrow > 0.0f ? (1.0f / sLrow) : 0.0f;
        Y[head * DIM + tid] = acc * inv;
    }
}
