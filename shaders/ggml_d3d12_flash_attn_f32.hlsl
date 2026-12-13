// Strided zero-copy FLASH_ATTN for the CLIP encoder (F32 Q/K/V, F16 mask).
// Q/K/V are F32 with their production strides and the mask is F16
// [n_kv, n_tokens].  Bidirectional: no causal early-break; the padding mask is
// applied per score.  The host binds the tensor VAs and byte strides.
//
// b0: c[0]=n_kv c[1]=N c[2]=n_head c[3]=n_head_kv c[4]=dk=64 c[5]=scale bits
//     c[6]=q_nb1 c[7]=q_nb2 c[8]=k_nb1 c[9]=k_nb2 c[10]=v_nb1 c[11]=v_nb2
//     c[12]=mask_nb1 c[13]=has_mask c[14]=kv_step_pad c[15]=flags
// Dispatch(n_head, ceil(N/16), 1). 256 threads: qrow=tid>>4, slot=tid&15.
// QK/softmax/AV stay in F32.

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
ByteAddressBuffer Mask : register(t4);
RWStructuredBuffer<float> Y : register(u0);

#define QT 16u
#ifndef DIM
#define DIM 64
#endif
#define KVSTEP 16u

groupshared float qLds[QT][DIM];
groupshared float kTile[DIM][17];
groupshared float vTile[QT][DIM + 4u];
groupshared float p[QT][17];
groupshared float mrow[QT];
groupshared float lrow[QT];
groupshared float alpha[QT];

float ldf16_byte(ByteAddressBuffer B, uint byte_off) {
    const uint w = B.Load(byte_off & ~3u);
    const uint h = (byte_off & 2u) != 0u ? (w >> 16) : (w & 0xffffu);
    return f16tof32(h);
}

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint head = gid.x;
    const uint tile = gid.y;
    const uint kv_head = n_head_kv > 0u ? (head * n_head_kv) / n_head : 0u;
    const float scale = asfloat(scale_bits);
    const uint qrow = tid >> 4;
    const uint slot = tid & 15u;
    const uint token = tile * QT + qrow;

    // Q tile: 16 rows x DIM dims. 64 dims: 4 floats per thread; 128: 8.
    {
        const uint vecs = DIM / 64u;
        const uint d = slot * (4u * vecs);
        const uint q_base = head * q_nb2 + min(token, N - 1u) * q_nb1;
        [unroll]
        for (uint v = 0u; v < vecs; ++v) {
            const uint4 qv =
                token < N ? Q.Load4(q_base + (d + 4u * v) * 4u) : uint4(0u, 0u, 0u, 0u);
            qLds[qrow][d + 4u * v + 0u] = asfloat(qv.x);
            qLds[qrow][d + 4u * v + 1u] = asfloat(qv.y);
            qLds[qrow][d + 4u * v + 2u] = asfloat(qv.z);
            qLds[qrow][d + 4u * v + 3u] = asfloat(qv.w);
        }
    }
    if (slot == 0u) {
        mrow[qrow] = -1.0e30f;
        lrow[qrow] = 0.0f;
        alpha[qrow] = 1.0f;
    }
    GroupMemoryBarrierWithGroupSync();

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
#if DIM == 128
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
#endif

    for (uint kv0 = 0u; kv0 < n_kv; kv0 += KVSTEP) {
        const uint kv_local = tid >> 4;
        const uint kv = kv0 + kv_local;
        const uint d = (tid & 15u) * 4u;
        const bool valid_kv = kv < n_kv;
        const uint safe_kv = min(kv, n_kv - 1u);
        const uint k_off = kv_head * k_nb2 + safe_kv * k_nb1 + d * 4u;
        const uint v_off = kv_head * v_nb2 + safe_kv * v_nb1 + d * 4u;
        const uint4 kf = K.Load4(k_off);
        const uint4 vf = V.Load4(v_off);
        kTile[d + 0u][kv_local] = valid_kv ? asfloat(kf.x) : 0.0f;
        kTile[d + 1u][kv_local] = valid_kv ? asfloat(kf.y) : 0.0f;
        kTile[d + 2u][kv_local] = valid_kv ? asfloat(kf.z) : 0.0f;
        kTile[d + 3u][kv_local] = valid_kv ? asfloat(kf.w) : 0.0f;
        vTile[kv_local][d + 0u] = valid_kv ? asfloat(vf.x) : 0.0f;
        vTile[kv_local][d + 1u] = valid_kv ? asfloat(vf.y) : 0.0f;
        vTile[kv_local][d + 2u] = valid_kv ? asfloat(vf.z) : 0.0f;
        vTile[kv_local][d + 3u] = valid_kv ? asfloat(vf.w) : 0.0f;
        GroupMemoryBarrierWithGroupSync();

        const uint safe_tok = min(token, N - 1u);
        const float mv = (has_mask != 0u)
                             ? ((token < N && (kv0 + slot) < n_kv)
                                    ? ldf16_byte(Mask, safe_tok * m_nb1 +
                                                           min(kv0 + slot, n_kv - 1u) * 2u)
                                    : -65504.0f)
                             : ((token < N && (kv0 + slot) < n_kv) ? 0.0f : -65504.0f);

        float dot_qk = 0.0f;
        if (token < N && (kv0 + slot) < n_kv && mv > -60000.0f) {
            [unroll]
            for (uint i = 0u; i < DIM; i += 4u) {
                dot_qk += qLds[qrow][i + 0u] * kTile[i + 0u][slot] +
                          qLds[qrow][i + 1u] * kTile[i + 1u][slot] +
                          qLds[qrow][i + 2u] * kTile[i + 2u][slot] +
                          qLds[qrow][i + 3u] * kTile[i + 3u][slot];
            }
            dot_qk = dot_qk * scale + mv;
        } else {
            dot_qk = -1.0e30f;
        }
        p[qrow][slot] = dot_qk;
        GroupMemoryBarrierWithGroupSync();

        // Online softmax, one thread per qrow; [loop] avoids the fxc tree.
        if (slot == 0u) {
            float rmax = mrow[qrow];
            [loop]
            for (uint s = 0u; s < KVSTEP; ++s) {
                if ((kv0 + s) < n_kv)
                    rmax = max(rmax, p[qrow][s]);
            }
            const float corr = (mrow[qrow] > -1.0e29f) ? exp(mrow[qrow] - rmax) : 0.0f;
            float lsum = lrow[qrow] * corr;
            [loop]
            for (uint s2 = 0u; s2 < KVSTEP; ++s2) {
                float w = 0.0f;
                if ((kv0 + s2) < n_kv && p[qrow][s2] > -1.0e29f)
                    w = exp(p[qrow][s2] - rmax);
                p[qrow][s2] = w;
                lsum += w;
            }
            alpha[qrow] = corr;
            mrow[qrow] = rmax;
            lrow[qrow] = lsum;
        }
        GroupMemoryBarrierWithGroupSync();

        if (token < N) {
        const float a = alpha[qrow];
        acc0 *= a;
        acc1 *= a;
        acc2 *= a;
        acc3 *= a;
#if DIM == 128
        acc4 *= a;
        acc5 *= a;
        acc6 *= a;
        acc7 *= a;
#endif
        const uint dbase = slot * (DIM / 16u);
        [unroll]
        for (uint s3 = 0u; s3 < KVSTEP; ++s3) {
            const float w = p[qrow][s3];
            acc0 += w * vTile[s3][dbase + 0u];
            acc1 += w * vTile[s3][dbase + 1u];
            acc2 += w * vTile[s3][dbase + 2u];
            acc3 += w * vTile[s3][dbase + 3u];
#if DIM == 128
            acc4 += w * vTile[s3][dbase + 4u];
            acc5 += w * vTile[s3][dbase + 5u];
            acc6 += w * vTile[s3][dbase + 6u];
            acc7 += w * vTile[s3][dbase + 7u];
#endif
        }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (token < N) {
        const float inv = lrow[qrow] > 0.0f ? (1.0f / lrow[qrow]) : 0.0f;
        const uint dbase = slot * (DIM / 16u);
        const uint out_off = (token * n_head + head) * DIM + dbase;
        Y[out_off + 0u] = acc0 * inv;
        Y[out_off + 1u] = acc1 * inv;
        Y[out_off + 2u] = acc2 * inv;
        Y[out_off + 3u] = acc3 * inv;
#if DIM == 128
        Y[out_off + 4u] = acc4 * inv;
        Y[out_off + 5u] = acc5 * inv;
        Y[out_off + 6u] = acc6 * inv;
        Y[out_off + 7u] = acc7 * inv;
#endif
    }
}
