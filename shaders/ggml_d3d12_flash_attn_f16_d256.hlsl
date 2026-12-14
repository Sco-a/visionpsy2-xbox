// Strided zero-copy FLASH_ATTN for dk=256 (GQA, N >= 1, F16 K/V + F32 Q/Out).
// Derived from ggml_d3d12_flash_attn_f16.hlsl (DIM=64/128, QT=16): at dk=256
// that tiling needs 16*256*4 (Q) + 256*17*4 (K) + 16*260*4 (V) ~= 51.5 KiB of
// groupshared, over the 32 KiB budget this kernel targets. This variant:
//   - QT=8 query rows per workgroup (tile = 8 rows x 256 dims, 8 KiB of LDS);
//   - K and V tiles staged one after the other over ONE flat backing store
//     (K view: [256][17], V view: [16][260]; both <= 4352 floats), because the
//     K tile is dead once the scores are in p[] -- the union is what makes
//     KVSTEP=16 fit: 8192 + 17408 + 544 (p) + 1024 (pPart) + 96 (rows) + 4
//     (tile_any) = 27268 B ~= 26.6 KiB <= 32 KiB;
//   - QK split over dk: 128 dots x 2 half-dots (tid<128 low half, tid>=128
//     high half), partials combined through pPart before scaling/masking;
//   - PV: one output dim per thread (tid), QT=8 named accumulators, the
//     NUM_THREADS/DIM remap of the parent shader degenerates to stride 1.
// Q is [256, n_tokens, n_head] F32, K/V are F16 with their production strides,
// and the mask is F16 [n_kv, n_tokens]. The host binds the tensor VAs (no CPU
// pack_kv) and passes the byte strides, exactly like the parent shader.
//
// b0: c[0]=n_kv c[1]=N c[2]=n_head c[3]=n_head_kv c[4]=dk=256 c[5]=scale bits
//     c[6]=q_nb1 c[7]=q_nb2 c[8]=k_nb1 c[9]=k_nb2 c[10]=v_nb1 c[11]=v_nb2
//     c[12]=mask_nb1 c[13]=has_mask c[14]=kv_step_pad c[15]=flags
// Dispatch(n_head, ceil(N/8), 1). 256 threads. GQA: gid.x is the Q head and
// kv_head = head*n_head_kv/n_head broadcasts the KV head (4:1 for 8Q/2KV);
// the 4 Q heads of a group re-read the same KV tile from L2, as in the parent.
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
ByteAddressBuffer Mask : register(t4);
RWStructuredBuffer<float> Y : register(u0);

#define DIM 256u
#define QT 8u
#define KVSTEP 16u
#define KSTRIDE 17u          // KVSTEP+1: K view is [DIM][KSTRIDE]
#define VSTRIDE (DIM + 4u)   // V view is [KVSTEP][VSTRIDE]

groupshared float qLds[QT][DIM];                    // 8 KiB
groupshared float kvTile[DIM * KSTRIDE];            // 17 KiB, K then V view
groupshared float p[QT][KSTRIDE];                   // 544 B
groupshared float pPart[QT * KVSTEP * 2u];          // 1 KiB split-dk halves
groupshared float mrow[QT];
groupshared float lrow[QT];
groupshared float alpha[QT];
groupshared uint tile_any;

float ldf16_byte(ByteAddressBuffer B, uint byte_off) {
    const uint w = B.Load(byte_off & ~3u);
    const uint h = (byte_off & 2u) != 0u ? (w >> 16) : (w & 0xffffu);
    return f16tof32(h);
}

// Mask bias for one (token, kv) score, or -65504 when the pair is out of range
// or masked by the has_mask==0 path of the parent shader.
float score_bias(uint token, uint kv_abs) {
    if (token >= N || kv_abs >= n_kv)
        return -65504.0f;
    if (has_mask == 0u)
        return 0.0f;
    return ldf16_byte(Mask, token * m_nb1 + kv_abs * 2u);
}

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint head = gid.x;
    const uint tile = gid.y;
    const uint kv_head = n_head_kv > 0u ? (head * n_head_kv) / n_head : 0u;
    const float scale = asfloat(scale_bits);

    // Q tile: QT rows x DIM dims. 256 threads as 8 rows x 32 slots, 8 dims
    // (2 x Load4) per thread.
    {
        const uint qrow = tid >> 5;
        const uint qslot = tid & 31u;
        const uint token = tile * QT + qrow;
        const uint d = qslot * 8u;
        const uint q_base = head * q_nb2 + min(token, N - 1u) * q_nb1;
        [unroll]
        for (uint v = 0u; v < 2u; ++v) {
            const uint4 qv =
                token < N ? Q.Load4(q_base + (d + 4u * v) * 4u) : uint4(0u, 0u, 0u, 0u);
            qLds[qrow][d + 4u * v + 0u] = asfloat(qv.x);
            qLds[qrow][d + 4u * v + 1u] = asfloat(qv.y);
            qLds[qrow][d + 4u * v + 2u] = asfloat(qv.z);
            qLds[qrow][d + 4u * v + 3u] = asfloat(qv.w);
        }
    }
    if (tid < QT) {
        mrow[tid] = -1.0e30f;
        lrow[tid] = 0.0f;
        alpha[tid] = 1.0f;
    }
    GroupMemoryBarrierWithGroupSync();

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

    // Causal early-out, as in the parent shader: the last query row of this
    // group has the longest active prefix; if all KVSTEP of its mask entries
    // for this tile are -inf, every row is masked here and in later tiles.
    const uint last_row = min(QT - 1u, (N - 1u) - tile * QT);
    const uint last_token = tile * QT + last_row;

    for (uint kv0 = 0u; kv0 < n_kv; kv0 += KVSTEP) {
        if (has_mask != 0u) {
            if (tid == 0u) {
                uint any = 0u;
                [unroll]
                for (uint s = 0u; s < KVSTEP; ++s) {
                    if ((kv0 + s) < n_kv &&
                        ldf16_byte(Mask, last_token * m_nb1 + (kv0 + s) * 2u) > -60000.0f)
                        any = 1u;
                }
                tile_any = any;
            }
            GroupMemoryBarrierWithGroupSync();
            if (tile_any == 0u)
                break;
        }

        // K load into the flat tile, K view [d][kv_local]. 256 threads as
        // KVSTEP rows x 16 slots, 16 dims (4 x Load2) per thread.
        {
            const uint kv_local = tid >> 4;
            const uint kv = kv0 + kv_local;
            const uint d = (tid & 15u) * 16u;
            const bool valid_kv = kv < n_kv;
            const uint safe_kv = min(kv, n_kv - 1u);
            const uint k_off = kv_head * k_nb2 + safe_kv * k_nb1 + d * 2u;
            [unroll]
            for (uint v = 0u; v < 4u; ++v) {
                const uint2 kpair = K.Load2(k_off + v * 8u);
                const uint kb = (d + 4u * v) * KSTRIDE + kv_local;
                kvTile[kb + 0u] = valid_kv ? f16tof32(kpair.x & 0xffffu) : 0.0f;
                kvTile[kb + 1u * KSTRIDE] = valid_kv ? f16tof32(kpair.x >> 16) : 0.0f;
                kvTile[kb + 2u * KSTRIDE] = valid_kv ? f16tof32(kpair.y & 0xffffu) : 0.0f;
                kvTile[kb + 3u * KSTRIDE] = valid_kv ? f16tof32(kpair.y >> 16) : 0.0f;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // QK: QT*KVSTEP=128 dots over 256 threads, split-dk in halves of 128.
        // tid&127 picks the dot (qrow = dot>>4, slot = dot&15), tid>>7 the
        // half. Masked or out-of-range dots write a 0 partial and are forced
        // to -1e30 by the combine step below (which recomputes the bias).
        {
            const uint dot = tid & 127u;
            const uint half = tid >> 7;
            const uint qrow = dot >> 4;
            const uint slot = dot & 15u;
            const uint token = tile * QT + qrow;
            float part = 0.0f;
            if (score_bias(token, kv0 + slot) > -60000.0f) {
                const uint d0 = half << 7;
                [unroll]
                for (uint j = 0u; j < 32u; ++j) {
                    const uint i = d0 + 4u * j;
                    part += qLds[qrow][i + 0u] * kvTile[(i + 0u) * KSTRIDE + slot] +
                            qLds[qrow][i + 1u] * kvTile[(i + 1u) * KSTRIDE + slot] +
                            qLds[qrow][i + 2u] * kvTile[(i + 2u) * KSTRIDE + slot] +
                            qLds[qrow][i + 3u] * kvTile[(i + 3u) * KSTRIDE + slot];
                }
            }
            pPart[(qrow * KVSTEP + slot) * 2u + half] = part;
        }
        GroupMemoryBarrierWithGroupSync();

        // Combine halves, then scale and add the mask bias.
        if (tid < 128u) {
            const uint qrow = tid >> 4;
            const uint slot = tid & 15u;
            const uint token = tile * QT + qrow;
            const uint pb = (qrow * KVSTEP + slot) * 2u;
            const float mv = score_bias(token, kv0 + slot);
            p[qrow][slot] = (mv > -60000.0f) ? (pPart[pb] + pPart[pb + 1u]) * scale + mv
                                             : -1.0e30f;
        }
        GroupMemoryBarrierWithGroupSync();

        // V load over the same backing store, V view [kv_local][d]. The
        // barrier above proves every QK read of the K view is done.
        {
            const uint kv_local = tid >> 4;
            const uint kv = kv0 + kv_local;
            const uint d = (tid & 15u) * 16u;
            const bool valid_kv = kv < n_kv;
            const uint safe_kv = min(kv, n_kv - 1u);
            const uint v_off = kv_head * v_nb2 + safe_kv * v_nb1 + d * 2u;
            const uint vb = kv_local * VSTRIDE + d;
            [unroll]
            for (uint v = 0u; v < 4u; ++v) {
                const uint2 vpair = V.Load2(v_off + v * 8u);
                kvTile[vb + 4u * v + 0u] = valid_kv ? f16tof32(vpair.x & 0xffffu) : 0.0f;
                kvTile[vb + 4u * v + 1u] = valid_kv ? f16tof32(vpair.x >> 16) : 0.0f;
                kvTile[vb + 4u * v + 2u] = valid_kv ? f16tof32(vpair.y & 0xffffu) : 0.0f;
                kvTile[vb + 4u * v + 3u] = valid_kv ? f16tof32(vpair.y >> 16) : 0.0f;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // Online softmax, one thread per query row (tid = row*16, row < QT).
        {
            const uint srow = tid >> 4;
            if ((tid & 15u) == 0u && srow < QT) {
                float rmax = mrow[srow];
                [loop]
                for (uint s = 0u; s < KVSTEP; ++s) {
                    if ((kv0 + s) < n_kv)
                        rmax = max(rmax, p[srow][s]);
                }
                const float corr = (mrow[srow] > -1.0e29f) ? exp(mrow[srow] - rmax) : 0.0f;
                float lsum = lrow[srow] * corr;
                [loop]
                for (uint s2 = 0u; s2 < KVSTEP; ++s2) {
                    float w = 0.0f;
                    if ((kv0 + s2) < n_kv && p[srow][s2] > -1.0e29f)
                        w = exp(p[srow][s2] - rmax);
                    p[srow][s2] = w;
                    lsum += w;
                }
                alpha[srow] = corr;
                mrow[srow] = rmax;
                lrow[srow] = lsum;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // PV: tid is the output dim; acc_j accumulates query row j.
        acc0 *= alpha[0];
        acc1 *= alpha[1];
        acc2 *= alpha[2];
        acc3 *= alpha[3];
        acc4 *= alpha[4];
        acc5 *= alpha[5];
        acc6 *= alpha[6];
        acc7 *= alpha[7];
        [unroll]
        for (uint s3 = 0u; s3 < KVSTEP; ++s3) {
            const float vf = kvTile[s3 * VSTRIDE + tid];
            acc0 += p[0][s3] * vf;
            acc1 += p[1][s3] * vf;
            acc2 += p[2][s3] * vf;
            acc3 += p[3][s3] * vf;
            acc4 += p[4][s3] * vf;
            acc5 += p[5][s3] * vf;
            acc6 += p[6][s3] * vf;
            acc7 += p[7][s3] * vf;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    {
        const uint odim = tid;
        if (tile * QT + 0u < N) {
            const uint r = tile * QT + 0u;
            const float inv = lrow[0] > 0.0f ? (1.0f / lrow[0]) : 0.0f;
            Y[(r * n_head + head) * DIM + odim] = acc0 * inv;
        }
        if (tile * QT + 1u < N) {
            const uint r = tile * QT + 1u;
            const float inv = lrow[1] > 0.0f ? (1.0f / lrow[1]) : 0.0f;
            Y[(r * n_head + head) * DIM + odim] = acc1 * inv;
        }
        if (tile * QT + 2u < N) {
            const uint r = tile * QT + 2u;
            const float inv = lrow[2] > 0.0f ? (1.0f / lrow[2]) : 0.0f;
            Y[(r * n_head + head) * DIM + odim] = acc2 * inv;
        }
        if (tile * QT + 3u < N) {
            const uint r = tile * QT + 3u;
            const float inv = lrow[3] > 0.0f ? (1.0f / lrow[3]) : 0.0f;
            Y[(r * n_head + head) * DIM + odim] = acc3 * inv;
        }
        if (tile * QT + 4u < N) {
            const uint r = tile * QT + 4u;
            const float inv = lrow[4] > 0.0f ? (1.0f / lrow[4]) : 0.0f;
            Y[(r * n_head + head) * DIM + odim] = acc4 * inv;
        }
        if (tile * QT + 5u < N) {
            const uint r = tile * QT + 5u;
            const float inv = lrow[5] > 0.0f ? (1.0f / lrow[5]) : 0.0f;
            Y[(r * n_head + head) * DIM + odim] = acc5 * inv;
        }
        if (tile * QT + 6u < N) {
            const uint r = tile * QT + 6u;
            const float inv = lrow[6] > 0.0f ? (1.0f / lrow[6]) : 0.0f;
            Y[(r * n_head + head) * DIM + odim] = acc6 * inv;
        }
        if (tile * QT + 7u < N) {
            const uint r = tile * QT + 7u;
            const float inv = lrow[7] > 0.0f ? (1.0f / lrow[7]) : 0.0f;
            Y[(r * n_head + head) * DIM + odim] = acc7 * inv;
        }
    }
}
