// Strided zero-copy FLASH_ATTN (GQA, N >= 1, F16 K/V + F32 Q/Out).
// Q is [dk, n_tokens, n_head] F32, K/V are F16 with their production strides,
// and the mask is F16 [n_kv, n_tokens]. The host binds the tensor VAs (no CPU
// pack_kv) and passes the byte strides; the pending ROPE/SET_ROWS writes are
// ordered by the UAV barrier submit_ops inserts before this dispatch.
//
// b0: c[0]=n_kv c[1]=N c[2]=n_head c[3]=n_head_kv c[4]=dk=64 c[5]=scale bits
//     c[6]=q_nb1 c[7]=q_nb2 c[8]=k_nb1 c[9]=k_nb2 c[10]=v_nb1 c[11]=v_nb2
//     c[12]=mask_nb1 c[13]=has_mask c[14]=kv_step_pad c[15]=flags
// Dispatch(n_head, ceil(N/16), 1). 256 threads: qrow=tid>>4, slot=tid&15.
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
groupshared uint tile_any;

float ldf16_byte(ByteAddressBuffer B, uint byte_off) {
    const uint w = B.Load(byte_off & ~3u);
    const uint h = (byte_off & 2u) != 0u ? (w >> 16) : (w & 0xffffu);
    return f16tof32(h);
}

#ifdef KV_Q8
// Four unaligned q8_0 bytes at |byte_off| (the 34 B block stride leaves every
// scale at 2 mod 4, so blend two aligned dwords).
uint ld_u32_byte(ByteAddressBuffer B, uint byte_off) {
    const uint b = byte_off & ~3u;
    const uint lo = B.Load(b);
    const uint hi = B.Load(b + 4u);
    const uint sh = (byte_off & 3u) * 8u;
    const uint mask = 0u - (uint)(sh != 0u);
    return (lo >> sh) | ((hi << ((32u - sh) & 31u)) & mask);
}

float q8_elem(uint word, uint i, float scale) {
    int v = int((word >> (8u * i)) & 0xffu);
    return (float)(v >= 128 ? v - 256 : v) * scale;
}
#endif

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
    // PV output remap (PerfGPU2 H3): acc_j owns output o_j = tid +
    // j*NUM_THREADS over the QT*DIM tile outputs, i.e. (row, dim) =
    // (o_j / DIM, o_j % DIM). NUM_THREADS is a multiple of DIM (256 over
    // 64/128), so row_j = orow0 + j*(NUM_THREADS/DIM) exactly.
    const uint orow0 = tid / DIM;
    const uint odim = tid - orow0 * DIM;

    // The causal mask is -inf after the active prefix.  The last query row of
    // this group has the longest prefix; if its 16 mask entries are all -inf,
    // every row is masked for this tile and all later tiles.  Check before
    // loading K/V, which is the expensive part (n_kv is the padded cache:
    // 256..8192 even when only a few dozen tokens are active).
    const uint last_row = min(QT - 1u, (N - 1u) - tile * QT);
    const uint last_token = tile * QT + last_row;

    for (uint kv0 = 0u; kv0 < n_kv; kv0 += KVSTEP) {
        if (has_mask != 0u) {
            if (tid == last_row * 16u) {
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
        const uint kv_local = tid >> 4;
        const uint kv = kv0 + kv_local;
        const uint vecs = DIM / 64u;
        const uint d = (tid & 15u) * (4u * vecs);
        const bool valid_kv = kv < n_kv;
        const uint safe_kv = min(kv, n_kv - 1u);
#ifdef KV_Q8
        // K/V are q8_0 [dk, n_kv, n_head_kv]: one 34 B block per 32 dims, so
        // this thread's 4 (DIM=64) or 8 (DIM=128) dims sit in one block.
        const uint blk = d >> 5;
        const uint boff = d & 31u;
        const uint kblk = kv_head * k_nb2 + safe_kv * k_nb1 + blk * 34u;
        const uint vblk = kv_head * v_nb2 + safe_kv * v_nb1 + blk * 34u;
        const float ks = ldf16_byte(K, kblk);
        const float vs = ldf16_byte(V, vblk);
        const uint k0 = ld_u32_byte(K, kblk + 2u + boff);
        const uint v0 = ld_u32_byte(V, vblk + 2u + boff);
#if DIM == 128
        const uint k1 = ld_u32_byte(K, kblk + 6u + boff);
        const uint v1 = ld_u32_byte(V, vblk + 6u + boff);
#endif
        [unroll]
        for (uint i = 0u; i < 4u; ++i) {
            kTile[d + i][kv_local] = valid_kv ? q8_elem(k0, i, ks) : 0.0f;
            vTile[kv_local][d + i] = valid_kv ? q8_elem(v0, i, vs) : 0.0f;
        }
#if DIM == 128
        [unroll]
        for (uint i1 = 0u; i1 < 4u; ++i1) {
            kTile[d + 4u + i1][kv_local] = valid_kv ? q8_elem(k1, i1, ks) : 0.0f;
            vTile[kv_local][d + 4u + i1] = valid_kv ? q8_elem(v1, i1, vs) : 0.0f;
        }
#endif
#else
        const uint k_off = kv_head * k_nb2 + safe_kv * k_nb1 + d * 2u;
        const uint v_off = kv_head * v_nb2 + safe_kv * v_nb1 + d * 2u;
        [unroll]
        for (uint v = 0u; v < vecs; ++v) {
            const uint2 kpair = K.Load2(k_off + v * 8u);
            const uint2 vpair = V.Load2(v_off + v * 8u);
            kTile[d + 4u * v + 0u][kv_local] = valid_kv ? f16tof32(kpair.x & 0xffffu) : 0.0f;
            kTile[d + 4u * v + 1u][kv_local] = valid_kv ? f16tof32(kpair.x >> 16) : 0.0f;
            kTile[d + 4u * v + 2u][kv_local] = valid_kv ? f16tof32(kpair.y & 0xffffu) : 0.0f;
            kTile[d + 4u * v + 3u][kv_local] = valid_kv ? f16tof32(kpair.y >> 16) : 0.0f;
            vTile[kv_local][d + 4u * v + 0u] = valid_kv ? f16tof32(vpair.x & 0xffffu) : 0.0f;
            vTile[kv_local][d + 4u * v + 1u] = valid_kv ? f16tof32(vpair.x >> 16) : 0.0f;
            vTile[kv_local][d + 4u * v + 2u] = valid_kv ? f16tof32(vpair.y & 0xffffu) : 0.0f;
            vTile[kv_local][d + 4u * v + 3u] = valid_kv ? f16tof32(vpair.y >> 16) : 0.0f;
        }
#endif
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

        acc0 *= alpha[orow0];
        acc1 *= alpha[orow0 + 1u * (NUM_THREADS / DIM)];
        acc2 *= alpha[orow0 + 2u * (NUM_THREADS / DIM)];
        acc3 *= alpha[orow0 + 3u * (NUM_THREADS / DIM)];
#if DIM == 128
        acc4 *= alpha[orow0 + 4u * (NUM_THREADS / DIM)];
        acc5 *= alpha[orow0 + 5u * (NUM_THREADS / DIM)];
        acc6 *= alpha[orow0 + 6u * (NUM_THREADS / DIM)];
        acc7 *= alpha[orow0 + 7u * (NUM_THREADS / DIM)];
#endif
        [unroll]
        for (uint s3 = 0u; s3 < KVSTEP; ++s3) {
            const float vf = vTile[s3][odim];
            acc0 += p[orow0][s3] * vf;
            acc1 += p[orow0 + 1u * (NUM_THREADS / DIM)][s3] * vf;
            acc2 += p[orow0 + 2u * (NUM_THREADS / DIM)][s3] * vf;
            acc3 += p[orow0 + 3u * (NUM_THREADS / DIM)][s3] * vf;
#if DIM == 128
            acc4 += p[orow0 + 4u * (NUM_THREADS / DIM)][s3] * vf;
            acc5 += p[orow0 + 5u * (NUM_THREADS / DIM)][s3] * vf;
            acc6 += p[orow0 + 6u * (NUM_THREADS / DIM)][s3] * vf;
            acc7 += p[orow0 + 7u * (NUM_THREADS / DIM)][s3] * vf;
#endif
        }
        GroupMemoryBarrierWithGroupSync();
    }

    {
        const uint ot0 = tile * QT + orow0;
        if (ot0 < N) {
            const float inv = lrow[orow0] > 0.0f ? (1.0f / lrow[orow0]) : 0.0f;
            Y[(ot0 * n_head + head) * DIM + odim] = acc0 * inv;
        }
        if (ot0 + 1u * (NUM_THREADS / DIM) < N) {
            const uint r = orow0 + 1u * (NUM_THREADS / DIM);
            const float inv = lrow[r] > 0.0f ? (1.0f / lrow[r]) : 0.0f;
            Y[((ot0 + 1u * (NUM_THREADS / DIM)) * n_head + head) * DIM + odim] = acc1 * inv;
        }
        if (ot0 + 2u * (NUM_THREADS / DIM) < N) {
            const uint r = orow0 + 2u * (NUM_THREADS / DIM);
            const float inv = lrow[r] > 0.0f ? (1.0f / lrow[r]) : 0.0f;
            Y[((ot0 + 2u * (NUM_THREADS / DIM)) * n_head + head) * DIM + odim] = acc2 * inv;
        }
        if (ot0 + 3u * (NUM_THREADS / DIM) < N) {
            const uint r = orow0 + 3u * (NUM_THREADS / DIM);
            const float inv = lrow[r] > 0.0f ? (1.0f / lrow[r]) : 0.0f;
            Y[((ot0 + 3u * (NUM_THREADS / DIM)) * n_head + head) * DIM + odim] = acc3 * inv;
        }
#if DIM == 128
        if (ot0 + 4u * (NUM_THREADS / DIM) < N) {
            const uint r = orow0 + 4u * (NUM_THREADS / DIM);
            const float inv = lrow[r] > 0.0f ? (1.0f / lrow[r]) : 0.0f;
            Y[((ot0 + 4u * (NUM_THREADS / DIM)) * n_head + head) * DIM + odim] = acc4 * inv;
        }
        if (ot0 + 5u * (NUM_THREADS / DIM) < N) {
            const uint r = orow0 + 5u * (NUM_THREADS / DIM);
            const float inv = lrow[r] > 0.0f ? (1.0f / lrow[r]) : 0.0f;
            Y[((ot0 + 5u * (NUM_THREADS / DIM)) * n_head + head) * DIM + odim] = acc5 * inv;
        }
        if (ot0 + 6u * (NUM_THREADS / DIM) < N) {
            const uint r = orow0 + 6u * (NUM_THREADS / DIM);
            const float inv = lrow[r] > 0.0f ? (1.0f / lrow[r]) : 0.0f;
            Y[((ot0 + 6u * (NUM_THREADS / DIM)) * n_head + head) * DIM + odim] = acc6 * inv;
        }
        if (ot0 + 7u * (NUM_THREADS / DIM) < N) {
            const uint r = orow0 + 7u * (NUM_THREADS / DIM);
            const float inv = lrow[r] > 0.0f ? (1.0f / lrow[r]) : 0.0f;
            Y[((ot0 + 7u * (NUM_THREADS / DIM)) * n_head + head) * DIM + odim] = acc7 * inv;
        }
#endif
    }
}
