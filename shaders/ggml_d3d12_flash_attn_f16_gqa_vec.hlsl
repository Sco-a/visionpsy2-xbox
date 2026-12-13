// GQA-aware split-K decode FLASH_ATTN (N == 1, F16 K/V + F32 Q/Out).
//
// One workgroup per (KV head, split): the RATIO query heads of the group
// share one K/V read, so the KV traffic drops RATIO times versus the per-head
// split-K. Writes the unnormalized O plus (m,l) to the partial buffer bound as
// u0; the reduce shader combines the splits with log-sum-exp.
//
// b0: c[0]=n_kv c[1]=N c[2]=n_head c[3]=n_head_kv c[4]=dk=64/128 c[5]=scale
//     c[6]=q_nb1 c[7]=q_nb2 c[8]=k_nb1 c[9]=k_nb2 c[10]=v_nb1 c[11]=v_nb2
//     c[12]=mask_nb1 c[13]=has_mask c[14]=n_splits c[15]=flags
// Dispatch(n_head_kv, n_splits, 1), 256 threads.
//
// Thread map (QK): slot = tid >> 3 (KVS = 32 KV positions per chunk),
// sub = tid & 7 (DSUB = dk/8 dims each). The four Q slices stay in registers
// for the whole kernel. cs_5_1 has no wave intrinsics (those are SM6), so the
// four dots reduce through the qk[] groupshared array and the per-head max /
// sum run on four threads. Softmax is online; PV spreads the RATIO*dk outputs
// over the 256 threads. All chunks are masked explicitly, so a tail chunk
// never reads past kv_end.

#ifndef NUM_THREADS
#define NUM_THREADS 256
#endif
#ifndef DIM
#define DIM 64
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

#define RATIO 4
#define KVS 32
#define DPT 8
#define DSUB (DIM / DPT)
#define PACC (RATIO * DIM / NUM_THREADS)

groupshared float qk[RATIO][KVS][DPT];
groupshared float vTile[KVS][DIM + 4u];
groupshared float p[RATIO][KVS + 2];
groupshared float mh[RATIO];
groupshared float lh[RATIO];
groupshared float ah[RATIO];

float ldf16_byte(ByteAddressBuffer B, uint byte_off) {
    const uint w = B.Load(byte_off & ~3u);
    const uint h = (byte_off & 2u) != 0u ? (w >> 16) : (w & 0xffffu);
    return f16tof32(h);
}

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint kv_head = gid.x;
    const uint split = gid.y;
    const uint splits = max(1u, kv_step_pad);
    const uint chunk = (n_kv + splits - 1u) / splits;
    const uint kv_begin = split * chunk;
    const uint kv_end = min(n_kv, kv_begin + chunk);
    const float scale = asfloat(scale_bits);

    const uint slot = tid >> 3;
    const uint sub = tid & 7u;
    const uint d0 = sub * DSUB;

    // Q slices: RATIO heads x DSUB dims in registers (N == 1, token 0).
    const uint qh0 = kv_head * RATIO;
    float q0[DSUB], q1[DSUB], q2[DSUB], q3[DSUB];
    [unroll]
    for (uint i = 0u; i < DSUB; ++i) {
        const uint qo = (d0 + i) * 4u;
        q0[i] = asfloat(Q.Load((qh0 + 0u) * q_nb2 + qo));
        q1[i] = asfloat(Q.Load((qh0 + 1u) * q_nb2 + qo));
        q2[i] = asfloat(Q.Load((qh0 + 2u) * q_nb2 + qo));
        q3[i] = asfloat(Q.Load((qh0 + 3u) * q_nb2 + qo));
    }

    if (tid < RATIO) {
        mh[tid] = -1.0e30f;
        lh[tid] = 0.0f;
    }

    // PV accumulators: output o = tid + j*NUM_THREADS, head o/DIM, dim o%DIM.
    float acc[PACC];
    [unroll]
    for (uint j = 0u; j < PACC; ++j)
        acc[j] = 0.0f;

    GroupMemoryBarrierWithGroupSync();

    for (uint kv0 = kv_begin; kv0 < kv_end; kv0 += KVS) {
        if (has_mask != 0u && ldf16_byte(Mask, kv0 * 2u) < -60000.0f)
            break; // causal: everything from here on is masked too

        const uint kv = kv0 + slot;
        const bool valid_kv = kv < kv_end;
        const uint safe_kv = min(kv, n_kv - 1u);
        const uint k_off = kv_head * k_nb2 + safe_kv * k_nb1 + d0 * 2u;

        // K slice: DSUB halves (32 B for dk=128, 16 B for dk=64).
        float kf[DSUB];
        {
            const uint4 ka = K.Load4(k_off);
            kf[0] = f16tof32(ka.x & 0xffffu);
            kf[1] = f16tof32(ka.x >> 16);
            kf[2] = f16tof32(ka.y & 0xffffu);
            kf[3] = f16tof32(ka.y >> 16);
            kf[4] = f16tof32(ka.z & 0xffffu);
            kf[5] = f16tof32(ka.z >> 16);
            kf[6] = f16tof32(ka.w & 0xffffu);
            kf[7] = f16tof32(ka.w >> 16);
#if DSUB > 8
            const uint4 kb = K.Load4(k_off + 16u);
            kf[8] = f16tof32(kb.x & 0xffffu);
            kf[9] = f16tof32(kb.x >> 16);
            kf[10] = f16tof32(kb.y & 0xffffu);
            kf[11] = f16tof32(kb.y >> 16);
            kf[12] = f16tof32(kb.z & 0xffffu);
            kf[13] = f16tof32(kb.z >> 16);
            kf[14] = f16tof32(kb.w & 0xffffu);
            kf[15] = f16tof32(kb.w >> 16);
#endif
        }

        // V slice staged in LDS with the same vectorized loads as K
        // (PerfGPU2 H1): slot = KV position, sub = dim slice. Tail
        // positions past kv_end stage 0.0f, matching the old guard.
        {
            float vv[DSUB];
            const uint v_off = kv_head * v_nb2 + safe_kv * v_nb1 + d0 * 2u;
            const uint4 va = V.Load4(v_off);
            vv[0] = f16tof32(va.x & 0xffffu);
            vv[1] = f16tof32(va.x >> 16);
            vv[2] = f16tof32(va.y & 0xffffu);
            vv[3] = f16tof32(va.y >> 16);
            vv[4] = f16tof32(va.z & 0xffffu);
            vv[5] = f16tof32(va.z >> 16);
            vv[6] = f16tof32(va.w & 0xffffu);
            vv[7] = f16tof32(va.w >> 16);
#if DSUB > 8
            const uint4 vb = V.Load4(v_off + 16u);
            vv[8] = f16tof32(vb.x & 0xffffu);
            vv[9] = f16tof32(vb.x >> 16);
            vv[10] = f16tof32(vb.y & 0xffffu);
            vv[11] = f16tof32(vb.y >> 16);
            vv[12] = f16tof32(vb.z & 0xffffu);
            vv[13] = f16tof32(vb.z >> 16);
            vv[14] = f16tof32(vb.w & 0xffffu);
            vv[15] = f16tof32(vb.w >> 16);
#endif
            [unroll]
            for (uint i = 0u; i < DSUB; ++i)
                vTile[slot][d0 + i] = valid_kv ? vv[i] : 0.0f;
        }

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        [unroll]
        for (uint v = 0u; v < DSUB; ++v) {
            const float kvf = valid_kv ? kf[v] : 0.0f;
            s0 += q0[v] * kvf;
            s1 += q1[v] * kvf;
            s2 += q2[v] * kvf;
            s3 += q3[v] * kvf;
        }
        qk[0][slot][sub] = s0;
        qk[1][slot][sub] = s1;
        qk[2][slot][sub] = s2;
        qk[3][slot][sub] = s3;
        GroupMemoryBarrierWithGroupSync();

        if (sub == 0u) {
            float mv = -1.0e30f;
            if (valid_kv)
                mv = (has_mask != 0u) ? ldf16_byte(Mask, kv * 2u) : 0.0f;
            const bool keep = valid_kv && mv > -60000.0f;
            [unroll]
            for (uint h = 0u; h < RATIO; ++h) {
                float s = 0.0f;
                [unroll]
                for (uint j = 0u; j < DPT; ++j)
                    s += qk[h][slot][j];
                p[h][slot] = keep ? s * scale + mv : -1.0e30f;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // Chunk max + running correction; four threads, one per head.
        if (tid < RATIO) {
            float m = mh[tid];
            [loop]
            for (uint s = 0u; s < KVS; ++s)
                m = max(m, p[tid][s]);
            const float corr = (mh[tid] > -1.0e29f) ? exp(mh[tid] - m) : 0.0f;
            mh[tid] = m;
            ah[tid] = corr;
        }
        GroupMemoryBarrierWithGroupSync();

        if (tid < RATIO * KVS) {
            const uint h = tid >> 5;
            const uint s = tid & (KVS - 1u);
            p[h][s] = p[h][s] > -1.0e29f ? exp(p[h][s] - mh[h]) : 0.0f;
        }
        GroupMemoryBarrierWithGroupSync();

        float a[PACC];
        [unroll]
        for (uint j2 = 0u; j2 < PACC; ++j2) {
            const uint o = tid + j2 * NUM_THREADS;
            a[j2] = ah[o / DIM];
            acc[j2] *= a[j2];
        }
        // V for this chunk: staged in LDS with the K load above (one
        // half per output dim per thread). Accumulation order (s2
        // ascending) is unchanged.
        [unroll]
        for (uint s2 = 0u; s2 < KVS; ++s2) {
            const float vf = vTile[s2][tid % DIM];
            [unroll]
            for (uint j3 = 0u; j3 < PACC; ++j3) {
                const uint h = (tid + j3 * NUM_THREADS) / DIM;
                acc[j3] += p[h][s2] * vf;
            }
        }

        // l update must see this chunk's p before the next overwrite.
        if (tid < RATIO) {
            float l = 0.0f;
            [loop]
            for (uint s3 = 0u; s3 < KVS; ++s3)
                l += p[tid][s3];
            lh[tid] = lh[tid] * ah[tid] + l;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    // Partial layout: [split][head][dk floats O | m | l].
    [unroll]
    for (uint j4 = 0u; j4 < PACC; ++j4) {
        const uint o = tid + j4 * NUM_THREADS;
        const uint h = o / DIM;
        const uint d = o - h * DIM;
        Y[(split * n_head + qh0 + h) * (DIM + 2u) + d] = acc[j4];
    }
    if (tid < RATIO) {
        const uint base = (split * n_head + qh0 + tid) * (DIM + 2u);
        Y[base + DIM + 0u] = mh[tid];
        Y[base + DIM + 1u] = lh[tid];
    }
}
