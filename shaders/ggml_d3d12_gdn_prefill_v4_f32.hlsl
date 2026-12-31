// Gated delta net prefill v4 (GGML_OP_GATED_DELTA_NET, T > 1, K == 1,
// scalar per-head gate): chunkwise WY scan, chunk = 64 tokens, 256 threads.
//
// Same root constants, bindings, state layout and per-element math as
// ggml_d3d12_gdn_prefill_v2_f32.hlsl. The differences are layout and phase
// order:
//   - B (M0 k) and the inter half of the output (M0 q) are fused: one M0 tile
//     fill feeds both products and stores B into U scratch and Gam_i*(M0 q_i)
//     into Dst; the output phase only adds the intra KQ*U term.
//   - Gram A runs after B, so APACK (2016 floats) is not live with the B/MQ
//     tiles. Gram KQ stores the packed lower triangle (2080 floats) instead of
//     the dense 64x64 matrix. Every phase fits in 4224 floats of groupshared
//     memory (17,664 B including the gate arrays), allowing three workgroups
//     per CU on the 64 KiB LDS.
//   - Solve (I + A) U = B runs in 8-row blocks over 32-column passes: all 256
//     threads compute the contribution of earlier blocks (one output per
//     thread), then 32 threads finish the 8-row triangular diagonal block.
//     Two barriers per 8 rows replace the per-row reduction of v2.
//   - Output intra and Mnew use 2x4 and 4x4 register tiles; Mnew scales U by
//     the beta/gate coefficient during the LDS fill and loads/stores State as
//     float4 through byte addresses.
//
// GDN_SPLIT_J=1 splits the value columns j into two workgroups per head
// (gid.x = head*2 + half), duplicating the token-only Gram phases and halving
// B/MQ, solve, answer and Mnew work per workgroup. The host dispatches
// Dispatch(Hv * (GDN_SPLIT_J ? 2 : 1), B, 1).
//
// Root constants b0 (same as v2):
//   c[0]=S c[1]=Hv c[2]=Hk c[3]=T c[4]=B c[5]=state seq stride
//   c[6]=phase mask (bit1 skips the solve for timing only)
//   c[7..9]=q nb1/nb2/nb3 c[10..12]=k strides c[13..15]=v strides.
// Bindings: Q/K/V ByteAddressBuffer t0/t1/t2, G/Beta StructuredBuffer<float>
// t3/t4, Dst u0, State u1, U scratch u2 (all byte addressed except G/Beta).
// Host admission: S == 128, q/k/v strides in 16-byte multiples, Dst rows
// aligned so every 4-float store below starts on a 16-byte boundary.

#ifndef GDN_SPLIT_J
#define GDN_SPLIT_J 0
#endif

#define GDN_THREADS 256u
#define GDN_TILE_STRIDE 36u
#define GDN_UTILE_STRIDE 68u

// Groupshared pool layout (floats, 4224 total):
//   B+MQ:   K [32][33] at 0, Q [32][33] at 1056, M0 transposed [32 a][65 j]
//           at 2112 (ends 4192).
//   Gram A: APACK [2016] at 0, T1 [32][33] at 2080, T2 [32][33] at 3136.
//   Solve:  APACK [2016] at 0, UT [64][32] at 2080 (ends 4128),
//           C block [8][32] at 4128 (ends 4384).
//   Gram KQ: KQ packed lower [2080] at 0, T1 at 2080, T2 at 3136.
//   Output: KQ packed lower at 0, U tile [32][65] at 2080 (ends 4160).
//   Mnew:   U tile [32][65] at 0, K tile [32][65] at 2080 (ends 4160).
#define OFF_K 0u
#define OFF_Q 1152u
#define OFF_M0 2304u
#define OFF_APACK 0u
#define OFF_T1 2080u
#define OFF_T2 3232u
#define OFF_UT 2080u
#define OFF_C 4128u
#define OFF_B 4384u
#define GDN_UT_STRIDE 32u
#define OFF_KQ 0u
#define OFF_UTILE 2080u
#define OFF_MNEW_U 0u
#define OFF_MNEW_K 2176u

cbuffer Params : register(b0) {
    uint S;
    uint Hv;
    uint Hk;
    uint T;
    uint B;
    uint stateSeq;
    uint ksnap;
    uint qNb1;
    uint qNb2;
    uint qNb3;
    uint kNb1;
    uint kNb2;
    uint kNb3;
    uint vNb1;
    uint vNb2;
    uint vNb3;
};

ByteAddressBuffer Q : register(t0);
ByteAddressBuffer K : register(t1);
ByteAddressBuffer V : register(t2);
StructuredBuffer<float> G : register(t3);
StructuredBuffer<float> Beta : register(t4);
RWByteAddressBuffer Dst : register(u0);
RWByteAddressBuffer State : register(u1);
RWByteAddressBuffer U : register(u2);

groupshared float smem[4640];
groupshared float gcs[64];

float4 lds4(uint off) {
    return float4(smem[off], smem[off + 1u], smem[off + 2u], smem[off + 3u]);
}
groupshared float gexp[64];
groupshared float betaL[64];

void loadKTile(uint t, uint tok0, uint row0, uint col0, uint validRows, uint dstOff, uint kh,
               uint seq) {
    const uint row = t >> 3;
    const uint col4 = (t & 7u) * 4u;
    const uint o = dstOff + row * GDN_TILE_STRIDE + col4;
    if (row < validRows) {
        const uint tok = tok0 + row0 + row;
        const uint4 kv = K.Load4((kh * kNb1 + tok * kNb2 + seq * kNb3 + col0 + col4) * 4u);
        smem[o + 0u] = asfloat(kv.x);
        smem[o + 1u] = asfloat(kv.y);
        smem[o + 2u] = asfloat(kv.z);
        smem[o + 3u] = asfloat(kv.w);
    } else {
        smem[o + 0u] = 0.0f;
        smem[o + 1u] = 0.0f;
        smem[o + 2u] = 0.0f;
        smem[o + 3u] = 0.0f;
    }
}

void loadQTile(uint t, uint tok0, uint row0, uint col0, uint validRows, uint dstOff, uint kh,
               uint seq) {
    const uint row = t >> 3;
    const uint col4 = (t & 7u) * 4u;
    const uint o = dstOff + row * GDN_TILE_STRIDE + col4;
    if (row < validRows) {
        const uint tok = tok0 + row0 + row;
        const uint4 qv = Q.Load4((kh * qNb1 + tok * qNb2 + seq * qNb3 + col0 + col4) * 4u);
        smem[o + 0u] = asfloat(qv.x);
        smem[o + 1u] = asfloat(qv.y);
        smem[o + 2u] = asfloat(qv.z);
        smem[o + 3u] = asfloat(qv.w);
    } else {
        smem[o + 0u] = 0.0f;
        smem[o + 1u] = 0.0f;
        smem[o + 2u] = 0.0f;
        smem[o + 3u] = 0.0f;
    }
}

[numthreads(256, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
#if GDN_SPLIT_J
    const uint head = gid.x >> 1;
    const uint jhalf = gid.x & 1u;
    const uint jB = jhalf * (S >> 1);
    const uint jE = jB + (S >> 1);
#else
    const uint head = gid.x;
    const uint jB = 0u;
    const uint jE = S;
#endif
    const uint seq = gid.y;
    const uint kh = head % Hk;
    const uint wg = seq * Hv + head;
    const uint stateBase = seq * stateSeq + head * (S * S);
    const uint ubase = wg * (64u * S);
    const uint gateSeq = Hv * T; // g/beta contiguous [1, Hv, T, B]
    const float scale = 1.0f / sqrt((float)S);

    const uint tr = tid >> 4; // 0..15
    const uint tc = tid & 15u; // 0..15
    const uint iloc0 = tr * 2u;
    const uint jloc = tc * 4u;

    for (uint tok0 = 0; tok0 < T; tok0 += 64u) {
        const uint clen = min(64u, T - tok0);

        // Cumulative gate, its exp, and beta for this chunk (thread 0, same
        // order as v2).
        if (tid < 64u) {
            if (tid < clen) {
                const uint goff = head + (tok0 + tid) * Hv + seq * gateSeq;
                gcs[tid] = G[goff];
                betaL[tid] = Beta[goff];
            } else {
                gcs[tid] = 0.0f;
                betaL[tid] = 0.0f;
            }
            gexp[tid] = 0.0f;
        }
        GroupMemoryBarrierWithGroupSync();
        if (tid == 0) {
            float acc = 0.0f;
            for (uint i = 0; i < 64u; ++i) {
                acc += gcs[i];
                gcs[i] = acc;
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if (tid < 64u)
            gexp[tid] = (tid < clen) ? exp(gcs[tid]) : 0.0f;
        GroupMemoryBarrierWithGroupSync();

        // ---- B = M0 k^T and inter = M0 q^T fused (APACK not live yet). ----
        if (!(ksnap & 4u))
        for (uint i0 = 0; i0 < clen; i0 += 32u) {
            const uint validRows = min(32u, clen - i0);
            for (uint j0 = jB; j0 < jE; j0 += 64u) {
                float b00 = 0.0f, b01 = 0.0f, b02 = 0.0f, b03 = 0.0f;
                float b10 = 0.0f, b11 = 0.0f, b12 = 0.0f, b13 = 0.0f;
                float q00 = 0.0f, q01 = 0.0f, q02 = 0.0f, q03 = 0.0f;
                float q10 = 0.0f, q11 = 0.0f, q12 = 0.0f, q13 = 0.0f;
                for (uint a0 = 0; a0 < S; a0 += 32u) {
                    loadKTile(tid, tok0, i0, a0, validRows, OFF_K, kh, seq);
                    loadQTile(tid, tok0, i0, a0, validRows, OFF_Q, kh, seq);
                    // M0 tile transposed [a][j]; 32 a x 64 j = 512 float4.
                    for (uint it = 0; it < 2u; ++it) {
                        const uint idx = tid + it * GDN_THREADS;
                        const uint jrow = idx >> 3;
                        const uint acol4 = (idx & 7u) * 4u;
                        const uint j = j0 + jrow;
                        const float4 mv = asfloat(State.Load4(
                            (stateBase + j * S + a0 + acol4) * 4u));
                        smem[OFF_M0 + (acol4 + 0u) * GDN_UTILE_STRIDE + jrow] = mv.x;
                        smem[OFF_M0 + (acol4 + 1u) * GDN_UTILE_STRIDE + jrow] = mv.y;
                        smem[OFF_M0 + (acol4 + 2u) * GDN_UTILE_STRIDE + jrow] = mv.z;
                        smem[OFF_M0 + (acol4 + 3u) * GDN_UTILE_STRIDE + jrow] = mv.w;
                    }
                    GroupMemoryBarrierWithGroupSync();
                    const uint row0 = OFF_K + iloc0 * GDN_TILE_STRIDE;
                    const uint row1 = OFF_K + (iloc0 + 1u) * GDN_TILE_STRIDE;
                    const uint qrow0 = OFF_Q + iloc0 * GDN_TILE_STRIDE;
                    const uint qrow1 = OFF_Q + (iloc0 + 1u) * GDN_TILE_STRIDE;
                    const uint mbase = OFF_M0 + jloc;
                    [unroll]
                    for (uint a4 = 0; a4 < 32u; a4 += 4u) {
                        const float4 k0v = lds4(row0 + a4);
                        const float4 k1v = lds4(row1 + a4);
                        const float4 q0v = lds4(qrow0 + a4);
                        const float4 q1v = lds4(qrow1 + a4);
                        const float4 m0 = lds4(mbase + (a4 + 0u) * GDN_UTILE_STRIDE);
                        const float4 m1 = lds4(mbase + (a4 + 1u) * GDN_UTILE_STRIDE);
                        const float4 m2 = lds4(mbase + (a4 + 2u) * GDN_UTILE_STRIDE);
                        const float4 m3 = lds4(mbase + (a4 + 3u) * GDN_UTILE_STRIDE);
                        b00 += k0v.x * m0.x; b01 += k0v.x * m0.y; b02 += k0v.x * m0.z; b03 += k0v.x * m0.w;
                        b10 += k1v.x * m0.x; b11 += k1v.x * m0.y; b12 += k1v.x * m0.z; b13 += k1v.x * m0.w;
                        q00 += q0v.x * m0.x; q01 += q0v.x * m0.y; q02 += q0v.x * m0.z; q03 += q0v.x * m0.w;
                        q10 += q1v.x * m0.x; q11 += q1v.x * m0.y; q12 += q1v.x * m0.z; q13 += q1v.x * m0.w;
                        b00 += k0v.y * m1.x; b01 += k0v.y * m1.y; b02 += k0v.y * m1.z; b03 += k0v.y * m1.w;
                        b10 += k1v.y * m1.x; b11 += k1v.y * m1.y; b12 += k1v.y * m1.z; b13 += k1v.y * m1.w;
                        q00 += q0v.y * m1.x; q01 += q0v.y * m1.y; q02 += q0v.y * m1.z; q03 += q0v.y * m1.w;
                        q10 += q1v.y * m1.x; q11 += q1v.y * m1.y; q12 += q1v.y * m1.z; q13 += q1v.y * m1.w;
                        b00 += k0v.z * m2.x; b01 += k0v.z * m2.y; b02 += k0v.z * m2.z; b03 += k0v.z * m2.w;
                        b10 += k1v.z * m2.x; b11 += k1v.z * m2.y; b12 += k1v.z * m2.z; b13 += k1v.z * m2.w;
                        q00 += q0v.z * m2.x; q01 += q0v.z * m2.y; q02 += q0v.z * m2.z; q03 += q0v.z * m2.w;
                        q10 += q1v.z * m2.x; q11 += q1v.z * m2.y; q12 += q1v.z * m2.z; q13 += q1v.z * m2.w;
                        b00 += k0v.w * m3.x; b01 += k0v.w * m3.y; b02 += k0v.w * m3.z; b03 += k0v.w * m3.w;
                        b10 += k1v.w * m3.x; b11 += k1v.w * m3.y; b12 += k1v.w * m3.z; b13 += k1v.w * m3.w;
                        q00 += q0v.w * m3.x; q01 += q0v.w * m3.y; q02 += q0v.w * m3.z; q03 += q0v.w * m3.w;
                        q10 += q1v.w * m3.x; q11 += q1v.w * m3.y; q12 += q1v.w * m3.z; q13 += q1v.w * m3.w;
                    }
                    GroupMemoryBarrierWithGroupSync();
                }
                const uint ii0 = i0 + iloc0;
                const uint ii1 = ii0 + 1u;
                if (ii0 < clen) {
                    const float gam = gexp[ii0];
                    const float bet = betaL[ii0];
                    const float4 vv = asfloat(V.Load4(
                        (head * vNb1 + (tok0 + ii0) * vNb2 + seq * vNb3 + j0 + jloc) * 4u));
                    const float4 bv = float4(bet * (vv.x - gam * b00), bet * (vv.y - gam * b01),
                                             bet * (vv.z - gam * b02), bet * (vv.w - gam * b03));
                    U.Store4((ubase + ii0 * S + j0 + jloc) * 4u, asuint(bv));
                    const uint e = (seq * T + tok0 + ii0) * (Hv * S) + head * S + j0 + jloc;
                    const float4 mq = float4(gam * q00, gam * q01, gam * q02, gam * q03);
                    Dst.Store4(e * 4u, asuint(mq));
                }
                if (ii1 < clen) {
                    const float gam = gexp[ii1];
                    const float bet = betaL[ii1];
                    const float4 vv = asfloat(V.Load4(
                        (head * vNb1 + (tok0 + ii1) * vNb2 + seq * vNb3 + j0 + jloc) * 4u));
                    const float4 bv = float4(bet * (vv.x - gam * b10), bet * (vv.y - gam * b11),
                                             bet * (vv.z - gam * b12), bet * (vv.w - gam * b13));
                    U.Store4((ubase + ii1 * S + j0 + jloc) * 4u, asuint(bv));
                    const uint e = (seq * T + tok0 + ii1) * (Hv * S) + head * S + j0 + jloc;
                    const float4 mq = float4(gam * q10, gam * q11, gam * q12, gam * q13);
                    Dst.Store4(e * 4u, asuint(mq));
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // ---- Gram A (K K^T, strict lower) into packed APACK. ----
        if (!(ksnap & 8u))
        for (uint i0 = 0; i0 < clen; i0 += 32u) {
            for (uint r0 = 0; r0 <= i0 && r0 < clen; r0 += 32u) {
                float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
                for (uint s0 = 0; s0 < S; s0 += 32u) {
                    loadKTile(tid, tok0, i0, s0, min(32u, clen - i0), OFF_T1, kh, seq);
                    loadKTile(tid, tok0, r0, s0, min(32u, clen - r0), OFF_T2, kh, seq);
                    GroupMemoryBarrierWithGroupSync();
                    const uint locA = (tid >> 4) * 2u;
                    const uint locB = (tid & 15u) * 2u;
                    const uint t1a = OFF_T1 + locA * GDN_TILE_STRIDE;
                    const uint t1b = OFF_T1 + (locA + 1u) * GDN_TILE_STRIDE;
                    const uint t2a = OFF_T2 + locB * GDN_TILE_STRIDE;
                    const uint t2b = OFF_T2 + (locB + 1u) * GDN_TILE_STRIDE;
                    [unroll]
                    for (uint s4 = 0; s4 < 32u; s4 += 4u) {
                        const float4 x0 = lds4(t1a + s4);
                        const float4 x1 = lds4(t1b + s4);
                        const float4 y0 = lds4(t2a + s4);
                        const float4 y1 = lds4(t2b + s4);
                        a00 += x0.x * y0.x + x0.y * y0.y + x0.z * y0.z + x0.w * y0.w;
                        a01 += x0.x * y1.x + x0.y * y1.y + x0.z * y1.z + x0.w * y1.w;
                        a10 += x1.x * y0.x + x1.y * y0.y + x1.z * y0.z + x1.w * y0.w;
                        a11 += x1.x * y1.x + x1.y * y1.y + x1.z * y1.z + x1.w * y1.w;
                    }
                    GroupMemoryBarrierWithGroupSync();
                }
                const uint locA = (tid >> 4) * 2u;
                const uint locB = (tid & 15u) * 2u;
                const uint i0v = i0 + locA;
                const uint i1v = i0v + 1u;
                const uint r0v = r0 + locB;
                const uint r1v = r0v + 1u;
                if (i0v < clen && r0v < i0v)
                    smem[OFF_APACK + i0v * (i0v - 1u) / 2u + r0v] =
                        betaL[i0v] * exp(gcs[i0v] - gcs[r0v]) * a00;
                if (i0v < clen && r1v < i0v)
                    smem[OFF_APACK + i0v * (i0v - 1u) / 2u + r1v] =
                        betaL[i0v] * exp(gcs[i0v] - gcs[r1v]) * a01;
                if (i1v < clen && r0v < i1v)
                    smem[OFF_APACK + i1v * (i1v - 1u) / 2u + r0v] =
                        betaL[i1v] * exp(gcs[i1v] - gcs[r0v]) * a10;
                if (i1v < clen && r1v < i1v)
                    smem[OFF_APACK + i1v * (i1v - 1u) / 2u + r1v] =
                        betaL[i1v] * exp(gcs[i1v] - gcs[r1v]) * a11;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // ---- Solve (I + A) U = B in 8-row blocks over 32-column passes. ----
        if (!(ksnap & 2u)) {
            for (uint j0 = jB; j0 < jE; j0 += 32u) {
                for (uint i0 = 0; i0 < clen; i0 += 8u) {
                    const uint row8 = tid >> 5; // 0..7, one warp per block row
                    const uint col = tid & 31u;
                    const uint ii = i0 + row8;
                    float cval = 0.0f;
                    float bval = 0.0f;
                    if (ii < clen) {
                        const uint aBase = ii * (ii - 1u) / 2u;
                        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                        uint r = 0u;
                        for (; r + 4u <= i0; r += 4u) {
                            c0 += smem[OFF_APACK + aBase + r] *
                                  smem[OFF_UT + r * GDN_UT_STRIDE + col];
                            c1 += smem[OFF_APACK + aBase + r + 1u] *
                                  smem[OFF_UT + (r + 1u) * GDN_UT_STRIDE + col];
                            c2 += smem[OFF_APACK + aBase + r + 2u] *
                                  smem[OFF_UT + (r + 2u) * GDN_UT_STRIDE + col];
                            c3 += smem[OFF_APACK + aBase + r + 3u] *
                                  smem[OFF_UT + (r + 3u) * GDN_UT_STRIDE + col];
                        }
                        for (; r < i0; ++r)
                            c0 += smem[OFF_APACK + aBase + r] *
                                  smem[OFF_UT + r * GDN_UT_STRIDE + col];
                        cval = (c0 + c1) + (c2 + c3);
                        bval = asfloat(U.Load((ubase + ii * S + j0 + col) * 4u));
                    }
                    smem[OFF_C + row8 * GDN_UT_STRIDE + col] = cval;
                    smem[OFF_B + row8 * GDN_UT_STRIDE + col] = bval;
                    GroupMemoryBarrierWithGroupSync();
                    if (tid < 32u) {
                        for (uint rr = 0; rr < 8u; ++rr) {
                            const uint i = i0 + rr;
                            if (i < clen) {
                                float u = smem[OFF_B + rr * GDN_UT_STRIDE + col] -
                                          smem[OFF_C + rr * GDN_UT_STRIDE + col];
                                const uint aBase = i * (i - 1u) / 2u;
                                for (uint r = i0; r < i; ++r)
                                    u -= smem[OFF_APACK + aBase + r] *
                                         smem[OFF_UT + r * GDN_UT_STRIDE + col];
                                smem[OFF_UT + i * GDN_UT_STRIDE + col] = u;
                            }
                        }
                    }
                    GroupMemoryBarrierWithGroupSync();
                    if (ii < clen)
                        U.Store((ubase + ii * S + j0 + col) * 4u,
                                asuint(smem[OFF_UT + ii * GDN_UT_STRIDE + col]));
                    GroupMemoryBarrierWithGroupSync();
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }

        // ---- Gram KQ (Q K^T, lower incl. diagonal) into packed KQ. ----
        if (!(ksnap & 16u))
        for (uint i0 = 0; i0 < clen; i0 += 32u) {
            for (uint r0 = 0; r0 <= i0 && r0 < clen; r0 += 32u) {
                float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
                for (uint s0 = 0; s0 < S; s0 += 32u) {
                    loadQTile(tid, tok0, i0, s0, min(32u, clen - i0), OFF_T1, kh, seq);
                    loadKTile(tid, tok0, r0, s0, min(32u, clen - r0), OFF_T2, kh, seq);
                    GroupMemoryBarrierWithGroupSync();
                    const uint locA = (tid >> 4) * 2u;
                    const uint locB = (tid & 15u) * 2u;
                    const uint t1a = OFF_T1 + locA * GDN_TILE_STRIDE;
                    const uint t1b = OFF_T1 + (locA + 1u) * GDN_TILE_STRIDE;
                    const uint t2a = OFF_T2 + locB * GDN_TILE_STRIDE;
                    const uint t2b = OFF_T2 + (locB + 1u) * GDN_TILE_STRIDE;
                    [unroll]
                    for (uint s4 = 0; s4 < 32u; s4 += 4u) {
                        const float4 x0 = lds4(t1a + s4);
                        const float4 x1 = lds4(t1b + s4);
                        const float4 y0 = lds4(t2a + s4);
                        const float4 y1 = lds4(t2b + s4);
                        a00 += x0.x * y0.x + x0.y * y0.y + x0.z * y0.z + x0.w * y0.w;
                        a01 += x0.x * y1.x + x0.y * y1.y + x0.z * y1.z + x0.w * y1.w;
                        a10 += x1.x * y0.x + x1.y * y0.y + x1.z * y0.z + x1.w * y0.w;
                        a11 += x1.x * y1.x + x1.y * y1.y + x1.z * y1.z + x1.w * y1.w;
                    }
                    GroupMemoryBarrierWithGroupSync();
                }
                const uint locA = (tid >> 4) * 2u;
                const uint locB = (tid & 15u) * 2u;
                const uint i0v = i0 + locA;
                const uint i1v = i0v + 1u;
                const uint r0v = r0 + locB;
                const uint r1v = r0v + 1u;
                if (i0v < clen && r0v <= i0v)
                    smem[OFF_KQ + i0v * (i0v + 1u) / 2u + r0v] =
                        exp(gcs[i0v] - gcs[r0v]) * a00;
                if (i0v < clen && r1v <= i0v)
                    smem[OFF_KQ + i0v * (i0v + 1u) / 2u + r1v] =
                        exp(gcs[i0v] - gcs[r1v]) * a01;
                if (i1v < clen && r0v <= i1v)
                    smem[OFF_KQ + i1v * (i1v + 1u) / 2u + r0v] =
                        exp(gcs[i1v] - gcs[r0v]) * a10;
                if (i1v < clen && r1v <= i1v)
                    smem[OFF_KQ + i1v * (i1v + 1u) / 2u + r1v] =
                        exp(gcs[i1v] - gcs[r1v]) * a11;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // ---- Output intra: add sum_{r<=i} KQ[i][r] U[r][j] to the stored
        // inter term, then scale by 1/sqrt(S). ----
        if (!(ksnap & 32u))
        for (uint i0 = 0; i0 < clen; i0 += 32u) {
            const uint ii0 = i0 + iloc0;
            const uint ii1 = ii0 + 1u;
            const bool valid0 = ii0 < clen;
            const bool valid1 = ii1 < clen;
            const uint kbase0 = ii0 * (ii0 + 1u) / 2u;
            const uint kbase1 = ii1 * (ii1 + 1u) / 2u;
            for (uint j0 = jB; j0 < jE; j0 += 64u) {
                float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
                float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
                if (valid0) {
                    const uint e = (seq * T + tok0 + ii0) * (Hv * S) + head * S + j0 + jloc;
                    const float4 dv = asfloat(Dst.Load4(e * 4u));
                    a00 = dv.x;
                    a01 = dv.y;
                    a02 = dv.z;
                    a03 = dv.w;
                }
                if (valid1) {
                    const uint e = (seq * T + tok0 + ii1) * (Hv * S) + head * S + j0 + jloc;
                    const float4 dv = asfloat(Dst.Load4(e * 4u));
                    a10 = dv.x;
                    a11 = dv.y;
                    a12 = dv.z;
                    a13 = dv.w;
                }
                for (uint r0 = 0; r0 <= i0 && r0 < clen; r0 += 32u) {
                    const uint validRows = min(32u, clen - r0);
                    for (uint it = 0; it < 2u; ++it) {
                        const uint idx = tid + it * GDN_THREADS;
                        const uint row = idx >> 4;
                        const uint col4 = (idx & 15u) * 4u;
                        const uint o = OFF_UTILE + row * GDN_UTILE_STRIDE + col4;
                        if (row < validRows) {
                            const float4 uv = asfloat(
                                U.Load4((ubase + (r0 + row) * S + j0 + col4) * 4u));
                            smem[o + 0u] = uv.x;
                            smem[o + 1u] = uv.y;
                            smem[o + 2u] = uv.z;
                            smem[o + 3u] = uv.w;
                        } else {
                            smem[o + 0u] = 0.0f;
                            smem[o + 1u] = 0.0f;
                            smem[o + 2u] = 0.0f;
                            smem[o + 3u] = 0.0f;
                        }
                    }
                    GroupMemoryBarrierWithGroupSync();
                    [unroll]
                    for (uint s = 0; s < 32u; ++s) {
                        const uint r = r0 + s;
                        const float k0 =
                            (valid0 && r <= ii0) ? smem[OFF_KQ + kbase0 + r] : 0.0f;
                        const float k1 =
                            (valid1 && r <= ii1) ? smem[OFF_KQ + kbase1 + r] : 0.0f;
                        const uint uo = OFF_UTILE + s * GDN_UTILE_STRIDE + jloc;
                        const float4 uv = lds4(uo);
                        const float u0 = uv.x;
                        const float u1 = uv.y;
                        const float u2 = uv.z;
                        const float u3 = uv.w;
                        a00 += k0 * u0;
                        a01 += k0 * u1;
                        a02 += k0 * u2;
                        a03 += k0 * u3;
                        a10 += k1 * u0;
                        a11 += k1 * u1;
                        a12 += k1 * u2;
                        a13 += k1 * u3;
                    }
                    GroupMemoryBarrierWithGroupSync();
                }
                if (valid0) {
                    const uint e = (seq * T + tok0 + ii0) * (Hv * S) + head * S + j0 + jloc;
                    Dst.Store4(e * 4u,
                               asuint(float4(a00 * scale, a01 * scale, a02 * scale,
                                             a03 * scale)));
                }
                if (valid1) {
                    const uint e = (seq * T + tok0 + ii1) * (Hv * S) + head * S + j0 + jloc;
                    Dst.Store4(e * 4u,
                               asuint(float4(a10 * scale, a11 * scale, a12 * scale,
                                             a13 * scale)));
                }
            }
        }

        // Mnew coefficients (betaL is dead after Gram A; reuse it).
        if (!(ksnap & 64u)) {
        if (tid < clen)
            betaL[tid] = exp(gcs[clen - 1u] - gcs[tid]);
        GroupMemoryBarrierWithGroupSync();

        // ---- Mnew = Gam[last] M0 + sum_r coef_r * delta_r (x) k_r. ----
        {
            const float glast = gexp[clen - 1u];
            const uint jloc4 = tr * 4u;
            const uint aloc4 = tc * 4u;
            for (uint j0 = jB; j0 < jE; j0 += 64u) {
                for (uint a0 = 0; a0 < S; a0 += 64u) {
                    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
                    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
                    float c20 = 0.0f, c21 = 0.0f, c22 = 0.0f, c23 = 0.0f;
                    float c30 = 0.0f, c31 = 0.0f, c32 = 0.0f, c33 = 0.0f;
                    for (uint r0 = 0; r0 < clen; r0 += 32u) {
                        const uint validRows = min(32u, clen - r0);
                        for (uint it = 0; it < 2u; ++it) {
                            const uint idx = tid + it * GDN_THREADS;
                            const uint row = idx >> 4;
                            const uint col4 = (idx & 15u) * 4u;
                            const uint ou = OFF_MNEW_U + row * GDN_UTILE_STRIDE + col4;
                            const uint ok = OFF_MNEW_K + row * GDN_UTILE_STRIDE + col4;
                            if (row < validRows) {
                                const float coef = betaL[r0 + row];
                                const float4 uv = asfloat(
                                    U.Load4((ubase + (r0 + row) * S + j0 + col4) * 4u));
                                const float4 kv = asfloat(K.Load4(
                                    (kh * kNb1 + (tok0 + r0 + row) * kNb2 + seq * kNb3 +
                                     a0 + col4) * 4u));
                                smem[ou + 0u] = coef * uv.x;
                                smem[ou + 1u] = coef * uv.y;
                                smem[ou + 2u] = coef * uv.z;
                                smem[ou + 3u] = coef * uv.w;
                                smem[ok + 0u] = kv.x;
                                smem[ok + 1u] = kv.y;
                                smem[ok + 2u] = kv.z;
                                smem[ok + 3u] = kv.w;
                            } else {
                                smem[ou + 0u] = 0.0f;
                                smem[ou + 1u] = 0.0f;
                                smem[ou + 2u] = 0.0f;
                                smem[ou + 3u] = 0.0f;
                                smem[ok + 0u] = 0.0f;
                                smem[ok + 1u] = 0.0f;
                                smem[ok + 2u] = 0.0f;
                                smem[ok + 3u] = 0.0f;
                            }
                        }
                        GroupMemoryBarrierWithGroupSync();
                        [unroll]
                        for (uint s = 0; s < 32u; ++s) {
                            const uint uo = OFF_MNEW_U + s * GDN_UTILE_STRIDE + jloc4;
                            const uint ko = OFF_MNEW_K + s * GDN_UTILE_STRIDE + aloc4;
                            const float u0 = smem[uo + 0u];
                            const float u1 = smem[uo + 1u];
                            const float u2 = smem[uo + 2u];
                            const float u3 = smem[uo + 3u];
                            const float k0 = smem[ko + 0u];
                            const float k1 = smem[ko + 1u];
                            const float k2 = smem[ko + 2u];
                            const float k3 = smem[ko + 3u];
                            c00 += u0 * k0;
                            c01 += u0 * k1;
                            c02 += u0 * k2;
                            c03 += u0 * k3;
                            c10 += u1 * k0;
                            c11 += u1 * k1;
                            c12 += u1 * k2;
                            c13 += u1 * k3;
                            c20 += u2 * k0;
                            c21 += u2 * k1;
                            c22 += u2 * k2;
                            c23 += u2 * k3;
                            c30 += u3 * k0;
                            c31 += u3 * k1;
                            c32 += u3 * k2;
                            c33 += u3 * k3;
                        }
                        GroupMemoryBarrierWithGroupSync();
                    }
                    const uint jb = j0 + jloc4;
                    const uint ab = a0 + aloc4;
                    // Epilogue: read M0 as float4 per j row and store the sum.
                    {
                        const uint off = (stateBase + (jb + 0u) * S + ab) * 4u;
                        const float4 m = asfloat(State.Load4(off));
                        State.Store4(off, asuint(float4(glast * m.x + c00, glast * m.y + c01,
                                                        glast * m.z + c02, glast * m.w + c03)));
                    }
                    {
                        const uint off = (stateBase + (jb + 1u) * S + ab) * 4u;
                        const float4 m = asfloat(State.Load4(off));
                        State.Store4(off, asuint(float4(glast * m.x + c10, glast * m.y + c11,
                                                        glast * m.z + c12, glast * m.w + c13)));
                    }
                    {
                        const uint off = (stateBase + (jb + 2u) * S + ab) * 4u;
                        const float4 m = asfloat(State.Load4(off));
                        State.Store4(off, asuint(float4(glast * m.x + c20, glast * m.y + c21,
                                                        glast * m.z + c22, glast * m.w + c23)));
                    }
                    {
                        const uint off = (stateBase + (jb + 3u) * S + ab) * 4u;
                        const float4 m = asfloat(State.Load4(off));
                        State.Store4(off, asuint(float4(glast * m.x + c30, glast * m.y + c31,
                                                        glast * m.z + c32, glast * m.w + c33)));
                    }
                }
            }
        }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    // Final state snapshot into the dst slot (rows jB..jE).
    {
        const uint fb = S * Hv * T * B + wg * (S * S);
        const uint nvec = (jE - jB) * 32u; // S == 128 (host admission)
        for (uint v = tid; v < nvec; v += GDN_THREADS) {
            const uint j = jB + (v >> 5);
            const uint a = (v & 31u) * 4u;
            const float4 sv = asfloat(State.Load4((stateBase + j * S + a) * 4u));
            Dst.Store4((fb + j * S + a) * 4u, asuint(sv));
        }
    }
}
