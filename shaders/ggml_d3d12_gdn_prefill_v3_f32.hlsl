// Gated delta net PREFILL v3 = v2 + per-head column split (2 workgroups per
// (value head, seq)). Same math, root signature, constants, scratch layout and
// per-element arithmetic as v2: workgroup gid.x = head*2 + half handles the
// value columns j in [half*S/2, half*S/2 + S/2), so B, the solve, the output
// (inter + intra), Mnew and the final snapshot only touch that half while
// Gram A and Gram KQ (token x token, j-free) are recomputed identically in
// both halves. The U scratch stays per (seq, head): the halves own disjoint
// columns. Host dispatch becomes Dispatch(2*Hv, B, 1) (was Dispatch(Hv, B, 1));
// nothing else changes on the host. Why: the v2 dispatch is 16 workgroups for
// 12 CUs, a makespan quantization of 2 WG-times (ideal 1.33); the split gives
// 32 workgroups at +17% duplicated MACs (Gram A + KQ) and ~55% of the v2
// barriers per workgroup. Expected 15-25% on the GDN dispatch, decided by a
// console A/B (see Plano/Agentes/Perf2/20-RELATORIOS/r5-gdn-concat.md G1).
//
// Gated delta net PREFILL v2 (GGML_OP_GATED_DELTA_NET, n_tokens > 1, K == 1,
// scalar per-head gate): chunkwise WY scan, chunk = 64 tokens, cooperative
// LDS-tiled rewrite of ggml_d3d12_gdn_prefill_f32.hlsl (v1). Same root
// signature, root constants and scratch layout as v1, so the host change is
// a PSO swap (see Plano/Agentes/TTFT/heavy/h9-gdn-v2.md).
//
// Reference semantics (llama.cpp ggml-cpu ops.cpp,
// ggml_compute_forward_gated_delta_net_one_chunk, scalar-gate branch).
// The state is stored transposed: flat[j * S + i] is math S[i][j] (row j of
// the stored matrix is column j of the math state). Per token, with
// gamma = exp(g) and beta:
//   M *= gamma;  delta = beta * (v - M k);  M += delta (x) k;  o = (M q) / sqrt(S)
//
// Chunkwise (WY) form over one chunk, M0 = state at the chunk start,
// gcum[i] = sum_{r<=i} g_r, Gam[i] = exp(gcum[i]):
//   (I + A) delta = B,  A[i][r] = beta_i * exp(gcum[i] - gcum[r]) * (k_i . k_r)
//   B[i] = beta_i * (v_i - Gam_i * (M0 k_i))
//   o_i  = (Gam_i * (M0 q_i) + sum_{r<=i} exp(gcum[i] - gcum[r]) (q_i . k_r) delta_r)
//          / sqrt(S)
//   Mnew = Gam[last] * M0 + sum_r exp(gcum[last] - gcum[r]) * delta_r (x) k_r
// exp of a gate difference is <= 1 for r <= i (gates are <= 0), so no
// division by a decayed Gam is ever formed.
//
// Dispatch: one workgroup per (value head, seq) -- Dispatch(Hv, n_seqs, 1) --
// looping over the 64-token chunks in-kernel. Between chunks the state
// round-trips through the state tensor (u1, updated in place); the solved
// delta block U[chunk][S] per workgroup lives in a backend scratch UAV (u2).
//
// v2 vs v1 (256 threads, was 128; thread tid owns no row here):
//   - Gram matrices A and KQ: 32x32 output tiles, thread owns a 2x2 microtile,
//     dot length tiled by s in steps of 32 over K/Q tiles in LDS (stride 33).
//   - B = M0 k^T: 32(i) x 32(j) tiles, thread owns 1 token x 4 consecutive j
//     (float4 accumulators, float4 U store, float4 V load in the epilogue).
//   - Solve (I+A) U = B: two 32-column sub-tiles per pass are LDS-resident
//     (UT0/UT1 [64][33]) and share one packed-triangular A read per r; the
//     r-sum of row i is split over 8 segments x 32 columns (all 256 threads),
//     partials reduced through LDS by segment 0, in the same per-sub-tile
//     subtraction order as the unpaired solve. 2 barriers per row i per pair
//     of sub-tiles (260/chunk at clen=64, was 520), no v1 stride-512B sweep.
//   - Output: M0 q^T inter part as a Gram-style GEMM into the same 2x2
//     register accumulators the intra part (KQ x U, U re-tiled into LDS per
//     32-token r-tile) accumulates into; float2 Dst stores.
//   - Mnew: 32(j) x 32(a) tiles, thread owns 1 j x 4 consecutive a, UT and K
//     re-tiled per 32-token r-tile; products summed first, Gam[last]*M0
//     added in the float4 epilogue (the one association change vs v1).
// Every dot is still a single scalar accumulator chain in ascending index
// order per output, exactly as in v1; only the solve reduction and the Mnew
// epilogue reassociate (measured in the report against the double ref).
//
// LDS account (one declared pool, phases alias disjoint slices):
//   smem[6816] floats = 27264 B, offsets in floats:
//     APACK packed strict-lower A  off    0..2079  (2016 used: idx i(i-1)/2+r,
//                                     solve only; written by the Gram A epilogue)
//     UT0   [64][33]               off 2080..4191  (solve only)
//     UT1   [64][33]               off 4192..6303  (solve only)
//     PART0 [8][32]  stride 32     off 6304..6559  (solve partials, subtile 0)
//     PART1 [8][32]  stride 32     off 6560..6815  (solve partials, subtile 1)
//     AMAT  [64][64] stride 64     off    0..4095  (non-solve phases: KQ)
//     T1    [32][33]               off 4096..5151  (left GEMM tile)
//     T2    [32][33]               off 5152..6207  (right GEMM tile)
//   gcs[64] + gexp[64] + betaL[64] = 768 B (betaL reused for Mnew coeffs)
//   total 28032 B <= 32768 B. Stride 33 keeps the column accesses used below
//   bank-conflict-free (address (33r + c) mod 32 = (r + c) mod 32).
//
// Root constants b0 (floats are byte strides / 4, from the ggml nb), IDENTICAL
// to v1: c[0]=S c[1]=Hv c[2]=Hk c[3]=T c[4]=B c[5]=state seq stride
//   c[6]=phase mask (ksnap; 1 = normal, bit1 = skip the solve, a timing-only
//   measurement channel set by the host knob, see the solve below)
//   c[7..9]=q nb1/nb2/nb3 c[10..12]=k strides
//   c[13..15]=v strides. g/beta are contiguous [1, Hv, T, B] by admission.
//
// Registers: t0=q t1=k t2=v (ByteAddressBuffer: the same root SRV slots the
// flash-attn kernels bind as byte buffers; float4 loads want byte offsets,
// computed here as floatOffset * 4 from the unchanged constants),
// t3=g t4=beta (StructuredBuffer<float>, as v1), u0=dst
// (RWStructuredBuffer<float2>: output pairs and the state snapshot),
// u1=state in place (RWStructuredBuffer<float4>: its rows are 128 floats by
// admission, so every M0/Mnew access is 16B aligned), u2=U scratch
// (RWStructuredBuffer<float4>, same wg * 64 * S float layout as v1).
// v2 admission additionally requires q/k/v nb[1..3] to be multiples of
// 16 bytes (float4 tile loads) and the tensors to fit in 4 GiB of byte
// offsets; the host refuses the op (CPU fallback) otherwise. See the patch.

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
RWStructuredBuffer<float2> Dst : register(u0);
RWStructuredBuffer<float4> State : register(u1);
RWStructuredBuffer<float4> U : register(u2);

groupshared float smem[6816];
groupshared float gcs[64];
groupshared float gexp[64];
groupshared float betaL[64];

#define AMAT_OFF 0u
#define T1_OFF 4096u
#define T2_OFF 5152u
#define APACK_OFF 0u
#define UT0_OFF 2080u
#define UT1_OFF 4192u
#define PART0_OFF 6304u
#define PART1_OFF 6560u
#define TILE_STRIDE 33u

// Cooperative 32x32 tile loads: 256 threads x one float4 each cover the tile
// exactly once (row = tid>>3, col4 = (tid&7)*4). Scalar LDS stores from the
// float4 register are bank-conflict-free at stride 33 (see header). Rows at
// or past validRows are zero-filled (tail chunk / Gram masks read them).
void loadKT(uint t, uint tok0, uint row0, uint col0, uint validRows, uint dstOff,
            uint kh, uint seq) {
    const uint row = t >> 3;
    const uint col4 = (t & 7u) * 4u;
    const uint o = dstOff + row * TILE_STRIDE + col4;
    if (row < validRows) {
        const uint tok = tok0 + row0 + row;
        const uint4 kv = K.Load4(((kh * kNb1 + tok * kNb2 + seq * kNb3 + col0 + col4) << 2));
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

void loadQT(uint t, uint tok0, uint row0, uint col0, uint validRows, uint dstOff,
            uint kh, uint seq) {
    const uint row = t >> 3;
    const uint col4 = (t & 7u) * 4u;
    const uint o = dstOff + row * TILE_STRIDE + col4;
    if (row < validRows) {
        const uint tok = tok0 + row0 + row;
        const uint4 qv = Q.Load4(((kh * qNb1 + tok * qNb2 + seq * qNb3 + col0 + col4) << 2));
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

// M0 tile [j0..j0+32) x [a0..a0+32) from the stored-transposed state.
void loadStateTile(uint t, uint j0, uint a0, uint dstOff, uint stateBase) {
    const uint row = t >> 3;
    const uint col4 = (t & 7u) * 4u;
    const uint o = dstOff + row * TILE_STRIDE + col4;
    const float4 mv = State[(stateBase + (j0 + row) * S + a0 + col4) >> 2];
    smem[o + 0u] = mv.x;
    smem[o + 1u] = mv.y;
    smem[o + 2u] = mv.z;
    smem[o + 3u] = mv.w;
}

// U tile [r0..r0+32) x [j0..j0+32) from the scratch (zero past validRows).
void loadUTile(uint t, uint r0, uint j0, uint validRows, uint dstOff, uint ubase) {
    const uint row = t >> 3;
    const uint col4 = (t & 7u) * 4u;
    const uint o = dstOff + row * TILE_STRIDE + col4;
    if (row < validRows) {
        const float4 uv = U[(ubase + (r0 + row) * S + j0 + col4) >> 2];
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

[numthreads(256, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    // v3: gid.x = head*2 + half. jB..jE is the value-column half this
    // workgroup owns; wg stays per (seq, head) so the U scratch layout is the
    // v2 one (the halves write disjoint columns of the same region).
    const uint head = gid.x >> 1;
    const uint jhalf = gid.x & 1u;
    const uint jB = jhalf * (S >> 1);
    const uint jE = jB + (S >> 1);
    const uint seq = gid.y;
    const uint kh = head % Hk;
    const uint wg = seq * Hv + head;
    const uint stateBase = seq * stateSeq + head * (S * S);
    const uint ubase = wg * (64u * S);
    const uint gateSeq = Hv * T; // g/beta contiguous [1, Hv, T, B]
    const float scale = 1.0f / sqrt((float)S);

    // Microtile maps (256 threads over one 32x32 output tile):
    //   MapA: 2x2, row = (tid>>4)*2 + di, col = (tid&15)*2 + dj  (Gram, output)
    //   MapB: 1x4, row = tid>>3,           col = (tid&7)*4 + dj  (B, Mnew by j)
    const uint locA = (tid >> 4) * 2u;
    const uint locB = (tid & 15u) * 2u;

    for (uint tok0 = 0; tok0 < T; tok0 += 64u) {
        const uint clen = min(64u, T - tok0);

        // Cumulative gate, its exp, and beta for this chunk (64 sequential
        // adds on thread 0, as v1; the scan is over tokens, not the work).
        if (tid == 0) {
            float acc = 0.0f;
            for (uint i = 0; i < clen; ++i) {
                const uint goff = head + (tok0 + i) * Hv + seq * gateSeq;
                acc += G[goff];
                gcs[i] = acc;
                gexp[i] = exp(acc);
                betaL[i] = Beta[goff];
            }
            // Tail rows must read as zero, not stale LDS: the Mnew epilogue
            // indexes betaL[r0 + s] up to 63 even when clen < 64.
            for (uint i = clen; i < 64u; ++i) {
                gcs[i]   = 0.0f;
                gexp[i]  = 0.0f;
                betaL[i] = 0.0f;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // ---- Gram A (K K^T, strict lower) into AMAT. ----
        for (uint i0 = 0; i0 < clen; i0 += 32u) {
            for (uint r0 = 0; r0 <= i0 && r0 < clen; r0 += 32u) {
                float acc[2][2];
                [unroll]
                for (uint di = 0; di < 2u; ++di)
                    [unroll]
                    for (uint dj = 0; dj < 2u; ++dj)
                        acc[di][dj] = 0.0f;
                for (uint s0 = 0; s0 < S; s0 += 32u) {
                    loadKT(tid, tok0, i0, s0, min(32u, clen - i0), T1_OFF, kh, seq);
                    loadKT(tid, tok0, r0, s0, min(32u, clen - r0), T2_OFF, kh, seq);
                    GroupMemoryBarrierWithGroupSync();
                    [unroll]
                    for (uint s = 0; s < 32u; ++s) {
                        const float a0 = smem[T1_OFF + locA * TILE_STRIDE + s];
                        const float a1 = smem[T1_OFF + (locA + 1u) * TILE_STRIDE + s];
                        const float b0 = smem[T2_OFF + locB * TILE_STRIDE + s];
                        const float b1 = smem[T2_OFF + (locB + 1u) * TILE_STRIDE + s];
                        acc[0][0] += a0 * b0;
                        acc[0][1] += a0 * b1;
                        acc[1][0] += a1 * b0;
                        acc[1][1] += a1 * b1;
                    }
                    GroupMemoryBarrierWithGroupSync();
                }
                [unroll]
                for (uint di = 0; di < 2u; ++di) {
                    [unroll]
                    for (uint dj = 0; dj < 2u; ++dj) {
                        const uint i = i0 + locA + di;
                        const uint r = r0 + locB + dj;
                        // Packed strict-lower A for the paired solve: only
                        // r < i entries exist, and every such (i, r) with
                        // i < clen is written exactly once here (its Gram
                        // tile has r0 <= i0). The dense AMAT cell is never
                        // built; KQ later reuses the same pool densely.
                        if (i < clen && r < i)
                            smem[APACK_OFF + i * (i - 1u) / 2u + r] =
                                betaL[i] * exp(gcs[i] - gcs[r]) * acc[di][dj];
                    }
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // ---- B into the U scratch: U[i][j] = beta_i (v_i[j] - Gam_i (M0 k_i)[j]). ----
        {
            const uint iloc = tid >> 3;
            const uint jloc = (tid & 7u) * 4u;
            for (uint i0 = 0; i0 < clen; i0 += 32u) {
                for (uint j0 = jB; j0 < jE; j0 += 32u) {
                    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                    for (uint a0 = 0; a0 < S; a0 += 32u) {
                        loadKT(tid, tok0, i0, a0, min(32u, clen - i0), T1_OFF, kh, seq);
                        loadStateTile(tid, j0, a0, T2_OFF, stateBase);
                        GroupMemoryBarrierWithGroupSync();
                        [unroll]
                        for (uint a = 0; a < 32u; ++a) {
                            const float kv = smem[T1_OFF + iloc * TILE_STRIDE + a];
                            acc0 += kv * smem[T2_OFF + jloc * TILE_STRIDE + a];
                            acc1 += kv * smem[T2_OFF + (jloc + 1u) * TILE_STRIDE + a];
                            acc2 += kv * smem[T2_OFF + (jloc + 2u) * TILE_STRIDE + a];
                            acc3 += kv * smem[T2_OFF + (jloc + 3u) * TILE_STRIDE + a];
                        }
                        GroupMemoryBarrierWithGroupSync();
                    }
                    const uint i = i0 + iloc;
                    if (i < clen) {
                        const float gam = gexp[i];
                        const float bet = betaL[i];
                        const uint voff = (head * vNb1 + (tok0 + i) * vNb2 + seq * vNb3 +
                                           j0 + jloc) << 2;
                        const float4 vv = asfloat(V.Load4(voff));
                        U[(ubase + i * S + j0 + jloc) >> 2] =
                            float4(bet * (vv.x - gam * acc0), bet * (vv.y - gam * acc1),
                                   bet * (vv.z - gam * acc2), bet * (vv.w - gam * acc3));
                    }
                }
            }
        }
        GroupMemoryBarrierWithGroupSync(); // B stores visible to the solve loads

        // ---- Forward solve (I + A) U = B, paired 32-column sub-tiles (H73,
        // H49 section 4-P2). Each pass loads UT0 (columns j0..j0+31) and UT1
        // (columns j0+32..j0+63) and solves both against the same packed A:
        // thread (seg = tid>>5, col = tid&31) sums r in [seg*8, seg*8+8) of
        // row i for both sub-tiles, reading each packed A[i][r] once; segment
        // 0 reduces both sets of 8 partials, in the same subtraction order the
        // unpaired solve used per sub-tile (segments 1..7, then segment 0).
        // Per-element arithmetic is therefore identical to the unpaired solve
        // (verified bit-for-bit in float32 simulation, see the H73 report);
        // only the barriers halve: 2 per row per pair, 260/chunk at clen=64.
        // When S leaves a single unpaired sub-tile, UT1 is zero-filled,
        // computed and discarded (no store-back), keeping the flow uniform.
        // Phase measurement (H71): ksnap bit1 (host knob
        // d3d12-gdn-phase-mask.txt = 2) starts the loop past the end, so the
        // whole solve body -- loads, barriers, store-back -- is skipped on a
        // uniform branch and the selftest gpu_ms (recorded before the
        // compare) times the remainder. Default mask 1 runs the solve.
        for (uint j0 = (ksnap & 2u) ? jE : jB; j0 < jE; j0 += 64u) {
            const bool second = (j0 + 32u < S);
            const uint j1 = j0 + 32u;
            for (uint it = 0; it < 2u; ++it) {
                const uint v = tid + it * 256u;
                const uint row = v >> 3;
                const uint col4 = (v & 7u) * 4u;
                const uint o0 = UT0_OFF + row * TILE_STRIDE + col4;
                const uint o1 = UT1_OFF + row * TILE_STRIDE + col4;
                if (row < clen) {
                    const float4 uv0 = U[(ubase + row * S + j0 + col4) >> 2];
                    smem[o0 + 0u] = uv0.x;
                    smem[o0 + 1u] = uv0.y;
                    smem[o0 + 2u] = uv0.z;
                    smem[o0 + 3u] = uv0.w;
                    if (second) {
                        const float4 uv1 = U[(ubase + row * S + j1 + col4) >> 2];
                        smem[o1 + 0u] = uv1.x;
                        smem[o1 + 1u] = uv1.y;
                        smem[o1 + 2u] = uv1.z;
                        smem[o1 + 3u] = uv1.w;
                    } else {
                        smem[o1 + 0u] = 0.0f;
                        smem[o1 + 1u] = 0.0f;
                        smem[o1 + 2u] = 0.0f;
                        smem[o1 + 3u] = 0.0f;
                    }
                } else {
                    smem[o0 + 0u] = 0.0f;
                    smem[o0 + 1u] = 0.0f;
                    smem[o0 + 2u] = 0.0f;
                    smem[o0 + 3u] = 0.0f;
                    smem[o1 + 0u] = 0.0f;
                    smem[o1 + 1u] = 0.0f;
                    smem[o1 + 2u] = 0.0f;
                    smem[o1 + 3u] = 0.0f;
                }
            }
            GroupMemoryBarrierWithGroupSync();
            const uint scol = tid & 31u;
            const uint seg = tid >> 5;
            const uint rBeg = seg * 8u;
            for (uint i = 0; i < clen; ++i) {
                float part0 = 0.0f;
                float part1 = 0.0f;
                const uint rEnd = min(rBeg + 8u, i);
                // i == 0 never enters the r loop (rEnd == 0), and the uint
                // product 0u * (0u-1u) is 0, so aBase needs no special case.
                const uint aBase = i * (i - 1u) / 2u;
                for (uint r = rBeg; r < rEnd; ++r) {
                    const float a = smem[APACK_OFF + aBase + r];
                    part0 += a * smem[UT0_OFF + r * TILE_STRIDE + scol];
                    part1 += a * smem[UT1_OFF + r * TILE_STRIDE + scol];
                }
                smem[PART0_OFF + seg * 32u + scol] = part0;
                smem[PART1_OFF + seg * 32u + scol] = part1;
                GroupMemoryBarrierWithGroupSync();
                if (seg == 0u) {
                    float acc0 = smem[UT0_OFF + i * TILE_STRIDE + scol];
                    [unroll]
                    for (uint s8 = 1u; s8 < 8u; ++s8)
                        acc0 -= smem[PART0_OFF + s8 * 32u + scol];
                    acc0 -= smem[PART0_OFF + scol];
                    smem[UT0_OFF + i * TILE_STRIDE + scol] = acc0;
                    float acc1 = smem[UT1_OFF + i * TILE_STRIDE + scol];
                    [unroll]
                    for (uint s8 = 1u; s8 < 8u; ++s8)
                        acc1 -= smem[PART1_OFF + s8 * 32u + scol];
                    acc1 -= smem[PART1_OFF + scol];
                    smem[UT1_OFF + i * TILE_STRIDE + scol] = acc1;
                }
                GroupMemoryBarrierWithGroupSync();
            }
            for (uint it = 0; it < 2u; ++it) {
                const uint v = tid + it * 256u;
                const uint row = v >> 3;
                const uint col4 = (v & 7u) * 4u;
                if (row < clen) {
                    const uint o0 = UT0_OFF + row * TILE_STRIDE + col4;
                    U[(ubase + row * S + j0 + col4) >> 2] =
                        float4(smem[o0 + 0u], smem[o0 + 1u], smem[o0 + 2u], smem[o0 + 3u]);
                    if (second) {
                        const uint o1 = UT1_OFF + row * TILE_STRIDE + col4;
                        U[(ubase + row * S + j1 + col4) >> 2] =
                            float4(smem[o1 + 0u], smem[o1 + 1u], smem[o1 + 2u],
                                   smem[o1 + 3u]);
                    }
                }
            }
            GroupMemoryBarrierWithGroupSync(); // UT reuse next pass
        }

        // No zero-upper fill (H71 P1): the Gram loops only visit r0 <= i0
        // tiles, so strict-upper AMAT blocks keep stale values -- but no
        // remaining phase reads them. The paired solve reads only packed
        // r < i entries (exactly the cells the Gram A epilogue wrote), the
        // KQ epilogues rewrite every visited cell, and the output intra
        // below is bounded to r0 <= i0 tiles, which is exactly the visited
        // set. The removed terms were exact 0.0f * delta.

        // ---- Gram KQ (Q K^T, lower incl. diagonal), overwrites AMAT. ----
        for (uint i0 = 0; i0 < clen; i0 += 32u) {
            for (uint r0 = 0; r0 <= i0 && r0 < clen; r0 += 32u) {
                float acc[2][2];
                [unroll]
                for (uint di = 0; di < 2u; ++di)
                    [unroll]
                    for (uint dj = 0; dj < 2u; ++dj)
                        acc[di][dj] = 0.0f;
                for (uint s0 = 0; s0 < S; s0 += 32u) {
                    loadQT(tid, tok0, i0, s0, min(32u, clen - i0), T1_OFF, kh, seq);
                    loadKT(tid, tok0, r0, s0, min(32u, clen - r0), T2_OFF, kh, seq);
                    GroupMemoryBarrierWithGroupSync();
                    [unroll]
                    for (uint s = 0; s < 32u; ++s) {
                        const float a0 = smem[T1_OFF + locA * TILE_STRIDE + s];
                        const float a1 = smem[T1_OFF + (locA + 1u) * TILE_STRIDE + s];
                        const float b0 = smem[T2_OFF + locB * TILE_STRIDE + s];
                        const float b1 = smem[T2_OFF + (locB + 1u) * TILE_STRIDE + s];
                        acc[0][0] += a0 * b0;
                        acc[0][1] += a0 * b1;
                        acc[1][0] += a1 * b0;
                        acc[1][1] += a1 * b1;
                    }
                    GroupMemoryBarrierWithGroupSync();
                }
                [unroll]
                for (uint di = 0; di < 2u; ++di) {
                    [unroll]
                    for (uint dj = 0; dj < 2u; ++dj) {
                        const uint i = i0 + locA + di;
                        const uint r = r0 + locB + dj;
                        float v = 0.0f;
                        if (i < clen && r <= i)
                            v = exp(gcs[i] - gcs[r]) * acc[di][dj];
                        smem[AMAT_OFF + i * 64u + r] = v;
                    }
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // ---- Output: o_i = (Gam_i (M0 q_i) + sum_{r<=i} KQ[i][r] delta_r) / sqrt(S). ----
        for (uint i0 = 0; i0 < clen; i0 += 32u) {
            for (uint j0 = jB; j0 < jE; j0 += 32u) {
                float acc[2][2];
                [unroll]
                for (uint di = 0; di < 2u; ++di)
                    [unroll]
                    for (uint dj = 0; dj < 2u; ++dj)
                        acc[di][dj] = 0.0f;
                for (uint a0 = 0; a0 < S; a0 += 32u) {
                    loadQT(tid, tok0, i0, a0, min(32u, clen - i0), T1_OFF, kh, seq);
                    loadStateTile(tid, j0, a0, T2_OFF, stateBase);
                    GroupMemoryBarrierWithGroupSync();
                    [unroll]
                    for (uint a = 0; a < 32u; ++a) {
                        const float a0v = smem[T1_OFF + locA * TILE_STRIDE + a];
                        const float a1v = smem[T1_OFF + (locA + 1u) * TILE_STRIDE + a];
                        const float b0 = smem[T2_OFF + locB * TILE_STRIDE + a];
                        const float b1 = smem[T2_OFF + (locB + 1u) * TILE_STRIDE + a];
                        acc[0][0] += a0v * b0;
                        acc[0][1] += a0v * b1;
                        acc[1][0] += a1v * b0;
                        acc[1][1] += a1v * b1;
                    }
                    GroupMemoryBarrierWithGroupSync();
                }
                [unroll]
                for (uint di = 0; di < 2u; ++di) {
                    const float gam = gexp[min(i0 + locA + di, 63u)];
                    acc[di][0] *= gam;
                    acc[di][1] *= gam;
                }
                for (uint r0 = 0; r0 <= i0 && r0 < clen; r0 += 32u) {
                    loadUTile(tid, r0, j0, min(32u, clen - r0), T1_OFF, ubase);
                    GroupMemoryBarrierWithGroupSync();
                    [unroll]
                    for (uint s = 0; s < 32u; ++s) {
                        const uint r = r0 + s;
                        const float k00 = smem[(i0 + locA) * 64u + r];
                        const float k10 = smem[(i0 + locA + 1u) * 64u + r];
                        const float u0 = smem[T1_OFF + s * TILE_STRIDE + locB];
                        const float u1 = smem[T1_OFF + s * TILE_STRIDE + locB + 1u];
                        acc[0][0] += k00 * u0;
                        acc[0][1] += k00 * u1;
                        acc[1][0] += k10 * u0;
                        acc[1][1] += k10 * u1;
                    }
                    GroupMemoryBarrierWithGroupSync();
                }
                [unroll]
                for (uint di = 0; di < 2u; ++di) {
                    const uint i = i0 + locA + di;
                    if (i < clen) {
                        const uint e = (seq * T + tok0 + i) * (Hv * S) + head * S + j0 + locB;
                        Dst[e >> 1] = float2(acc[di][0], acc[di][1]) * scale;
                    }
                }
            }
        }

        // Mnew coefficients into the betaL storage (beta is dead now).
        if (tid < clen)
            betaL[tid] = exp(gcs[clen - 1u] - gcs[tid]);
        GroupMemoryBarrierWithGroupSync();

        // ---- Mnew = Gam[last] M0 + sum_r coef_r * delta_r (x) k_r, in place.
        // Thread owns 1 j x 4 consecutive a (MapB transposed): j = j0 + tid>>3,
        // a = a0 + (tid&7)*4 + {0..3}; float4 state load/store in epilogue.
        {
            const float glast = gexp[clen - 1u];
            const uint jloc = tid >> 3;
            const uint aloc = (tid & 7u) * 4u;
            for (uint j0 = jB; j0 < jE; j0 += 32u) {
                for (uint a0 = 0; a0 < S; a0 += 32u) {
                    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                    for (uint r0 = 0; r0 < clen; r0 += 32u) {
                        loadUTile(tid, r0, j0, min(32u, clen - r0), T1_OFF, ubase);
                        loadKT(tid, tok0, r0, a0, min(32u, clen - r0), T2_OFF, kh, seq);
                        GroupMemoryBarrierWithGroupSync();
                        [unroll]
                        for (uint s = 0; s < 32u; ++s) {
                            const float w =
                                betaL[r0 + s] * smem[T1_OFF + s * TILE_STRIDE + jloc];
                            acc0 += w * smem[T2_OFF + s * TILE_STRIDE + aloc];
                            acc1 += w * smem[T2_OFF + s * TILE_STRIDE + aloc + 1u];
                            acc2 += w * smem[T2_OFF + s * TILE_STRIDE + aloc + 2u];
                            acc3 += w * smem[T2_OFF + s * TILE_STRIDE + aloc + 3u];
                        }
                        GroupMemoryBarrierWithGroupSync();
                    }
                    const uint j = j0 + jloc;
                    const uint sidx = (stateBase + j * S + a0 + aloc) >> 2;
                    const float4 m0 = State[sidx];
                    State[sidx] = glast * m0 + float4(acc0, acc1, acc2, acc3);
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    // Final state into the dst snapshot slot (unconditional; ksnap bit0 is
    // the legacy admission value 1 and bit1 is the measurement skip above):
    // float4 State reads, two float2 Dst stores per vector. v3 writes only the
    // j rows of this half (S == 128 is a host admission, so 32 vectors/row).
    {
        const uint fb = S * Hv * T * B + wg * (S * S);
        for (uint v = jB * 32u + tid; v < jE * 32u; v += 256u) {
            const uint j = v >> 5;
            const uint a = (v & 31u) * 4u;
            const float4 sv = State[(stateBase + j * S + a) >> 2];
            const uint e = fb + j * S + a;
            Dst[e >> 1] = float2(sv.x, sv.y);
            Dst[(e + 2u) >> 1] = float2(sv.z, sv.w);
        }
    }
}
