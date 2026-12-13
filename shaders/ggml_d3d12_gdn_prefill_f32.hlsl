// Gated delta net PREFILL (GGML_OP_GATED_DELTA_NET, n_tokens > 1, K == 1,
// scalar per-head gate): chunkwise WY scan, chunk = 64 tokens.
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
//   B[i] = beta_i * (v_i - Gam[i] * (M0 k_i))
//   o_i  = (Gam[i] * (M0 q_i) + sum_{r<=i} exp(gcum[i] - gcum[r]) (q_i . k_r) delta_r)
//          / sqrt(S)
//   Mnew = Gam[last] * M0 + sum_r exp(gcum[last] - gcum[r]) * delta_r (x) k_r
// exp of a gate difference is <= 1 for r <= i (gates are <= 0), so no
// division by a decayed Gam is ever formed.
//
// Dispatch: one workgroup per (value head, seq) -- Dispatch(Hv, n_seqs, 1) --
// looping over the 64-token chunks in-kernel. Between chunks the state
// round-trips through the state tensor (u1, updated in place); the solved
// delta block U[chunk][S] per workgroup lives in a backend scratch UAV (u2).
// Thread tid owns stored row j = tid (128 threads, S = 128 by admission):
// every phase is sequential over the other index inside one thread, so the
// triangular solve is column-private and needs no per-token barrier.
//
// LDS account (declared groupshared, all of it):
//   Amat[64 * 64]   16384 B  (A matrix, then reused as the KQ matrix)
//   gcs[64]           256 B  (cumulative gate)
//   gexp[64]          256 B  (exp(gcum))
//   betaL[64]         256 B  (beta; reused for the Mnew coefficients)
//   total           17152 B  <= 32768 B
//
// Root constants b0 (floats are byte strides / 4, from the ggml nb):
//   c[0]=S c[1]=Hv c[2]=Hk c[3]=T c[4]=B c[5]=state seq stride
//   c[6]=K (=1 by admission) c[7..9]=q nb1/nb2/nb3 c[10..12]=k strides
//   c[13..15]=v strides. g/beta are contiguous [1, Hv, T, B] by admission.
//
// t0=q t1=k t2=v t3=g t4=beta (SRV), u0=dst (attn scores then final state),
// u1=state in place, u2=U scratch (64 * 128 floats per workgroup).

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

StructuredBuffer<float> Q : register(t0);
StructuredBuffer<float> K : register(t1);
StructuredBuffer<float> V : register(t2);
StructuredBuffer<float> G : register(t3);
StructuredBuffer<float> Beta : register(t4);
RWStructuredBuffer<float> Dst : register(u0);
RWStructuredBuffer<float> State : register(u1);
RWStructuredBuffer<float> U : register(u2);

groupshared float Amat[64 * 64];
groupshared float gcs[64];
groupshared float gexp[64];
groupshared float betaL[64];

[numthreads(128, 1, 1)]
void CSMain(uint tid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    const uint head = gid.x;
    const uint seq = gid.y;
    const uint kh = head % Hk;
    const uint wg = seq * Hv + head;
    const uint stateBase = seq * stateSeq + head * (S * S);
    const uint ubase = wg * (64u * S);
    const uint gateSeq = Hv * T; // g/beta contiguous [1, Hv, T, B]
    const float scale = 1.0f / sqrt((float)S);

    for (uint tok0 = 0; tok0 < T; tok0 += 64u) {
        const uint clen = min(64u, T - tok0);

        // Cumulative gate, its exp, and beta for this chunk.
        if (tid == 0) {
            float acc = 0.0f;
            for (uint i = 0; i < clen; ++i) {
                const uint goff = head + (tok0 + i) * Hv + seq * gateSeq;
                acc += G[goff];
                gcs[i] = acc;
                gexp[i] = exp(acc);
                betaL[i] = Beta[goff];
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // A[i][r] (r < i) into Amat; the rest stays zero (unit diagonal).
        for (uint idx = tid; idx < 64u * 64u; idx += 128u) {
            const uint i = idx >> 6;
            const uint r = idx & 63u;
            float a = 0.0f;
            if (r < i && i < clen) {
                const uint ki = kh * kNb1 + (tok0 + i) * kNb2 + seq * kNb3;
                const uint kr = kh * kNb1 + (tok0 + r) * kNb2 + seq * kNb3;
                float dot = 0.0f;
                for (uint s = 0; s < S; ++s)
                    dot += K[ki + s] * K[kr + s];
                a = betaL[i] * exp(gcs[i] - gcs[r]) * dot;
            }
            Amat[idx] = a;
        }
        GroupMemoryBarrierWithGroupSync();

        // B into the U scratch: U[i][j] = beta_i (v_i[j] - Gam_i (M0 k_i)[j]).
        for (uint i = 0; i < clen; ++i) {
            const uint ki = kh * kNb1 + (tok0 + i) * kNb2 + seq * kNb3;
            const uint sb = stateBase + tid * S;
            float mk = 0.0f;
            for (uint a = 0; a < S; ++a)
                mk += State[sb + a] * K[ki + a];
            const uint voff = head * vNb1 + (tok0 + i) * vNb2 + seq * vNb3;
            U[ubase + i * S + tid] = betaL[i] * (V[voff + tid] - gexp[i] * mk);
        }
        GroupMemoryBarrierWithGroupSync();

        // Forward solve (I + A) U = B. Thread j touches only column j of U,
        // so no barrier is needed inside the sweep.
        for (uint i = 0; i < clen; ++i) {
            float acc = U[ubase + i * S + tid];
            for (uint r = 0; r < i; ++r)
                acc -= Amat[i * 64u + r] * U[ubase + r * S + tid];
            U[ubase + i * S + tid] = acc;
        }
        GroupMemoryBarrierWithGroupSync();

        // KQ[i][r] (r <= i) into the same Amat storage.
        for (uint idx = tid; idx < 64u * 64u; idx += 128u) {
            const uint i = idx >> 6;
            const uint r = idx & 63u;
            float a = 0.0f;
            if (r <= i && i < clen) {
                const uint qi = kh * qNb1 + (tok0 + i) * qNb2 + seq * qNb3;
                const uint kr = kh * kNb1 + (tok0 + r) * kNb2 + seq * kNb3;
                float dot = 0.0f;
                for (uint s = 0; s < S; ++s)
                    dot += Q[qi + s] * K[kr + s];
                a = exp(gcs[i] - gcs[r]) * dot;
            }
            Amat[idx] = a;
        }
        GroupMemoryBarrierWithGroupSync();

        // o_i = (Gam_i (M0 q_i) + sum_{r<=i} KQ[i][r] delta_r) / sqrt(S).
        for (uint i = 0; i < clen; ++i) {
            const uint qi = kh * qNb1 + (tok0 + i) * qNb2 + seq * qNb3;
            const uint sb = stateBase + tid * S;
            float mq = 0.0f;
            for (uint a = 0; a < S; ++a)
                mq += State[sb + a] * Q[qi + a];
            float oi = gexp[i] * mq;
            for (uint r = 0; r <= i; ++r)
                oi += Amat[i * 64u + r] * U[ubase + r * S + tid];
            Dst[(seq * T + (tok0 + i)) * (Hv * S) + head * S + tid] = oi * scale;
        }
        GroupMemoryBarrierWithGroupSync();

        // Mnew coefficients into the betaL storage (beta is dead now).
        if (tid < clen)
            betaL[tid] = exp(gcs[clen - 1u] - gcs[tid]);
        GroupMemoryBarrierWithGroupSync();

        // Mnew = Gam[last] M0 + sum_r coef_r * delta_r (x) k_r, in place.
        {
            const float glast = gexp[clen - 1u];
            const uint sb = stateBase + tid * S;
            for (uint a = 0; a < S; ++a) {
                float acc = glast * State[sb + a];
                for (uint r = 0; r < clen; ++r) {
                    const uint kr = kh * kNb1 + (tok0 + r) * kNb2 + seq * kNb3;
                    acc += betaL[r] * U[ubase + r * S + tid] * K[kr + a];
                }
                State[sb + a] = acc;
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    // Final state into the dst snapshot slot (ksnap == 1 by admission).
    {
        const uint fb = S * Hv * T * B + wg * (S * S);
        const uint sb = stateBase + tid * S;
        for (uint a = 0; a < S; ++a)
            Dst[fb + tid * S + a] = State[sb + a];
    }
}
