// Gated delta net DECODE (GGML_OP_GATED_DELTA_NET, T == 1, K == 1, scalar
// per-head gate, S == 128). Dedicated single-token recurrence:
//
// Reference semantics (same as gdn_prefill_v2, chunk length 1):
//   gamma = exp(g);  delta = beta * (v - gamma * (M k));
//   M' = gamma * M + delta (x) k;  o = M' q / sqrt(S)
// The state is stored transposed: flat[j * S + i] is math S[i][j] (row j of
// the stored matrix is column j of the math state), so:
//   (M k)[i] = sum_j State[j][i] * k[j]      (output index i = value dim)
//   (M q)[i] = sum_j State[j][i] * q[j]
//   o[i] = (gamma * (M q)[i] + (q . k) * delta[i]) / sqrt(S)
//   State'[j][i] = gamma * State[j][i] + delta[i] * k[j]
//
// Same root signature, root constants (fa_c) and bindings as
// gdn_prefill_v2: t0=q t1=k t2=v (ByteAddressBuffer, byte offsets from the
// ggml float strides), t3=g t4=beta (StructuredBuffer<float>), u0=dst,
// u1=state in place. u2 (U scratch) is not touched.
// Dispatch(Hv, B, 1), 256 threads: one workgroup per (value head, seq).
//
// Thread map: lane4 = tid & 31 owns four consecutive value columns
// i0 = lane4*4; jg = tid >> 5 (0..7) owns stored rows j = jg + 8*r
// (16 rows). Every state load/store is a coalesced float4 row segment.
// Phase B streams the state once for both M k and M q, reduces the 8 jg
// partials in LDS, then phase C streams the state again for the in-place
// update and writes the final snapshot slot alongside it. The snapshot
// write is the same unconditional Dst layout v2 produces (rows past the
// token outputs: one S*S slot per (seq, head)).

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

groupshared float qL[128];
groupshared float kL[128];
groupshared float vL[128];
groupshared float4 redK[8][32];
groupshared float4 redM[8][32];
groupshared float4 deltaV[32];
groupshared float4 scal; // x=gamma, y=beta, z=q.k, w=unused

[numthreads(256, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint head = gid.x;
    const uint seq = gid.y;
    const uint kh = head % Hk;
    const uint wg = seq * Hv + head;
    const uint stateBase = seq * stateSeq + head * (S * S);
    const uint lane4 = tid & 31u;
    const uint jg = tid >> 5;
    const uint i0 = lane4 * 4u;
    const float invS = 1.0f / sqrt((float)S);

    // ---- Load the token vectors (T == 1: token 0) and the scalar gate. ----
    if (tid < 128u) {
        qL[tid] = asfloat(Q.Load(((kh * qNb1 + seq * qNb3 + tid) << 2)));
        kL[tid] = asfloat(K.Load(((kh * kNb1 + seq * kNb3 + tid) << 2)));
        vL[tid] = asfloat(V.Load(((head * vNb1 + seq * vNb3 + tid) << 2)));
    }
    if (tid == 0u) {
        const uint gi = head + seq * (Hv * T);
        scal.x = exp(G[gi]);
        scal.y = Beta[gi];
        scal.z = 0.0f;
        scal.w = 0.0f;
    }
    GroupMemoryBarrierWithGroupSync();

    // ---- Phase B: M k and M q over the stored-transposed state. ----
    float4 mk = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 mq = float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint r = 0u; r < 16u; ++r) {
        const uint j = jg + r * 8u;
        const float kj = kL[j];
        const float qj = qL[j];
        const float4 sv = State[(stateBase + j * S + i0) >> 2];
        mk += sv * kj;
        mq += sv * qj;
    }
    redK[jg][lane4] = mk;
    redM[jg][lane4] = mq;
    if (tid == 0u) {
        float acc = 0.0f;
        for (uint i = 0u; i < 128u; ++i)
            acc += qL[i] * kL[i];
        scal.z = acc;
    }
    GroupMemoryBarrierWithGroupSync();

    // ---- delta, output and the shared delta tile (warp 0 only). ----
    if (jg == 0u) {
        float4 ks = redK[0][lane4];
        float4 qs = redM[0][lane4];
        [unroll]
        for (uint g = 1u; g < 8u; ++g) {
            ks += redK[g][lane4];
            qs += redM[g][lane4];
        }
        const float4 vv = float4(vL[i0 + 0u], vL[i0 + 1u], vL[i0 + 2u], vL[i0 + 3u]);
        const float4 del = scal.y * (vv - scal.x * ks);
        deltaV[lane4] = del;
        const float4 oq = (scal.x * qs + scal.z * del) * invS;
        const uint e = (seq * T) * (Hv * S) + head * S + i0;
        Dst[e >> 1] = float2(oq.x, oq.y);
        Dst[(e + 2u) >> 1] = float2(oq.z, oq.w);
    }
    GroupMemoryBarrierWithGroupSync();

    // ---- Phase C: M' = gamma M + delta (x) k, plus the dst snapshot slot. ----
    const float gam = scal.x;
    const float4 del = deltaV[lane4];
    const uint fb = S * Hv * T * B + wg * (S * S);
    for (uint r = 0u; r < 16u; ++r) {
        const uint j = jg + r * 8u;
        const uint sidx = (stateBase + j * S + i0) >> 2;
        const float4 sv = State[sidx];
        const float4 nv = gam * sv + del * kL[j];
        State[sidx] = nv;
        const uint e = fb + j * S + i0;
        Dst[e >> 1] = float2(nv.x, nv.y);
        Dst[(e + 2u) >> 1] = float2(nv.z, nv.w);
    }
}
