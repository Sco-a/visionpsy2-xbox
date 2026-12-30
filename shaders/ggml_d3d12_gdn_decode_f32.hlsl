// Gated delta net DECODE (GGML_OP_GATED_DELTA_NET, T == 1, K == 1, scalar
// per-head gate, S == 128). Dedicated single-token recurrence:
//
// Reference semantics (same as gdn_prefill_v2, chunk length 1):
//   gamma = exp(g);  delta = beta * (v - gamma * (M k));
//   M' = gamma * M + delta (x) k;  o = M' q / sqrt(S)
// The state is stored transposed: flat[j * S + i] has j = value dim (v/delta/
// output index) and i = key dim (k/q index), so per stored row j:
//   (M k)[j] = sum_i State[j][i] * k[i]
//   (M q)[j] = sum_i State[j][i] * q[i]
//   delta[j] = beta * (v[j] - gamma * (M k)[j])
//   o[j] = (gamma * (M q)[j] + (q . k) * delta[j]) / sqrt(S)
//   State'[j][i] = gamma * State[j][i] + delta[j] * k[i]
//
// Same root signature, root constants (fa_c) and bindings as
// gdn_prefill_v2: t0=q t1=k t2=v (ByteAddressBuffer, byte offsets from the
// ggml float strides), t3=g t4=beta (StructuredBuffer<float>), u0=dst,
// u1=state in place. u2 (U scratch) is not touched.
// Dispatch(Hv * GDN_DEC_SPLITS, B, 1), 256 threads.
//
// Thread map: each thread owns 16 consecutive columns of one state row
// (row = tid>>3, sub = tid&7, columns sub*16..sub*16+15), loads them with
// four coalesced float4 reads into registers, dots against k/q held in LDS,
// and after the 8-way row reduction writes the updated row back with the
// same four float4 stores. No LDS tile round trip: the row stays in
// registers from load to store. The snapshot write is the same unconditional
// Dst layout v2 produces (rows past the token outputs: one S*S slot per
// (seq, head)).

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
groupshared float2 part[32][8];
groupshared float deltaS[32];
groupshared float outS[32];
groupshared float4 scal; // x=gamma, y=beta, z=q.k, w=1/sqrt(S)

// Two workgroups per (head, seq) split the 128 stored rows (64 each) so the
// dispatch has 32 groups for Hv=16 and fills all 12 CUs in three balanced
// waves; rows are independent (only q/k/v/g are shared), so no cross-group
// communication is needed. Host dispatch: Hv * 2 on x, B on y.
#define GDN_DEC_SPLITS 2u
#define GDN_DEC_ROWS (128u / GDN_DEC_SPLITS)

[numthreads(256, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint head = gid.x / GDN_DEC_SPLITS;
    const uint rpart = gid.x % GDN_DEC_SPLITS;
    const uint seq = gid.y;
    const uint kh = head % Hk;
    const uint wg = seq * Hv + head;
    const uint stateBase = seq * stateSeq + head * (S * S);
    const uint fb = S * Hv * T * B + wg * (S * S);
    const uint rowoff = tid >> 3;     // state row 0..31 of the 32-row pass
    const uint sub = tid & 7u;        // column group 0..7
    const uint cbase = sub * 16u;     // first column of this thread's 16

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
        scal.w = 1.0f / sqrt((float)S);
    }
    GroupMemoryBarrierWithGroupSync();
    if (tid == 0u) {
        float acc = 0.0f;
        for (uint i = 0u; i < 128u; ++i)
            acc += qL[i] * kL[i];
        scal.z = acc;
    }
    GroupMemoryBarrierWithGroupSync();

    for (uint t0 = rpart * GDN_DEC_ROWS; t0 < (rpart + 1u) * GDN_DEC_ROWS; t0 += 32u) {
        // ---- Load this thread's 16 state floats (row, columns sub*16..) ----
        const uint sbase = stateBase + (t0 + rowoff) * S + cbase;
        const float4 v0 = State[(sbase + 0u) >> 2];
        const float4 v1 = State[(sbase + 4u) >> 2];
        const float4 v2 = State[(sbase + 8u) >> 2];
        const float4 v3 = State[(sbase + 12u) >> 2];
        const float x[16] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
                             v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w};

        // ---- Per-row k/q dots: 16 columns per thread, 8 partials. ----
        float dk = 0.0f;
        float dq = 0.0f;
        [unroll]
        for (uint i = 0u; i < 16u; ++i) {
            const uint col = cbase + i;
            dk += x[i] * kL[col];
            dq += x[i] * qL[col];
        }
        part[rowoff][sub] = float2(dk, dq);
        GroupMemoryBarrierWithGroupSync();

        // ---- Row threads: delta, output and the row update coefficient. ----
        if (tid < 32u) {
            float2 sum = part[tid][0];
            for (uint s = 1u; s < 8u; ++s)
                sum += part[tid][s];
            const float del = scal.y * (vL[t0 + tid] - scal.x * sum.x);
            deltaS[tid] = del;
            outS[tid] = (scal.x * sum.y + scal.z * del) * scal.w;
        }
        GroupMemoryBarrierWithGroupSync();
        if (tid < 16u) {
            const uint eo = (seq * T) * (Hv * S) + head * S + t0 + tid * 2u;
            Dst[eo >> 1] = float2(outS[tid * 2u], outS[tid * 2u + 1u]);
        }

        // ---- Update the row in registers and store it back. ----
        const float del = deltaS[rowoff];
        const float gam = scal.x;
        const float4 n0 = gam * v0 + del * float4(kL[cbase], kL[cbase + 1u], kL[cbase + 2u], kL[cbase + 3u]);
        const float4 n1 = gam * v1 + del * float4(kL[cbase + 4u], kL[cbase + 5u], kL[cbase + 6u], kL[cbase + 7u]);
        const float4 n2 = gam * v2 + del * float4(kL[cbase + 8u], kL[cbase + 9u], kL[cbase + 10u], kL[cbase + 11u]);
        const float4 n3 = gam * v3 + del * float4(kL[cbase + 12u], kL[cbase + 13u], kL[cbase + 14u], kL[cbase + 15u]);
        State[(sbase + 0u) >> 2] = n0;
        State[(sbase + 4u) >> 2] = n1;
        State[(sbase + 8u) >> 2] = n2;
        State[(sbase + 12u) >> 2] = n3;
        if ((ksnap & 8u) == 0u) {
            // Snapshot copy for the standalone layout; the fused state
            // path updates the persistent cache row in place (u1) and
            // skips this redundant copy via ksnap bit3.
            const uint e = fb + (t0 + rowoff) * S + cbase;
            Dst[(e + 0u) >> 1] = float2(n0.x, n0.y);
            Dst[(e + 2u) >> 1] = float2(n0.z, n0.w);
            Dst[(e + 4u) >> 1] = float2(n1.x, n1.y);
            Dst[(e + 6u) >> 1] = float2(n1.z, n1.w);
            Dst[(e + 8u) >> 1] = float2(n2.x, n2.y);
            Dst[(e + 10u) >> 1] = float2(n2.z, n2.w);
            Dst[(e + 12u) >> 1] = float2(n3.x, n3.y);
            Dst[(e + 14u) >> 1] = float2(n3.z, n3.w);
        }
        GroupMemoryBarrierWithGroupSync();
    }
}
