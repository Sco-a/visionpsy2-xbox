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
// Dispatch(Hv, B, 1), 256 threads: one workgroup per (value head, seq).
//
// Thread map: 32-row state tiles (4 tiles of 32 rows over S = 128). Tile
// rows are staged in LDS with stride 129 (pad avoids row conflicts) by 256
// coalesced float4 loads; thread (r = tid>>3, sub = tid&7) dots 16 columns
// of its row against k and q, eight partials per row reduce in LDS, and
// row threads (tid<32) form delta and the output pair. The update reads the
// tiled rows once more from LDS and writes the state and the dst snapshot
// slot together (coalesced float4 stores per row). The snapshot write is
// the same unconditional Dst layout v2 produces (rows past the token
// outputs: one S*S slot per (seq, head)).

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
groupshared float tile[32][129];
groupshared float2 part[32][8];
groupshared float deltaS[32];
groupshared float outS[32];
groupshared float4 scal; // x=gamma, y=beta, z=q.k, w=1/sqrt(S)

[numthreads(256, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint head = gid.x;
    const uint seq = gid.y;
    const uint kh = head % Hk;
    const uint wg = seq * Hv + head;
    const uint stateBase = seq * stateSeq + head * (S * S);
    const uint fb = S * Hv * T * B + wg * (S * S);
    const uint rowoff = tid >> 3;     // tile row 0..31
    const uint sub = tid & 7u;        // column group 0..7
    const uint cbase = sub * 16u;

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

    for (uint t0 = 0u; t0 < 128u; t0 += 32u) {
        // ---- Stage a 32-row state tile (128 floats per row) in LDS. ----
        for (uint it = 0u; it < 4u; ++it) {
            const uint v = tid + it * 256u;
            const uint row = v >> 5;
            const uint col4 = (v & 31u) * 4u;
            const float4 sv = State[(stateBase + (t0 + row) * S + col4) >> 2];
            tile[row][col4 + 0u] = sv.x;
            tile[row][col4 + 1u] = sv.y;
            tile[row][col4 + 2u] = sv.z;
            tile[row][col4 + 3u] = sv.w;
        }
        GroupMemoryBarrierWithGroupSync();

        // ---- Per-row k/q dots: 16 columns per thread, 8 partials. ----
        float dk = 0.0f;
        float dq = 0.0f;
        for (uint c = 0u; c < 16u; ++c) {
            const float x = tile[rowoff][cbase + c];
            dk += x * kL[cbase + c];
            dq += x * qL[cbase + c];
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

        // ---- Update the tile rows and write state + snapshot together. ----
        {
            const uint j = t0 + rowoff;
            const float del = deltaS[rowoff];
            const float gam = scal.x;
            for (uint g = 0u; g < 4u; ++g) {
                const uint c0 = cbase + g * 4u;
                const float4 nv =
                    gam * float4(tile[rowoff][c0 + 0u], tile[rowoff][c0 + 1u],
                                 tile[rowoff][c0 + 2u], tile[rowoff][c0 + 3u]) +
                    del * float4(kL[c0 + 0u], kL[c0 + 1u], kL[c0 + 2u], kL[c0 + 3u]);
                State[(stateBase + j * S + c0) >> 2] = nv;
                const uint e = fb + j * S + c0;
                Dst[e >> 1] = float2(nv.x, nv.y);
                Dst[(e + 2u) >> 1] = float2(nv.z, nv.w);
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
}
