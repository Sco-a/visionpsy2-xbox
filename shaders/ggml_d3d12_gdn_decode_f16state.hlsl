// Gated delta net DECODE with an F16 state shadow (GGML_OP_GATED_DELTA_NET,
// T == 1, K == 1, scalar per-head gate, S == 128). Same math and thread map
// as ggml_d3d12_gdn_decode_f32.hlsl, but the persistent state is read and
// written as F16 (half the state traffic per token); the host seeds the
// shadow from the F32 state after a prefill.
//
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
RWByteAddressBuffer State16 : register(u1);

uint f32_to_h16_rne(float x) {
    const uint u = asuint(x);
    const uint sign = (u >> 16) & 0x8000u;
    const uint exp = (u >> 23) & 0xffu;
    uint mant = u & 0x7fffffu;
    if (exp == 0u)
        return sign;
    const int e = int(exp) - 127 + 15;
    if (e >= 31)
        return sign | 0x7c00u;
    uint h;
    if (e <= 0) {
        if (e < -10)
            return sign;
        mant |= 0x800000u;
        const uint v = mant >> uint(1 - e);
        h = v >> 13;
        const uint r = v & 0x1fffu;
        if (r > 0x1000u || (r == 0x1000u && (h & 1u) != 0u))
            ++h;
        return sign | h;
    }
    h = (uint(e) << 10) | (mant >> 13);
    const uint r = mant & 0x1fffu;
    if (r > 0x1000u || (r == 0x1000u && (h & 1u) != 0u))
        ++h;
    return sign | h;
}

groupshared float qL[128];
groupshared float kL[128];
groupshared float vL[128];
groupshared float tile[32][136];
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
    const uint rowoff = tid >> 3;     // tile row 0..31
    const uint sub = tid & 7u;        // column group 0..7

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
        // ---- Stage a 32-row state tile (128 halves per row) in LDS. ----
        for (uint it = 0u; it < 2u; ++it) {
            const uint v = tid + it * 256u;
            const uint row = v >> 4;
            const uint col8 = (v & 15u) * 8u;
            const uint4 raw = State16.Load4((stateBase + (t0 + row) * S + col8) * 2u);
            tile[row][col8 + 0u] = f16tof32(raw.x & 0xffffu);
            tile[row][col8 + 1u] = f16tof32(raw.x >> 16);
            tile[row][col8 + 2u] = f16tof32(raw.y & 0xffffu);
            tile[row][col8 + 3u] = f16tof32(raw.y >> 16);
            tile[row][col8 + 4u] = f16tof32(raw.z & 0xffffu);
            tile[row][col8 + 5u] = f16tof32(raw.z >> 16);
            tile[row][col8 + 6u] = f16tof32(raw.w & 0xffffu);
            tile[row][col8 + 7u] = f16tof32(raw.w >> 16);
        }
        GroupMemoryBarrierWithGroupSync();

        // ---- Per-row k/q dots: 16 columns per thread, 8 partials. ----
        // Column c*8+sub: with the 136-float tile stride the 4 rows x 8 subs
        // of a warp land on 32 distinct LDS banks (no conflicts).
        float dk = 0.0f;
        float dq = 0.0f;
        [unroll]
        for (uint c = 0u; c < 16u; ++c) {
            const uint col = c * 8u + sub;
            const float x = tile[rowoff][col];
            dk += x * kL[col];
            dq += x * qL[col];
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

        // ---- Update the tile rows: full-row coalesced float4 stores. ----
        for (uint v = tid; v < 1024u; v += 256u) {
            const uint rr = v >> 5;
            const uint col4 = (v & 31u) * 4u;
            const uint j = t0 + rr;
            const float del = deltaS[rr];
            const float gam = scal.x;
            const float4 nv =
                gam * float4(tile[rr][col4 + 0u], tile[rr][col4 + 1u], tile[rr][col4 + 2u],
                             tile[rr][col4 + 3u]) +
                del * float4(kL[col4 + 0u], kL[col4 + 1u], kL[col4 + 2u], kL[col4 + 3u]);
            uint2 pk;
            pk.x = f32_to_h16_rne(nv.x) | (f32_to_h16_rne(nv.y) << 16);
            pk.y = f32_to_h16_rne(nv.z) | (f32_to_h16_rne(nv.w) << 16);
            State16.Store2((stateBase + j * S + col4) * 2u, pk);
            if ((ksnap & 8u) == 0u) {
                // Snapshot copy for the standalone layout; the fused state
                // path updates the persistent cache row in place (u1) and
                // skips this redundant copy via ksnap bit3.
                const uint e = fb + j * S + col4;
                Dst[e >> 1] = float2(nv.x, nv.y);
                Dst[(e + 2u) >> 1] = float2(nv.z, nv.w);
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
}
