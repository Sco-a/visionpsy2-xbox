// F32 LayerNorm (GGML_OP_NORM, eps in b0): y = (x - mean) * rsqrt(var + eps),
// then * w + b when the flags ask for them. One group per row, 128 threads.
// Rows up to LN_MAX_N are staged in groupshared (X read once, Y written once);
// larger rows (the LFM2.5-VL projector, ne0=4608) use a streaming 3-pass path
// with no srow allocation, so the 1152-wide LFM/SmolVLM rows keep the 8 KiB
// LDS and eight groups per CU.
// Root constants b0: c[0] = n (elements per row), c[1] = rows,
// c[2] = asuint(eps), c[3] = flags (bit0 has w, bit1 has b).
// t0 X, t1 W, t2 B, u0 Y. Bind t1/t2 to any valid SRV even with the flag off:
// fxc flattens the uniform branches and may issue the load anyway.
// Dispatch(1, rows, 1). Reductions use the safe [loop] 128->16->1 form: fxc /O2
// mis-compiles the unrolled tree on GCN2.

#ifndef NUM_THREADS
#define NUM_THREADS 128
#endif

// Rows above this use the streaming path. 2048 floats = 8 KiB of LDS and keeps
// eight groups per CU for the common 768/1152 rows.
#ifndef LN_MAX_N
#define LN_MAX_N 2048
#endif

cbuffer Params : register(b0) {
    uint n;
    uint rows;
    uint eps_bits;
    uint flags;
};

StructuredBuffer<float> X : register(t0);
StructuredBuffer<float> W : register(t1);
StructuredBuffer<float> B : register(t2);
RWStructuredBuffer<float> Y : register(u0);

groupshared float srow[LN_MAX_N];
groupshared float partial[NUM_THREADS];
groupshared float s_mean;
groupshared float s_inv;

// Sum partial[0..NUM_THREADS-1] and write partial_sum * scale to s_mean.
void reduce_scaled(uint tid, float scale) {
    GroupMemoryBarrierWithGroupSync();
    if (tid < 16u) {
        float v = partial[tid];
        [loop]
        for (uint j = tid + 16u; j < NUM_THREADS; j += 16u)
            v += partial[j];
        partial[tid] = v;
    }
    GroupMemoryBarrierWithGroupSync();
    if (tid == 0u) {
        float v = partial[0];
        [loop]
        for (uint j = 1u; j < 16u; ++j)
            v += partial[j];
        s_mean = v * scale;
    }
    GroupMemoryBarrierWithGroupSync();
}

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint row = gid.y;
    const uint base = row * n;
    const float eps = asfloat(eps_bits);
    const bool with_w = (flags & 1u) != 0u;
    const bool with_b = (flags & 2u) != 0u;
    const bool stream = n > (uint)LN_MAX_N;
    const float inv_n = 1.0f / (float)n;

    float sum = 0.0f;
    for (uint i = tid; i < n; i += NUM_THREADS) {
        const float x = X[base + i];
        if (!stream)
            srow[min(i, (uint)LN_MAX_N - 1u)] = x;
        sum += x;
    }
    partial[tid] = sum;
    reduce_scaled(tid, inv_n);
    const float mean = s_mean;

    float acc = 0.0f;
    for (uint i = tid; i < n; i += NUM_THREADS) {
        const float x = stream ? X[base + i] : srow[min(i, (uint)LN_MAX_N - 1u)];
        const float d = x - mean;
        acc += d * d;
    }
    partial[tid] = acc;
    reduce_scaled(tid, inv_n);
    if (tid == 0u)
        s_inv = rsqrt(s_mean + eps);
    GroupMemoryBarrierWithGroupSync();

    const float inv = s_inv;
    for (uint i = tid; i < n; i += NUM_THREADS) {
        const float x = stream ? X[base + i] : srow[min(i, (uint)LN_MAX_N - 1u)];
        float y = (x - mean) * inv;
        if (with_w)
            y *= W[i];
        if (with_b)
            y += B[i];
        Y[base + i] = y;
    }
}
