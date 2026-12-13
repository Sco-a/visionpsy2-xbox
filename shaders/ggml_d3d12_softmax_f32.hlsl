// F32 SOFT_MAX, one group per (head, token) row. Mirrors ggml's CPU softmax:
// y[p] = exp(x[p]*scale + mask[p]) / sum_j exp(x[j]*scale + mask[j]).
//
// Root constants b0 (8 dwords):
//   c[0]=n_kv (<= 2048), c[1]=n_head, c[2]=n_tokens, c[3]=asuint(scale),
//   c[4]=has_mask, c[5]=mask_stride (elements between mask tokens),
//   c[6]=x_stride (elements between rows; n_kv when contiguous), c[7]=0.
// Dispatch(1, n_head*n_tokens, 1), 128 threads. gid.y is the row index in the
// contiguous [n_kv, n_head, n_tokens] layout: row = head + n_head*token, so
// token = row / n_head. The host rejects n_kv>2048, bias/sinks,
// non-F32/non-contiguous tensors and non-F32 masks.
//
// Max and sum use a two-stage [loop] reduction, not a serial tid==0 loop and
// not an unrolled tree: fxc /O2 mis-compiles the strided tree on GCN2 and the
// old serial loop left 127/128 threads idle for up to 2*1024 iterations per
// row (12*12288 rows per SmolVLM encode). Stage 1 has every thread reduce its
// strided elements; stage 2a has 16 threads reduce 8 each; stage 2b has tid 0
// reduce 16 with [loop]. s_scalar and the barriers also close the WAR race on
// red[0] between the max and the sum.

#ifndef NUM_THREADS
#define NUM_THREADS 128
#endif

#define MAX_KV 2048u

cbuffer Params : register(b0) {
    uint n_kv;
    uint n_head;
    uint n_tokens;
    uint scale_bits;
    uint has_mask;
    uint mask_stride;
    uint x_stride;
    uint pad0;
};

StructuredBuffer<float> X : register(t0);
StructuredBuffer<float> M : register(t1);
RWStructuredBuffer<float> Y : register(u0);

groupshared float s[MAX_KV];
groupshared float red[NUM_THREADS];
groupshared float s_scalar;

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint row = gid.y;
    const uint token = row / n_head;
    const float scale = asfloat(scale_bits);
    const uint xb = row * x_stride;

    float local_mx = -3.402823466e+38f;
    for (uint p = tid; p < n_kv; p += NUM_THREADS) {
        float v = X[xb + p] * scale;
        if (has_mask != 0u)
            v += M[token * mask_stride + p];
        s[p] = v;
        local_mx = max(local_mx, v);
    }
    red[tid] = local_mx;
    GroupMemoryBarrierWithGroupSync();

    if (tid < 16u) {
        float v = red[tid];
        [loop]
        for (uint j = tid + 16u; j < NUM_THREADS; j += 16u)
            v = max(v, red[j]);
        red[tid] = v;
    }
    GroupMemoryBarrierWithGroupSync();

    if (tid == 0u) {
        float v = red[0];
        [loop]
        for (uint j = 1u; j < 16u; ++j)
            v = max(v, red[j]);
        s_scalar = v;
    }
    GroupMemoryBarrierWithGroupSync();

    const float mx = s_scalar;
    float local_sum = 0.0f;
    for (uint p = tid; p < n_kv; p += NUM_THREADS) {
        const float e = exp(s[p] - mx);
        s[p] = e;
        local_sum += e;
    }
    red[tid] = local_sum;
    GroupMemoryBarrierWithGroupSync();

    if (tid < 16u) {
        float v = red[tid];
        [loop]
        for (uint j = tid + 16u; j < NUM_THREADS; j += 16u)
            v += red[j];
        red[tid] = v;
    }
    GroupMemoryBarrierWithGroupSync();

    if (tid == 0u) {
        float v = red[0];
        [loop]
        for (uint j = 1u; j < 16u; ++j)
            v += red[j];
        s_scalar = v;
    }
    GroupMemoryBarrierWithGroupSync();

    const float inv = 1.0f / s_scalar;
    for (uint p = tid; p < n_kv; p += NUM_THREADS)
        Y[xb + p] = s[p] * inv;
}
