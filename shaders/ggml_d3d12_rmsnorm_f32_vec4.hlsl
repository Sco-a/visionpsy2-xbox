// F32 RMSNorm with FOUR elements per thread through Load4/Store4:
//   y[row*n + i] = x[row*n + i] * rsqrt(sum(x[row]^2)/n + eps) * w[i]
// Same contract as ggml_d3d12_rmsnorm_f32.hlsl: one group per row, 128
// threads (kept at 128 to preserve the proven 128 -> 16 -> 1 [loop] reduction
// of ggml_d3d12_layernorm_f32.hlsl; NUM_THREADS may be overridden down to 16,
// the reduction adapts). Each thread owns 4 consecutive elements per sweep
// (i = 4*tid, step 4*NUM_THREADS) with a scalar tail for n % 4.
//
// Root constants b0 (same 8-dword layout as the scalar kernel):
//   c[0] = n (elements per row), c[1] = rows,
//   c[2] = asuint(eps), c[3] = flags (bit0 fused MUL weight, bit1 fused ADD,
//   bit2 strided X rows), c[4] = s1 (X stride of ne[1] in floats),
//   c[5] = s2 (X stride of ne[2] in floats), c[6] = ne1 (rows per token),
//   c[7] = 0.
// With bit2 set, row decomposes as h = row % ne1, t = row / ne1 and X is read
// at h*s1 + t*s2 + i while Y (and the fused-ADD sum) stay dense at row*n + i.
// Bindings: t0 = X, t1 = W, t2 = B, u0 = Y, u1 = SUM (same as scalar).
// Dispatch(1, rows, 1).
// Load4/Store4 need 16-byte alignment: the host gate requires 16-byte aligned
// tensor bases; the shader additionally checks each row's xbase/ybase (a
// strided row or an n % 4 != 0 row can be unaligned) and falls back to the
// scalar loop for that row. The reduction uses the safe [loop] 128->16->1
// form: fxc /O2 mis-compiles the unrolled tree on GCN2.

#ifndef NUM_THREADS
#define NUM_THREADS 128
#endif

cbuffer Params : register(b0) {
    uint n;
    uint rows;
    uint eps_bits;
    uint flags;
    uint s1;
    uint s2;
    uint ne1r;
    uint pad1;
};

ByteAddressBuffer X : register(t0);
ByteAddressBuffer W : register(t1);
ByteAddressBuffer B : register(t2);
RWByteAddressBuffer Y : register(u0);
RWByteAddressBuffer SUM : register(u1);

groupshared float partial[NUM_THREADS];

// Sum partial[0..NUM_THREADS-1] and write rsqrt(sum/n + eps) to partial[0].
void reduce_scale(uint tid, float eps) {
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
        partial[0] = rsqrt(v / (float)n + eps);
    }
    GroupMemoryBarrierWithGroupSync();
}

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint row = gid.y;
    const uint ybase = row * n;
    const float eps = asfloat(eps_bits);
    const bool has_w = (flags & 1u) != 0u;
    const bool has_add = (flags & 2u) != 0u;
    const bool strided = (flags & 4u) != 0u;
    uint xbase = ybase;
    if (strided && ne1r > 0u)
        xbase = (row % ne1r) * s1 + (row / ne1r) * s2;
    const bool vec = ((xbase & 3u) == 0u) && ((ybase & 3u) == 0u);
    const uint nvec = n & ~3u;

    float sum = 0.0f;
    if (vec) {
        for (uint i = tid * 4u; i < nvec; i += NUM_THREADS * 4u) {
            const float4 x = asfloat(X.Load4((xbase + i) * 4u)) +
                             (has_add ? asfloat(B.Load4((ybase + i) * 4u))
                                      : float4(0.0f, 0.0f, 0.0f, 0.0f));
            sum += x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
        }
        const uint tail = nvec + tid;
        if (tail < n) {
            const float x = asfloat(X.Load((xbase + tail) * 4u)) +
                            (has_add ? asfloat(B.Load((ybase + tail) * 4u)) : 0.0f);
            sum += x * x;
        }
    } else {
        for (uint i = tid; i < n; i += NUM_THREADS) {
            const float x = asfloat(X.Load((xbase + i) * 4u)) +
                            (has_add ? asfloat(B.Load((ybase + i) * 4u)) : 0.0f);
            sum += x * x;
        }
    }
    partial[tid] = sum;
    reduce_scale(tid, eps);
    const float scale = partial[0];

    if (vec) {
        for (uint i = tid * 4u; i < nvec; i += NUM_THREADS * 4u) {
            const float4 x = asfloat(X.Load4((xbase + i) * 4u)) +
                             (has_add ? asfloat(B.Load4((ybase + i) * 4u))
                                      : float4(0.0f, 0.0f, 0.0f, 0.0f));
            if (has_add)
                SUM.Store4((ybase + i) * 4u, asuint(x));
            const float4 w = has_w ? asfloat(W.Load4(i * 4u))
                                   : float4(1.0f, 1.0f, 1.0f, 1.0f);
            Y.Store4((ybase + i) * 4u, asuint(x * scale * w));
        }
        const uint tail = nvec + tid;
        if (tail < n) {
            const float x = asfloat(X.Load((xbase + tail) * 4u)) +
                            (has_add ? asfloat(B.Load((ybase + tail) * 4u)) : 0.0f);
            if (has_add)
                SUM.Store((ybase + tail) * 4u, asuint(x));
            const float w = has_w ? asfloat(W.Load(tail * 4u)) : 1.0f;
            Y.Store((ybase + tail) * 4u, asuint(x * scale * w));
        }
    } else {
        for (uint i = tid; i < n; i += NUM_THREADS) {
            const float x = asfloat(X.Load((xbase + i) * 4u)) +
                            (has_add ? asfloat(B.Load((ybase + i) * 4u)) : 0.0f);
            if (has_add)
                SUM.Store((ybase + i) * 4u, asuint(x));
            const float w = has_w ? asfloat(W.Load(i * 4u)) : 1.0f;
            Y.Store((ybase + i) * 4u, asuint(x * scale * w));
        }
    }
}
