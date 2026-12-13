// GGML_OP_SET_ROWS into a q8_0 KV cache. Two 32-element blocks (68 B) per
// thread so the 34 B block stride never makes two threads share a dword:
// block0 = [d0:2][qs0:32], block1 = [d1:2][qs1:32]; the pair is 17 dwords and
// 68 is 4-byte aligned, so every store is aligned and race-free.
//
// b0: c[0]=total threads (rows * nc/64), c[1]=pairs per row (nc/64),
//     c[2]=src row (floats), c[3]=id bytes (4 or 8), c[4]=dst row (dwords,
//     the SET_ROWS c[4] the F16 kernel already receives),
//     c[5..7]=0. Dispatch(ceil(total/256), 1, 1).

#ifndef NUM_THREADS
#define NUM_THREADS 256
#endif

cbuffer Params : register(b0) {
    uint total;
    uint pairs;
    uint src_row;
    uint id_bytes;
    uint dst_row;
    uint pad0;
    uint pad1;
    uint pad2;
};

ByteAddressBuffer Src : register(t0);
ByteAddressBuffer Ids : register(t1);
RWByteAddressBuffer Dst : register(u0);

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

// roundf(): half away from zero, like ggml's quantize_row_q8_0_ref.
int q8_round(float v) {
    return int(v + (v >= 0.0f ? 0.5f : -0.5f));
}

uint q8_byte(float x, float id) {
    return uint(max(-127, min(127, q8_round(x * id))) & 0xff);
}

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_DispatchThreadID) {
    if (tid >= total)
        return;
    const uint row = tid / pairs;
    const uint pair = tid % pairs;
    const uint slot = Ids.Load(row * id_bytes);
    const uint src = row * src_row * 4u + pair * 256u;
    const uint dst = slot * dst_row * 4u + pair * 68u;

    float x[32];
    [unroll]
    for (uint i = 0u; i < 8u; ++i) {
        const uint4 v = Src.Load4(src + i * 16u);
        x[i * 4u + 0u] = asfloat(v.x);
        x[i * 4u + 1u] = asfloat(v.y);
        x[i * 4u + 2u] = asfloat(v.z);
        x[i * 4u + 3u] = asfloat(v.w);
    }
    float amax = 0.0f;
    [unroll]
    for (uint j = 0u; j < 32u; ++j)
        amax = max(amax, abs(x[j]));
    const float d0 = amax / 127.0f;
    const float id0 = d0 != 0.0f ? 1.0f / d0 : 0.0f;

    // dword 0 = d0 | qs0[0] | qs0[1]<<16; dwords 1..7 = qs0[2..29].
    Dst.Store(dst, f32_to_h16_rne(d0) | (q8_byte(x[0], id0) << 16) |
                       (q8_byte(x[1], id0) << 24));
    [unroll]
    for (uint w = 0u; w < 7u; ++w) {
        const uint b = 2u + w * 4u;
        Dst.Store(dst + 4u + w * 4u,
                  q8_byte(x[b], id0) | (q8_byte(x[b + 1u], id0) << 8) |
                      (q8_byte(x[b + 2u], id0) << 16) | (q8_byte(x[b + 3u], id0) << 24));
    }
    const uint q30 = q8_byte(x[30], id0);
    const uint q31 = q8_byte(x[31], id0);

    // Block 1: bytes 34..67. dword 8 mixes qs0[30..31] and d1.
    [unroll]
    for (uint i1 = 0u; i1 < 8u; ++i1) {
        const uint4 v = Src.Load4(src + 128u + i1 * 16u);
        x[i1 * 4u + 0u] = asfloat(v.x);
        x[i1 * 4u + 1u] = asfloat(v.y);
        x[i1 * 4u + 2u] = asfloat(v.z);
        x[i1 * 4u + 3u] = asfloat(v.w);
    }
    amax = 0.0f;
    [unroll]
    for (uint j1 = 0u; j1 < 32u; ++j1)
        amax = max(amax, abs(x[j1]));
    const float d1 = amax / 127.0f;
    const float id1 = d1 != 0.0f ? 1.0f / d1 : 0.0f;

    Dst.Store(dst + 32u, q30 | (q31 << 8) | (f32_to_h16_rne(d1) << 16));
    // dwords 9..16 = qs1[0..31].
    [unroll]
    for (uint w1 = 0u; w1 < 8u; ++w1) {
        const uint b = w1 * 4u;
        Dst.Store(dst + 36u + w1 * 4u,
                  q8_byte(x[b], id1) | (q8_byte(x[b + 1u], id1) << 8) |
                      (q8_byte(x[b + 2u], id1) << 16) | (q8_byte(x[b + 3u], id1) << 24));
    }
}
