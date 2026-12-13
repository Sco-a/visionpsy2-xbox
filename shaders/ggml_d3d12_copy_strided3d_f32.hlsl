// F32 strided copy of a 3D source view into a contiguous destination:
//   dst[tid] = src[i0 + ne0*(i1 + ne1*i2)], tid = i0 + ne0*(i1 + ne1*i2)
// with src address i0*nb0 + i1*nb1 + i2*nb2. Used by GGML_OP_CPY when the
// source is a permute with ne[2] > 1, which is the clip pixel shuffle
// (two CPYs: [3072,32,8] -> [12288,8,8] and [12288,8,8] -> [12288,64] for
// SmolVLM). The destination is a fresh contiguous tensor, so its index is the
// linear one and only the source needs the three strides.
// nb0 is a real stride here, not an assumed 4 bytes: a permuted view can move
// any axis to dim 0. F32 elements keep every nb a multiple of 4, so the float
// strides fit in 32 bits and the loads stay dword aligned.
// Root constants b0: c[0..2] = src ne0/ne1/ne2, c[3..5] = src nb0/nb1/nb2 in
// floats (bytes/4), c[6] = total elements, c[7] = last valid src element
// index. Every load address is clamped: fxc flattens branches and executes
// loads in the untaken ones.
// Dispatch(ceil(total/256), 1, 1). Src is t0, dst is u0.

#ifndef NUM_THREADS
#define NUM_THREADS 256
#endif

cbuffer Params : register(b0) {
    uint ne0;
    uint ne1;
    uint ne2;
    uint nb0;
    uint nb1;
    uint nb2;
    uint total;
    uint src_last;
};

ByteAddressBuffer Src : register(t0);
RWStructuredBuffer<float> Dst : register(u0);

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_DispatchThreadID) {
    if (tid >= total)
        return;
    const uint i0 = tid % ne0;
    const uint rest = tid / ne0;
    const uint i1 = rest % ne1;
    const uint i2 = rest / ne1;
    const uint off = min(i0 * nb0 + i1 * nb1 + i2 * nb2, src_last);
    Dst[tid] = asfloat(Src.Load(off * 4u));
}
