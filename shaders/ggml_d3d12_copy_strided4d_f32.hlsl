// F32 strided copy of a 4D source view into a contiguous destination:
//   dst[tid] = src[i0*nb0 + i1*nb1 + i2*nb2 + i3*nb3]
//   tid = i0 + ne0*(i1 + ne1*(i2 + ne2*i3))
// The destination index enumerates the source dimensions in row-major order.
// Root constants b0: c[0..2] = src ne0/ne1/ne2, c[3..5] = src nb0/nb1/nb2
// in floats, c[6] = total elements, c[7] = last valid src element index,
// c[8] = src nb3 in floats. ne3 is implicit through total.
// Every load is clamped because fxc may execute loads in untaken branches.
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
    uint nb3;
};

ByteAddressBuffer Src : register(t0);
RWStructuredBuffer<float> Dst : register(u0);

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_DispatchThreadID) {
    if (tid >= total)
        return;
    const uint i0 = tid % ne0;
    const uint r1 = tid / ne0;
    const uint i1 = r1 % ne1;
    const uint r2 = r1 / ne1;
    const uint i2 = r2 % ne2;
    const uint i3 = r2 / ne2;
    const uint off = min(i0 * nb0 + i1 * nb1 + i2 * nb2 + i3 * nb3, src_last);
    Dst[tid] = asfloat(Src.Load(off * 4u));
}
