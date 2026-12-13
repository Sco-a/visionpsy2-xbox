// C8: strided F32 copies that used to split the ggml graph: GGML_OP_CPY (state
// snapshots) and GGML_OP_CONCAT(dim 0) (shortconv state + bx). One thread copies
// one F32; ne[2]/ne[3] == 1 on the One S LFM2.5 path. All loads are clamped to
// valid addresses: fxc flattens branches and executes loads in untaken ones.
//
// COPY_MODE 0 (CPY):   b0 = [total, ne0, ne1, 0, src nb1/4, 0, 0, 0]
//                     src offset = (i % ne0) + (i / ne0) * src_nb1; dst = i.
// COPY_MODE 1 (CONCAT): b0 = [total, dst ne0, dst ne1, split,
//                             src0 nb1/4, 0, src1 nb0/4, src1 nb1/4]
//                     i < split reads src0, else src1; dst = i.
// Dispatch(ceil(total/256), 1, 1). Src0 is t0, src1 is t1, dst is u0.

#ifndef NUM_THREADS
#define NUM_THREADS 256
#endif
#ifndef COPY_MODE
#define COPY_MODE 0
#endif

cbuffer Params : register(b0) {
    uint total;
    uint ne0;
    uint ne1;
    uint split;
    uint src0_nb1;
    uint src0_nb2;
    uint src1_nb0;
    uint src1_nb1;
};

ByteAddressBuffer Src0 : register(t0);
ByteAddressBuffer Src1 : register(t1);
RWStructuredBuffer<float> Dst : register(u0);

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_DispatchThreadID) {
    if (tid >= total)
        return;
    const uint i0 = tid % ne0;
    const uint i1 = tid / ne0; // ne[2] == 1
#if COPY_MODE == 0
    const uint src = min(i0 + i1 * src0_nb1, total - 1u);
    Dst[tid] = asfloat(Src0.Load(src * 4u));
#else
    const uint from_first = i0 < split ? 1u : 0u;
    const uint s0 = min(i0, split - 1u) + i1 * src0_nb1;
    const uint s1 = (i0 - split * (1u - from_first)) * src1_nb0 + i1 * src1_nb1;
    const uint src = from_first ? s0 : s1;
    Dst[tid] = from_first ? asfloat(Src0.Load(src * 4u)) : asfloat(Src1.Load(src * 4u));
#endif
}
