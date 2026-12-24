// C8: GGML_OP_SET_ROWS with an F32 destination (mixed image embeddings).
// One thread copies one F32, so the operation is bit-exact and needs no
// rounding. Src is F32 with contiguous rows, Ids is I32/I64 (the low word is
// the destination slot), and Dst is the F32 embedding tensor.
//
// b0: c[0]=total threads (rows * nc), c[1]=nc, c[2]=src row (floats),
//     c[3]=id bytes (4 or 8), c[4]=dst row (floats), c[5..7]=0.
// Dispatch(ceil(total/256), 1, 1).

#ifndef NUM_THREADS
#define NUM_THREADS 256
#endif

cbuffer Params : register(b0) {
    uint total;
    uint nc;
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

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_DispatchThreadID) {
    if (tid >= total)
        return;
    const uint row = tid / nc;
    const uint i = tid % nc;
    const uint slot = Ids.Load(row * id_bytes); // low word of I32/I64
    const uint src_word = (row * src_row + i) * 4u;
    Dst.Store((slot * dst_row + i) * 4u, Src.Load(src_word));
}
