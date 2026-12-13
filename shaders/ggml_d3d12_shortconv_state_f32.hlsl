// C8: second half of the fused shortconv. After the convolution has read the
// state, write the last two b*x values back in ggml's [channel][k] layout.
//
// b0: c[0]=n_embd, c[1]=n_tokens, c[3]=bx token stride (floats),
//     c[4]=bx channel stride (floats), c[6]=state channel stride (floats).
// t0=bx, u1=state. Dispatch(ceil(n_embd/256), 1, 1).
// One thread per channel; no barriers and no stale-slot reads.

#ifndef NUM_THREADS
#define NUM_THREADS 256
#endif

cbuffer Params : register(b0) {
    uint n_embd;
    uint n_tokens;
    uint taps;
    uint bx_tok_stride;
    uint bx_chan_stride;
    uint weight_chan_stride;
    uint state_chan_stride;
    uint pad0;
};

StructuredBuffer<float> Bx : register(t0);
RWByteAddressBuffer State : register(u1);

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    const uint ch = gid.x * NUM_THREADS + tid;
    if (ch >= n_embd)
        return;

    // n_tokens == 1: shift the previous state row into slot 0.
    const uint prev = n_tokens >= 2u ? n_tokens - 2u : 0u;
    const float v0 = n_tokens >= 2u
                         ? Bx[prev * bx_tok_stride + ch * bx_chan_stride]
                         : asfloat(State.Load((ch * state_chan_stride + 1u) * 4u));
    const float v1 = Bx[(n_tokens - 1u) * bx_tok_stride + ch * bx_chan_stride];
    State.Store((ch * state_chan_stride) * 4u, asuint(v0));
    State.Store((ch * state_chan_stride + 1u) * 4u, asuint(v1));
}
