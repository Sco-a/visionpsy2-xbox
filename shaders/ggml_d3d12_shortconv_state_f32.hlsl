// C8: second half of the fused shortconv. After the convolution has read the
// state, write the last taps-1 b*x values back in ggml's [channel][k] layout.
//
// b0: c[0]=n_embd, c[1]=n_tokens, c[2]=taps, c[3]=bx token stride (floats),
//     c[4]=bx channel stride (floats), c[6]=state channel stride (floats).
// t0=bx, t1=old state (read), u1=new state (write). Dispatch(ceil(n_embd/256), 1, 1).
// One thread per channel; no barriers and no stale-slot reads. In the direct
// pattern t1 and u1 are the same tensor; in the build_rs pattern t1 is the
// GET_ROWS temporary and u1 is the persistent cache slot.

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
ByteAddressBuffer StateR : register(t1);
RWByteAddressBuffer State : register(u1);

[numthreads(NUM_THREADS, 1, 1)] void CSMain(uint tid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    const uint ch = gid.x * NUM_THREADS + tid;
    if (ch >= n_embd)
        return;

    // New state = last taps-1 rows of the virtual concat [old state; bx]:
    // slot s reads concat coord ci = n_tokens + s. ci > s, so no slot read
    // here was written by this thread earlier in the loop. For taps == 3
    // this is the old two-slot write (T == 1: state[1], bx[0]; T >= 2:
    // bx[T-2], bx[T-1]).
    [loop] for (uint s = 0u; s < taps - 1u; ++s) {
        const int ci = int(n_tokens) + int(s);
        // fxc may flatten the select and evaluate both loads. Clamp both
        // indices so the unselected side is also in bounds.
        const uint state_i = uint(clamp(ci, 0, int(taps - 2u)));
        const uint bx_i = uint(clamp(ci - int(taps - 1u), 0, int(n_tokens) - 1));
        const float v = ci < int(taps - 1u)
                            ? asfloat(StateR.Load((ch * state_chan_stride + state_i) * 4u))
                            : Bx[bx_i * bx_tok_stride + ch * bx_chan_stride];
        State.Store((ch * state_chan_stride + s) * 4u, asuint(v));
    }
}
