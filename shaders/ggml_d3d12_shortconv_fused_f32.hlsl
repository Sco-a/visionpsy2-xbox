// C8: fused shortconv (ggml path; LFM2 taps=3, qwen35 taps=4). Reads b*x and
// the recurrent state directly: no CONCAT and no state CPY in the hot path.
// State stays in the ggml [channel][k] layout (k + ch*(taps-1)), with taps-1
// state rows; Pithos' [k][D] layout is deliberately NOT used here.
//
// b0: c[0]=n_embd, c[1]=n_tokens, c[2]=taps, c[3]=bx token stride (floats),
//     c[4]=bx channel stride (floats), c[5]=weight channel stride (floats),
//     c[6]=state channel stride (floats, = taps-1), c[7]=0.
// t0=bx [n_tokens, n_embd], t1=conv weight [taps, n_embd], u0=conv_out
// [n_embd, n_tokens], u1=state (read here, written by shortconv_state).
// Dispatch(ceil(n_embd/256), n_tokens, 1). One thread per (channel, token).
// All addresses are clamped before the load: fxc flattens branches.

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
StructuredBuffer<float> Weight : register(t1);
RWStructuredBuffer<float> Y : register(u0);
RWByteAddressBuffer State : register(u1);

[numthreads(NUM_THREADS, 1, 1)] void CSMain(uint tid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    const uint ch = gid.x * NUM_THREADS + tid;
    const uint token = gid.y;
    if (ch >= n_embd || token >= n_tokens)
        return;

    float sum = 0.0f;
    [loop] for (uint k = 0u; k < taps; ++k) {
        // X[t + k] lives in the state when t+k < taps-1, in bx otherwise.
        const int xi = int(token) + int(k) - int(taps - 1u);
        const uint sidx = uint(clamp(xi + int(taps - 1u), 0, int(taps - 2u))); // slot = token+k
        const uint bidx = uint(clamp(xi, 0, int(n_tokens) - 1)); // bx idx = token+k-(taps-1)
        const float vs = asfloat(State.Load((ch * state_chan_stride + sidx) * 4u));
        const float vb = Bx[bidx * bx_tok_stride + ch * bx_chan_stride];
        const float x = xi < 0 ? vs : vb;
        sum += Weight[ch * weight_chan_stride + k] * x;
    }
    Y[token * n_embd + ch] = sum;
}
