// C8 v2: fused shortconv with a token window per thread. Same contract as
// ggml_d3d12_shortconv_fused_f32.hlsl (reads b*x and the recurrent state
// directly, no CONCAT and no state CPY in the hot path; state stays in the
// ggml [channel][k] layout, k + ch*(taps-1), with taps-1 state rows), so it is
// a drop-in replacement for elem 12 with a different dispatch and one flag.
//
// Why: the v1 thread computes one (channel, token) and reloads each b*x
// element once per tap (taps loads per output). Here one thread computes
// TOKENS_PER_THREAD consecutive tokens of one channel: the b*x window
// [t0-(taps-1), t0+TOKENS_PER_THREAD) is loaded once into registers and reused
// by every tap, so b*x is read (TOKENS_PER_THREAD + taps - 1)/TOKENS_PER_THREAD
// times per element instead of taps times (1.75x vs 4x at taps=4, TPT=4).
// The per-output accumulation order is unchanged (k ascending, one scalar
// accumulator), so taps=4 is bit-identical to v1 (float32 simulation:
// taps 2/3/4 x T {1,2,5,17,64,307} x TPT {1,2,4,8}, ALL OK).
//
// b0: c[0]=n_embd, c[1]=n_tokens, c[2]=taps, c[3]=bx token stride (floats),
//     c[4]=bx channel stride (floats), c[5]=weight channel stride (floats),
//     c[6]=state channel stride (floats, = taps-1),
//     c[7]=flags (bit0: write SiLU(sum) instead of sum; the planner then skips
//                  the UNARY:conv_output_silu node and binds u0 to its output).
// t0=bx [n_tokens, n_embd], t1=conv weight [taps, n_embd], u0=conv_out
// [n_embd, n_tokens], u1=state (read here, written by shortconv_state).
// Dispatch(ceil(n_embd/NUM_THREADS), ceil(n_tokens/TOKENS_PER_THREAD), 1).
// One thread per (channel, token window). Every array index below is a
// compile-time constant after unrolling, so nothing spills to local memory.
// All addresses are clamped before the load: fxc flattens branches.

#ifndef NUM_THREADS
    #define NUM_THREADS 256
#endif
#ifndef TOKENS_PER_THREAD
    #define TOKENS_PER_THREAD 4
#endif
#define TAPS_MAX 4
#define WINDOW_MAX (TOKENS_PER_THREAD + TAPS_MAX - 1)

cbuffer Params : register(b0) {
    uint n_embd;
    uint n_tokens;
    uint taps;
    uint bx_tok_stride;
    uint bx_chan_stride;
    uint weight_chan_stride;
    uint state_chan_stride;
    uint flags;
};

StructuredBuffer<float> Bx : register(t0);
StructuredBuffer<float> Weight : register(t1);
RWStructuredBuffer<float> Y : register(u0);
RWByteAddressBuffer State : register(u1);

[numthreads(NUM_THREADS, 1, 1)] void CSMain(uint tid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    const uint ch = gid.x * NUM_THREADS + tid;
    const uint t0 = gid.y * TOKENS_PER_THREAD;
    if (ch >= n_embd || t0 >= n_tokens)
        return;

    // Conv weights for this channel (taps <= 4; the unused ones are 0 so the
    // unrolled sum below keeps the exact k-ascending order of v1).
    float w[TAPS_MAX];
    [unroll] for (uint k = 0u; k < TAPS_MAX; ++k)
        w[k] = k < taps ? Weight[ch * weight_chan_stride + k] : 0.0f;

    // Old state slots for this channel. Only the first taps-1 window positions
    // (ti = t0 + wi - (taps-1) < 0, i.e. the t0 == 0 group) can read them, so
    // three scalar loads cover every window; the guards keep taps < 4 in
    // bounds and the unrolled window below uses constant indices only.
    const uint sbase = ch * state_chan_stride;
    float st0 = 0.0f, st1 = 0.0f, st2 = 0.0f;
    if (taps > 1u)
        st0 = asfloat(State.Load((sbase + 0u) * 4u));
    if (taps > 2u)
        st1 = asfloat(State.Load((sbase + 1u) * 4u));
    if (taps > 3u)
        st2 = asfloat(State.Load((sbase + 2u) * 4u));

    // Window of b*x values, index wi covers token t0 - (taps-1) + wi.
    const uint bxbase = ch * bx_chan_stride;
    const bool first = t0 == 0u; // the only group that reads the state
    float win[WINDOW_MAX];
    [unroll] for (uint wi = 0u; wi < WINDOW_MAX; ++wi) {
        const int ti = int(t0) + int(wi) - int(taps - 1u);
        const uint bidx = uint(clamp(ti, 0, int(n_tokens) - 1));
        float x = Bx[bidx * bx_tok_stride + bxbase];
        if (first && wi < taps - 1u)
            x = wi == 0u ? st0 : (wi == 1u ? st1 : st2);
        win[wi] = x;
    }

    const bool silu = (flags & 1u) != 0u;
    [unroll] for (uint t = 0u; t < TOKENS_PER_THREAD; ++t) {
        const uint tok = t0 + t;
        if (tok >= n_tokens)
            break;
        float sum = 0.0f;
        [unroll] for (uint k = 0u; k < TAPS_MAX; ++k)
            sum += w[k] * win[t + k];
        Y[tok * n_embd + ch] = silu ? sum / (1.0f + exp(-sum)) : sum;
    }
}
