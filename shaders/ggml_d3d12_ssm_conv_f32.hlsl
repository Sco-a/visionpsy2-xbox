// F32 ggml_ssm_conv: y[chan, token, seq] = sum_k X[token+k, chan, seq] *
// K[k, chan]. Matches llama.cpp ggml_compute_forward_ssm_conv_f32: src0 is
// [d_conv - 1 + n_tokens, d_inner, n_seqs], so the per-channel stride is
// ncs = d_conv + n_tokens - 1 and the sliding window starts at `token`.
// src1 is [d_conv, d_inner]; dst is [d_inner, n_tokens, n_seqs].
// Root constants b0: c[0]=d_conv, c[1]=n_embd (d_inner), c[2]=n_tokens,
// c[3]=n_seqs. Dispatch(ceil(n_embd*n_tokens*n_seqs / 128), 1, 1).

#ifndef NUM_THREADS
#define NUM_THREADS 128
#endif

cbuffer Params : register(b0) {
    uint d_conv;
    uint n_embd;
    uint n_tokens;
    uint n_seqs;
    uint flags;
};

StructuredBuffer<float> X : register(t0);
StructuredBuffer<float> K : register(t1);
RWStructuredBuffer<float> Y : register(u0);

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_DispatchThreadID) {
    const uint total = n_embd * n_tokens * n_seqs;
    if (tid >= total)
        return;

    const uint chan = tid % n_embd;
    const uint q = tid / n_embd;
    const uint token = q % n_tokens;
    const uint seq = q / n_tokens;
    const uint ncs = d_conv + n_tokens - 1u;
    const uint xb = seq * n_embd * ncs + chan * ncs + token;
    const uint kb = chan * d_conv;

    float sum = 0.0f;
    [loop]
    for (uint k = 0u; k < d_conv; ++k)
        sum += X[xb + k] * K[kb + k];
    if ((flags & 1u) != 0u)
        sum = sum / (1.0f + exp(-sum));
    Y[tid] = sum;
}
