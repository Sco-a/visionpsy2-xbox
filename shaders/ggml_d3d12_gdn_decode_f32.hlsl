// F32 gated delta net, DECODE step only (n_tokens == 1): the one-token
// recurrence of llama.cpp ggml_compute_forward_gated_delta_net_one_chunk
// (llama.cpp/ggml/src/ggml-cpu/ops.cpp), one workgroup per (head_v, seq).
//
// Layout (llama.cpp/ggml/include/ggml.h, ggml_gated_delta_net):
//   q, k  : [S_k, H_k, 1, n_seqs]   v : [S_v, H_v, 1, n_seqs]
//   g     : [1, H_v, 1, n_seqs] (scalar) or [S_v, H_v, 1, n_seqs] (KDA)
//   beta  : [1, H_v, 1, n_seqs]
//   state : [S_v, S_v, H_v, n_seqs] (s0; internally kept transposed by the
//           CPU reference: row j of the stored matrix is column j of S,
//           ops.cpp:11227-11228 -- this kernel keeps that stored layout)
//   dst   : [S_v*H_v, n_seqs + K*S_v*n_seqs] = scores, then K state
//           snapshots (slot 0 = final state). With one token the CPU writes
//           only slot 0 (target_slot = n_tokens-1-t = 0, ops.cpp:11265),
//           for any K >= 1; this kernel does the same.
//
// Admission (host side, ggml_d3d12.cpp gdn_decode_shape_ok): S_k == S_v ==
// 128 (hard-coded below as GDN_S), H_v % H_k == 0, equal seq counts on all
// inputs (decode ubatches are equal-seqs), every tensor F32 with nb[0] == 4.
// The qwen35 graph feeds the scalar gate (llama.cpp/src/models/qwen35.cpp:390
// reshapes g to [1, H_v, T, B]); the KDA branch is the CPU's vector-gate form
// and is kept so other graphs need no second kernel.
//
// Per token, line by line against the CPU reference:
//   decay    M[j][i] *= exp(g)      ops.cpp:11240 (scalar),
//                                   ops.cpp:11231-11238 (KDA: per-column)
//   delta_j  = (v[j] - sum_i M[j][i]*k[i]) * beta    ops.cpp:11243-11248
//   update   M[j][i] += delta_j * k[i]               ops.cpp:11250-11253
//   out_j    = sum_i M[j][i]*q[i] * (1/sqrt(S_v))    ops.cpp:11255-11260
// Head mapping follows the CPU: head_k = head_v % H_k (ops.cpp:11199-11200);
// the seq ratios rq3/rk3 (ops.cpp:11202-11203) are 1 under the admission.
//
// Thread mapping: thread tid owns column i = tid of the stored state.
// Row j is processed cooperatively -- M[j][tid] loads are coalesced
// (consecutive threads, consecutive addresses), the decayed value stays in
// a register across the delta/update/out phases, and the two row reductions
// use the two-stage [loop] idiom of ggml_d3d12_softmax_f32.hlsl (an fxc
// strided tree reduction is miscompiled on GCN2; see that header). The
// 128x128 state (64 KB) lives in VRAM and is streamed once per group; it is
// NOT staged in groupshared (64 KB exceeds the cs_5_1 groupshared budget).
//
// Traffic per group (one head, one seq): state read 64 KB + state write
// (snapshot slot 0) 64 KB + scores 512 B + q/k/v/g/beta ~1.5 KB.
// Per decode token: 12 layers x 16 heads x 128 KB ~= 25 MB of state traffic
// (128*128*4*2 per head), vs 244 MB of weights streamed per token (~10%).
// At the One S DRAM ceiling (~68 GB/s) the compulsory state traffic is
// ~0.4 ms/token, and the 1 MB/layer state working set is expected to stay
// L2-warm across tokens (expectation, not a guarantee).
//
// Occupancy: [numthreads(128,1,1)], groupshared 516 B (red[128] + s_scalar),
// no loop-carried arrays (estimated < 40 registers/thread). Neither shared
// memory nor registers is the limiter: a decode dispatch has only
// 16 groups (1 seq x 16 heads) for 12 CUs, so the kernel is latency-bound
// by design (6 group barriers per row x 128 rows). The serial per-token
// step is acceptable in decode because the graph itself is serial here:
// token t+1 consumes token t's state (the recurrent CPY chain) and layers
// run in order, so one dispatch per (layer, token) adds no dependency the
// graph does not already have, while removing the CPU scalar scan. Prefill
// (n_tokens > 1) is refused by admission; it needs the chunkwise kernel.
//
// Selftest case this kernel needs (porter): type "gdn_decode", S=128,
// H_v=H_k=16, n_tokens=1, seeded non-zero state, K=1, plus a second row
// with the state viewed at a non-zero slot (stateId != 0: n_seqs=2, seq 1
// with different data) so a hard-coded base-0 state offset fails. Criterion:
// max|gpu-cpu| / max|cpu| over scores + slot-0 snapshot vs the CPU
// ggml_gated_delta_net <= kD3d12SelftestRelTol (1e-5), the existing gate.
// HLSL exp() vs libm expf() may differ by ~1 ulp; the gate is tolerance,
// not bit-identity (docs/visionpsy2-ssm-plan.md, Proof standard).
//
// Root constants b0 (16 dwords, element strides = nb/4):
//   c[0]=asuint(scale), c[1]=H_v, c[2]=H_k, c[3]=n_seqs, c[4]=kda,
//   c[5..6]=q head/seq stride, c[7..8]=k head/seq stride,
//   c[9..10]=v head/seq stride, c[11..12]=g head/seq stride,
//   c[13..14]=beta head/seq stride, c[15]=state seq stride.
// Bindings: t0=q, t1=k, t2=v, t3=g, t4=beta, t5=state, u0=dst.
// Dispatch(H_v * n_seqs, 1, 1); gid.x = seq*H_v + head.

#ifndef NUM_THREADS
#define NUM_THREADS 128
#endif

#define GDN_S 128u

cbuffer Params : register(b0) {
    uint scale_bits;
    uint n_head_v;
    uint n_head_k;
    uint n_seqs;
    uint kda;
    uint q_hstride;
    uint q_sstride;
    uint k_hstride;
    uint k_sstride;
    uint v_hstride;
    uint v_sstride;
    uint g_hstride;
    uint g_sstride;
    uint b_hstride;
    uint b_sstride;
    uint state_sstride;
};

StructuredBuffer<float> Q : register(t0);
StructuredBuffer<float> K : register(t1);
StructuredBuffer<float> V : register(t2);
StructuredBuffer<float> G : register(t3);
StructuredBuffer<float> B : register(t4);
StructuredBuffer<float> S0 : register(t5);
RWStructuredBuffer<float> Y : register(u0);

groupshared float red[NUM_THREADS];
groupshared float s_scalar;

// Sum red[0..127] into s_scalar. Two-stage [loop] reduction (softmax idiom);
// the caller writes red[tid] first and reads s_scalar after the call. The
// separate s_scalar closes the WAR race on red[0] across the two reductions
// of a row: every s_scalar write follows a barrier that all readers of the
// previous value passed after reading it in program order.
void reduce_sum(uint tid) {
    GroupMemoryBarrierWithGroupSync();
    if (tid < 16u) {
        float v = red[tid];
        [loop]
        for (uint j = tid + 16u; j < NUM_THREADS; j += 16u)
            v += red[j];
        red[tid] = v;
    }
    GroupMemoryBarrierWithGroupSync();
    if (tid == 0u) {
        float v = red[0];
        [loop]
        for (uint j = 1u; j < 16u; ++j)
            v += red[j];
        s_scalar = v;
    }
    GroupMemoryBarrierWithGroupSync();
}

[numthreads(NUM_THREADS, 1, 1)]
void CSMain(uint tid : SV_GroupIndex, uint3 gid : SV_GroupID) {
    const uint head = gid.x % n_head_v;
    const uint seq = gid.x / n_head_v;
    const uint head_k = head % n_head_k;
    const float scale = asfloat(scale_bits);

    const uint q_base = seq * q_sstride + head_k * q_hstride;
    const uint k_base = seq * k_sstride + head_k * k_hstride;
    const uint v_base = seq * v_sstride + head * v_hstride;
    const uint g_base = seq * g_sstride + head * g_hstride;
    const uint b_base = seq * b_sstride + head * b_hstride;

    // One token per dispatch: token index 0 in every input (admission).
    const float q_i = Q[q_base + tid];
    const float k_i = K[k_base + tid];
    const float beta = B[b_base];
    float exp_g;
    if (kda != 0u)
        exp_g = exp(G[g_base + tid]); // KDA: M[j][i] *= exp(g[i])
    else
        exp_g = exp(G[g_base]); // scalar: whole state *= exp(g)

    const uint s_base = seq * state_sstride + head * (GDN_S * GDN_S);
    const uint score_base = (seq * n_head_v + head) * GDN_S;
    // attn_score_elems (n_tokens == 1) precedes the K snapshot slots.
    const uint snap_base = GDN_S * n_head_v * n_seqs + (seq * n_head_v + head) * (GDN_S * GDN_S);

    for (uint j = 0u; j < GDN_S; ++j) {
        // Decay (in register; the updated row is stored once, below).
        const float dv = S0[s_base + j * GDN_S + tid] * exp_g;

        // delta_j = (v[j] - sum_i M[j][i]*k[i]) * beta
        red[tid] = dv * k_i;
        reduce_sum(tid);
        const float delta = (V[v_base + j] - s_scalar) * beta;

        // Update: M[j][i] += delta_j * k[i]; write snapshot slot 0.
        const float nv = dv + delta * k_i;
        Y[snap_base + j * GDN_S + tid] = nv;

        // out_j = sum_i M[j][i]*q[i] * scale
        red[tid] = nv * q_i;
        reduce_sum(tid);
        if (tid == j)
            Y[score_base + j] = s_scalar * scale;
    }
}
