#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Verify a d3d12be-result.csv against the requested console selftest profile."""

import argparse
import csv
import math
import re
import sys
from datetime import datetime
from pathlib import Path

FIELDS = "type n k ncols rel_err gpu_ms packed_gbs ok d3d12_ran host date error".split()
# run_d3d12_selftest's producer contract. The CSV type includes the operation
# (bare quant names are MUL_MAT) and, for RoPE, the mode and staged variant.
DECODE = {
    "q4_0": [(8192, 2048), (2048, 8192)],
    "q4_k": [(11008, 2048), (2048, 11008)],
    "q6_k": [(2048, 11008), (65536, 1024)],
    "q5_k": [(11008, 2048), (2048, 11008)],
    "iq4_xs": [(2048, 2048)],
    "iq3_xxs": [(2048, 2048), (3, 256)],
}
BIAS = ("add_f32", 129, 0, 2)
ROPE = [(mode + suffix, 128, heads, cols) for mode in ("rope_neox", "rope_norm")
        for suffix, heads, cols in (("", 16, 1), ("", 2, 1), ("", 2, 512),
                                    ("_staged", 16, 7), ("", 4, 3))]
UNAVAILABLE = re.compile(r"^\[xllama\] d3d12: optional (q5_k|iq4_xs|iq3_xxs) "
                         r"t(?:64|128) pipeline unavailable: .+ — type stays on CPU$", re.M)
# Ministral 3B Q4_K shapes added to the selftest after the 2026-11-24 receipts.
# They are validated when present but not required, so historical receipts
# (and devices running an older build) still pass the same gate.
MINISTRAL = {
    ("q4_k", 3072, 3072, 1),
    ("q4_k", 9216, 3072, 1),
    ("q4_k", 3072, 9216, 1),
    ("q4_k", 3072, 3072, 31),
    ("q4_k", 9216, 3072, 31),
    ("q4_k", 3072, 3072, 64),
}
# Prefill profile: ncols=256 GEMM rows in the Ministral production shapes
# plus the generic N>1 flash_attn row. Optional (in EXTRA) for receipts
# predating them; --require-prefill makes the set required. The flash_attn
# row encodes n=dk, k=n_head, ncols=n_tokens; dk=128, n_head_kv=8, causal
# mask and n_kv == n_tokens are fixed by the case contract (ggml_d3d12.cpp).
PREFILL = {
    ("q4_k", 3072, 3072, 256),
    ("q4_k", 9216, 3072, 256),
    ("q4_k", 3072, 9216, 256),
    ("flash_attn", 128, 32, 256),
}
# Optional kernels the full selftest emits when their PSOs exist.  They are
# validated when present, like MINISTRAL, so older receipts stay valid.
EXTRA = MINISTRAL | PREFILL | {
    ("bcast", 576, 64, 1),
    ("bcast", 768, 1024, 1),
    # Production broadcast buffer pairs: weights read, staged CPU input, ADD.
    ("bcast_w", 3072, 1, 1),
    ("bcast_w", 1152, 1024, 1),
    ("bcast_cpu", 3072, 1, 1),
    # The text tail: both operands staged from D3D12_Host, output aliasing the
    # first input (gallocr reuses the norm buffer).
    ("bcast_inplace", 3072, 1, 1),
    ("bcast_add", 1152, 1024, 1),
    ("bcast_add_w", 1152, 1024, 1),
    ("bcast_add_cpu", 3072, 1, 1),
    ("upscale", 16, 16, 1152),
    # Narrow 8/16-column tiles for speculative verify and short prefill.
    ("q4_k", 3072, 3072, 8),
    ("q4_k", 3072, 3072, 16),
    ("q4_k", 9216, 3072, 8),
    ("q4_k", 9216, 3072, 16),
    ("q6_k", 9216, 3072, 8),
    ("q6_k", 9216, 3072, 16),
    ("q6_k", 3072, 9216, 31),
    # VisionPsy2 LM tile-64 GEMM shapes at the single-batch prefill width
    # (304 = 4*64 + 48 padded): porteiro for the Q6_K interleaved miolo
    # and, in the same shapes, for the Q4_K Load4 activation fill.
    ("q6_k", 6144, 1024, 304),
    ("q6_k", 2048, 1024, 304),
    ("q6_k", 1024, 2048, 304),
    ("q6_k", 4096, 1024, 304),
    ("q6_k", 512, 1024, 304),
    ("q4_k", 6144, 1024, 304),
    ("q4_k", 2048, 1024, 304),
    ("q4_k", 1024, 2048, 304),
    ("q4_k", 4096, 1024, 304),
    ("q4_k", 512, 1024, 304),
    # Vision LLM shapes, emitted when d3d12-vision=1: Q8_0 K=576 (64-element
    # tail) and F16 K=4304 (16-element tail), MMV and GEMM widths.
    ("q8_0", 576, 576, 1),
    ("q8_0", 576, 576, 8),
    ("q8_0", 576, 576, 16),
    ("q8_0", 576, 576, 24),
    ("q8_0", 576, 576, 64),
    ("q8_0", 192, 576, 1),
    ("q8_0", 1536, 576, 64),
    ("q8_0", 576, 1536, 1),
    ("q8_0", 49280, 576, 1),
    ("f16", 1152, 4304, 1),
    ("f16", 1152, 4304, 64),
    # GDN chunkwise prefill case, emitted only with d3d12-gdn-prefill.txt and
    # the PSO ready. Encodes n=S, k=Hv, ncols=T (run_gdn_prefill_case in
    # ggml_d3d12.cpp). Optional: receipts without the knob stay valid.
    ("gdn_prefill", 128, 16, 256),
    # Fused shortconv cases (elem 12/13), emitted only with
    # d3d12-shortconv-fused.txt=1 (plus kv-ops/ssmconv) and both PSOs ready.
    # Encode n=C, k=taps, ncols=T of the first block; a chained T=1 decode
    # block over the same state adds one token (run_shortconv_fused_case in
    # ggml_d3d12.cpp). Optional like gdn_prefill; tolerance 1e-4 below.
    ("shortconv_fused", 256, 3, 1),
    ("shortconv_fused", 256, 3, 2),
    ("shortconv_fused", 256, 3, 304),
    ("shortconv_fused", 256, 4, 1),
    ("shortconv_fused", 256, 4, 2),
    ("shortconv_fused", 256, 4, 304),
    # Fused shortconv over the production build_rs pattern (elem 12/13
    # reading the GET_ROWS temporary and writing the persistent slot),
    # emitted only with the same knobs as shortconv_fused plus the F32
    # GET_ROWS and FILL kernels ready (run_shortconv_fused_rs_case in
    # ggml_d3d12.cpp). Encodes n=C, k=taps, ncols=T of the first block; a
    # chained T=1 block gathers the line the first block wrote. Optional
    # like the other rows; tolerance 1e-4 below.
    ("shortconv_fused_rs", 256, 3, 1),
    ("shortconv_fused_rs", 256, 3, 2),
    ("shortconv_fused_rs", 256, 3, 304),
    ("shortconv_fused_rs", 256, 4, 1),
    ("shortconv_fused_rs", 256, 4, 2),
    ("shortconv_fused_rs", 256, 4, 304),
    # GDN decode cases (elem 21 v2 at T=1), emitted only with
    # d3d12-gdn-decode.txt on and the v2 PSO ready. Encode n=S, k=Hv,
    # ncols=T: B=1 production shape, B=2 distinct state per sequence, and
    # the chaining case (256 prefill steps + 8 decode steps = 264) over one
    # shared state tensor. Optional like gdn_prefill.
    ("gdn_decode", 128, 16, 1),
    ("gdn_decode_b2", 128, 16, 1),
    ("gdn_decode_chain", 128, 16, 264),
    # dk=256 FA (VisionPsy2 LM attention): encodes n=dk, k=n_head,
    # ncols=tokens with n_kv == n_tokens and a causal mask, per the case
    # contract in ggml_d3d12.cpp. Optional like the other vision rows.
    ("flash_attn_d256", 256, 8, 64),
    ("flash_attn_d256", 256, 8, 304),
    # SOFTPLUS unary case (elem 22), emitted when its PSO exists. Encodes
    # n=width, k=0, ncols=columns (run_softplus_case in ggml_d3d12.cpp).
    ("softplus", 257, 0, 2),
    # SIGMOID unary case (elem 23), emitted when its PSO exists. Encodes
    # n=width, k=0, ncols=columns (run_sigmoid_case in ggml_d3d12.cpp).
    ("sigmoid", 257, 0, 2),
    # SCALE unary case (elem 25), emitted when its PSO exists. Encodes
    # n=width, k=0, ncols=columns (run_scale_case in ggml_d3d12.cpp); the
    # chained GDN-l2 shape encodes n=ne0, k=ne1, ncols=ne2 (rms_norm over a
    # strided 4D view, then scale 1/sqrt(ne0)). Optional like the other rows.
    ("scale", 257, 0, 2),
    ("scale_gdn", 128, 16, 64),
    # FILL cases (elem 27), emitted when its PSO exists. The dense case
    # encodes n=width, k=0, ncols=columns (run_fill_case in ggml_d3d12.cpp);
    # the cache case encodes n=ne0, k=ne1, ncols=ne2 at the production
    # cache_s shape. A constant write is bit-exact, so these rows keep the
    # default tolerance 0 (not in the 1e-4 tuple below). Optional like the
    # other rows.
    ("fill", 257, 0, 2),
    ("fill_cache", 128, 16, 64),
    # Zero-element CPY + FILL case (build_rs pattern at n_rs == n_seqs),
    # emitted when kv-ops and the FILL PSO are ready. Encodes n=ne0,
    # k=ne1 (0), ncols=0 (run_zero_elem_case in ggml_d3d12.cpp). No
    # element is compared, so the row keeps rel_err 0 (default
    # tolerance). Optional like the other rows.
    ("cpy_fill_zero", 128, 0, 0),
    # H27 half2 probe (elem 26), emitted when both probe PSOs exist. Encodes
    # n=k=ncols=1 by convention (no tensor shape; the measurement travels in
    # the error/note field as f32_ms/half2_ms/ratio, like the RoPE rows carry
    # their comparison). Optional like the other rows.
    ("half2_probe", 1, 1, 1),
    # H60 decisive experiment (elem 30, H56 sec.5.1), emitted when all three
    # ldsprobe PSOs exist. Encodes n=k=ncols=1 by convention (no tensor
    # shape; the measurement travels in the error/note field as
    # reg_ms/ldsh_ms/ldsu_ms/tf_reg/tf_ldsh/tf_ldsu). Optional like the other
    # rows: receipts without the PSOs stay valid.
    ("half2_ldsprobe", 1, 1, 1),
    # H34 packed GEMM cases (elem 28), emitted when the gemm_f16packed PSO
    # exists (elementwise block at init). Encode n, k, ncols of the 7 real
    # tower shapes; the success note carries tflops=..., re-derived from
    # gpu_ms below. Tolerance is 3e-3 (half2 accumulation over F16-rounded
    # operands), not the 1e-4 of the other vision rows. Optional like the
    # other rows: receipts without the PSO stay valid.
    ("gemm_f16packed", 2304, 768, 1024),
    ("gemm_f16packed", 768, 768, 1024),
    ("gemm_f16packed", 3072, 768, 1024),
    ("gemm_f16packed", 768, 3072, 1024),
    ("gemm_f16packed", 3072, 3072, 256),
    ("gemm_f16packed", 1024, 3072, 256),
    ("gemm_f16packed", 2304, 768, 256),
    # H36 register-fragment GEMM cases (elem 29), emitted when the
    # gemm_f16reg PSO exists (elementwise block at init). Same 7 tower
    # shapes, same 3e-3 tolerance and tflops note as gemm_f16packed above:
    # see the shared branch in verify().
    ("gemm_f16reg", 2304, 768, 1024),
    ("gemm_f16reg", 768, 768, 1024),
    ("gemm_f16reg", 3072, 768, 1024),
    ("gemm_f16reg", 768, 3072, 1024),
    ("gemm_f16reg", 3072, 3072, 256),
    ("gemm_f16reg", 1024, 3072, 256),
    ("gemm_f16reg", 2304, 768, 256),
    # H65 geometry-2 packed GEMM cases (elem 31), emitted when the
    # gemm_f16lds2 PSO exists (elementwise block at init). Same 7 tower
    # shapes, same 3e-3 tolerance and tflops note as gemm_f16packed above:
    # see the shared branch in verify().
    ("gemm_f16lds2", 2304, 768, 1024),
    ("gemm_f16lds2", 768, 768, 1024),
    ("gemm_f16lds2", 3072, 768, 1024),
    ("gemm_f16lds2", 768, 3072, 1024),
    ("gemm_f16lds2", 3072, 3072, 256),
    ("gemm_f16lds2", 1024, 3072, 256),
    ("gemm_f16lds2", 2304, 768, 256),
    # RMS_NORM cases (elem 1), emitted when the rmsnorm PSO exists. Encode
    # n=ne0, k=ne1, ncols=ne2 (run_rmsnorm_case in ggml_d3d12.cpp): dense
    # fused, Q+gate strided fused at prefill (304) and decode (1), the
    # strided unfused generic dispatch, and the GDN-like 4D strided view
    # (128, 16, 64). Optional like the other rows.
    ("rmsnorm", 256, 8, 304),
    ("rmsnorm_strided", 256, 8, 304),
    ("rmsnorm_strided", 256, 8, 1),
    ("rmsnorm_strided_unfused", 256, 8, 304),
    ("rmsnorm_strided", 128, 16, 64),
    # ROPE VISION case (mode 24), emitted when the rope_vision PSO exists.
    # Encodes n=d_head, k=heads, ncols=tokens (run_rope_vision_case).
    ("rope_vision", 64, 12, 1024),
    # ROPE MROPE (8) LM cases, emitted when the rope_mrope PSO exists.
    # Encodes n=dk, k=heads, ncols=tokens (run_rope_mrope_case).
    ("rope_mrope", 256, 8, 64),
    ("rope_mrope", 256, 8, 304),
    # ROPE IMROPE (40) upstream Qwen3.5 shape (n_dims=64 over dk=256).
    ("rope_imrope", 256, 8, 304),
    # IM2COL patch-embed variant case (F16 kernel -> F32 output), emitted
    # when its PSO exists. Encodes n=IW, k=IH, ncols=IC at 512x512
    # (run_im2col_patch_case in ggml_d3d12.cpp). The copy is bit-exact.
    ("im2col_patch", 512, 512, 3),
    # Swapped F32X case (ggml_conv_2d order): F32 activation [K, ncols] is
    # src[0], F16 kernel [K, OC] is src[1]. Encodes n=OC, k=K, ncols=patches
    # (run_swapped_f16_case in ggml_d3d12.cpp). Optional like the other
    # vision rows: validated when present, absent on older receipts.
    ("f16_swapped", 768, 768, 1024),
    # Tower-shape Q8_0 GEMM cases (64-column tile, K=768/3072), emitted
    # under vision+f32x like the other q8_0 rows. The @1024 rows are the
    # production column count; the 65-row row is the ragged clamp case.
    ("q8_0", 2304, 768, 256),
    ("q8_0", 3072, 768, 256),
    ("q8_0", 768, 3072, 256),
    ("q8_0", 3072, 3072, 64),
    ("q8_0", 768, 768, 1024),
    ("q8_0", 2304, 768, 1024),
    ("q8_0", 768, 3072, 1024),
    ("q8_0", 3072, 768, 1024),
    ("q8_0", 65, 768, 64),
    # Tower flash-attention case (dk=64 F16 path with CAST), emitted when the
    # FA and cast PSOs exist. Encodes n=dk, k=heads, ncols=tokens.
    ("flash_attn_tower", 64, 12, 1024),
    # GET_ROWS Q4_K case (VisionPsy2 tied token_embd, H30), emitted only when
    # the Q4_K GET_ROWS PSO exists. Encodes n=vocab rows, k=K, ncols=ids; the
    # copy is bit-exact like get_rows_q6_k (tolerance 0 below). Optional like
    # the other rows: receipts without the PSO stay valid.
    ("get_rows_q4_k", 65536, 1024, 6),
    # GET_ROWS F32 reading rows from the D3D12 KV buffer (H86: the LM
    # cache_r/cache_s islands). Bit-exact like the other get_rows rows.
    ("get_rows_kv", 2048, 1024, 6),
}


def inventory(unavailable, bias, rope, prefill=False):
    expected = {("get_rows_q6_k", 151936, 2048, 6), ("get_rows_q6_k", 65536, 1024, 6)}
    for quant, shapes in DECODE.items():
        if quant in unavailable:
            continue
        expected.update((quant, n, k, 1) for n, k in shapes)
        for cols in ((7,) if quant == "iq3_xxs" else (7, 512)):
            expected.add((quant, 1024, 1024, cols))
    if bias:
        expected.add(BIAS)
    if rope:
        expected.update(ROPE)
    if prefill:
        expected.update(PREFILL)
    return expected


def verify(stream, log="", bias=False, rope=False, allow_unavailable=False, device="series-s",
           allow_rope=False, prefill=False):
    unavailable = set(UNAVAILABLE.findall(log)) if allow_unavailable else set()
    expected = inventory(unavailable, bias, rope or allow_rope, prefill)
    reader = csv.DictReader(stream, strict=True)
    if sorted(reader.fieldnames or []) != sorted(FIELDS):
        raise ValueError("missing, duplicate or unexpected CSV column")
    seen = set()
    ordered = []
    for row in reader:
        if None in row or any(not (row[k] or "").strip() for k in FIELDS):
            raise ValueError(f"line {reader.line_num}: incomplete or overlong row")
        # The producer (uwp/inference-bridge.cpp) writes the operator's
        # declaration from LocalState\d3d12-selftest-host.txt, or
        # xbox-undeclared when none was made; older receipts say
        # xbox-series-s because the label used to be hardcoded. The
        # per-device bandwidth profile comes from --device
        # (bench/README.md, hardware declaration).
        if row["host"] not in ("xbox-one-s", "xbox-one-x", "xbox-series-s",
                               "xbox-series-x", "xbox-undeclared"):
            raise ValueError(f"line {reader.line_num}: unexpected host {row['host']!r}")
        try:
            timestamp = datetime.strptime(row["date"], "%Y-%m-%dT%H:%M:%SZ")
        except ValueError as exc:
            raise ValueError(f"line {reader.line_num}: invalid UTC date") from exc
        if timestamp.isoformat(timespec="seconds") + "Z" != row["date"]:
            raise ValueError(f"line {reader.line_num}: noncanonical UTC date")
        typ = row["type"]
        key = (typ, *(int(row[k]) for k in ("n", "k", "ncols")))
        if key not in expected and key not in EXTRA:
            raise ValueError(f"unexpected case {key}")
        if key in seen:
            raise ValueError(f"duplicate case {key}")
        seen.add(key)
        ordered.append(key)
        if row["ok"] != "1" or row["d3d12_ran"] != "1":
            raise ValueError(f"{key}: requires ok=1 and d3d12_ran=1")
        err, ms, gbs = (float(row[k]) for k in ("rel_err", "gpu_ms", "packed_gbs"))
        if not all(math.isfinite(x) and x >= 0 for x in (err, ms, gbs)):
            raise ValueError(f"{key}: invalid metric")
        # RoPE reports NMSE. ADD and GET_ROWS compare exactly.
        if key in ROPE:
            note = re.fullmatch(r"nmse=(\S+) max_abs=(\S+) bit_identical=[01]", row["error"])
            if not note:
                raise ValueError(f"{key}: missing RoPE comparison")
            nmse, max_abs = map(float, note.groups())
            if nmse != err or not math.isfinite(max_abs) or max_abs < 0:
                raise ValueError(f"{key}: invalid RoPE comparison")
            tolerance = 1e-7
        elif typ == "half2_probe":
            # Measurement row: rel_err stays 0 and no numeric tolerance
            # applies; the note carries both GPU times (ratio=f32/half2).
            # "-" is accepted for synthetic fixtures (tests/test_d3d12_selftest.py
            # builds EXTRA rows with the placeholder error).
            if row["error"] != "-":
                note = re.fullmatch(r"f32_ms=(\S+) half2_ms=(\S+) ratio=(\S+)", row["error"])
                if not note:
                    raise ValueError(f"{key}: missing half2 probe measurement")
                f32_ms, half2_ms, ratio = map(float, note.groups())
                if not all(math.isfinite(x) and x > 0 for x in (f32_ms, half2_ms, ratio)):
                    raise ValueError(f"{key}: invalid half2 probe measurement")
                expected_ratio = f32_ms / half2_ms
                if abs(ratio - expected_ratio) > 0.02 * max(1.0, expected_ratio):
                    raise ValueError(f"{key}: inconsistent half2 probe ratio")
            tolerance = 0
        elif typ == "half2_ldsprobe":
            # Measurement row (H56 sec.5.1): rel_err stays 0 and no numeric
            # tolerance applies; the note carries the three arm times and
            # their scalar-equivalent TFLOPS over the fixed funnel
            # (65536 threads x 32768 iters x 64 FLOP). Each tf is re-derived
            # from its own ms, like the half2 ratio above. "-" is accepted
            # for synthetic fixtures (tests/test_d3d12_selftest.py builds
            # EXTRA rows with the placeholder error).
            if row["error"] != "-":
                note = re.fullmatch(
                    r"reg_ms=(\S+) ldsh_ms=(\S+) ldsu_ms=(\S+) "
                    r"tf_reg=(\S+) tf_ldsh=(\S+) tf_ldsu=(\S+)", row["error"])
                if not note:
                    raise ValueError(f"{key}: missing half2_ldsprobe measurement")
                reg_ms, ldsh_ms, ldsu_ms, tf_reg, tf_ldsh, tf_ldsu = map(float, note.groups())
                if not all(math.isfinite(x) and x > 0
                           for x in (reg_ms, ldsh_ms, ldsu_ms, tf_reg, tf_ldsh, tf_ldsu)):
                    raise ValueError(f"{key}: invalid half2_ldsprobe measurement")
                funnel = 65536.0 * 32768.0 * 64.0
                for arm_ms, arm_tf in ((reg_ms, tf_reg), (ldsh_ms, tf_ldsh), (ldsu_ms, tf_ldsu)):
                    expected_tf = funnel / (arm_ms * 1e9)
                    if abs(arm_tf - expected_tf) > 0.02 * max(1.0, expected_tf):
                        raise ValueError(f"{key}: inconsistent half2_ldsprobe tflops")
            tolerance = 0
        elif typ in ("gemm_f16packed", "gemm_f16reg", "gemm_f16lds2"):
            # Packed GEMMs (slice 1 LDS half2, H36 register fragments, H65
            # geometry-2 LDS supertile):
            # rel_err is against a double reference over the F16-rounded
            # operands, gated at 3e-3 (half2 accumulation error, H34
            # sec.4.1; slice1/f16reg reduce every 32 k and geometry 2 every
            # 64 k, both inside the shared 3e-3 tolerance). The success
            # note carries tflops, re-derived from
            # gpu_ms and the shape like the half2 ratio. "-" is accepted for
            # synthetic fixtures (tests/test_d3d12_selftest.py builds EXTRA
            # rows with the placeholder error).
            if row["error"] != "-":
                note = re.fullmatch(r"tflops=(\S+)", row["error"])
                if not note:
                    raise ValueError(f"{key}: missing {typ} tflops note")
                tflops = float(note.group(1))
                if not math.isfinite(tflops) or tflops <= 0:
                    raise ValueError(f"{key}: invalid {typ} tflops")
                if ms <= 0:
                    raise ValueError(f"{key}: invalid {typ} gpu_ms")
                expected_tflops = 2.0 * key[1] * key[2] * key[3] / (ms * 1e9)
                if abs(tflops - expected_tflops) > 0.02 * max(1.0, expected_tflops):
                    raise ValueError(f"{key}: inconsistent {typ} tflops")
            tolerance = 3e-3
        else:
            if row["error"] != "-":
                raise ValueError(f"{key}: {row['error']}")
            # Q8_0/F16 are the vision F32X path: the reference is the
            # dequantized F32 matmul, not a q8 vec_dot, and the vision gate is
            # 1e-4 (ggml_d3d12.cpp). flash_attn compares against a manual
            # causal-attention reference over the F16-rounded K/V, also 1e-4.
            # The rest compare exactly.
            if typ in DECODE:
                tolerance = 1e-5
            elif typ in ("q8_0", "f16", "flash_attn", "flash_attn_d256", "gdn_prefill",
                         "gdn_decode", "gdn_decode_b2", "gdn_decode_chain",
                         "softplus", "sigmoid", "scale", "scale_gdn", "rope_vision",
                         "rope_mrope", "rope_imrope", "f16_swapped", "flash_attn_tower",
                         "rmsnorm", "rmsnorm_strided", "rmsnorm_strided_unfused",
                         "shortconv_fused", "shortconv_fused_rs"):
                tolerance = 1e-4
            elif typ.startswith("get_rows_"):
                tolerance = 0  # GET_ROWS (Q6_K/Q4_K) compares bit-exactly
            else:
                tolerance = 0
        if err > tolerance:
            raise ValueError(f"{key}: rel_err {err} exceeds {tolerance}")
        if typ in DECODE and key[3] == 1 and key != ("iq3_xxs", 3, 256, 1):
            # 100 GB/s is the Series S/X profile; the One S DDR3 tops out near
            # 68 GB/s and the MMV paths measure 26-39 GB/s (2026-12-01).
            if device == "series-s":
                floor = 55 if typ == "iq3_xxs" else 100
            else:
                # The One S profile is for the shipped text/vision quants; the
                # optional IQ types still have to be correct, not fast.
                floor = 20 if typ in ("q4_0", "q4_k", "q6_k", "q5_k") else 0
            if gbs < floor:
                raise ValueError(f"{key}: packed_gbs {gbs} below {floor}")
    if expected - seen:
        raise ValueError(f"missing cases {sorted(expected - seen)}")
    if bias and (ordered[0] != BIAS or "[xllama] d3d12be: bias ADD cold_scratch=1" not in log.splitlines()
                 or not re.search(r"^\[xllama\] d3d12be: add_f32 .* ok=1 err=-$", log, re.M)):
        raise ValueError("first cold bias ADD success missing")
    if rope or allow_rope:
        if [key for key in ordered if key in ROPE] != ROPE:
            raise ValueError("ordered RoPE cases missing")
        # The full profile runs bcast/upscale first, which warm the staging
        # buffer; only the strict rope-only profile can prove cold_scratch=1.
        if rope and "[xllama] d3d12be: rope cold_scratch=1" not in log.splitlines():
            raise ValueError("rope cold scratch proof missing")
    return len(seen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--run-log", type=Path, help="console log slice for this run")
    parser.add_argument("--require-bias-add", action="store_true")
    parser.add_argument("--require-rope", action="store_true")
    parser.add_argument("--allow-rope", action="store_true",
                        help="require the rope rows but waive the cold scratch proof "
                             "(the full profile warms the staging buffer first)")
    parser.add_argument("--require-prefill", action="store_true",
                        help="require the PREFILL rows (ncols=256 GEMM + flash_attn); "
                             "without it they are validated when present, like EXTRA")
    parser.add_argument("--allow-unavailable-mmv", action="store_true",
                        help="omit optional types whose pipeline initialization failed in this run")
    parser.add_argument("--device", choices=("series-s", "one-s"), default="series-s",
                        help="decode bandwidth profile (default: series-s, 100 GB/s floor)")
    args = parser.parse_args()
    try:
        if (args.allow_unavailable_mmv or args.require_bias_add or args.require_rope) and not args.run_log:
            raise ValueError("profile requires --run-log")
        log = args.run_log.read_text(errors="replace") if args.run_log else ""
        with args.csv.open(newline="") as stream:
            count = verify(stream, log, args.require_bias_add, args.require_rope,
                           args.allow_unavailable_mmv, args.device, args.allow_rope,
                           args.require_prefill)
    except (ValueError, OSError, csv.Error) as exc:
        print(f"GATE=FAIL ({exc})", file=sys.stderr)
        return 1
    print(f"Verified {count} distinct selftest cases\nGATE=PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
