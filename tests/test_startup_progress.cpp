// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// C3/C7: the header the TV view polls must stay WinRT-free and host-testable.
// The GPU-path claim is fail-closed: a partial path must never be reported as
// "whole forward pass on the GPU" to the operator.
#include "xllama/startup_progress.h"

#include <doctest/doctest.h>

#include <string>

using namespace xllama;

TEST_CASE("startup phases have one stable label for the log and the TV pill") {
    CHECK(std::string(startup_phase_name(StartupPhase::Idle)) == "idle");
    CHECK(std::string(startup_phase_name(StartupPhase::Args)) == "args");
    CHECK(std::string(startup_phase_name(StartupPhase::Device)) == "device");
    CHECK(std::string(startup_phase_name(StartupPhase::Weights)) == "weights");
    CHECK(std::string(startup_phase_name(StartupPhase::Context)) == "context");
    CHECK(std::string(startup_phase_name(StartupPhase::FirstForward)) == "first-forward");
    CHECK(std::string(startup_phase_name(StartupPhase::ServerReady)) == "server-ready");
    CHECK(std::string(startup_phase_name(StartupPhase::Error)) == "error");
}

TEST_CASE("StartupProgress keeps weight bytes after later phases") {
    StartupProgress progress;
    progress.enter(StartupPhase::Weights, "D3D12");
    progress.bytes(kStartupWeightChunkBytes, 3 * kStartupWeightChunkBytes);
    progress.leave();
    progress.enter(StartupPhase::ServerReady);
    progress.set_gpu_path(true);

    const StartupSnapshot s = progress.snapshot();
    CHECK(s.phase == StartupPhase::ServerReady);
    CHECK(s.bytes_done == kStartupWeightChunkBytes);
    CHECK(s.bytes_total == 3 * kStartupWeightChunkBytes);
    CHECK(s.backend == "D3D12");
    CHECK(s.gpu_path);
    CHECK(s.phase_ms >= 0);
    CHECK(s.elapsed_ms >= 0);

    const std::string line = format_startup_log(s);
    CHECK(line.find("[startup] phase=server-ready") == 0);
    CHECK(line.find("bytes=67108864/201326592") != std::string::npos);
    CHECK(line.find("backend=D3D12") != std::string::npos);

    progress.set_error("device removed");
    const StartupSnapshot failed = progress.snapshot();
    CHECK(failed.phase == StartupPhase::Error);
    CHECK(failed.error == "device removed");
    CHECK(format_startup_log(failed).find("error=device removed") != std::string::npos);
}

TEST_CASE("whole_forward_on_gpu is fail-closed on every missing proof") {
    GpuPathEvidence evidence;
    evidence.d3d12_device = true;
    evidence.gpu_layers = 99;
    evidence.flash_attn_gpu = true;
    evidence.kv_on_device = true;
    evidence.submissions_per_call = 1.0;
    CHECK(whole_forward_on_gpu(evidence));

    // No measurement, an impossible measurement, or one missing condition must
    // produce "partial GPU path" with the reason, never the strong claim.
    for (const double submissions : {0.0, -1.0, 1.5 + 0.01, 20.0}) {
        GpuPathEvidence e = evidence;
        e.submissions_per_call = submissions;
        CHECK_FALSE(whole_forward_on_gpu(e));
        CHECK(format_gpu_path_log(e).find("partial GPU path:") != std::string::npos);
    }
    GpuPathEvidence e = evidence;
    e.d3d12_device = false;
    CHECK(gpu_path_reason(e) == "no D3D12 device registered");
    e = evidence;
    e.kv_on_device = false;
    CHECK(gpu_path_reason(e) == "KV cache not offloaded");
    CHECK(format_gpu_path_log(evidence).find("whole forward pass on the GPU") != std::string::npos);
}
