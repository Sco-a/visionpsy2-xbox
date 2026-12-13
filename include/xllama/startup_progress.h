// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// WinRT-free startup phase publication (C3, docs/10 §4). The UWP loading UI
// polls snapshot() from its own DispatcherTimer; the engine only writes atomic
// fields, so there is no callback from a worker thread into XAML.
//
// Bytes are published at 64 MiB granularity (the Pithos staging-buffer size,
// r62 §1.5). A phase publishes its own elapsed milliseconds when it completes.
#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <utility>

namespace xllama {

enum class StartupPhase { Idle, Args, Device, Weights, Context, FirstForward, ServerReady, Error };

inline const char* startup_phase_name(StartupPhase phase) noexcept {
    switch (phase) {
    case StartupPhase::Args:
        return "args";
    case StartupPhase::Device:
        return "device";
    case StartupPhase::Weights:
        return "weights";
    case StartupPhase::Context:
        return "context";
    case StartupPhase::FirstForward:
        return "first-forward";
    case StartupPhase::ServerReady:
        return "server-ready";
    case StartupPhase::Error:
        return "error";
    case StartupPhase::Idle:
        break;
    }
    return "idle";
}

/// One published chunk of the weight upload. The backend should call bytes()
/// at these boundaries so a UI can show deterministic progress (r62 §1.5).
inline constexpr std::uint64_t kStartupWeightChunkBytes = 64ull << 20;

/// A graph is only "whole forward pass on the GPU" when every graph call needs
/// at most this many submits (1 submit/token is the target, r62 §1.6). A value
/// <= 0 means "not measured" and always fails the predicate (fail closed).
inline constexpr double kWholeGpuMaxSubmissionsPerCall = 1.5;

struct StartupSnapshot {
    StartupPhase phase = StartupPhase::Idle;
    std::uint64_t bytes_done = 0;
    std::uint64_t bytes_total = 0;
    std::int64_t phase_ms = 0;
    std::int64_t elapsed_ms = 0;
    std::string backend; // "D3D12" / "CPU"; empty until the session is known
    std::string error;   // operator-facing, never a path or a key
    bool gpu_path = false;
};

class StartupProgress {
  public:
    StartupProgress() : started_(now_ms()) {}

    StartupProgress(const StartupProgress&) = delete;
    StartupProgress& operator=(const StartupProgress&) = delete;

    /// Start a phase: starts its timer. Byte counters are owned by the caller
    /// so a completed upload stays visible to the UI through later phases.
    void enter(StartupPhase phase, std::string backend = {}) {
        if (!backend.empty())
            set_backend(std::move(backend));
        phase_start_.store(now_ms(), std::memory_order_relaxed);
        phase_.store(static_cast<int>(phase), std::memory_order_release);
    }

    /// Complete the current phase: records its duration without changing phase.
    void leave() {
        const std::int64_t started = phase_start_.load(std::memory_order_relaxed);
        phase_ms_.store(now_ms() - started, std::memory_order_release);
    }

    /// Publish weight-upload bytes. Call once per ~64 MiB chunk.
    void bytes(std::uint64_t done, std::uint64_t total) {
        bytes_done_.store(done, std::memory_order_release);
        bytes_total_.store(total, std::memory_order_release);
    }

    void set_backend(std::string backend) {
        std::lock_guard<std::mutex> lock(strings_mu_);
        backend_ = std::move(backend);
    }

    void set_error(std::string error) {
        {
            std::lock_guard<std::mutex> lock(strings_mu_);
            error_ = std::move(error);
        }
        leave();
        phase_.store(static_cast<int>(StartupPhase::Error), std::memory_order_release);
    }

    void set_gpu_path(bool whole_gpu) {
        gpu_path_.store(whole_gpu ? 1 : 0, std::memory_order_release);
    }

    StartupSnapshot snapshot() const {
        StartupSnapshot s;
        s.phase = static_cast<StartupPhase>(phase_.load(std::memory_order_acquire));
        s.bytes_done = bytes_done_.load(std::memory_order_acquire);
        s.bytes_total = bytes_total_.load(std::memory_order_acquire);
        s.phase_ms = phase_ms_.load(std::memory_order_acquire);
        s.elapsed_ms = now_ms() - started_;
        s.gpu_path = gpu_path_.load(std::memory_order_acquire) != 0;
        {
            std::lock_guard<std::mutex> lock(strings_mu_);
            s.backend = backend_;
            s.error = error_;
        }
        return s;
    }

    static StartupProgress& instance() {
        static StartupProgress progress;
        return progress;
    }

  private:
    static std::int64_t now_ms() {
        return static_cast<std::int64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                             std::chrono::steady_clock::now().time_since_epoch())
                                             .count());
    }

    const std::int64_t started_;
    std::atomic<int> phase_{static_cast<int>(StartupPhase::Idle)};
    std::atomic<std::uint64_t> bytes_done_{0};
    std::atomic<std::uint64_t> bytes_total_{0};
    std::atomic<std::int64_t> phase_start_{0};
    std::atomic<std::int64_t> phase_ms_{0};
    std::atomic<int> gpu_path_{0};
    mutable std::mutex strings_mu_;
    std::string backend_;
    std::string error_;
};

inline StartupProgress& startup_progress() {
    return StartupProgress::instance();
}

/// The simple accessor the C2 UI contract is built on.
inline StartupSnapshot startup_snapshot() {
    return startup_progress().snapshot();
}

inline std::string format_startup_log(const StartupSnapshot& s) {
    char buf[192];
    std::snprintf(buf, sizeof(buf), "[startup] phase=%s ms=%lld bytes=%llu/%llu backend=%s%s%s\n",
                  startup_phase_name(s.phase), static_cast<long long>(s.phase_ms),
                  static_cast<unsigned long long>(s.bytes_done),
                  static_cast<unsigned long long>(s.bytes_total),
                  s.backend.empty() ? "?" : s.backend.c_str(),
                  s.error.empty() ? "" : " error=", s.error.c_str());
    return buf;
}

/// Evidence gathered at the first-forward boundary. Every condition must be
/// proven before the "whole forward pass on the GPU" claim is allowed.
struct GpuPathEvidence {
    bool d3d12_device = false;         // a registered D3D12 ggml device exists
    int gpu_layers = 0;                // layers actually requested for D3D12
    bool flash_attn_gpu = false;       // D3D12 FLASH_ATTN kernel requested
    bool kv_on_device = false;         // KV offloaded beside that kernel
    double submissions_per_call = 0.0; // measured; <= 0 or NaN = unknown
    std::size_t kv_mb = 0;             // dry-run KV/context bytes, best effort
    std::size_t activations_mb = 0;    // dry-run compute bytes, best effort
    std::string backend = "D3D12";
};

inline bool whole_forward_on_gpu(const GpuPathEvidence& e) noexcept {
    return e.d3d12_device && e.gpu_layers > 0 && e.flash_attn_gpu && e.kv_on_device &&
           e.submissions_per_call > 0.0 && e.submissions_per_call <= kWholeGpuMaxSubmissionsPerCall;
}

inline std::string gpu_path_reason(const GpuPathEvidence& e) {
    if (!e.d3d12_device)
        return "no D3D12 device registered";
    if (e.gpu_layers <= 0)
        return "no layers on D3D12";
    if (!e.flash_attn_gpu)
        return "FLASH_ATTN not on the GPU";
    if (!e.kv_on_device)
        return "KV cache not offloaded";
    if (!(e.submissions_per_call > 0.0))
        return "submissions per token not measured";
    return "submissions per token above the 100% GPU threshold";
}

inline std::string format_gpu_path_log(const GpuPathEvidence& e) {
    char buf[256];
    if (whole_forward_on_gpu(e)) {
        std::snprintf(buf, sizeof(buf),
                      "[xllama] whole forward pass on the GPU, %.0f MB of KV cache, "
                      "%.0f MB of activations (backend %s, submissions/call %.2f)\n",
                      static_cast<double>(e.kv_mb), static_cast<double>(e.activations_mb),
                      e.backend.c_str(), e.submissions_per_call);
    } else {
        const std::string reason = gpu_path_reason(e);
        std::snprintf(buf, sizeof(buf), "[xllama] partial GPU path: %s (backend %s)\n",
                      reason.c_str(), e.backend.c_str());
    }
    return buf;
}

} // namespace xllama
