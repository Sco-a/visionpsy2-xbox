// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// Image generation is not part of this fork: the Pithos frontend is chat,
// the catalogue ships no diffusion model and the ORT/DML lane was removed.
// This stub keeps the native image page and the headless diffuse flag
// compiling and failing with a clear message instead of dragging the ONNX
// Runtime into the package.
#include "inference-bridge.h"

#include <cstddef>

#include "xllama/local_knob.h"
#include "xllama/platform.h"

namespace xllama {
namespace bridge {

std::size_t run_diffuse() {
    ::xllama::write_local_text("diffuse-progress.txt", "unavailable");
    ::xllama::log_output(
        "[xllama] diffuse: image generation is not part of this fork (no ORT backend)\n");
    return 0;
}

} // namespace bridge
} // namespace xllama
