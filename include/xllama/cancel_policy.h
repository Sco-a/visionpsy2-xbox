// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// Which job a cancel request targets.
//
// The UI has one Cancel affordance and one back-request handler, but two jobs
// can be running behind them — text inference and image generation — and each
// stops by a different mechanism: the text loop polls an abort flag, diffusion
// watches diffuse-cancel.flag on disk. Picking the wrong one is silent: the
// caller disables the Cancel button, reports "cancelling", and the job keeps
// running with no way left to stop it.
//
// That failure shipped. MainPageController::SetRunning() is called by both
// jobs, so m_is_running means "a job is running", not "text is running"; a
// back-request handler that read it and set the text abort flag looked correct
// and cancelled nothing when an image was on screen.
//
// The decision is pure policy over two booleans, so it lives here and is
// exhaustively tested on the host, where the UI it serves cannot be built.
#pragma once

namespace xllama {

enum class CancelTarget {
    None,  // nothing is running — a cancel request must be a no-op
    Image, // diffuse-cancel.flag
    Text,  // the inference abort flag, polled per token
};

// Precedence is image > text, and it is not arbitrary: the generic
// "a job is running" flag is set by both jobs, so the specific flag is the
// only one that identifies the job. Testing it first is what makes the generic
// flag safe to pass in as `text_running`.
inline constexpr CancelTarget cancel_target(bool image_running, bool text_running) {
    if (image_running)
        return CancelTarget::Image;
    if (text_running)
        return CancelTarget::Text;
    return CancelTarget::None;
}

} // namespace xllama
