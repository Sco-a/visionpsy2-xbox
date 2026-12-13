// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// Parse an OpenAI chat body into a tool transcript, or into the plain-chat
// turns ChatFormat renders. The LAN handler keeps WinRT for the HTTP frame;
// these parsers are what host tests exercise for roles, content arrays, null
// content, and legacy `functions`.
#pragma once

#include "xllama/api_policy.h"
#include "xllama/chat_prompt.h"
#include "xllama/tool_transcript.h"

#include <cstdint>
#include <string>
#include <vector>

namespace xllama {

struct ToolRequest {
    ApiToolDisposition disposition = ApiToolDisposition::None;
    std::string error;
    std::vector<ChatMessage> messages;
    std::vector<ToolSpec> tools;
    ToolChoice choice = ToolChoice::Auto;
    std::string forced_name;
};

// The media marker mtmd expects where an image sits in the prompt. Keep in
// sync with mtmd_default_marker() in llama.cpp/tools/mtmd/mtmd.cpp.
inline constexpr const char kChatImageMarker[] = "<__media__>";

// One image decoded from an OpenAI `image_url` part.
struct ChatImageData {
    std::string mime; // image/png or image/jpeg
    std::vector<std::uint8_t> bytes;
};

// Decode a `data:image/...;base64,...` URL. Other schemes, other MIME types,
// bad base64, empty payloads and images above 6 MB are refused. Portable and
// host-testable; this is the only image decoder the LAN API and both chat
// parsers use.
bool decode_chat_image_url(const std::string& url, ChatImageData& out, std::string& error);

// Read ONE messages[] entry, serialized as JSON. Text parts join with no
// separator; an image_url part is decoded and replaced by |marker| in |text|.
// |has_image| tells whether that part was present. Shared by the API vision
// branch and by parse_plain_chat / parse_tool_request, so the surfaces cannot
// drift on which content shapes they accept.
bool read_chat_content(const std::string& message_json, const std::string& marker,
                       std::string& text, ChatImageData& image, bool& has_image,
                       std::string& error);

// `error` is set on a malformed body. Plain chat (`None`) does not parse
// message content here: parse_plain_chat does, with the same content rules.
// |replay_without_tools| (a native Ollama transcript that replays tool calls
// and results but offers no tools, api_ollama.h) turns what would be plain
// chat into a proposal with ToolChoice::None, so the GGUF template renders the
// tool turns plain chat cannot.
ToolRequest parse_tool_request(const std::string& body, bool replay_without_tools = false);

// A plain-chat messages[] folded into ChatFormat::render_prompt's inputs. Both
// parsers read a message the same way through read_chat_content: `developer`
// (OpenAI's newer name for the system role) is a system message, and content is
// a string, null, or an array of {type:"text",text} parts joined with no
// separator. A well-formed `image_url` data URL is accepted and leaves the
// media marker in the text; a malformed one, or any other part, sets `error`
// to "unsupported message content". System and developer contents join with
// "\n" in order; the trailing user message is `final_user` (empty when the
// transcript does not end on one). Roles plain chat cannot render (`tool`,
// unknown names) are skipped, as before.
struct PlainChatRequest {
    std::string error;
    std::string system;
    std::vector<ChatTurn> history;
    std::string final_user;
};

PlainChatRequest parse_plain_chat(const std::string& body);

} // namespace xllama
