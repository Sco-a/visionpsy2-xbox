// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "xllama/tool_request.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstddef>
#include <string_view>
#include <utility>

namespace xllama {
namespace {

using json = nlohmann::json;

// The LAN body cap is 8 MB of base64, so a decoded image cannot exceed ~6 MB.
constexpr std::size_t kMaxChatImageBytes = 6ull * 1024 * 1024;

int base64_value(char c) {
    if (c >= 'A' && c <= 'Z')
        return c - 'A';
    if (c >= 'a' && c <= 'z')
        return c - 'a' + 26;
    if (c >= '0' && c <= '9')
        return c - '0' + 52;
    if (c == '+')
        return 62;
    if (c == '/')
        return 63;
    return -1;
}

bool decode_base64(const std::string& in, std::vector<std::uint8_t>& out) {
    if (in.size() % 4 != 0)
        return false;
    out.clear();
    out.reserve(in.size() / 4 * 3);
    for (std::size_t i = 0; i < in.size(); i += 4) {
        int quad[4];
        for (std::size_t j = 0; j < 4; ++j) {
            quad[j] = in[i + j] == '=' ? 0 : base64_value(in[i + j]);
            if (quad[j] < 0)
                return false;
        }
        const bool pad2 = in[i + 2] == '=';
        const bool pad3 = in[i + 3] == '=';
        if (pad2 && !pad3)
            return false; // '=' in the third slot needs a fourth '='
        if (pad3 && i + 4 != in.size())
            return false; // padding only in the final quad
        out.push_back(static_cast<std::uint8_t>((quad[0] << 2) | (quad[1] >> 4)));
        if (!pad2)
            out.push_back(static_cast<std::uint8_t>((quad[1] << 4) | (quad[2] >> 2)));
        if (!pad3)
            out.push_back(static_cast<std::uint8_t>((quad[2] << 6) | quad[3]));
    }
    return true;
}

bool decode_chat_image_url_impl(const std::string& url, ChatImageData& out, std::string& error) {
    error.clear();
    if (url.compare(0, 5, "data:") != 0) {
        error = "image_url must be a data: URL (http(s) and file URLs are refused)";
        return false;
    }
    const std::size_t semi = url.find(';');
    const std::size_t comma = url.find(',', 5);
    if (semi == std::string::npos || comma == std::string::npos || semi >= comma) {
        error = "malformed image data URL";
        return false;
    }
    out.mime = url.substr(5, semi - 5);
    if (out.mime != "image/png" && out.mime != "image/jpeg" && out.mime != "image/jpg") {
        error = "unsupported image format; use PNG or JPEG";
        return false;
    }
    if (comma < 7 || url.compare(comma - 7, 7, ";base64") != 0) {
        error = "image data URL must use base64";
        return false;
    }
    const std::string b64 = url.substr(comma + 1);
    if (b64.empty() || b64.size() > (kMaxChatImageBytes / 3 + 1) * 4 ||
        !decode_base64(b64, out.bytes)) {
        error = "invalid or oversized base64 image data";
        return false;
    }
    if (out.bytes.empty() || out.bytes.size() > kMaxChatImageBytes) {
        error = "image is empty or too large";
        return false;
    }
    // Magic bytes as well as the MIME label: a mislabelled payload never
    // reaches the native image decoder.
    if (out.mime == "image/png") {
        static constexpr std::uint8_t png[] = {0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a};
        if (out.bytes.size() < sizeof(png) ||
            !std::equal(png, png + sizeof(png), out.bytes.begin())) {
            error = "image is not a PNG";
            return false;
        }
    } else if (out.bytes.size() < 3 || out.bytes[0] != 0xff || out.bytes[1] != 0xd8 ||
               out.bytes[2] != 0xff) {
        error = "image is not a JPEG";
        return false;
    }
    return true;
}

// The one content reader. |detail| carries a specific error for the LAN
// vision route; the chat parsers collapse it to their documented contract.
bool read_content_value(const json& value, const std::string& marker, std::string& text,
                        ChatImageData& image, bool& has_image, std::string& detail) {
    text.clear();
    has_image = false;
    if (value.is_null())
        return true;
    if (value.is_string()) {
        text = value.get<std::string>();
        return true;
    }
    if (!value.is_array()) {
        detail = "unsupported message content";
        return false;
    }
    for (const json& part : value) {
        if (!part.is_object() || !part.contains("type") || !part.at("type").is_string()) {
            detail = "unsupported message content";
            return false;
        }
        const std::string type = part.at("type").get<std::string>();
        if (type == "text") {
            if (!part.contains("text") || part.at("text").is_null())
                continue;
            if (!part.at("text").is_string()) {
                detail = "unsupported message content";
                return false;
            }
            text += part.at("text").get<std::string>();
        } else if (type == "image_url") {
            if (has_image) {
                detail = "only one image per request is supported";
                return false;
            }
            std::string url;
            if (part.contains("image_url")) {
                const json& spec = part.at("image_url");
                if (spec.is_string())
                    url = spec.get<std::string>();
                else if (spec.is_object() && spec.contains("url") && spec.at("url").is_string())
                    url = spec.at("url").get<std::string>();
            }
            if (!decode_chat_image_url_impl(url, image, detail))
                return false;
            has_image = true;
            // mtmd needs text after the marker to derive the first logits.
            text += marker;
            text += ' ';
        } else {
            detail = "unsupported message content";
            return false;
        }
    }
    return true;
}

bool read_content(const json& message, std::string& content, std::string& error) {
    if (!message.contains("content")) {
        content.clear();
        return true;
    }
    ChatImageData ignored;
    bool has_image = false;
    std::string detail;
    if (!read_content_value(message.at("content"), kChatImageMarker, content, ignored, has_image,
                            detail)) {
        // Keep the host-tested contract for the text parsers; the LAN vision
        // route calls read_chat_content directly and gets the specific detail.
        error = "unsupported message content";
        return false;
    }
    return true;
}

// One role table for both parsers. `developer` is OpenAI's newer name for the
// system role (o-series models and current SDK defaults).
bool read_role(const std::string& role, ChatRole& out) {
    if (role == "system" || role == "developer")
        out = ChatRole::System;
    else if (role == "user")
        out = ChatRole::User;
    else if (role == "assistant")
        out = ChatRole::Assistant;
    else if (role == "tool")
        out = ChatRole::Tool;
    else
        return false;
    return true;
}

bool read_tool(const json& item, ToolSpec& tool, std::string& error) {
    if (!item.is_object()) {
        error = "tool is missing a name";
        return false;
    }
    if (item.contains("type") && item.at("type").is_string() && item.at("type") != "function") {
        error = "unsupported tool type";
        return false;
    }
    const json* function = &item;
    if (item.contains("function") && item.at("function").is_object())
        function = &item.at("function");
    if (!function->contains("name") || !function->at("name").is_string() ||
        function->at("name").get<std::string>().empty()) {
        error = "tool is missing a name";
        return false;
    }
    tool.name = function->at("name").get<std::string>();
    if (function->contains("description") && function->at("description").is_string())
        tool.description = function->at("description").get<std::string>();
    if (!function->contains("parameters") || function->at("parameters").is_null()) {
        tool.parameters_json = "{}";
        return true;
    }
    if (!function->at("parameters").is_object()) {
        error = "tool parameters must be a JSON object";
        return false;
    }
    tool.parameters_json = function->at("parameters").dump();
    return true;
}

bool read_arguments(const json& function, std::string& arguments, std::string& error) {
    if (!function.contains("arguments") || function.at("arguments").is_null()) {
        arguments = "{}";
        return true;
    }
    const json& value = function.at("arguments");
    if (value.is_string()) {
        arguments = value.get<std::string>();
        return true;
    }
    if (value.is_object() || value.is_array()) {
        arguments = value.dump();
        return true;
    }
    error = "tool call arguments must be a JSON string or object";
    return false;
}

bool read_message(const json& item, ChatMessage& message, std::string& error) {
    if (!item.is_object() || !item.contains("role") || !item.at("role").is_string()) {
        error = "unknown message role";
        return false;
    }
    if (!read_role(item.at("role").get<std::string>(), message.role)) {
        error = "unknown message role";
        return false;
    }
    if (!read_content(item, message.content, error))
        return false;
    if (message.role == ChatRole::Tool) {
        if (!item.contains("tool_call_id") || !item.at("tool_call_id").is_string() ||
            item.at("tool_call_id").get<std::string>().empty()) {
            error = "tool message requires tool_call_id";
            return false;
        }
        message.tool_call_id = item.at("tool_call_id").get<std::string>();
        if (item.contains("name") && item.at("name").is_string())
            message.name = item.at("name").get<std::string>();
    }
    if (!item.contains("tool_calls") || item.at("tool_calls").is_null())
        return true;
    if (message.role != ChatRole::Assistant) {
        error = "tool_calls are only valid on assistant messages";
        return false;
    }
    if (!item.at("tool_calls").is_array()) {
        error = "tool_calls must be an array";
        return false;
    }
    for (const json& call : item.at("tool_calls")) {
        if (!call.is_object()) {
            error = "tool call is missing a name";
            return false;
        }
        const json* function = &call;
        if (call.contains("function") && call.at("function").is_object())
            function = &call.at("function");
        ToolCall out;
        if (call.contains("id") && call.at("id").is_string())
            out.id = call.at("id").get<std::string>();
        if (!function->contains("name") || !function->at("name").is_string() ||
            function->at("name").get<std::string>().empty()) {
            error = "tool call is missing a name";
            return false;
        }
        out.name = function->at("name").get<std::string>();
        if (!read_arguments(*function, out.arguments_json, error))
            return false;
        message.tool_calls.push_back(std::move(out));
    }
    return true;
}

ApiToolChoice read_choice(const json& root, std::string& forced, std::string& error) {
    if (!root.contains("tool_choice") || root.at("tool_choice").is_null())
        return ApiToolChoice::Absent;
    const json& choice = root.at("tool_choice");
    if (choice.is_string()) {
        const std::string text = choice.get<std::string>();
        if (text == "none")
            return ApiToolChoice::None;
        if (text == "auto")
            return ApiToolChoice::Auto;
        if (text == "required")
            return ApiToolChoice::Required;
        error = "invalid tool_choice";
        return ApiToolChoice::Invalid;
    }
    if (!choice.is_object() || !choice.contains("type") || !choice.at("type").is_string() ||
        choice.at("type") != "function" || !choice.contains("function") ||
        !choice.at("function").is_object()) {
        error = "invalid tool_choice";
        return ApiToolChoice::Invalid;
    }
    const json& function = choice.at("function");
    if (!function.contains("name") || !function.at("name").is_string() ||
        function.at("name").get<std::string>().empty()) {
        error = "invalid tool_choice";
        return ApiToolChoice::Invalid;
    }
    forced = function.at("name").get<std::string>();
    return ApiToolChoice::Named;
}

ToolChoice to_choice(ApiToolChoice choice) {
    switch (choice) {
    case ApiToolChoice::Required:
        return ToolChoice::Required;
    case ApiToolChoice::Named:
        return ToolChoice::Named;
    case ApiToolChoice::None:
        return ToolChoice::None;
    case ApiToolChoice::Absent:
    case ApiToolChoice::Auto:
    case ApiToolChoice::Invalid:
        return ToolChoice::Auto;
    }
    return ToolChoice::Auto;
}

bool read_tool_array(const json& array, std::vector<ToolSpec>& tools, std::string& error) {
    for (const json& item : array) {
        ToolSpec tool;
        if (!read_tool(item, tool, error))
            return false;
        tools.push_back(std::move(tool));
    }
    return true;
}

} // namespace

bool decode_chat_image_url(const std::string& url, ChatImageData& out, std::string& error) {
    return decode_chat_image_url_impl(url, out, error);
}

bool read_chat_content(const std::string& message_json, const std::string& marker,
                       std::string& text, ChatImageData& image, bool& has_image,
                       std::string& error) {
    json value;
    try {
        value = json::parse(message_json);
    } catch (const std::exception&) {
        error = "invalid message object";
        return false;
    }
    // Callers pass either a whole messages[] entry ({"role":...,"content":...})
    // or only the content value ("hi" / [{"type":"text",...}]). Accept both.
    if (value.is_object()) {
        if (!value.contains("content"))
            return read_content_value(json(), marker, text, image, has_image, error);
        value = value.at("content");
    }
    return read_content_value(value, marker, text, image, has_image, error);
}

ToolRequest parse_tool_request(const std::string& body, bool replay_without_tools) {
    ToolRequest out;
    json root;
    try {
        root = json::parse(body);
    } catch (const std::exception&) {
        out.disposition = ApiToolDisposition::Invalid;
        out.error = "invalid JSON body";
        return out;
    }
    if (!root.is_object()) {
        out.disposition = ApiToolDisposition::Invalid;
        out.error = "invalid JSON body";
        return out;
    }

    ApiToolFields fields;
    if (root.contains("tools") && !root.at("tools").is_null()) {
        if (!root.at("tools").is_array()) {
            out.disposition = ApiToolDisposition::Invalid;
            out.error = "tools must be an array";
            return out;
        }
        fields.has_tools = true;
        fields.tools_empty = root.at("tools").empty();
    }
    if (root.contains("functions") && !root.at("functions").is_null()) {
        if (!root.at("functions").is_array()) {
            out.disposition = ApiToolDisposition::Invalid;
            out.error = "functions must be an array";
            return out;
        }
        fields.has_functions = true;
        fields.functions_empty = root.at("functions").empty();
    }
    std::string choice_error;
    fields.choice = read_choice(root, out.forced_name, choice_error);
    if (!choice_error.empty()) {
        out.disposition = ApiToolDisposition::Invalid;
        out.error = choice_error;
        return out;
    }

    const ApiToolClass classified = classify_api_tools(fields);
    out.disposition = classified.disposition;
    out.choice = to_choice(fields.choice);
    if (classified.disposition == ApiToolDisposition::Invalid) {
        out.error = classified.error;
        return out;
    }
    if (classified.disposition == ApiToolDisposition::None) {
        if (!replay_without_tools)
            return out;
        out.disposition = ApiToolDisposition::Proposal;
        out.choice = ToolChoice::None;
    } else {
        const json& schemas = classified.disposition == ApiToolDisposition::Legacy
                                  ? root.at("functions")
                                  : root.at("tools");
        if (!read_tool_array(schemas, out.tools, out.error)) {
            out.disposition = ApiToolDisposition::Invalid;
            return out;
        }
    }
    if (!root.contains("messages") || !root.at("messages").is_array()) {
        out.disposition = ApiToolDisposition::Invalid;
        out.error = "missing or non-array 'messages'";
        return out;
    }
    for (const json& item : root.at("messages")) {
        ChatMessage message;
        if (!read_message(item, message, out.error)) {
            out.disposition = ApiToolDisposition::Invalid;
            return out;
        }
        out.messages.push_back(std::move(message));
    }
    const AdmitResult admitted =
        admit_transcript(out.messages, out.tools, out.choice, out.forced_name);
    if (!admitted.ok) {
        out.disposition = ApiToolDisposition::Invalid;
        out.error = admitted.error;
    }
    return out;
}

PlainChatRequest parse_plain_chat(const std::string& body) {
    PlainChatRequest out;
    json root;
    try {
        root = json::parse(body);
    } catch (const std::exception&) {
        out.error = "invalid JSON body";
        return out;
    }
    if (!root.is_object() || !root.contains("messages") || !root.at("messages").is_array()) {
        out.error = "missing or non-array 'messages'";
        return out;
    }
    std::string cur_user;
    bool have_user = false;
    for (const json& item : root.at("messages")) {
        if (!item.is_object() || !item.contains("role") || !item.at("role").is_string()) {
            out.error = "unknown message role";
            return out;
        }
        ChatRole role = ChatRole::User;
        const bool known = read_role(item.at("role").get<std::string>(), role);
        std::string content;
        if (!read_content(item, content, out.error))
            return out;
        if (!known || role == ChatRole::Tool)
            continue; // plain chat has no turn to render them in
        if (role == ChatRole::System) {
            if (!out.system.empty())
                out.system += "\n";
            out.system += content;
        } else if (role == ChatRole::User) {
            if (have_user) // consecutive user turns: close the previous unanswered
                out.history.push_back({cur_user, ""});
            cur_user = std::move(content);
            have_user = true;
        } else if (have_user) { // assistant
            out.history.push_back({cur_user, std::move(content)});
            have_user = false;
        }
    }
    if (have_user)
        out.final_user = cur_user; // trailing user turn is the one we answer
    return out;
}

} // namespace xllama
