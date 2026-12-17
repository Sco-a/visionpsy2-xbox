// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <string_view>

namespace xllama {

// ---------------------------------------------------------------------------
// Optional Bearer auth for the LAN API (r60/r65, C1).
//
// The key lives ONLY in LocalState\api-key.txt: never in argv (the console
// echoes arguments into its log), never in a response, never in a log line.
// No file = the historical open LAN server. A present file is fail-closed: an
// empty or invalid one denies every caller, a valid one requires the
// credential on /v1, /api, /props and the helpers (401 without it); /health,
// the UI and the CORS preflight stay open.
//
// These helpers are WinRT-free so host tests can pin the parsing and the
// constant-time comparison without a socket. uwp/api-server.cpp extracts the
// header from the raw request head and holds the one loaded config.
// ---------------------------------------------------------------------------

inline constexpr std::size_t kMaxApiKeyChars = 256;
inline constexpr std::size_t kMaxApiKeyFileBytes = 4096;
inline constexpr std::size_t kMaxAuthorizationChars = 2048;

inline bool ascii_iequals(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size())
        return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const unsigned char x = static_cast<unsigned char>(a[i]);
        const unsigned char y = static_cast<unsigned char>(b[i]);
        const auto lower = [](unsigned char c) { return c >= 'A' && c <= 'Z' ? c + 32 : c; };
        if (lower(x) != lower(y))
            return false;
    }
    return true;
}

// Leading/trailing HTTP whitespace only; an interior space makes a key invalid.
inline std::string_view trim_http_space(std::string_view s) noexcept {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t'))
        s.remove_prefix(1);
    while (!s.empty() &&
           (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n'))
        s.remove_suffix(1);
    return s;
}

// One header value from a complete HTTP head. Duplicated names return empty:
// a proxy that injected a second Authorization must not widen access.
// True when the Host header names this machine in a way a browser reaches
// without DNS: an IP literal, localhost, a single-label name or an mDNS
// *.local name. An absent Host (HTTP/1.0, scripts) is allowed. Any other name
// is a DNS name, which a rebinding page can point here while staying
// same-origin, so it is refused.
// Routes served without a Bearer credential: the embedded UI, the health
// probe and the OPTIONS preflight. Everything else is fail-closed when an API
// key file exists. read_request uses it to answer the 401 before the body;
// handle_connection dispatches the same three routes early and must be kept in
// sync with this predicate.
inline bool route_is_public(std::string_view method, std::string_view path) {
    if (method == "OPTIONS")
        return true;
    return method == "GET" &&
           (path == "/" || path == "/index.html" || path == "/health" || path == "/v1/health");
}

inline bool http_host_is_local(std::string_view host) noexcept {
    while (!host.empty() && (host.back() == ' ' || host.back() == '\t'))
        host.remove_suffix(1);
    while (!host.empty() && (host.front() == ' ' || host.front() == '\t'))
        host.remove_prefix(1);
    if (host.empty())
        return true;
    if (host.front() == '[') { // [IPv6] or [IPv6]:port
        const std::size_t close = host.find(']');
        if (close == std::string_view::npos || close == 1)
            return false;
        for (const char ch : host.substr(1, close - 1)) {
            const bool ok = (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f') ||
                            (ch >= 'A' && ch <= 'F') || ch == ':' || ch == '.';
            if (!ok)
                return false;
        }
        return true;
    }
    const std::string_view name = host.substr(0, host.find(':'));
    if (name.empty())
        return false;
    if (name == "localhost")
        return true;
    if (name.find('.') == std::string_view::npos)
        return true; // single-label host name (NetBIOS/mDNS short name)
    bool digits_only = true;
    for (const char ch : name)
        if (!((ch >= '0' && ch <= '9') || ch == '.'))
            digits_only = false;
    if (digits_only)
        return true; // IPv4 literal (no DNS name can be all digits and dots)
    return name.size() > 6 && name.substr(name.size() - 6) == ".local";
}

inline std::string_view http_header_value(std::string_view head, std::string_view name) noexcept {
    std::string_view value;
    bool seen = false;
    std::size_t pos = 0;
    while (pos < head.size()) {
        std::size_t end = head.find("\r\n", pos);
        if (end == std::string_view::npos)
            end = head.size();
        const std::string_view line = head.substr(pos, end - pos);
        pos = end == head.size() ? end : end + 2;
        const std::size_t colon = line.find(':');
        if (colon == std::string_view::npos || !ascii_iequals(line.substr(0, colon), name))
            continue;
        if (seen)
            return {};
        seen = true;
        value = trim_http_space(line.substr(colon + 1));
    }
    return value;
}

enum class ApiCredentialKind { None, Bearer, Raw, Malformed };

struct ApiCredential {
    ApiCredentialKind kind = ApiCredentialKind::None;
    std::string token; // never logged: callers use it only for the comparison
};

// "Bearer <key>" is canonical. A bare token is accepted for compatibility
// with Pithos' authorized(), but no other scheme is.
inline ApiCredential parse_api_credential(std::string_view header) {
    ApiCredential out;
    const std::string_view value = trim_http_space(header);
    if (value.empty())
        return out;
    if (value.size() > kMaxAuthorizationChars) {
        out.kind = ApiCredentialKind::Malformed;
        return out;
    }
    if (value.size() >= 7 && ascii_iequals(value.substr(0, 7), "Bearer ")) {
        out.kind = ApiCredentialKind::Bearer;
        out.token.assign(trim_http_space(value.substr(7)));
    } else {
        out.kind = ApiCredentialKind::Raw;
        out.token.assign(value);
    }
    const auto printable = [](const std::string& token) {
        for (const char ch : token) {
            const unsigned char c = static_cast<unsigned char>(ch);
            if (c < 0x21 || c == 0x7f)
                return false;
        }
        return true;
    };
    if (out.token.empty() || !printable(out.token))
        out.kind = ApiCredentialKind::Malformed;
    return out;
}

// No early exit on a differing byte: the loop always runs over the longer of
// the two values. Lengths and the header size are public; the bytes are not.
inline bool constant_time_equals(std::string_view a, std::string_view b) noexcept {
    unsigned char diff = static_cast<unsigned char>(a.size() ^ b.size());
    const std::size_t n = std::max(a.size(), b.size());
    for (std::size_t i = 0; i < n; ++i) {
        const unsigned char x = i < a.size() ? static_cast<unsigned char>(a[i]) : 0;
        const unsigned char y = i < b.size() ? static_cast<unsigned char>(b[i]) : 0;
        diff |= static_cast<unsigned char>(x ^ y);
    }
    volatile unsigned char sink = diff; // keeps the XOR from being folded away
    (void)sink;
    return diff == 0;
}

struct ApiKeyConfig {
    bool required = false; // a key file is present (if empty, every caller is denied)
    std::string value;     // empty with required=true means "deny every caller"
};

// |present| is false only when the file could not be opened. A key file that
// is empty or invalid (too long, embedded whitespace/control bytes) is
// fail-closed; only an absent file leaves the LAN open.
inline ApiKeyConfig make_api_key_config(std::string_view raw, bool present) {
    ApiKeyConfig out;
    if (!present)
        return out;
    if (raw.size() > kMaxApiKeyFileBytes) {
        out.required = true;
        return out;
    }
    const std::string_view key = trim_http_space(raw);
    if (key.empty()) {
        // Present but empty: fail closed. An operator who created the file
        // must not silently keep an open LAN.
        out.required = true;
        return out;
    }
    out.required = true;
    if (key.size() > kMaxApiKeyChars)
        return out;
    for (const char ch : key) {
        const unsigned char c = static_cast<unsigned char>(ch);
        if (c < 0x21 || c == 0x7f)
            return out;
    }
    out.value.assign(key);
    return out;
}

inline bool api_key_allows(const ApiKeyConfig& config, std::string_view authorization) {
    if (!config.required)
        return true;
    if (config.value.empty())
        return false;
    const ApiCredential credential = parse_api_credential(authorization);
    if (credential.kind != ApiCredentialKind::Bearer && credential.kind != ApiCredentialKind::Raw)
        return false;
    return constant_time_equals(credential.token, config.value);
}

// The only explicit chat response_format both backends satisfy. /health lists
// it under "response_formats".
inline constexpr char kTextResponseFormat[] = "text";

// A chat request's `response_format`, as the JSON parser saw it.
struct ApiResponseFormat {
    enum class Kind { Absent, Null, Object, Other };
    Kind kind = Kind::Absent;
    std::size_t members = 0;     // keys of the object
    bool type_is_string = false; // `type` present and a string
    std::string type;
};

// Absent or null (OpenAI's "not given") is plain text. An object must be
// exactly {"type":"text"}: an extra key such as a JSON schema would be a
// constraint this server silently drops, so it is refused instead.
inline bool api_response_format_supported(const ApiResponseFormat& f) {
    using Kind = ApiResponseFormat::Kind;
    if (f.kind == Kind::Absent || f.kind == Kind::Null)
        return true;
    return f.kind == Kind::Object && f.members == 1 && f.type_is_string &&
           f.type == kTextResponseFormat;
}

// How a chat request names tools. The JSON parser fills this; the classifier
// stays free of WinRT and of llama.cpp so host tests can pin it.
enum class ApiToolChoice {
    Absent,
    None,
    Auto,
    Required,
    Named,
    Invalid,
};

// Presence of the OpenAI tool keys. Empty arrays are present and empty:
// `tools: []` is not a proposal.
struct ApiToolFields {
    bool has_tools = false;
    bool tools_empty = true;
    bool has_functions = false;
    bool functions_empty = true;
    ApiToolChoice choice = ApiToolChoice::Absent;
};

// What the chat handler should do. xllama still has no tool executor: a
// proposal is text in the HTTP response, and the client runs the tool.
enum class ApiToolDisposition {
    None,     // plain chat (no schema to offer, or tool_choice "none")
    Proposal, // `tools` to render and parse
    Legacy,   // `functions` translated into tools, then the same path
    Invalid,  // both keys, or a choice that names nothing
};

struct ApiToolClass {
    ApiToolDisposition disposition = ApiToolDisposition::None;
    // Static string when disposition is Invalid. Empty otherwise.
    const char* error = "";
};

// `tools` and `functions` together are invalid. `tool_choice: none` and an
// empty tool list fall through to plain chat. `required` or a named function
// with no schema is invalid.
inline ApiToolClass classify_api_tools(const ApiToolFields& fields) {
    ApiToolClass out;
    if (fields.has_tools && fields.has_functions) {
        out.disposition = ApiToolDisposition::Invalid;
        out.error = "tools and functions cannot be combined";
        return out;
    }
    if (fields.choice == ApiToolChoice::Invalid) {
        out.disposition = ApiToolDisposition::Invalid;
        out.error = "invalid tool_choice";
        return out;
    }
    if (fields.choice == ApiToolChoice::None)
        return out;

    const bool tools = fields.has_tools && !fields.tools_empty;
    const bool functions = fields.has_functions && !fields.functions_empty;
    const bool forcing =
        fields.choice == ApiToolChoice::Required || fields.choice == ApiToolChoice::Named;
    if (forcing && !tools && !functions) {
        out.disposition = ApiToolDisposition::Invalid;
        out.error = "tool_choice requires a tool";
        return out;
    }
    if (functions) {
        out.disposition = ApiToolDisposition::Legacy;
        return out;
    }
    if (tools)
        out.disposition = ApiToolDisposition::Proposal;
    return out;
}

// max_tokens / max_completion_tokens as the JSON parser hands them over (a
// double), checked before any model load (F01). A whole number from 1 to
// n_ctx - 1: the reply plus at least one prompt token must fit the context.
// `error` is empty when `value` is usable.
struct ApiTokenLimit {
    int value = 0;
    std::string error;
};

inline ApiTokenLimit validate_max_tokens(const char* key, double v, int n_ctx) {
    ApiTokenLimit out;
    const std::string name(key);
    if (!std::isfinite(v) || v != std::floor(v))
        out.error = name + " must be a whole number";
    else if (v < 1)
        out.error = name + " must be at least 1";
    else if (v >= n_ctx)
        out.error =
            name + " must be less than the model context (n_ctx " + std::to_string(n_ctx) + ")";
    else
        out.value = static_cast<int>(v);
    return out;
}

// A sampling number from the JSON body, checked before any model load (F01):
// finite and inside [lo, hi], and whole when `whole`. Converting an
// out-of-range double to an integer is undefined behaviour, so the range check
// comes before any cast.
inline std::string validate_api_number(const char* key, double v, double lo, double hi,
                                       bool whole) {
    const std::string name(key);
    if (!std::isfinite(v) || (whole && v != std::floor(v)))
        return name + (whole ? " must be a whole number" : " must be a finite number");
    if (v < lo || v > hi) {
        auto text = [](double x) {
            std::string s = std::to_string(x);
            s.erase(s.find_last_not_of('0') + 1);
            if (!s.empty() && s.back() == '.')
                s.pop_back();
            return s;
        };
        return name + " must be between " + text(lo) + " and " + text(hi);
    }
    return std::string();
}

// The smallest context a request may load (options.num_ctx, chat and
// embeddings alike).
inline constexpr int kMinContextOverride = 32;

// options.num_ctx only reduces a load: a whole number from 32 to the
// catalogue context |configured| (catalogue_n_ctx), which it never raises.
// A different value is a different load (same_load), so the hub reloads.
inline std::string validate_context_override(double value, int configured) {
    return validate_api_number("options.num_ctx", value, kMinContextOverride, configured, true);
}

// The reply limit of a request that sets none: 512, or half the context when
// a reduced context is 1024 or less, so the reply reserve (prompt_budget.h)
// still leaves the prompt room.
inline int default_max_tokens(int n_ctx) {
    return n_ctx > 1024 ? 512 : std::max(1, n_ctx / 2);
}

} // namespace xllama
