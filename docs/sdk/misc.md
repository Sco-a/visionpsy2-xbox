# Miscellaneous APIs

## Tool budget error

Format the overflow error for a tool proposal. The baseline counts the same
retained transcript rendered without tools. The formatter sets `param` when
either the baseline or the added tool tokens independently exceed the input
budget and the other fits. Pass `-1` for an unavailable baseline.

```cpp
struct ToolBudgetError {
    std::string message;
    const char* param; // "tools", "messages", or empty
    const char* code;  // "context_length_exceeded"
};

std::string tool_prompt_too_long_prefix(int n_tokens, int n_predict, int n_ctx);
ToolBudgetError tool_prompt_too_long(int n_tokens, int n_tokens_without_tools, int n_predict,
                                     int n_ctx);
```

## Cancel Policy

```cpp
enum class CancelTarget {
    None,  // nothing is running
    Image, // diffuse-cancel.flag
    Text,  // the inference abort flag
};

CancelTarget cancel_target(bool image_running, bool text_running);
```

Precedence: image > text.

## JSON Utilities

```cpp
std::string json_escape(const std::string& s);
bool json_read_string(const std::string& s, size_t& pos, std::string& out);
```

## Speculative Decoding (Phase 15 W2)

```cpp
inline constexpr int kSpecDraftKDefault = 2;
inline constexpr int kSpecNgramDefault = 2;

std::vector<int32_t> prompt_lookup_draft(const std::vector<int32_t>& history,
                                         int n_gram = kSpecNgramDefault,
                                         int k_max = kSpecDraftKDefault);
```

## Preference Capture

```cpp
bool preference_label_valid(const std::string& label);
std::string format_preference_sample_jsonl(
    const std::string& label,
    const std::vector<std::pair<std::string, std::string>>& messages,
    const std::string& preferred_assistant = {},
    const std::string& ts_iso = {});
bool append_preference_sample_file(const std::string& path, const std::string& jsonl_line);
inline const char* kPreferenceSamplesRelPath = "training/samples.jsonl";
```
