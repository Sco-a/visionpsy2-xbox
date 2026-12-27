// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include <doctest/doctest.h>

#include "xllama/model_provision.h"

#include <string>
#include <vector>

using namespace xllama;

using WS = std::vector<std::wstring>;

TEST_CASE("provision: gguf current quant present -> true") {
    WS present{L"gemma-4-E2B-it-Q3_K_S.gguf"};
    WS expected{L"gemma-4-E2B-it-Q3_K_S.gguf"};
    CHECK(dir_satisfies_expected_files(present, expected));
}

TEST_CASE("provision: stale quant present, current expected -> false (the bug)") {
    // The reported on-console case: dir holds the old IQ2_M, manifest wants Q3_K_S.
    WS present{L"gemma-4-E2B-it-UD-IQ2_M.gguf"};
    WS expected{L"gemma-4-E2B-it-Q3_K_S.gguf"};
    CHECK_FALSE(dir_satisfies_expected_files(present, expected));
}

TEST_CASE("provision: old + new both present, expects new -> true (extra ignored)") {
    WS present{L"gemma-4-E2B-it-UD-IQ2_M.gguf", L"gemma-4-E2B-it-Q3_K_S.gguf"};
    WS expected{L"gemma-4-E2B-it-Q3_K_S.gguf"};
    CHECK(dir_satisfies_expected_files(present, expected));
}

TEST_CASE("provision: a missing expected file -> false") {
    WS present{L"config.json", L"tokenizer.json", L"tokenizer_config.json"};
    WS expected{L"config.json", L"tokenizer.json", L"tokenizer_config.json", L"weights.gguf"};
    CHECK_FALSE(dir_satisfies_expected_files(present, expected));
}

TEST_CASE("provision: multi-subdir set present -> true") {
    WS present{L"model.gguf", L"mmproj/model.gguf", L"extra/sidecar.json"};
    WS expected{L"model.gguf", L"mmproj/model.gguf", L"extra/sidecar.json"};
    CHECK(dir_satisfies_expected_files(present, expected));
}

TEST_CASE("provision: native backslash present vs forward-slash expected -> true") {
    WS present{L"mmproj\\model.gguf", L"extra\\sidecar.json"};
    WS expected{L"mmproj/model.gguf", L"extra/sidecar.json"};
    CHECK(dir_satisfies_expected_files(present, expected));
}

TEST_CASE("provision: case-insensitive filename match -> true") {
    WS present{L"model.gguf"};
    WS expected{L"Model.GGUF"};
    CHECK(dir_satisfies_expected_files(present, expected));
}

TEST_CASE("provision: empty expected -> false (caller does loose fallback)") {
    WS present{L"anything.gguf"};
    CHECK_FALSE(dir_satisfies_expected_files(present, WS{}));
}

TEST_CASE("provision: empty present, non-empty expected -> false") {
    WS expected{L"model.gguf"};
    CHECK_FALSE(dir_satisfies_expected_files(WS{}, expected));
}

TEST_CASE("provision: present is a strict superset of expected -> true") {
    WS present{L"model.gguf", L"README.md", L".complete", L"extra.bin"};
    WS expected{L"model.gguf"};
    CHECK(dir_satisfies_expected_files(present, expected));
}

TEST_CASE("provision: one required subdir file missing -> false") {
    WS present{L"model.gguf", L"mmproj/model.gguf"};
    WS expected{L"model.gguf", L"mmproj/model.gguf", L"extra/sidecar.json"};
    CHECK_FALSE(dir_satisfies_expected_files(present, expected));
}

TEST_CASE("provision: normalize_model_path lowercases and unifies separators") {
    CHECK(normalize_model_path(L"MMproj\\Model.GGUF") == L"mmproj/model.gguf");
}

TEST_CASE("model_dir_files_ready: base GGUF counts") {
    CHECK(model_dir_files_ready({"model.gguf"}));
    CHECK(model_dir_files_ready({"Model.GGUF", "adapter.gguf"}));
    CHECK(model_dir_files_ready({"adapter.gguf"}));
    CHECK(model_dir_files_ready({"ADAPTER.GGUF"}));
}

TEST_CASE("model_dir_files_ready: junk-only directories are not servable") {
    CHECK_FALSE(model_dir_files_ready({}));
    CHECK_FALSE(model_dir_files_ready({"README.md", ".complete", "manifest.json"}));
    CHECK_FALSE(model_dir_files_ready({"notgguf", "gguf", ".gguf-tmp"}));
}

TEST_CASE("provision: licence pairing requires LICENSE next to the weights") {
    // Catalogue entries list LICENSE in files[]; a weights-only dir is stale.
    WS present{L"VisionPsy2-490M-Q4_K_M.gguf"};
    WS expected{L"VisionPsy2-490M-Q4_K_M.gguf", L"LICENSE"};
    CHECK_FALSE(dir_satisfies_expected_files(present, expected));
    present.push_back(L"LICENSE");
    CHECK(dir_satisfies_expected_files(present, expected));
}

TEST_CASE("provision: a NOTICE entry in files[] is required like LICENSE") {
    WS present{L"VisionPsy2-490M-Q4_K_M.gguf", L"LICENSE"};
    WS expected{L"VisionPsy2-490M-Q4_K_M.gguf", L"LICENSE", L"NOTICE"};
    CHECK_FALSE(dir_satisfies_expected_files(present, expected));
    present.push_back(L"NOTICE");
    CHECK(dir_satisfies_expected_files(present, expected));
}

TEST_CASE("USB inventory identifies the missing GGUF path before publication") {
    const std::vector<std::wstring> expected{L"VisionPsy2-490M-Q4_K_M.gguf", L"mmproj/model.gguf"};
    CHECK(xllama::missing_usb_model_file({L"VisionPsy2-490M-Q4_K_M.gguf"}, expected) ==
          L"mmproj/model.gguf");
    CHECK(xllama::missing_usb_model_file({L"visionpsy2-490m-q4_k_m.gguf", L"mmproj\\model.gguf"},
                                         expected)
              .empty());
}

TEST_CASE("uncatalogued GGUF USB imports need a GGUF beside the directory") {
    CHECK(xllama::missing_usb_model_file({}, {L"VisionPsy2-490M-Q4_K_M.gguf"}) ==
          L"VisionPsy2-490M-Q4_K_M.gguf");
    CHECK(xllama::missing_usb_model_file({L"VisionPsy2-490M-Q4_K_M.gguf"}, {}).empty() == false);
    CHECK(xllama::missing_usb_model_file({L"VisionPsy2-490M-Q4_K_M.gguf"},
                                         {L"VisionPsy2-490M-Q4_K_M.gguf"})
              .empty());
}

TEST_CASE("catalogued GGUF USB imports need no ORT config") {
    const std::vector<std::wstring> expected{L"VisionPsy2-490M-Q4_K_M.gguf"};
    CHECK(xllama::missing_usb_model_file(expected, expected).empty());
    CHECK(xllama::missing_usb_model_file({}, expected) == L"VisionPsy2-490M-Q4_K_M.gguf");
}
