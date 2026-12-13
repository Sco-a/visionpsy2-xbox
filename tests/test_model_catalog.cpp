// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// models.tsv runtime catalogue parser. No GGUF required.

#include <doctest/doctest.h>

#include "xllama/model_catalog.h"

#include <string>

using namespace xllama;

namespace {
const char* kRow =
    "m1\tm1.gguf\t1234\taaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\t"
    "validated\t2\thttps://example.com/m1.gguf\tModel one";
const char* kRow2 =
    "m1.mmproj\tmmproj.gguf\t99\tbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\t"
    "experimental\t1\thttps://example.com/mmproj.gguf\tProjector";
} // namespace

TEST_CASE("catalog: parses rows, comments and lookups") {
    const std::string text = std::string("# header\n\n") + kRow + "\n" + kRow2 + "\n";
    const ModelCatalog c = parse_models_tsv(text);
    REQUIRE(c.ok());
    REQUIRE(c.entries.size() == 2);
    CHECK(c.entries[0].id == "m1");
    CHECK(c.entries[0].bytes == 1234);
    CHECK(c.entries[0].ram_gb == 2);
    REQUIRE(c.default_entry() != nullptr);
    CHECK(c.default_entry()->id == "m1");
    REQUIRE(c.find("m1.mmproj") != nullptr);
    CHECK(c.find("m1.mmproj")->bytes == 99);
    CHECK(c.find("nope") == nullptr);
}

TEST_CASE("catalog: a malformed catalogue is rejected whole") {
    CHECK_FALSE(parse_models_tsv("").ok());                              // no rows
    CHECK_FALSE(parse_models_tsv(std::string(kRow) + "\n" + kRow).ok()); // duplicate id
    CHECK_FALSE(parse_models_tsv(std::string(kRow) + "\textra\n").ok()); // 9 fields
    CHECK_FALSE(parse_models_tsv(kRow2).ok());                           // no validated default

    std::string bad = kRow;
    bad.replace(bad.find("https://"), 8, "http://");
    CHECK_FALSE(parse_models_tsv(bad).ok());

    bad = kRow;
    bad.replace(bad.find("validated"), 9, "maybe");
    CHECK_FALSE(parse_models_tsv(bad).ok());

    // All-digit but overflowing fields must reject, not throw (the parser
    // runs on an uploadable LocalState file; an exception there is a crash).
    bad = kRow;
    bad.replace(bad.find("1234"), 4, "99999999999999999999999999");
    CHECK_FALSE(parse_models_tsv(bad).ok());

    bad = kRow;
    bad.replace(bad.find("\t2\t"), 3, "\t9999999999\t");
    CHECK_FALSE(parse_models_tsv(bad).ok());
}
