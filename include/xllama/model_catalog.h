// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// Runtime model catalogue: the models.tsv format the app downloads from.
// Pure functions only (no llama.h, no I/O) so the rules are host-testable.
//
// Format, one model per line, TAB separated:
//   id  file  bytes  sha256  status  ram_gb  url  description
// `#` starts a comment line, blank lines are skipped. ID.mmproj is the
// projector of model ID and follows its base line.

#pragma once

#include <cstdint>
#include <exception>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace xllama {

struct ModelCatalogEntry {
    std::string id;
    std::string file;
    std::uint64_t bytes = 0;
    std::string sha256;
    std::string status; // "validated" or "experimental"
    int ram_gb = 0;
    std::string url;
    std::string description;
};

struct ModelCatalog {
    std::vector<ModelCatalogEntry> entries;
    std::string error; // empty when the whole file parsed

    bool ok() const {
        return error.empty();
    }
    const ModelCatalogEntry* find(const std::string& id) const {
        for (const ModelCatalogEntry& e : entries)
            if (e.id == id)
                return &e;
        return nullptr;
    }
    // First validated entry: the default of a download without an id.
    const ModelCatalogEntry* default_entry() const {
        for (const ModelCatalogEntry& e : entries)
            if (e.status == "validated")
                return &e;
        return nullptr;
    }
};

// Parses and validates models.tsv. The first problem found stops the parse
// and lands in ModelCatalog::error, so a half-trusted catalogue is never used.
inline ModelCatalog parse_models_tsv(const std::string& text) {
    ModelCatalog cat;
    std::map<std::string, bool> seen_id;
    std::map<std::string, bool> seen_file;
    std::size_t lineno = 0;
    std::istringstream in(text);
    std::string line;
    const auto fail = [&](const std::string& why) {
        cat.error = "line " + std::to_string(lineno) + ": " + why;
        return cat;
    };
    while (std::getline(in, line)) {
        ++lineno;
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        if (line.empty() || line[0] == '#')
            continue;
        std::vector<std::string> f;
        std::size_t start = 0;
        for (;;) {
            const std::size_t tab = line.find('\t', start);
            f.push_back(line.substr(start, tab == std::string::npos ? tab : tab - start));
            if (tab == std::string::npos)
                break;
            start = tab + 1;
        }
        if (f.size() != 8)
            return fail("expected 8 fields, got " + std::to_string(f.size()));
        ModelCatalogEntry e;
        e.id = f[0];
        e.file = f[1];
        e.sha256 = f[3];
        e.status = f[4];
        e.url = f[6];
        e.description = f[7];
        if (e.id.empty() || seen_id.count(e.id))
            return fail("duplicate or empty id " + e.id);
        if (e.file.empty() || seen_file.count(e.file))
            return fail("duplicate or empty file " + e.file);
        if (e.file.size() < 6 || e.file.compare(e.file.size() - 5, 5, ".gguf") != 0)
            return fail("file is not .gguf: " + e.file);
        if (f[2].empty() || f[2].find_first_not_of("0123456789") != std::string::npos)
            return fail("bytes is not a positive integer");
        try {
            e.bytes = std::stoull(f[2]);
        } catch (const std::exception&) {
            return fail("bytes out of range");
        }
        if (e.bytes == 0)
            return fail("bytes is zero");
        if (e.sha256.size() != 64 ||
            e.sha256.find_first_not_of("0123456789abcdef") != std::string::npos)
            return fail("sha256 is not 64 lowercase hex digits");
        if (e.status != "validated" && e.status != "experimental")
            return fail("status must be validated or experimental");
        if (f[5].empty() || f[5].find_first_not_of("0123456789") != std::string::npos)
            return fail("ram_gb is not an integer");
        try {
            e.ram_gb = std::stoi(f[5]);
        } catch (const std::exception&) {
            return fail("ram_gb out of range");
        }
        if (e.url.rfind("https://", 0) != 0)
            return fail("url is not https");
        seen_id[e.id] = true;
        seen_file[e.file] = true;
        cat.entries.push_back(std::move(e));
    }
    if (cat.entries.empty())
        return fail("no model rows");
    if (!cat.default_entry())
        return fail("no validated model to use as the default");
    return cat;
}

} // namespace xllama
