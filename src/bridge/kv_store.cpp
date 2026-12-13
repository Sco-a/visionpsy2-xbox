// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT

#include "xllama/kv_store.h"

#include "xllama/local_knob.h"
#include "xllama/prefix_snapshot.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace xllama {

namespace {
constexpr const char* kExt = ".kv";
constexpr const char* kIdxExt = ".idx";
constexpr const char* kTmpExt = ".tmp";
constexpr const char* kBadExt = ".bad";
// Mirrors the v1 header written by Session::save_state. Nothing here rewrites
// that blob: this reader only checks that the declared sizes fit the file.
constexpr const char* kStateMagic = "xllama-kv";
constexpr const char* kCheckpointMagic = "xllama-ckpt";
constexpr uint64_t kMaxStateBytes = 512ull << 20;
constexpr uint64_t kMaxTokens = 1ull << 20;

struct Snapshot {
    std::filesystem::path path;
    std::filesystem::file_time_type mtime;
    uint64_t bytes;
};

// Snapshots newest-first, plus the abandoned .tmp files pruning has to clear.
std::vector<Snapshot> scan(const std::string& dir, std::vector<std::filesystem::path>* tmps) {
    std::vector<Snapshot> out;
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator(dir, ec)) {
        if (ec)
            break;
        if (!e.is_regular_file(ec))
            continue;
        const auto ext = e.path().extension().string();
        if (ext == kTmpExt) {
            if (tmps)
                tmps->push_back(e.path());
            continue;
        }
        if (ext != kExt)
            continue;
        std::error_code ec2;
        const auto t = std::filesystem::last_write_time(e.path(), ec2);
        const auto n = std::filesystem::file_size(e.path(), ec2);
        if (ec2)
            continue;
        out.push_back({e.path(), t, static_cast<uint64_t>(n)});
    }
    std::sort(out.begin(), out.end(),
              [](const Snapshot& a, const Snapshot& b) { return a.mtime > b.mtime; });
    return out;
}

std::string hex16(uint64_t v) {
    char buf[17] = {};
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(v));
    return std::string(buf);
}

bool parse_hex16(const std::string& s, uint64_t* out) {
    if (s.size() != 16)
        return false;
    uint64_t v = 0;
    for (const char c : s) {
        uint64_t d = 0;
        if (c >= '0' && c <= '9')
            d = static_cast<uint64_t>(c - '0');
        else if (c >= 'a' && c <= 'f')
            d = static_cast<uint64_t>(c - 'a' + 10);
        else
            return false;
        v = (v << 4) | d;
    }
    *out = v;
    return true;
}

bool parse_u64(const std::string& s, uint64_t* out) {
    if (s.empty())
        return false;
    uint64_t v = 0;
    for (const char c : s) {
        const auto uc = static_cast<unsigned char>(c);
        if (!std::isdigit(uc))
            return false;
        const uint64_t d = static_cast<uint64_t>(c - '0');
        if (v > (std::numeric_limits<uint64_t>::max() - d) / 10)
            return false;
        v = v * 10 + d;
    }
    *out = v;
    return true;
}

uint64_t now_us() {
    const auto n = std::chrono::duration_cast<std::chrono::microseconds>(
                       std::chrono::system_clock::now().time_since_epoch())
                       .count();
    return n > 0 ? static_cast<uint64_t>(n) : 0;
}

uint64_t mtime_us(const std::filesystem::path& p) {
    std::error_code ec;
    const auto t = std::filesystem::last_write_time(p, ec);
    if (ec)
        return 0;
    const auto n =
        std::chrono::duration_cast<std::chrono::microseconds>(t.time_since_epoch()).count();
    return n > 0 ? static_cast<uint64_t>(n) : 0;
}

// Everything the cheap state check needs, read from the v1 header + trailer.
struct StateHeader {
    uint64_t n_state = 0;
    uint64_t n_tokens = 0;
    uint64_t checkpoint_n = 0;
    uint64_t checkpoint_bytes = 0;
    std::string fingerprint;
};

KvStore::StateStatus read_state_header(const std::string& path, StateHeader* h, std::string* err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        if (err)
            *err = "no state file at " + path;
        return KvStore::StateStatus::Missing;
    }
    char buf[512] = {};
    f.getline(buf, sizeof(buf));
    std::string line(buf);
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n'))
        line.pop_back();
    const std::size_t t0 = line.find('\t');
    const std::size_t t1 = t0 == std::string::npos ? t0 : line.find('\t', t0 + 1);
    const std::size_t t2 = t1 == std::string::npos ? t1 : line.find('\t', t1 + 1);
    if (t0 == std::string::npos || t1 == std::string::npos || t2 == std::string::npos) {
        if (err)
            *err = "malformed state header";
        return KvStore::StateStatus::Corrupt;
    }
    if (line.substr(0, t0) != kStateMagic) {
        if (err)
            *err = "not an xllama KV state file";
        return KvStore::StateStatus::NotXllama;
    }
    uint64_t n_state = 0;
    uint64_t n_tokens = 0;
    if (!parse_u64(line.substr(t0 + 1, t1 - t0 - 1), &n_state) ||
        !parse_u64(line.substr(t1 + 1, t2 - t1 - 1), &n_tokens) || n_state == 0 ||
        n_state > kMaxStateBytes || n_tokens == 0 || n_tokens > kMaxTokens) {
        if (err)
            *err = "state header out of range";
        return KvStore::StateStatus::Corrupt;
    }

    const auto off = f.tellg();
    const uint64_t header_bytes =
        off > 0 ? static_cast<uint64_t>(off) : static_cast<uint64_t>(line.size()) + 1;
    std::error_code ec;
    const uint64_t total = static_cast<uint64_t>(std::filesystem::file_size(path, ec));
    if (ec)
        return KvStore::StateStatus::Missing;
    const uint64_t tokens_bytes = n_tokens * static_cast<uint64_t>(sizeof(int32_t));
    if (tokens_bytes > std::numeric_limits<uint64_t>::max() - header_bytes ||
        header_bytes + tokens_bytes > std::numeric_limits<uint64_t>::max() - n_state) {
        if (err)
            *err = "state size overflow";
        return KvStore::StateStatus::Corrupt;
    }
    const uint64_t body_end = header_bytes + tokens_bytes + n_state;
    if (total < body_end) {
        if (err)
            *err = "state file truncated";
        return KvStore::StateStatus::Corrupt;
    }

    // The optional recurrent-state trailer is short; checking its declared
    // length catches a truncated checkpoint without reading the KV blob.
    uint64_t checkpoint_n = 0;
    uint64_t checkpoint_bytes = 0;
    if (total > body_end) {
        f.clear();
        f.seekg(static_cast<std::streamoff>(body_end));
        char ck[96] = {};
        f.getline(ck, sizeof(ck));
        std::string cl(ck);
        while (!cl.empty() && (cl.back() == '\r' || cl.back() == '\n'))
            cl.pop_back();
        const std::size_t c0 = cl.find('\t');
        const std::size_t c1 = c0 == std::string::npos ? c0 : cl.find('\t', c0 + 1);
        if (c0 != std::string::npos && c1 != std::string::npos &&
            cl.substr(0, c0) == kCheckpointMagic) {
            uint64_t n = 0;
            uint64_t bytes = 0;
            if (!parse_u64(cl.substr(c0 + 1, c1 - c0 - 1), &n) ||
                !parse_u64(cl.substr(c1 + 1), &bytes) || n == 0 || n > n_tokens || bytes == 0 ||
                bytes > kMaxStateBytes) {
                if (err)
                    *err = "malformed checkpoint trailer";
                return KvStore::StateStatus::Corrupt;
            }
            const auto ck_end = f.tellg();
            const uint64_t ck_off =
                ck_end > 0 ? static_cast<uint64_t>(ck_end) : body_end + cl.size() + 1;
            if (ck_off > std::numeric_limits<uint64_t>::max() - bytes || ck_off + bytes > total) {
                if (err)
                    *err = "checkpoint trailer truncated";
                return KvStore::StateStatus::Corrupt;
            }
            checkpoint_n = n;
            checkpoint_bytes = bytes;
        }
    }
    if (h) {
        h->n_state = n_state;
        h->n_tokens = n_tokens;
        h->checkpoint_n = checkpoint_n;
        h->checkpoint_bytes = checkpoint_bytes;
        h->fingerprint = line.substr(t2 + 1);
    }
    return KvStore::StateStatus::Ok;
}

} // namespace

bool KvStore::valid_id(const std::string& id) {
    if (id.empty() || id.size() > 64)
        return false;
    for (const char c : id) {
        const auto uc = static_cast<unsigned char>(c);
        if (!std::isalnum(uc) && c != '-' && c != '_')
            return false;
    }
    return true;
}

std::string KvStore::path_for(const std::string& id) const {
    if (dir.empty() || !valid_id(id))
        return {};
    return (std::filesystem::path(dir) / (id + kExt)).string();
}

std::string KvStore::manifest_path_for(const std::string& key) const {
    if (dir.empty() || !valid_id(key))
        return {};
    return (std::filesystem::path(dir) / (key + kIdxExt)).string();
}

void KvStore::erase(const std::string& id) const {
    const std::string p = path_for(id);
    if (p.empty())
        return;
    std::error_code ec;
    std::filesystem::remove(p, ec);
    std::filesystem::remove(p + kTmpExt, ec);
    const std::string idx = manifest_path_for(id);
    if (!idx.empty()) {
        std::filesystem::remove(idx, ec);
        std::filesystem::remove(idx + kTmpExt, ec);
    }
}

std::string KvStore::key_for(const std::string& model_id, const std::string& prompt) {
    const std::string ab = model_id + '\0' + prompt;
    const std::string ba = prompt + '\0' + model_id;
    return hex16(prefix_snapshot_hash(ab)) + hex16(prefix_snapshot_hash(ba, 0x9e3779b97f4a7c15ull));
}

KvStore::Budget KvStore::Budget::from_knobs() {
    Budget b;
    b.max_files = static_cast<size_t>(
        read_local_int_in("kv-cache-files.txt", static_cast<int>(kKvStoreMaxFiles), 3, 16));
    b.max_bytes = static_cast<uint64_t>(read_local_int_in(
                      "kv-cache-mb.txt", static_cast<int>(kKvStoreMaxBytes >> 20), 32, 512))
                  << 20;
    return b;
}

bool KvStore::write_manifest(const std::string& key, const Manifest& m, std::string* err) const {
    const std::string p = manifest_path_for(key);
    if (p.empty() || m.key != key) {
        if (err)
            *err = "invalid snapshot key";
        return false;
    }
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        if (err)
            *err = "cannot create " + dir;
        return false;
    }
    std::ostringstream os;
    os << kManifestMagic << ' ' << kManifestVersion << ' ' << m.key << ' ' << hex16(m.model_hash)
       << ' ' << hex16(m.fingerprint_hash) << ' ' << m.state_bytes << ' ' << m.n_tokens << ' '
       << m.checkpoint_n << ' ' << m.checkpoint_bytes << ' ' << m.last_used_us << ' '
       << (m.legacy_v1 ? 1 : 0) << ' ';
    const std::string body = os.str();
    const std::string line = body + hex16(prefix_snapshot_hash(body)) + "\n";
    const std::string tmp = p + kTmpExt;
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) {
            if (err)
                *err = "cannot open " + tmp;
            return false;
        }
        f.write(line.data(), static_cast<std::streamsize>(line.size()));
        f.close();
        if (f.fail()) {
            std::filesystem::remove(tmp, ec);
            if (err)
                *err = "write failed for " + tmp;
            return false;
        }
    }
    std::filesystem::rename(tmp, p, ec);
    if (ec) {
        std::filesystem::remove(tmp, ec);
        if (err)
            *err = "rename failed: " + ec.message();
        return false;
    }
    return true;
}

bool KvStore::read_manifest(const std::string& key, Manifest* m, std::string* err) const {
    if (!m) {
        if (err)
            *err = "no manifest output";
        return false;
    }
    const std::string p = manifest_path_for(key);
    if (p.empty()) {
        if (err)
            *err = "invalid snapshot key";
        return false;
    }
    std::ifstream f(p, std::ios::binary);
    if (!f) {
        if (err)
            *err = "no manifest at " + p;
        return false;
    }
    std::string line;
    std::getline(f, line);
    while (!line.empty() && line.back() == '\r')
        line.pop_back();
    std::istringstream is(line);
    std::vector<std::string> fv;
    std::string word;
    while (is >> word)
        fv.push_back(word);
    const auto bad = [err](const char* why) {
        if (err)
            *err = why;
        return false;
    };
    if (fv.size() != 12)
        return bad("malformed snapshot manifest");
    if (fv[0] != kManifestMagic)
        return bad("not an xllama snapshot manifest");
    uint64_t version = 0;
    if (!parse_u64(fv[1], &version) || version != kManifestVersion)
        return bad("unsupported snapshot manifest version");
    if (!valid_id(fv[2]) || fv[2] != key)
        return bad("manifest key mismatch");
    uint64_t sum = 0;
    if (!parse_hex16(fv[11], &sum))
        return bad("malformed manifest checksum");
    std::string body;
    for (std::size_t i = 0; i < 11; ++i) {
        body += fv[i];
        body += ' ';
    }
    if (sum != prefix_snapshot_hash(body))
        return bad("snapshot manifest checksum mismatch");

    Manifest out;
    out.key = fv[2];
    uint64_t legacy = 0;
    if (!parse_hex16(fv[3], &out.model_hash) || !parse_hex16(fv[4], &out.fingerprint_hash) ||
        !parse_u64(fv[5], &out.state_bytes) || !parse_u64(fv[6], &out.n_tokens) ||
        !parse_u64(fv[7], &out.checkpoint_n) || !parse_u64(fv[8], &out.checkpoint_bytes) ||
        !parse_u64(fv[9], &out.last_used_us) || !parse_u64(fv[10], &legacy) || legacy > 1) {
        return bad("malformed snapshot manifest");
    }
    out.legacy_v1 = legacy != 0;
    *m = std::move(out);
    return true;
}

KvStore::StateStatus KvStore::check_state(const std::string& key, std::string* err) const {
    const std::string p = state_path_for(key);
    if (p.empty()) {
        if (err)
            *err = "invalid snapshot key";
        return StateStatus::Corrupt;
    }
    return read_state_header(p, nullptr, err);
}

bool KvStore::touch(const std::string& key) const {
    if (dir.empty() || !valid_id(key))
        return false;
    bool ok = false;
    Manifest m;
    if (read_manifest(key, &m, nullptr)) {
        m.last_used_us = now_us();
        ok = write_manifest(key, m, nullptr);
    }
    std::error_code ec;
    const std::string p = state_path_for(key);
    if (!p.empty() && std::filesystem::exists(p, ec)) {
        std::filesystem::last_write_time(p, std::filesystem::file_time_type::clock::now(), ec);
        if (!ec)
            ok = true;
    }
    return ok;
}

KvStore::MigrationReport KvStore::migrate_legacy(std::string* err) const {
    MigrationReport report;
    if (dir.empty())
        return report;
    std::error_code ec;
    for (std::filesystem::directory_iterator it(dir, ec), end; it != end && !ec; it.increment(ec)) {
        const auto p = it->path();
        if (p.extension().string() != kExt || !it->is_regular_file(ec))
            continue;
        const std::string key = p.stem().string();
        const std::string idx = manifest_path_for(key);
        if (!valid_id(key) || std::filesystem::exists(idx, ec))
            continue;
        StateHeader h;
        std::string why;
        const StateStatus st = read_state_header(p.string(), &h, &why);
        if (st == StateStatus::Missing)
            continue; // vanished between scan and open: nothing to migrate
        if (st == StateStatus::Ok) {
            Manifest m;
            m.key = key;
            m.model_hash = prefix_snapshot_hash(h.fingerprint);
            m.fingerprint_hash = prefix_snapshot_hash(h.fingerprint, 0x9e3779b97f4a7c15ull);
            m.state_bytes = h.n_state;
            m.n_tokens = h.n_tokens;
            m.checkpoint_n = h.checkpoint_n;
            m.checkpoint_bytes = h.checkpoint_bytes;
            m.last_used_us = mtime_us(p);
            m.legacy_v1 = true;
            if (write_manifest(key, m, &why))
                ++report.adopted;
            else if (err)
                *err += "could not adopt " + key + ": " + why + "\n";
            continue;
        }
        ++report.corrupt;
        std::filesystem::rename(p, p.string() + kBadExt, ec);
        if (!ec)
            ++report.quarantined;
        else if (err)
            *err += "could not quarantine " + key + ": " + ec.message() + "\n";
    }
    return report;
}

void KvStore::prune(const Budget& budget) const {
    if (dir.empty())
        return;
    std::vector<std::filesystem::path> tmps;
    const auto snaps = scan(dir, &tmps);
    std::error_code ec;
    for (const auto& t : tmps)
        std::filesystem::remove(t, ec);

    struct Entry {
        std::filesystem::path path;
        std::string key;
        uint64_t bytes = 0;
        uint64_t stamp = 0;
    };
    std::vector<Entry> entries;
    for (const auto& s : snaps) {
        Entry e;
        e.path = s.path;
        e.key = s.path.stem().string();
        e.bytes = s.bytes;
        e.stamp = mtime_us(s.path);
        Manifest m;
        if (valid_id(e.key) && read_manifest(e.key, &m, nullptr)) {
            e.stamp = m.last_used_us;
            const std::string idx = manifest_path_for(e.key);
            std::error_code ec2;
            const auto n = std::filesystem::file_size(idx, ec2);
            if (!ec2)
                e.bytes += static_cast<uint64_t>(n);
        }
        entries.push_back(std::move(e));
    }
    // Newest first: keep the most recently used entries and evict the oldest.
    std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
        if (a.stamp != b.stamp)
            return a.stamp > b.stamp;
        return a.key < b.key;
    });
    uint64_t kept_bytes = 0;
    size_t kept = 0;
    for (const auto& e : entries) {
        if (kept < budget.max_files &&
            e.bytes <= std::numeric_limits<uint64_t>::max() - kept_bytes &&
            kept_bytes + e.bytes <= budget.max_bytes) {
            ++kept;
            kept_bytes += e.bytes;
            continue;
        }
        std::filesystem::remove(e.path, ec);
        if (valid_id(e.key)) {
            const std::string idx = manifest_path_for(e.key);
            std::filesystem::remove(idx, ec);
            std::filesystem::remove(idx + kTmpExt, ec);
        }
    }

    // Quarantined files are invalid, but still bounded: keep only the newest
    // max_files of them so a stream of corrupt files cannot fill LocalState.
    std::vector<std::pair<std::filesystem::file_time_type, std::filesystem::path>> bad;
    for (std::filesystem::directory_iterator it(dir, ec), end; it != end && !ec; it.increment(ec)) {
        if (it->path().extension().string() == kBadExt && it->is_regular_file(ec))
            bad.emplace_back(std::filesystem::last_write_time(it->path(), ec), it->path());
    }
    if (bad.size() > budget.max_files) {
        std::sort(bad.begin(), bad.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
        for (std::size_t i = budget.max_files; i < bad.size(); ++i)
            std::filesystem::remove(bad[i].second, ec);
    }
}

void KvStore::prune(size_t max_files, uint64_t max_bytes) const {
    prune(Budget{max_files, max_bytes});
}

uint64_t KvStore::total_bytes() const {
    if (dir.empty())
        return 0;
    uint64_t sum = 0;
    for (const auto& s : scan(dir, nullptr))
        sum += s.bytes;
    return sum;
}

} // namespace xllama
