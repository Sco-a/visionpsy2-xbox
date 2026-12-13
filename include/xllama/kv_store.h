// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
// xllama::KvStore — on-disk KV snapshots, one per conversation (#170b), plus
// the C6 sidecar that makes a snapshot reusable across restart and conversations.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace xllama {

// A snapshot is cached work, never a source of truth: any of them may be
// missing, stale, or refused at load time, and every caller must fall back to
// a normal prefill. That is what makes unconditional pruning safe — dropping a
// snapshot costs a re-prefill, nothing else.
//
// Size discipline matters here: a snapshot is ~12 KiB per resident token
// (measured: 17.6 MB for a 1476-token LFM2.5 conversation at n_ctx 2048), and
// Dev Mode ships with ~2.2 GB free (uwp-constraints §9), so the pool is capped
// both by file count and by total bytes.
struct KvStore {
    std::string dir;

    // Conversation ids come from the chat UI. Refuse anything that is not a
    // plain identifier, so an id can never reach outside `dir`.
    static bool valid_id(const std::string& id);

    // Empty string when the id is unusable.
    std::string path_for(const std::string& id) const;

    void erase(const std::string& id) const;

    // Keep at most max_files snapshots and max_bytes in total, dropping the
    // least recently modified first. Also removes .tmp files abandoned by an
    // interrupted save.
    void prune(size_t max_files, uint64_t max_bytes) const;

    uint64_t total_bytes() const;

    // ---------------------------------------------------------------------
    // C6 — multi-conversation reuse across restart.
    //
    // The state blob keeps its existing v1 layout (written by Session::save_state):
    //   "xllama-kv\t<n_state>\t<n_tokens>\t<fingerprint>\n" + tokens + state
    //   [ + "xllama-ckpt\t<n>\t<bytes>\n" + recurrent-state blob ]
    // Only a small sibling `.idx` sidecar is new. It carries a signature, a
    // version, the stable model+prompt key and a checksum. A v1 snapshot with
    // no sidecar stays loadable by old and new builds alike; migrate_legacy()
    // adopts it without rewriting or deleting the state file.
    // ---------------------------------------------------------------------

    // Signature and version of the new sidecar. A file with another signature
    // or a newer version is refused, never silently overwritten.
    static constexpr const char* kManifestMagic = "XLLAMAKV2";
    static constexpr int kManifestVersion = 2;

    struct Budget {
        size_t max_files = 3;              // kKvStoreMaxFiles, legacy default
        uint64_t max_bytes = 192ull << 20; // kKvStoreMaxBytes, legacy default

        // LocalState\kv-cache-files.txt (3..16, default 3) and
        // LocalState\kv-cache-mb.txt (32..512, default 192). Clamped: raising
        // the file count never raises the byte ceiling past the conservative
        // default envelope, which stays far inside the console disk budget.
        static Budget from_knobs();
    };

    // Metadata about one snapshot. All fields are numeric so the sidecar is a
    // single checksummed line with no quoting rules. |fingerprint_hash| is a
    // cheap advisory check; Session::load_state still compares the real
    // model/n_ctx/KV-quant/LoRA fingerprint from the state header.
    struct Manifest {
        std::string key;               // stable key, or adopted legacy chat id
        uint64_t model_hash = 0;       // hash of the model id that created it
        uint64_t fingerprint_hash = 0; // hash of the v1 header fingerprint
        uint64_t state_bytes = 0;
        uint64_t n_tokens = 0;
        uint64_t checkpoint_n = 0; // recurrent-state checkpoint (0 = none)
        uint64_t checkpoint_bytes = 0;
        uint64_t last_used_us = 0; // LRU stamp; only the ordering matters
        bool legacy_v1 = false;
    };

    enum class StateStatus {
        Ok,        // header and declared sizes fit inside the file
        Missing,   // no state file
        NotXllama, // a file exists but does not carry the v1 magic
        Corrupt,   // malformed header, implausible size, or truncated blob
    };

    struct MigrationReport {
        size_t adopted = 0;     // valid v1 file got a sidecar
        size_t corrupt = 0;     // invalid file found
        size_t quarantined = 0; // invalid file renamed to .bad (never deleted)
    };

    // Stable, collision-tolerant key for a (model, prompt) pair: two FNV-1a
    // words = 32 hex chars, which is a valid_id() and safe as a filename.
    static std::string key_for(const std::string& model_id, const std::string& prompt);

    std::string state_path_for(const std::string& key) const {
        return path_for(key);
    }
    std::string manifest_path_for(const std::string& key) const;

    // Atomic sidecar write (sibling .tmp + rename). A failed write leaves any
    // existing valid sidecar untouched; only the .tmp is removed.
    bool write_manifest(const std::string& key, const Manifest& m, std::string* err) const;
    bool read_manifest(const std::string& key, Manifest* m, std::string* err) const;

    // Refresh the LRU stamp in the sidecar and the mtime of the state file, so
    // both the new and the legacy prune order agree.
    bool touch(const std::string& key) const;

    // Cheap validation of the v1 header and declared sizes; does not read the
    // multi-MB blob. A refused file is never modified here.
    StateStatus check_state(const std::string& key, std::string* err) const;

    // Adopt v1 snapshots that have no sidecar. Valid files are left byte-for-
    // byte intact and only gain a manifest; corrupt files are quarantined as
    // `.bad` instead of being deleted. Idempotent.
    MigrationReport migrate_legacy(std::string* err) const;

    // LRU over the same files as prune(max_files, max_bytes), but using the
    // sidecar stamp when present. Valid snapshots are only removed here, and
    // only when they fall outside the configured budget.
    void prune(const Budget& budget) const;
};

inline constexpr size_t kKvStoreMaxFiles = 3;
inline constexpr uint64_t kKvStoreMaxBytes = 192ull << 20;

} // namespace xllama
