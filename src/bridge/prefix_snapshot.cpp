// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// Compile-time guard for the disk-snapshot policy.
//
// All disk-snapshot policy deliberately lives inline in
// include/xllama/prefix_snapshot.h: KvStore (already in the CMake source list)
// calls prefix_snapshot_hash() and plan_disk_snapshot() from there, so the
// policy needs no build-file change and cannot leave a declared-but-undefined
// symbol behind. This translation unit
// is the single place where the wire invariants are asserted; it has no
// exported symbols and is safe to add to any source list.
#include "xllama/prefix_snapshot.h"

#include <cstddef>

namespace xllama {
namespace {

static_assert(kPrefixSnapshotTailSlack > 0,
              "the head checkpoint must leave a tail to prefill and seed logits");
static_assert(kPrefixCheckpointStep % 512 == 0,
              "the checkpoint grid must stay aligned with the 512-token ubatch");
static_assert(kPrefixCheckpointGridBytes <= 32u * 1024u * 1024u,
              "the in-memory grid must stay inside its conservative budget");
static_assert(prefix_snapshot_hash("") == 14695981039346656037ull,
              "the FNV-1a basis is shared with the KvStore sidecar checksum");

} // namespace
} // namespace xllama
