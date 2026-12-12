// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 InferX Open Inference Team
// InferVK - see LICENSE at the repository root. No warranty.
// Qwen2 byte-level BPE, read straight out of the LM GGUF: `tokenizer.ggml.tokens` is the vocab and
// `tokenizer.ggml.merges` the merge list. Pre-tokenisation follows the Qwen2 regex closely enough
// to reproduce its splits for ordinary caption/lyric text.
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace ofc {
class GgufFile;
}  // namespace ofc

namespace ofc {
namespace audio {

class SaBpe {
public:
    bool load(const ofc::GgufFile& gguf, std::string& err);
    std::vector<int> encode(const std::string& utf8) const;
    bool loaded() const { return !vocab_.empty(); }

private:
    struct Symbol {
        std::string s;
    };
    std::unordered_map<std::string, int> vocab_;
    std::unordered_map<std::string, int> ranks_;   // "a b" -> merge rank
    std::unordered_map<uint32_t, std::string> byteToChar_;
    std::unordered_map<uint32_t, uint32_t> charToByte_;
    std::vector<int> encodeChunk(const std::string& chunk) const;
};

}  // namespace audio
}  // namespace ofc
