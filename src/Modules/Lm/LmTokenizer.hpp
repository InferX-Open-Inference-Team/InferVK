// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 InferX Open Inference Team
// InferVK - see LICENSE at the repository root. No warranty.
#pragma once

#include "Modules/Model/Gguf.hpp"

#include <string>
#include <unordered_map>
#include <vector>

namespace ofc {
namespace lm {

class LmTokenizer {
public:
    bool load(const GgufFile& g, std::string& err);
    std::vector<int> encode(const std::string& text) const;
    // Same as encode(), but literal occurrences of control tokens (GGUF token_type == 3, e.g.
    // "<|im_start|>") are emitted as their own ids instead of being fed through the BPE. ChatML
    // prompts must go through this: the BPE would otherwise spell "<|im_start|>" out as 8 pieces.
    std::vector<int> encodeSpecial(const std::string& text) const;
    std::string decode(const std::vector<int>& ids) const;
    std::string decodeOne(int id) const;
    int find(const std::string& piece) const;
    int idOf(const char* piece) const;

    int vocabSize() const { return (int)tokens_.size(); }
    int eosId = -1, bosId = -1, imEndId = -1;

private:
    std::vector<int> encodeChunk(const std::string& chunk) const;
    std::vector<int> encodeSpm(const std::string& text) const;
    std::vector<std::string> tokens_;
    std::unordered_map<std::string, int> vocab_;
    std::unordered_map<std::string, int> ranks_;
    std::unordered_map<uint32_t, std::string> byteToChar_;
    std::unordered_map<uint32_t, uint32_t> charToByte_;
    std::vector<float> scores_;
    std::vector<std::pair<std::string, int>> specials_;  // control tokens, longest first
    bool spm_ = false;
    bool addSpacePrefix_ = true;
};

}  // namespace lm
}  // namespace ofc
