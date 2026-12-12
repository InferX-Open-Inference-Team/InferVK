// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 InferX Open Inference Team
// InferVK - see LICENSE at the repository root. No warranty.
#pragma once

#include "LmConfig.hpp"
#include "LmTokenizer.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace ofc {
namespace lm {

class LmModel {
public:
    struct Options {
        int ctx = 2048;
        int vramMb = -1;
        int chunk = 16;
        int stageMb = 128;
        bool forceStream = false;
        bool dryRun = false;
    };
    ~LmModel();
    bool load(const std::string& ggufPath, const std::string& spvDir, const Options& o, std::string& err);
    bool eval(const std::vector<int>& ids, int& pos, std::vector<float>& logits, std::string& err);
    // Encoder-style use: return the penultimate decoder layer's hidden state for every token.
    // Transformers records layer outputs (not the final norm), so hidden_states[-2] is the state
    // before the last decoder layer. Used by diffusion text conditioning (Z-Image, MOSS).
    bool evalHidden(const std::vector<int>& ids, int& pos, std::vector<float>& hidden, std::string& err);
    void reset() { implPos_ = 0; }
    const LmConfig& config() const;
    const LmTokenizer& tokenizer() const;
    const std::vector<uint64_t>& moeStats() const;
    std::string describe() const;
    double lastMs() const;

private:
    struct Impl;
    Impl* impl_ = nullptr;
    int implPos_ = 0;
};

}  // namespace lm
}  // namespace ofc
