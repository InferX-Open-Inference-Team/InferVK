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
    // Multi-tap encoder use: return the state *entering* layer `taps[k]` for every token, i.e.
    // hidden_states[tap] in the Transformers tuple where hidden_states[0] is the embedding output.
    // This is exactly what ComfyUI records for a `layer=[...]` tap list (it appends x before
    // running layer i, and the "explicit taps read the raw last layer output" path is not hit
    // because Krea2's taps stop at nLayer-1).
    // Layout: out[(row * taps.size() + k) * dim + i], row = token index.
    bool evalTaps(const std::vector<int>& ids, int& pos, const std::vector<int>& taps,
                  std::vector<float>& out, std::string& err);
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
