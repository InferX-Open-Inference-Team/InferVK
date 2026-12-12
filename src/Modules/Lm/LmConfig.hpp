// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 InferX Open Inference Team
// InferVK - see LICENSE at the repository root. No warranty.
#pragma once

#include "Modules/Model/Gguf.hpp"

#include <string>

namespace ofc {
namespace lm {

struct LmConfig {
    std::string arch;
    int nLayer = 0, dim = 0, ffn = 0, nHead = 0, nKvHead = 0, hd = 0, vocab = 0, ctxTrain = 0;
    float eps = 1e-6f, theta = 10000.0f;
    int ropeDim = 0;
    bool qkNorm = false;
    int nExpert = 0, nExpertUsed = 0, ffnExp = 0, nShared = 0, ffnShared = 0;
    bool normTopk = true;

    bool gemma = false;
    bool gelu = false;
    bool sandwich = false;
    float embedScale = 1.0f;
    float logitSoftcap = 0.0f;
    int slidingWindow = 0;
    int globalEvery = 0;
    float thetaLocal = 0.0f;
    float ropeScale = 1.0f;

    bool moe() const { return nExpert > 0; }
    int kvDim() const { return nKvHead * hd; }
    bool globalLayer(int l) const { return globalEvery > 0 ? ((l + 1) % globalEvery == 0) : true; }
};

bool lmConfigFromGguf(const GgufFile& g, LmConfig& c, std::string& err);

}  // namespace lm
}  // namespace ofc
