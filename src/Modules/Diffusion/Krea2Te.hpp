// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 InferX Open Inference Team
// InferVK - see LICENSE at the repository root. No warranty.
#pragma once
// Krea2 text conditioning: Qwen3-VL-4B, 12-layer hidden tap.
//
// ComfyUI conditions Krea2's DiT on the hidden states *entering* 12 layers of Qwen3-VL-4B
// (`KREA2_TAP_LAYERS`), flattened to (seq, 12*2560) and unpacked inside the DiT's txtfusion
// adapter. The tap list is hidden_states[k] with hidden_states[0] = embedding output, so tap k is
// the state that layer k consumes.
//
// The prompt goes through Krea2's system template and the system+user opening prefix is then
// stripped, leaving the prompt plus the trailing "<|im_end|>\n<|im_start|>assistant\n".

#include "Modules/Lm/LmModel.hpp"

#include <string>
#include <vector>

namespace ofc {
namespace krea2 {

inline constexpr int kTapLayers[] = {2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35};
inline constexpr int kTapCount = (int)(sizeof(kTapLayers) / sizeof(kTapLayers[0]));
inline constexpr int kTextDim = 2560;

struct TextCond {
    int seq = 0;
    int dim = kTextDim;
    std::vector<int> ids;
    // (seq, kTapCount * dim), tap-major per token: token t, tap k, channel c at
    // ((t * kTapCount + k) * dim + c).
    std::vector<float> hidden;
};

// Krea2's chat template (identical system prompt to Qwen-Image).
const char* templateText();

// Tokenize `prompt` through the template and strip the system+user prefix, exactly like
// Krea2TEModel.encode_token_weights.
std::vector<int> tokenize(const lm::LmTokenizer& tok, const std::string& prompt);

// Tokenize + run the encoder + collect the 12 taps.
bool encode(lm::LmModel& model, const std::string& prompt, TextCond& out, std::string& err);

}  // namespace krea2
}  // namespace ofc
