// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 InferX Open Inference Team
// InferVK - see LICENSE at the repository root. No warranty.
#include "Krea2Te.hpp"

#include <algorithm>
#include <cstring>

namespace ofc {
namespace krea2 {

namespace {

constexpr int kImStart = 151644;
constexpr int kImEnd = 151645;
constexpr int kUser = 872;
constexpr int kNewline = 198;

const char* kTemplate =
    "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, "
    "text, spatial relationships of the objects and background:<|im_end|>\n"
    "<|im_start|>user\n{}<|im_end|>\n"
    "<|im_start|>assistant\n";

}  // namespace

const char* templateText() { return kTemplate; }

std::vector<int> tokenize(const lm::LmTokenizer& tok, const std::string& prompt) {
    std::string text;
    const char* t = kTemplate;
    for (const char* p = t; *p; p++) {
        if (*p == '{' && p[1] == '}') {
            text += prompt;
            p++;
        } else {
            text.push_back(*p);
        }
    }
    std::vector<int> ids = tok.encodeSpecial(text);
    if (ids.empty()) return ids;

    // Strip the system turn and the "user\n" opening: Krea2 keeps only the prompt plus the
    // trailing "<|im_end|>\n<|im_start|>assistant\n".
    int end = -1, seen = 0;
    for (size_t i = 0; i < ids.size() && seen < 2; i++) {
        if (ids[i] == kImStart) {
            end = (int)i;
            seen++;
        }
    }
    if (end >= 0) {
        const size_t e = (size_t)end;
        if (ids.size() > e + 2 && ids[e + 1] == kUser && ids[e + 2] == kNewline) end += 3;
        if (end > 0 && (size_t)end < ids.size()) ids.erase(ids.begin(), ids.begin() + end);
    }
    return ids;
}

bool encode(lm::LmModel& model, const std::string& prompt, TextCond& out, std::string& err) {
    const std::vector<int> ids = tokenize(model.tokenizer(), prompt);
    if (ids.empty()) {
        err = "prompt tokenized to nothing";
        return false;
    }
    std::vector<int> taps(kTapLayers, kTapLayers + kTapCount);
    std::vector<float> hidden;
    int pos = 0;
    if (!model.evalTaps(ids, pos, taps, hidden, err)) return false;

    const int dim = model.config().dim;
    if (dim != kTextDim) {
        err = "text encoder hidden size is " + std::to_string(dim) + ", Krea2 expects 2560";
        return false;
    }
    if (hidden.size() != ids.size() * (size_t)kTapCount * (size_t)dim) {
        err = "tap output has an unexpected size";
        return false;
    }
    out.seq = (int)ids.size();
    out.dim = dim;
    out.ids = ids;
    out.hidden = std::move(hidden);
    return true;
}

}  // namespace krea2
}  // namespace ofc
