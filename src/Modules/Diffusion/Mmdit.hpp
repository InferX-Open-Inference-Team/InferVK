// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 InferX Open Inference Team
// InferVK - see LICENSE at the repository root. No warranty.
// Joint-attention diffusion transformers (Flux.1, SD3/3.5): a config-driven MMDiT executor that
// reads its shape from the checkpoint instead of hard-coding a family, plus the T5-XXL and
// CLIP-L conditioners and the flow-matching sampler those models use.
#pragma once

#include "Eval.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace ofc {
namespace mmdit {

// Everything that distinguishes one MMDiT checkpoint from another. Filled by probe(), which only
// reads safetensors headers: no GPU, no weight upload.
struct Probe {
    bool ok = false;
    std::string family;  // "flux" | "sd3"
    int doubleBlocks = 0, singleBlocks = 0;
    int hidden = 0, heads = 0, headDim = 0;
    int inChannels = 16, patch = 2;
    int ctxDim = 0;         // width of the text-conditioning stream
    int ctxTokens = 512;    // T5 context length (Flux) / 77+... for SD3
    bool guidanceEmbed = false;
    uint64_t weightBytes = 0;
    std::vector<std::string> files;
};

// Header-only classification of a DiT file set (shards resolved from the file name).
bool probeDit(const std::vector<std::string>& files, Probe& out, std::string& err);

// Text-to-image through the DiT, with the Flux/SD3 flow-matching sampler and VAE decode.
// `dit` is any one shard of the checkpoint; the rest of the shard set is discovered from it.
ofc::sdxl::RunResult run(const ofc::sdxl::GenParams& p, const std::string& dit, const std::string& t5,
                         const std::string& t5Tok, const std::string& clipL, const std::string& clipTok,
                         const std::string& ae, const ofc::sdxl::ProgressFn& onProgress);

}  // namespace mmdit
}  // namespace ofc
