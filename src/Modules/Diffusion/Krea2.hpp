// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 InferX Open Inference Team
// InferVK - see LICENSE at the repository root. No warranty.
#pragma once
// Krea2 (pig GGUF) SingleStreamDiT: the sampling transformer that consumes the 12-layer Qwen3-VL
// conditioning from Krea2Te. Text and image tokens share one 28-block stream; the weights stay in
// their GGUF Q2_K form and are dequantised inside the GEMM shader.

#include "Modules/Diffusion/Eval.hpp"
#include "Modules/Diffusion/GenParams.hpp"

#include <string>
#include <vector>

namespace ofc {
namespace krea2 {

// One forward pass: latent (16,h,w) + conditioning (seq, 12*2560) + timestep -> velocity (16,h,w).
// Exposed separately from run() so the forward can be diffed against tools/krea2_ref.py without a
// sampler or a VAE in the loop.
bool ditForward(const std::string& ditGguf, const std::string& spvDir, const std::vector<float>& cond,
                int condSeq, const std::vector<float>& latent, int h, int w, float timestep,
                std::vector<float>& out, std::string& err);

// Text->latent: flow-matching euler over the DiT. 8 steps, flow shift 1.15, cfg 1 (Krea2-Turbo is
// step-distilled; the negative branch is never evaluated).
bool sample(const std::string& ditGguf, const std::string& spvDir, const std::vector<float>& cond, int condSeq,
            int h, int w, int steps, float shift, unsigned seed, std::vector<float>& latent, std::string& err);

// Full text->latent pipeline: encode the prompt, unload the encoder, load the DiT, sample.
bool run(const sdxl::GenParams& in, const sdxl::ProgressFn& onProgress, sdxl::RunResult& res);

}  // namespace krea2
}  // namespace ofc
