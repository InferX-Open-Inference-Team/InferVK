// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 InferX Open Inference Team
// InferVK - see LICENSE at the repository root. No warranty.
// Z-Image-Turbo (Tongyi-MAI) inference on the shared Vulkan compute engine.
//
// Required paths in GenParams:
//   --unet  <z-image-turbo-Q4_K_M.gguf>   transformer
//   --qwen  <Qwen3-4B-Q4_K_M.gguf>        text encoder + tokenizer
//   --vae   <Z-Image ae.safetensors>      16-channel AutoencoderKL
//   --arch  zimage
#pragma once

#include "Eval.hpp"

namespace ofc {
namespace zimage {

// Runs one prompt end to end. Fills res with the image and timing/metadata; runtime failures
// are reported in res.error with res.ok=false instead of throwing.
bool run(const sdxl::GenParams& p, const sdxl::ProgressFn& onProgress, sdxl::RunResult& res);

}  // namespace zimage
}  // namespace ofc
