// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 InferX Open Inference Team
// InferVK - see LICENSE at the repository root. No warranty.
//
// DINOv3 ViT-H/16plus conditioning tower (the `--cond` input of Direct3D-V3).
//
// The denoiser was trained on four block outputs of the ViT-H/16plus encoder, each LayerNormed
// and concatenated on the channel axis (4 x 1280 = 5120). The reference pipeline calls the
// transformers `DINOv3ViTModel`; this is a host-side port that reads the same safetensors file,
// so image-to-3D needs no Python or CUDA at runtime.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace ofc {
namespace dino {

struct Stats {
    int tokens = 0;     // 1 CLS + 4 registers + patches
    int dim = 0;        // 5120
    int width = 0;
    int height = 0;
    double seconds = 0;
};

// Preprocess an RGBA/RGB PNG exactly like direct3d/utils/image.py + prepare_image():
// composite over 127, keep the reference's BGR channel order, pad to a square with 255,
// resize to 1536 (PIL bicubic), then bicubic antialias to `imageSize` and ImageNet-normalise.
// Output is CHW float32.
bool preprocessImage(const std::string& path, int imageSize, std::vector<float>& chw, int& width, int& height,
                     std::string& err);

// Run the tower on a preprocessed CHW input. `features` is token-major [tokens, 4*hidden].
bool extract(const std::string& weightsPath, const std::vector<float>& chw, int imageSize,
             std::vector<float>& features, Stats& stats, std::string& err);

// Convenience: preprocess + extract. Also writes the intermediate CHW when `chwOut` is set.
bool imageToFeatures(const std::string& weightsPath, const std::string& imagePath, int imageSize,
                     std::vector<float>& features, Stats& stats, const std::string& chwOut, std::string& err);

// Raw little-endian f32 [tokens, dim] as consumed by `--cond`.
bool writeFeatures(const std::string& path, const std::vector<float>& features, std::string& err);

}  // namespace dino
}  // namespace ofc
