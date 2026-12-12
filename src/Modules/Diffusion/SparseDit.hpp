// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 InferX Open Inference Team
// InferVK - see LICENSE at the repository root. No warranty.
// Direct3D-V3 latent-free voxel DiT executor (Vulkan). Operates on sparse patch tokens whose
// positions come from voxelizing a coarse mesh. Implements the official SparseDiT forward:
// t/x embedders, 17 blocks (windowed self-attn + cross-attn to DINOv3 cond + adaLN MLP + skips),
// and the PixelAttentionDecoder producing per-token SDF values.
//
// Weight format: fp16/bf16/fp32 safetensors, dequantized to fp32 on load (same path as Mmdit's
// readF32); the GEMM shaders take fp32 activations. Q8 conversion can be layered on later.
#pragma once

#include "Eval.hpp"
#include "ThreeD.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace ofc {
namespace spdit {

struct Config {
    int resolution = 512;
    float mcThreshold = 0.1f;
    int imageSize = 512;
    int inChannels = 1;
    int hidden = 1536;
    int contextDim = 5120;
    int depth = 17;
    int heads = 16;
    int patch = 8;            // patch side; tokens carry patch^3 * inChannels floats
    int decoderChannels = 8;  // decoder_hidden_size
    int decoderBlocks = 2;
    int windowSize = 32;
    int shiftWindow = 16;
    float timeFactor = 1000.0f;
    bool qkNorm = true;
};

// Read the denoiser config from a Direct3D-V3 shape_transformers_<res>/config.json.
bool loadConfig(const std::string& configPath, Config& out, std::string& err);

// Check a denoiser package without touching the GPU: resolve every weight the executor asks for,
// counting how many come from the w8g32 int8 layout, then dequantise one large weight and report
// its range so a broken scale layout shows up before any inference is attempted.
struct Inspect {
    int resolved = 0;
    int quantised = 0;
    int optionalAbsent = 0;  // qkv biases a qkv_bias=false checkpoint does not ship
    std::vector<std::string> missing;
    std::string sample;      // name of the weight measured below
    uint32_t sampleRows = 0, sampleCols = 0;
    float sampleMaxAbs = 0.0f, sampleMeanAbs = 0.0f;
    std::string error;
};
Inspect inspect(const Config& cfg, const std::string& weightsPath);

// Sparse token coordinate: [batch, x, y, z] in patch-grid space (grid = resolution / patch).
struct Coord { int32_t batch, x, y, z; };

// Window partition for one shift amount, matching calc_window_partition exactly.
// `fwd` orders tokens by window; `bwd` restores original order; `seqLens` are the window sizes.
// `voxelScale` multiplies the patch-grid coordinates before partitioning; the reference passes
// the raw coordinate values, so the executor uses 1.
struct WindowCache {
    std::vector<uint32_t> fwd, bwd, seqLens;
};
void calcWindowPartition(const std::vector<Coord>& coords, int windowSize, int shift, WindowCache& out,
                         int voxelScale = 1);

// One feed-forward pass of the denoiser over the sparse tokens.
// `latents`  : [L, patch^3 * inChannels] float, x_t
// `coords`   : [L] sparse positions
// `t`        : scalar timestep in [0,1]
// `cond`     : [C, contextDim] float, DINOv3 features (batch of one; C = number of image tokens)
// `sdfOut`   : [L, patch^3 * inChannels] float (clamped to [-1,1])
struct ForwardResult {
    bool ok = false;
    std::string error;
};
ForwardResult forward(const Config& cfg, const std::string& weightsPath,
                      const std::vector<float>& latents, const std::vector<Coord>& coords,
                      float t, const std::vector<float>& cond, std::vector<float>& sdfOut);

// Error of the last sampleX0 run, empty when it finished every step.
extern std::string gLastSampleError;

// x0 flow sampler (official algorithm). `noise` is the initial Gaussian (used as x at t=0);
// `seed` drives the per-step fresh noise. Returns final latents.
void sampleX0(const Config& cfg, const std::string& weightsPath,
              const std::vector<Coord>& coords, const std::vector<float>& cond,
              int steps, float guidance, float cfgLo, float cfgHi,
              unsigned seed,
              const std::vector<float>& noise, std::vector<float>& out,
              const std::function<void(int, int)>& onStep);

}  // namespace spdit
}  // namespace ofc
