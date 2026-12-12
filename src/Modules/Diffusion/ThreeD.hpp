// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 InferX Open Inference Team
// InferVK - see LICENSE at the repository root. No warranty.
// Header-only compatibility probe for native 3D generation model packages.
//
// It reads safetensors headers and the small config files shipped with a model folder. No GPU,
// no weight upload, no frameworks: the same rule as mmdit::probeDit. The report tells which
// family a folder belongs to, the tensor shapes the executor would have to honour, and which
// pieces of the pipeline are still missing before InferVK can actually sample from it.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace ofc {
namespace threed {

enum class Family {
    None = 0,
    Step1XGeometry,
    Step1XTexture,
    Hunyuan3D21Shape,
    Hunyuan3D21Paint,
    Hunyuan3DOmni,
    Direct3DV3,
    Hoodie,  // name requested by the user; no public package identified yet
};

struct Component {
    std::string path;
    std::string role;
    uint64_t bytes = 0;
};

struct Probe {
    bool ok = false;
    Family family = Family::None;
    std::string familyName;
    std::string role;
    std::string configPath;

    // DiT geometry, read from the checkpoint header where possible, config otherwise.
    int latentTokens = 0;      // vecset count / voxel tokens
    int latentChannels = 0;    // in_channels of the denoiser
    int hidden = 0;
    int depth = 0;             // joint / cross-attention blocks
    int singleDepth = 0;       // Flux-style single-stream blocks (Step1X)
    int heads = 0;
    int headDim = 0;
    int contextDim = 0;
    int patch = 0;             // voxel patch side (Direct3D-V3: 8)
    int resolution = 0;        // native voxel grid edge
    int numExperts = 0;        // Hunyuan3D 2.1 shape DiT MoE
    int moeTopK = 0;
    int numMoeLayers = 0;

    uint64_t weightBytes = 0;
    std::vector<Component> components;
    std::vector<std::string> notes;     // what maps onto the current engine
    std::vector<std::string> missing;   // what still has to be written
    std::vector<std::string> warn;

    void addNote(const char* s) { notes.push_back(s); }
    void addMissing(const char* s) { missing.push_back(s); }
};

const char* familyName(Family f);

// Probe a whole model package (a repo checkout, a diffusers-style tree, or a flat export).
bool probeDir(const std::string& dir, Probe& out, std::string& err);

// Probe one file. Shard siblings are not resolved here; use probeDir for a package.
bool probeFile(const std::string& path, Probe& out, std::string& err);

// True when every piece needed to sample the family exists in the engine. None of the 3D
// families is runnable yet; the function is the single place to flip when one lands.
bool runnable(const Probe& p);

}  // namespace threed
}  // namespace ofc
