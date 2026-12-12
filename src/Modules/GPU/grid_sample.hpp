#pragma once
// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 InferX Open Inference Team
// sdvk - see LICENSE at the repository root. No warranty.
//
// Differentiable-free grid sampling, matching PyTorch F.grid_sample layout conventions.
// This is the primitive triplane / NeRF-style decoders are built from: three planes sampled at
// (x,y), (y,z), (x,z) for a 3D point is just three calls to gridSample2d with a gathered grid.
//
//   gridSample2d: in [B][C][H][W]      grid [B][OH][OW][2]  -> out [B][C][OH][OW]
//   gridSample3d: in [B][C][D][H][W]   grid [B][OD][OH][OW][3] -> out [B][C][OD][OH][OW]
//
// grid coordinates are normalized to [-1,1] with x mapping to the innermost (W) axis, matching
// PyTorch. padding: 0 = zeros, 1 = border.

#include <cstdint>

#include "Modules/GPU/vk_engine.hpp"

namespace ofc::gpu {

enum class GridPadding : uint32_t { Zeros = 0, Border = 1 };

struct GridSample2dPC {
    uint32_t C, H, W;
    uint32_t OH, OW;
    uint32_t B;
    uint32_t alignCorners;
    uint32_t padMode;
};

struct GridSample3dPC {
    uint32_t C, D, H, W;
    uint32_t OD, OH, OW;
    uint32_t B;
    uint32_t alignCorners;
    uint32_t padMode;
};

inline void gridSample2d(Engine& eng, const BufRef& in, const BufRef& grid, const BufRef& out, uint32_t B,
                         uint32_t C, uint32_t H, uint32_t W, uint32_t OH, uint32_t OW, bool alignCorners,
                         GridPadding padding) {
    GridSample2dPC pc{C, H, W, OH, OW, B, alignCorners ? 1u : 0u, (uint32_t)padding};
    const uint32_t n = B * C * OH * OW;
    eng.dispatch("grid_sample_2d", {in, grid, out}, &pc, (n + 255) / 256);
}

inline void gridSample3d(Engine& eng, const BufRef& in, const BufRef& grid, const BufRef& out, uint32_t B,
                         uint32_t C, uint32_t D, uint32_t H, uint32_t W, uint32_t OD, uint32_t OH, uint32_t OW,
                         bool alignCorners, GridPadding padding) {
    GridSample3dPC pc{C, D, H, W, OD, OH, OW, B, alignCorners ? 1u : 0u, (uint32_t)padding};
    const uint32_t n = B * C * OD * OH * OW;
    eng.dispatch("grid_sample_3d", {in, grid, out}, &pc, (n + 255) / 256);
}

}  // namespace ofc::gpu
