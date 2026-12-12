#pragma once
// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 InferX Open Inference Team
// sdvk - see LICENSE at the repository root. No warranty.
//
// General N-D convolution operators built from two kernels plus the existing gemm family:
//
//   convNd            = im2col_nd + gemm_nt(weight[Cout][K], col)
//   convTransposeNd   = zero_insert + im2col_nd(flipped weight, pad' = (K-1)*d - P) + gemm_nn
//
// Both take tensors in [B][C][D][H][W] order; pass D=1 for 2D and D=H=1 for 1D, so the same
// call sites cover conv1d/2d/3d without new kernels. Activations are f32, matching the rest of
// the engine; quantised weights are handled by the gemm variant you pick below.

#include <cstdint>
#include <vector>

#include "Modules/GPU/vk_engine.hpp"

namespace ofc::gpu {

struct ConvNdShape {
    uint32_t B = 1;
    uint32_t C = 1;                  // input channels
    uint32_t D = 1, H = 1, W = 1;    // input spatial extent (D=1 -> 2D, D=H=1 -> 1D)
    uint32_t KD = 1, KH = 1, KW = 1; // kernel
    uint32_t SD = 1, SH = 1, SW = 1; // stride
    uint32_t PD = 0, PH = 0, PW = 0; // padding
    uint32_t DD = 1, DH = 1, DW = 1; // dilation
};

inline uint32_t convOutExtent(uint32_t in, uint32_t k, uint32_t s, uint32_t p, uint32_t d) {
    const int64_t num = (int64_t)in + 2 * (int64_t)p - (int64_t)d * ((int64_t)k - 1) - 1;
    if (num < 0) return 0;
    return (uint32_t)(num / (int64_t)s + 1);
}

inline void convNdExtents(const ConvNdShape& c, uint32_t& OD, uint32_t& OH, uint32_t& OW) {
    OD = convOutExtent(c.D, c.KD, c.SD, c.PD, c.DD);
    OH = convOutExtent(c.H, c.KH, c.SH, c.PH, c.DH);
    OW = convOutExtent(c.W, c.KW, c.SW, c.PW, c.DW);
}

inline uint64_t convNdColFloats(const ConvNdShape& c) {
    uint32_t OD, OH, OW;
    convNdExtents(c, OD, OH, OW);
    return (uint64_t)c.B * c.C * c.KD * c.KH * c.KW * OD * OH * OW;
}

struct Im2colNdPC {
    uint32_t C, D, H, W;
    uint32_t KD, KH, KW;
    uint32_t SD, SH, SW;
    uint32_t PD, PH, PW;
    uint32_t DD, DH, DW;
    uint32_t OD, OH, OW;
    uint32_t B;
};

struct ZeroInsertPC {
    uint32_t C, D, H, W;
    uint32_t SD, SH, SW;
    uint32_t OD, OH, OW;
    uint32_t B;
};

// col[B][C*KD*KH*KW][OD*OH*OW] -- the right-hand operand for gemm_nt.
inline void im2colNd(Engine& eng, const BufRef& in, const BufRef& col, const ConvNdShape& c) {
    Im2colNdPC pc{c.C, c.D, c.H, c.W, c.KD, c.KH, c.KW, c.SD, c.SH, c.SW,
                  c.PD, c.PH, c.PW, c.DD, c.DH, c.DW, 0, 0, 0, c.B};
    convNdExtents(c, pc.OD, pc.OH, pc.OW);
    const uint32_t K = c.C * c.KD * c.KH * c.KW;
    const uint32_t OP = pc.OD * pc.OH * pc.OW;
    eng.dispatch("im2col_nd", {in, col}, &pc, (uint32_t)(((uint64_t)c.B * K * OP + 255) / 256));
}

// Stride scatter [B][C][D][H][W] -> [B][C][(D-1)*S+1][...], zeros in between.
inline void zeroInsert(Engine& eng, const BufRef& in, const BufRef& out, const ConvNdShape& c) {
    ZeroInsertPC pc{c.C, c.D, c.H, c.W, c.SD, c.SH, c.SW,
                    (c.D - 1) * c.SD + 1, (c.H - 1) * c.SH + 1, (c.W - 1) * c.SW + 1, c.B};
    eng.dispatch("zero_insert", {in, out}, &pc,
                 (uint32_t)(((uint64_t)c.B * c.C * pc.OD * pc.OH * pc.OW + 255) / 256));
}

// Host-side kernel flip + [Cout][Cin][kD][kH][kW] -> [Cout][Cin*kD*kH*kW] for conv_transpose.
// `w` is laid out [Cout][Cin][KD][KH][KW]; the result is what gemm_nn wants.
inline std::vector<float> flipWeightsForTranspose(const std::vector<float>& w, uint32_t Cin, uint32_t Cout,
                                                  uint32_t KD, uint32_t KH, uint32_t KW) {
    const uint32_t K = Cin * KD * KH * KW;
    std::vector<float> out((size_t)Cout * K, 0.0f);
    for (uint32_t co = 0; co < Cout; ++co)
        for (uint32_t ci = 0; ci < Cin; ++ci)
            for (uint32_t kd = 0; kd < KD; ++kd)
                for (uint32_t kh = 0; kh < KH; ++kh)
                    for (uint32_t kw = 0; kw < KW; ++kw) {
                        const uint32_t fk = ((ci * KD + (KD - 1 - kd)) * KH + (KH - 1 - kh)) * KW + (KW - 1 - kw);
                        const size_t src = ((((size_t)co * Cin + ci) * KD + kd) * KH + kh) * KW + kw;
                        out[(size_t)co * K + fk] = w[src];
                    }
    return out;
}

}  // namespace ofc::gpu
