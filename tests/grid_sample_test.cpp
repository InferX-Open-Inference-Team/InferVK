// Numeric check for grid_sample_2d / grid_sample_3d.
// Build: cmake --build build --target grid_sample_test
// Run:   ./grid_sample_test [spvDir] [dumpDir]
//
// Compares the GPU kernels against an independent CPU reference, then (when dumpDir is given)
// writes every case as raw f32 so tools/grid_sample_ref.py can re-check the same numbers against
// real torch.nn.functional.grid_sample. Two independent references, no self-confirmation.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include "Modules/GPU/grid_sample.hpp"
#include "Modules/GPU/vk_engine.hpp"

namespace {

uint32_t ceilDiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

float coordToIndex(float g, uint32_t n, bool alignCorners) {
    if (alignCorners) return (g + 1.0f) * 0.5f * float(n - 1);
    return ((g + 1.0f) * float(n) - 1.0f) * 0.5f;
}

struct Sampler {
    const std::vector<float>& in;
    uint32_t C, D, H, W, B;
    bool border;
    float at(uint32_t b, uint32_t c, int x, int y, int z) const {
        if (x < 0 || y < 0 || z < 0 || x >= (int)W || y >= (int)H || z >= (int)D) return 0.0f;
        return in[(((size_t)(b * C + c) * D + (uint32_t)z) * H + (uint32_t)y) * W + (uint32_t)x];
    }
};

std::vector<float> ref2d(const std::vector<float>& in, const std::vector<float>& grid, uint32_t B, uint32_t C,
                         uint32_t H, uint32_t W, uint32_t OH, uint32_t OW, bool alignCorners, bool border) {
    Sampler s{in, C, 1, H, W, B, border};
    std::vector<float> out((size_t)B * C * OH * OW, 0.0f);
    for (uint32_t b = 0; b < B; ++b)
        for (uint32_t oh = 0; oh < OH; ++oh)
            for (uint32_t ow = 0; ow < OW; ++ow) {
                const size_t g = ((size_t)(b * OH + oh) * OW + ow) * 2;
                float fx = coordToIndex(grid[g], W, alignCorners);
                float fy = coordToIndex(grid[g + 1], H, alignCorners);
                if (border) {
                    fx = std::min(std::max(fx, 0.0f), (float)(W - 1));
                    fy = std::min(std::max(fy, 0.0f), (float)(H - 1));
                }
                int x0 = (int)std::floor(fx), y0 = (int)std::floor(fy);
                int x1 = x0 + 1, y1 = y0 + 1;
                const float wx = fx - (float)x0, wy = fy - (float)y0;
                for (uint32_t c = 0; c < C; ++c) {
                    const float v = s.at(b, c, x0, y0, 0) * (1 - wx) * (1 - wy) +
                                    s.at(b, c, x1, y0, 0) * wx * (1 - wy) +
                                    s.at(b, c, x0, y1, 0) * (1 - wx) * wy + s.at(b, c, x1, y1, 0) * wx * wy;
                    out[((size_t)(b * C + c) * OH + oh) * OW + ow] = v;
                }
            }
    return out;
}

std::vector<float> ref3d(const std::vector<float>& in, const std::vector<float>& grid, uint32_t B, uint32_t C,
                         uint32_t D, uint32_t H, uint32_t W, uint32_t OD, uint32_t OH, uint32_t OW,
                         bool alignCorners, bool border) {
    Sampler s{in, C, D, H, W, B, border};
    std::vector<float> out((size_t)B * C * OD * OH * OW, 0.0f);
    for (uint32_t b = 0; b < B; ++b)
        for (uint32_t od = 0; od < OD; ++od)
            for (uint32_t oh = 0; oh < OH; ++oh)
                for (uint32_t ow = 0; ow < OW; ++ow) {
                    const size_t g = (((size_t)(b * OD + od) * OH + oh) * OW + ow) * 3;
                    float fx = coordToIndex(grid[g], W, alignCorners);
                    float fy = coordToIndex(grid[g + 1], H, alignCorners);
                    float fz = coordToIndex(grid[g + 2], D, alignCorners);
                    if (border) {
                        fx = std::min(std::max(fx, 0.0f), (float)(W - 1));
                        fy = std::min(std::max(fy, 0.0f), (float)(H - 1));
                        fz = std::min(std::max(fz, 0.0f), (float)(D - 1));
                    }
                    int x0 = (int)std::floor(fx), y0 = (int)std::floor(fy), z0 = (int)std::floor(fz);
                    int x1 = x0 + 1, y1 = y0 + 1, z1 = z0 + 1;
                    const float wx = fx - (float)x0, wy = fy - (float)y0, wz = fz - (float)z0;
                    for (uint32_t c = 0; c < C; ++c) {
                        double acc = 0.0;
                        for (int dz = 0; dz < 2; ++dz) {
                            const int z = dz ? z1 : z0;
                            const float wzz = dz ? wz : 1 - wz;
                            for (int dy = 0; dy < 2; ++dy) {
                                const int y = dy ? y1 : y0;
                                const float wyy = dy ? wy : 1 - wy;
                                for (int dx = 0; dx < 2; ++dx) {
                                    const int x = dx ? x1 : x0;
                                    const float wxx = dx ? wx : 1 - wx;
                                    acc += (double)s.at(b, c, x, y, z) * wxx * wyy * wzz;
                                }
                            }
                        }
                        out[((size_t)(b * C + c) * OD + od) * OH * OW + oh * OW + ow] = (float)acc;
                    }
                }
    return out;
}

void dump(const std::string& dir, const std::string& name, const std::vector<float>& v) {
    if (dir.empty()) return;
    const std::string path = dir + "/" + name + ".bin";
    if (FILE* f = std::fopen(path.c_str(), "wb")) {
        std::fwrite(v.data(), 4, v.size(), f);
        std::fclose(f);
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const char* spvDir = argc > 1 ? argv[1] : "shaders";
    const std::string dumpDir = argc > 2 ? argv[2] : "";
    if (!dumpDir.empty()) std::filesystem::create_directories(dumpDir);

    ofc::gpu::Engine eng;
    eng.init();
    eng.loadKernels(spvDir);

    std::mt19937 rng(20261211);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> gdist(-1.25f, 1.25f);  // deliberately out of range too
    int failures = 0;

    auto check = [&](const char* name, const std::vector<float>& got, const std::vector<float>& ref) {
        double maxAbs = 0.0, maxRef = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            maxAbs = std::max(maxAbs, std::fabs((double)got[i] - (double)ref[i]));
            maxRef = std::max(maxRef, std::fabs((double)ref[i]));
        }
        const double rel = maxAbs / std::max(1e-9, maxRef);
        const bool ok = rel <= 1e-6;
        std::printf("%s %-52s maxAbs=%.3g rel=%.3g\n", ok ? "PASS" : "FAIL", name, maxAbs, rel);
        if (!ok) ++failures;
    };

    // ---- 2D ----
    struct Case2 {
        const char* name;
        uint32_t B, C, H, W, OH, OW;
        bool align, border;
    };
    const Case2 c2[] = {
        {"2d B1 C1 8x8 -> 5x5 align0 zeros", 1, 1, 8, 8, 5, 5, false, false},
        {"2d B1 C1 8x8 -> 5x5 align1 zeros", 1, 1, 8, 8, 5, 5, true, false},
        {"2d B2 C3 7x9 -> 6x4 align0 border", 2, 3, 7, 9, 6, 4, false, true},
        {"2d B2 C3 7x9 -> 6x4 align1 border", 2, 3, 7, 9, 6, 4, true, true},
        {"2d B1 C4 1x1 -> 3x3 align0 zeros", 1, 4, 1, 1, 3, 3, false, false},
    };
    for (const Case2& k : c2) {
        std::vector<float> in((size_t)k.B * k.C * k.H * k.W);
        for (auto& x : in) x = dist(rng);
        std::vector<float> grid((size_t)k.B * k.OH * k.OW * 2);
        for (auto& x : grid) x = gdist(rng);
        std::vector<float> ref = ref2d(in, grid, k.B, k.C, k.H, k.W, k.OH, k.OW, k.align, k.border);

        const uint64_t inB = (uint64_t)in.size() * 4, gB = (uint64_t)grid.size() * 4,
                       oB = (uint64_t)k.B * k.C * k.OH * k.OW * 4;
        ofc::gpu::Arena arena;
        arena.init(eng.device(), eng.physDevice(), inB + gB + oB + (4u << 20), true, false);
        ofc::gpu::BufRef a = arena.alloc(inB), b = arena.alloc(gB), c = arena.alloc(oB);
        eng.uploadNow(a, in.data(), inB);
        eng.uploadNow(b, grid.data(), gB);
        eng.beginStep();
        ofc::gpu::gridSample2d(eng, a, b, c, k.B, k.C, k.H, k.W, k.OH, k.OW, k.align,
                               k.border ? ofc::gpu::GridPadding::Border : ofc::gpu::GridPadding::Zeros);
        eng.endStep();
        eng.waitStep();
        std::vector<float> got((size_t)k.B * k.C * k.OH * k.OW);
        eng.downloadNow(c, got.data(), oB);
        check(k.name, got, ref);
        const std::string tag = std::string("2d_") + std::to_string(k.B) + "x" + std::to_string(k.C) + "_" +
                                std::to_string(k.H) + "x" + std::to_string(k.W) + "_" +
                                std::to_string(k.OH) + "x" + std::to_string(k.OW) + (k.align ? "_a1" : "_a0") +
                                (k.border ? "_border" : "_zeros");
        dump(dumpDir, tag + "_in", in);
        dump(dumpDir, tag + "_grid", grid);
        dump(dumpDir, tag + "_out", got);
        arena.destroy();
    }

    // ---- 3D ----
    struct Case3 {
        const char* name;
        uint32_t B, C, D, H, W, OD, OH, OW;
        bool align, border;
    };
    const Case3 c3[] = {
        {"3d B1 C1 5x6x7 -> 4x4x4 align0 zeros", 1, 1, 5, 6, 7, 4, 4, 4, false, false},
        {"3d B1 C1 5x6x7 -> 4x4x4 align1 zeros", 1, 1, 5, 6, 7, 4, 4, 4, true, false},
        {"3d B2 C2 4x5x6 -> 3x4x5 align0 border", 2, 2, 4, 5, 6, 3, 4, 5, false, true},
        {"3d B2 C2 4x5x6 -> 3x4x5 align1 border", 2, 2, 4, 5, 6, 3, 4, 5, true, true},
        {"3d B1 C3 1x1x1 -> 2x2x2 align0 zeros", 1, 3, 1, 1, 1, 2, 2, 2, false, false},
    };
    for (const Case3& k : c3) {
        std::vector<float> in((size_t)k.B * k.C * k.D * k.H * k.W);
        for (auto& x : in) x = dist(rng);
        std::vector<float> grid((size_t)k.B * k.OD * k.OH * k.OW * 3);
        for (auto& x : grid) x = gdist(rng);
        std::vector<float> ref =
            ref3d(in, grid, k.B, k.C, k.D, k.H, k.W, k.OD, k.OH, k.OW, k.align, k.border);

        const uint64_t inB = (uint64_t)in.size() * 4, gB = (uint64_t)grid.size() * 4,
                       oB = (uint64_t)k.B * k.C * k.OD * k.OH * k.OW * 4;
        ofc::gpu::Arena arena;
        arena.init(eng.device(), eng.physDevice(), inB + gB + oB + (4u << 20), true, false);
        ofc::gpu::BufRef a = arena.alloc(inB), b = arena.alloc(gB), c = arena.alloc(oB);
        eng.uploadNow(a, in.data(), inB);
        eng.uploadNow(b, grid.data(), gB);
        eng.beginStep();
        ofc::gpu::gridSample3d(eng, a, b, c, k.B, k.C, k.D, k.H, k.W, k.OD, k.OH, k.OW, k.align,
                               k.border ? ofc::gpu::GridPadding::Border : ofc::gpu::GridPadding::Zeros);
        eng.endStep();
        eng.waitStep();
        std::vector<float> got((size_t)k.B * k.C * k.OD * k.OH * k.OW);
        eng.downloadNow(c, got.data(), oB);
        check(k.name, got, ref);
        const std::string tag = std::string("3d_") + std::to_string(k.B) + "x" + std::to_string(k.C) + "_" +
                                std::to_string(k.D) + "x" + std::to_string(k.H) + "x" + std::to_string(k.W) + "_" +
                                std::to_string(k.OD) + "x" + std::to_string(k.OH) + "x" + std::to_string(k.OW) +
                                (k.align ? "_a1" : "_a0") + (k.border ? "_border" : "_zeros");
        dump(dumpDir, tag + "_in", in);
        dump(dumpDir, tag + "_grid", grid);
        dump(dumpDir, tag + "_out", got);
        arena.destroy();
    }

    std::printf("\n%s\n", failures ? "FAILURES" : "all grid_sample checks passed");
    return failures ? 1 : 0;
}
