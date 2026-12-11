// Numeric check for the rotary-embedding family.
// Build: cmake --build build --target rope_test
// Run:   ./rope_test [spvDir]
//
// There are four RoPE kernels and they differ in more than parameters: the pairing (half-split
// versus adjacent), where the angle comes from (a position array plus a computed frequency, a
// precomputed cos/sin table, a per-token coordinate array, or a grid position derived from the
// token index), and whether they rotate one buffer or a q/k pair. Before any of that is merged,
// each variant needs a reference to be checked against - which is what this file is.
//
// Every case runs the GPU kernel and the CPU reference over the same inputs and reports the worst
// relative error. The references are written from the shader's own definition, so they also serve
// as executable documentation of what each variant means.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "Modules/GPU/vk_engine.hpp"

namespace {

uint32_t ceilDiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

// ---------------------------------------------------------------- rope_fwd
//
// x is [batch][seq][2*hd]: each row holds two half-heads and the pair (hi, hi+hd) rotates
// together. Angle = pos[t] * base^(-hi/hd), negated when inverse is set.
struct PC_fwd {
    uint32_t batch, seq, hd, inverse;
    float base;
    uint32_t pad;
};

std::vector<float> refRopeFwd(const std::vector<float>& x, const std::vector<int32_t>& pos, const PC_fwd& p) {
    std::vector<float> o(x.size(), 0.0f);
    for (uint32_t b = 0; b < p.batch; ++b)
        for (uint32_t t = 0; t < p.seq; ++t) {
            const size_t row = ((size_t)b * p.seq + t) * (2u * p.hd);
            for (uint32_t hi = 0; hi < p.hd; ++hi) {
                const float inv = 1.0f / std::pow(p.base, (float)hi / (float)p.hd);
                const float ang = (float)pos[t] * inv * (p.inverse == 1u ? -1.0f : 1.0f);
                const float c = std::cos(ang), s = std::sin(ang);
                const float x1 = x[row + hi], x2 = x[row + hi + p.hd];
                o[row + hi] = x1 * c - x2 * s;
                o[row + hi + p.hd] = x2 * c + x1 * s;
            }
        }
    return o;
}

// ---------------------------------------------------------------- sa_rope
//
// In-place, strided. Only the first `rot` dims of each `hd`-wide head rotate, split into two
// halves of rot/2, with cos/sin supplied as [seq][rot/2] tables.
struct PC_sa {
    uint32_t seq, heads, hd, rot, rowStride, base;
};

std::vector<float> refSaRope(const std::vector<float>& x, const std::vector<float>& cosv,
                             const std::vector<float>& sinv, const PC_sa& p) {
    std::vector<float> o = x;
    const uint32_t halfR = p.rot / 2u;
    for (uint32_t s = 0; s < p.seq; ++s)
        for (uint32_t h = 0; h < p.heads; ++h) {
            const size_t rowOff = (size_t)s * p.rowStride + (size_t)h * p.hd + p.base;
            for (uint32_t q = 0; q < halfR; ++q) {
                const float c = cosv[(size_t)s * halfR + q];
                const float sn = sinv[(size_t)s * halfR + q];
                const float a = x[rowOff + q];
                const float b = x[rowOff + q + halfR];
                o[rowOff + q] = a * c - b * sn;
                o[rowOff + q + halfR] = b * c + a * sn;
            }
        }
    return o;
}

// ---------------------------------------------------------------- spdit_rope
//
// In-place q and k. Adjacent pairing (2p, 2p+1). The head is split into `dim` equal axes of
// freqDim pairs each; axis a takes its position from coords[i*4 + a + 1].
struct PC_spdit {
    uint32_t n, heads, hd, freqDim, dim;
    float base;
};

void refSpditRope(std::vector<float>& q, std::vector<float>& k, const std::vector<uint32_t>& coords,
                  const PC_spdit& p) {
    const uint32_t pairs = p.hd / 2u;
    for (uint32_t i = 0; i < p.n; ++i)
        for (uint32_t h = 0; h < p.heads; ++h)
            for (uint32_t pi = 0; pi < pairs; ++pi) {
                const uint32_t axis = pi / p.freqDim;
                if (axis >= p.dim) continue;
                const uint32_t fi = pi % p.freqDim;
                const float freq = 1.0f / std::pow(p.base, (float)fi / (float)p.freqDim);
                const float angle = (float)coords[(size_t)i * 4 + axis + 1] * freq;
                const float c = std::cos(angle), s = std::sin(angle);
                const size_t a = ((size_t)i * p.heads + h) * p.hd + pi * 2u;
                const float x0 = q[a], y0 = q[a + 1];
                q[a] = x0 * c - y0 * s;
                q[a + 1] = x0 * s + y0 * c;
                const float x1 = k[a], y1 = k[a + 1];
                k[a] = x1 * c - y1 * s;
                k[a + 1] = x1 * s + y1 * c;
            }
}

// ---------------------------------------------------------------- flux_rope
//
// In-place single buffer. Adjacent pairing. Three axes of widths a0/a1/a2 pairs; axis 0 carries
// position 0 so its pairs are left alone, the other two read the token's grid row and column.
// Note `n` is the invocation count, not the token count: the kernel guards on the flat index and
// derives the token from it, so callers pass tokens*heads*hd/2.
struct PC_flux {
    uint32_t n, heads, hd, gridW;
    uint32_t a0, a1, a2, pad;
};

const float kTheta = 10000.0f;

std::vector<float> refFluxRope(const std::vector<float>& x, const PC_flux& p, uint32_t tokens) {
    std::vector<float> o = x;
    const uint32_t pairs = p.hd / 2u;
    const uint32_t half0 = p.a0 / 2u;
    const uint32_t half01 = half0 + p.a1 / 2u;
    for (uint32_t t = 0; t < tokens; ++t)
        for (uint32_t h = 0; h < p.heads; ++h)
            for (uint32_t q = 0; q < pairs; ++q) {
                float angle = 0.0f;
                if (q >= half0 && q < half01) {
                    const uint32_t j = q - half0;
                    const float freq = std::pow(kTheta, -2.0f * (float)j / (float)p.a1);
                    angle = (float)(t / p.gridW) * freq;
                } else if (q >= half01) {
                    const uint32_t j = q - half01;
                    const float freq = std::pow(kTheta, -2.0f * (float)j / (float)p.a2);
                    angle = (float)(t % p.gridW) * freq;
                } else {
                    continue;
                }
                const float c = std::cos(angle), s = std::sin(angle);
                const size_t base = (size_t)t * (p.heads * p.hd) + (size_t)h * p.hd + q * 2u;
                const float x0 = x[base], x1 = x[base + 1u];
                o[base] = x0 * c - x1 * s;
                o[base + 1u] = x1 * c + x0 * s;
            }
    return o;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const char* spvDir = argc > 1 ? argv[1] : "shaders";

    ofc::gpu::Engine eng;
    eng.init();
    eng.loadKernels(spvDir);

    std::mt19937 rng(20261211);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    int failures = 0;

    auto check = [&](const char* name, const std::vector<float>& got, const std::vector<float>& ref) {
        double maxAbs = 0.0, maxRef = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            maxAbs = std::max(maxAbs, std::fabs((double)got[i] - (double)ref[i]));
            maxRef = std::max(maxRef, std::fabs((double)ref[i]));
        }
        const double rel = maxAbs / std::max(1e-9, maxRef);
        const bool ok = rel <= 1e-6;
        std::printf("%s %-46s maxAbs=%.3g rel=%.3g\n", ok ? "PASS" : "FAIL", name, maxAbs, rel);
        if (!ok) ++failures;
    };

    // ---- rope_fwd: out-of-place, half-split, position array, forward and inverse ----
    for (int inverse = 0; inverse < 2; ++inverse) {
        PC_fwd p{};
        p.batch = 2;
        p.seq = 5;
        p.hd = 4;
        p.inverse = (uint32_t)inverse;
        p.base = 10000.0f;

        const size_t n = (size_t)p.batch * p.seq * 2u * p.hd;
        std::vector<float> x(n);
        for (auto& v : x) v = dist(rng);
        std::vector<int32_t> pos(p.seq);
        for (uint32_t t = 0; t < p.seq; ++t) pos[t] = (int32_t)(t * 3 + 1);

        const uint64_t xb = (uint64_t)x.size() * 4, pb = (uint64_t)pos.size() * 4;
        ofc::gpu::Arena arena;
        arena.init(eng.device(), eng.physDevice(), xb * 2 + pb + (4u << 20), true, false);
        ofc::gpu::BufRef aX = arena.alloc(xb);
        ofc::gpu::BufRef aP = arena.alloc(pb);
        ofc::gpu::BufRef aO = arena.alloc(xb);
        eng.uploadNow(aX, x.data(), xb);
        eng.uploadNow(aP, pos.data(), pb);

        eng.beginStep();
        eng.dispatch("rope_fwd", {aX, aP, aO}, &p, ceilDiv(p.batch * p.seq * p.hd, 256));
        eng.endStep();
        eng.waitStep();

        std::vector<float> got(x.size());
        eng.downloadNow(aO, got.data(), xb);
        char name[96];
        std::snprintf(name, sizeof(name), "rope_fwd B%u S%u hd%u inverse=%d", p.batch, p.seq, p.hd, inverse);
        check(name, got, refRopeFwd(x, pos, p));
        arena.destroy();
    }

    // ---- sa_rope: in-place, strided, partial rotary, cos/sin tables ----
    {
        PC_sa p{};
        p.seq = 3;
        p.heads = 2;
        p.hd = 8;
        p.rot = 4;
        p.rowStride = 40;  // a fused qkv row wider than heads*hd
        p.base = 3;        // slice start inside the row

        const size_t n = (size_t)p.seq * p.rowStride;
        std::vector<float> x(n);
        for (auto& v : x) v = dist(rng);
        const uint32_t halfR = p.rot / 2u;
        std::vector<float> cosv((size_t)p.seq * halfR), sinv((size_t)p.seq * halfR);
        for (uint32_t s = 0; s < p.seq; ++s)
            for (uint32_t q = 0; q < halfR; ++q) {
                const float a = (float)(s * 7 + q) * 0.31f;
                cosv[(size_t)s * halfR + q] = std::cos(a);
                sinv[(size_t)s * halfR + q] = std::sin(a);
            }

        const uint64_t xb = (uint64_t)x.size() * 4;
        const uint64_t tb = (uint64_t)cosv.size() * 4;
        ofc::gpu::Arena arena;
        arena.init(eng.device(), eng.physDevice(), xb + tb * 2 + (4u << 20), true, false);
        ofc::gpu::BufRef aX = arena.alloc(xb);
        ofc::gpu::BufRef aC = arena.alloc(tb);
        ofc::gpu::BufRef aS = arena.alloc(tb);
        eng.uploadNow(aX, x.data(), xb);
        eng.uploadNow(aC, cosv.data(), tb);
        eng.uploadNow(aS, sinv.data(), tb);

        eng.beginStep();
        eng.dispatch("sa_rope", {aX, aC, aS}, &p, ceilDiv(p.seq * p.heads * halfR, 256));
        eng.endStep();
        eng.waitStep();

        std::vector<float> got(x.size());
        eng.downloadNow(aX, got.data(), xb);
        check("sa_rope S3 H2 hd8 rot4 stride40 off3", got, refSaRope(x, cosv, sinv, p));
        arena.destroy();
    }

    // ---- spdit_rope: in-place q+k, adjacent pairing, 3 axes from a coordinate array ----
    {
        PC_spdit p{};
        p.n = 4;
        p.heads = 2;
        p.hd = 8;
        p.freqDim = 2;
        p.dim = 3;  // 3 axes * 2 pairs = 6 <= hd/2 = 4? no: pairs=4, so axis 2 is only reached
        p.base = 10000.0f;
        // pairs = 4, freqDim 2 -> axes 0,1 are covered and axis 2 is never reached. That is the
        // real Direct3D-V3 shape (hd 96, freqDim 16, dim 3), just scaled down; keep dim=3 so the
        // `axis >= dim` guard is exercised on the same code path.

        const size_t n = (size_t)p.n * p.heads * p.hd;
        std::vector<float> q(n), k(n);
        for (auto& v : q) v = dist(rng);
        for (auto& v : k) v = dist(rng);
        std::vector<uint32_t> coords((size_t)p.n * 4);
        for (uint32_t i = 0; i < p.n; ++i) {
            coords[(size_t)i * 4 + 0] = 0;
            coords[(size_t)i * 4 + 1] = 3 + i;      // x
            coords[(size_t)i * 4 + 2] = 5 + 2 * i;  // y
            coords[(size_t)i * 4 + 3] = 1 + i;      // z
        }

        const uint64_t nb = (uint64_t)n * 4, cb = (uint64_t)coords.size() * 4;
        ofc::gpu::Arena arena;
        arena.init(eng.device(), eng.physDevice(), nb * 2 + cb + (4u << 20), true, false);
        ofc::gpu::BufRef aQ = arena.alloc(nb);
        ofc::gpu::BufRef aK = arena.alloc(nb);
        ofc::gpu::BufRef aC = arena.alloc(cb);
        eng.uploadNow(aQ, q.data(), nb);
        eng.uploadNow(aK, k.data(), nb);
        eng.uploadNow(aC, coords.data(), cb);

        eng.beginStep();
        eng.dispatch("spdit_rope", {aQ, aK, aC}, &p, ceilDiv(p.n * p.heads * (p.hd / 2u), 256));
        eng.endStep();
        eng.waitStep();

        std::vector<float> gotQ(n), gotK(n);
        eng.downloadNow(aQ, gotQ.data(), nb);
        eng.downloadNow(aK, gotK.data(), nb);
        std::vector<float> refQ = q, refK = k;
        refSpditRope(refQ, refK, coords, p);
        check("spdit_rope n4 H2 hd8 freq2 axes3 (q)", gotQ, refQ);
        check("spdit_rope n4 H2 hd8 freq2 axes3 (k)", gotK, refK);
        arena.destroy();
    }

    // ---- flux_rope: in-place single buffer, adjacent pairing, grid position, axis 0 skipped ----
    {
        PC_flux p{};
        p.hd = 8;
        p.heads = 2;
        p.gridW = 3;
        const uint32_t tokens = 12;  // 4 grid rows of 3
        p.n = tokens * p.heads * (p.hd / 2u);
        p.a0 = 2;  // axis 0: 1 pair, position 0 -> untouched
        p.a1 = 4;  // axis 1: 2 pairs, row
        p.a2 = 2;  // axis 2: 1 pair, column
        // 1 + 2 + 1 = 4 = hd/2, so every pair is accounted for

        const size_t n = (size_t)tokens * p.heads * p.hd;
        std::vector<float> x(n);
        for (auto& v : x) v = dist(rng);

        const uint64_t xb = (uint64_t)n * 4;
        ofc::gpu::Arena arena;
        arena.init(eng.device(), eng.physDevice(), xb * 2 + (4u << 20), true, false);
        ofc::gpu::BufRef aX = arena.alloc(xb);
        ofc::gpu::BufRef aO = arena.alloc(xb);
        eng.uploadNow(aX, x.data(), xb);
        eng.uploadNow(aO, x.data(), xb);

        eng.beginStep();
        eng.dispatch("flux_rope", {aX}, &p, ceilDiv(p.n * p.heads * (p.hd / 2u), 256));
        eng.endStep();
        eng.waitStep();

        std::vector<float> got(n);
        eng.downloadNow(aX, got.data(), xb);
        check("flux_rope n12 H2 hd8 grid3 a0/1/2=2/4/2", got, refFluxRope(x, p, tokens));
        arena.destroy();
    }

    std::printf("\n%s\n", failures ? "FAILURES" : "all rope checks passed");
    return failures ? 1 : 0;
}
