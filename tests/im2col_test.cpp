// Numeric check for the general N-D im2col / zero_insert operators.
// Build: cmake --build build --target im2col_test
// Run:   ./im2col_test [spvDir]
//
// Every case compares the GPU kernel against a straightforward CPU reference. The last block
// composes zero_insert + im2col_nd + a host-flipped kernel into conv_transpose and checks it
// against a direct transposed-convolution reference, which is the whole point of the pair.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "Modules/GPU/conv_nd.hpp"
#include "Modules/GPU/vk_engine.hpp"

namespace {

struct PC {
    uint32_t C, D, H, W;
    uint32_t KD, KH, KW;
    uint32_t SD, SH, SW;
    uint32_t PD, PH, PW;
    uint32_t DD, DH, DW;
    uint32_t OD, OH, OW;
    uint32_t B;
};

struct ZPC {
    uint32_t C, D, H, W;
    uint32_t SD, SH, SW;
    uint32_t OD, OH, OW;
    uint32_t B;
};

uint32_t ceilDiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

// out[b][c][od][oh][ow] = in[b][c][od*S - P + kd*Dl][...], zero outside.
std::vector<float> refIm2col(const std::vector<float>& in, const PC& p) {
    const uint32_t K = p.C * p.KD * p.KH * p.KW;
    const uint32_t OP = p.OD * p.OH * p.OW;
    std::vector<float> col((size_t)p.B * K * OP, 0.0f);
    for (uint32_t b = 0; b < p.B; ++b)
        for (uint32_t c = 0; c < p.C; ++c)
            for (uint32_t kd = 0; kd < p.KD; ++kd)
                for (uint32_t kh = 0; kh < p.KH; ++kh)
                    for (uint32_t kw = 0; kw < p.KW; ++kw) {
                        const uint32_t k = ((c * p.KD + kd) * p.KH + kh) * p.KW + kw;
                        for (uint32_t od = 0; od < p.OD; ++od)
                            for (uint32_t oh = 0; oh < p.OH; ++oh)
                                for (uint32_t ow = 0; ow < p.OW; ++ow) {
                                    const int id = int(od * p.SD + kd * p.DD) - int(p.PD);
                                    const int ih = int(oh * p.SH + kh * p.DH) - int(p.PH);
                                    const int iw = int(ow * p.SW + kw * p.DW) - int(p.PW);
                                    float v = 0.0f;
                                    if (id >= 0 && id < int(p.D) && ih >= 0 && ih < int(p.H) && iw >= 0 &&
                                        iw < int(p.W)) {
                                        const size_t off =
                                            (((size_t)(b * p.C + c) * p.D + (uint32_t)id) * p.H + (uint32_t)ih) *
                                                p.W +
                                            (uint32_t)iw;
                                        v = in[off];
                                    }
                                    const size_t o = ((size_t)b * K + k) * OP + (od * p.OH + oh) * p.OW + ow;
                                    col[o] = v;
                                }
                    }
    return col;
}

std::vector<float> refZeroInsert(const std::vector<float>& in, const ZPC& p) {
    const uint32_t OP = p.OD * p.OH * p.OW;
    std::vector<float> out((size_t)p.B * p.C * OP, 0.0f);
    for (uint32_t b = 0; b < p.B; ++b)
        for (uint32_t c = 0; c < p.C; ++c)
            for (uint32_t oz = 0; oz < p.OD; ++oz)
                for (uint32_t oy = 0; oy < p.OH; ++oy)
                    for (uint32_t ox = 0; ox < p.OW; ++ox) {
                        if (ox % p.SW || oy % p.SH || oz % p.SD) continue;
                        const uint32_t ix = ox / p.SW, iy = oy / p.SH, iz = oz / p.SD;
                        if (ix >= p.W || iy >= p.H || iz >= p.D) continue;
                        const size_t src = (((size_t)(b * p.C + c) * p.D + iz) * p.H + iy) * p.W + ix;
                        const size_t dst = ((size_t)b * p.C + c) * OP + (oz * p.OH + oy) * p.OW + ox;
                        out[dst] = in[src];
                    }
    return out;
}

// Direct transposed convolution: out[co][od][oh][ow] = sum_ci,k w[ci][co][k] * in[ci][id][ih][iw]
// with od = id*S - P + kd*Dl. Implemented by brute force so it is independent of im2col.
std::vector<float> refConvTranspose(const std::vector<float>& in, const std::vector<float>& w, uint32_t Cin,
                                    uint32_t Cout, const uint32_t* k, const uint32_t* s, const uint32_t* pd,
                                    const uint32_t* inSp, const uint32_t* outSp) {
    const uint32_t Din = inSp[0], Hin = inSp[1], Win = inSp[2];
    const uint32_t Do = outSp[0], Ho = outSp[1], Wo = outSp[2];
    std::vector<float> out((size_t)Cout * Do * Ho * Wo, 0.0f);
    for (uint32_t co = 0; co < Cout; ++co)
        for (uint32_t od = 0; od < Do; ++od)
            for (uint32_t oh = 0; oh < Ho; ++oh)
                for (uint32_t ow = 0; ow < Wo; ++ow) {
                    double acc = 0.0;
                    for (uint32_t ci = 0; ci < Cin; ++ci)
                        for (uint32_t kd = 0; kd < k[0]; ++kd)
                            for (uint32_t kh = 0; kh < k[1]; ++kh)
                                for (uint32_t kw = 0; kw < k[2]; ++kw) {
                                    const int tz = int(od) + int(pd[0]) - int(kd);
                                    const int ty = int(oh) + int(pd[1]) - int(kh);
                                    const int tx = int(ow) + int(pd[2]) - int(kw);
                                    if (tz < 0 || tz % int(s[0]) || ty < 0 || ty % int(s[1]) || tx < 0 ||
                                        tx % int(s[2]))
                                        continue;
                                    const uint32_t iz = (uint32_t)tz / s[0], iy = (uint32_t)ty / s[1],
                                                   ix = (uint32_t)tx / s[2];
                                    if (iz >= Din || iy >= Hin || ix >= Win) continue;
                                    const size_t wi = (((size_t)ci * Cout + co) * k[0] + kd) * k[1] * k[2] +
                                                      kh * k[2] + kw;
                                    const size_t ii = ((size_t)ci * Din + iz) * Hin * Win + iy * Win + ix;
                                    acc += (double)w[wi] * (double)in[ii];
                                }
                    out[((size_t)co * Do + od) * Ho * Wo + oh * Wo + ow] = (float)acc;
                }
    return out;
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

    // ---- im2col_nd: 1D / 2D / 3D, stride, pad, dilation, batch, non-cubic kernels ----
    struct Case {
        const char* name;
        PC p;
    };
    // field order: C D H W | KD KH KW | SD SH SW | PD PH PW | DD DH DW | OD OH OW | B
    const Case cases[] = {
        {"1D  C3 K4   s2 p1 d1 L11", {3, 1, 1, 11, 4, 1, 1, 2, 1, 1, 1, 0, 0, 1, 1, 1, 5, 1, 1, 1}},
        {"2D  C4 K3x3 s1 p1 9x7", {4, 1, 9, 7, 1, 3, 3, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 9, 7, 1}},
        {"2D  C2 K3x2 s2 p0 8x6", {2, 1, 8, 6, 1, 3, 2, 2, 2, 2, 0, 0, 0, 1, 1, 1, 1, 3, 3, 1}},
        {"2D  C3 K3x3 s1 p2 d2 10x10", {3, 1, 10, 10, 1, 3, 3, 1, 1, 1, 0, 2, 2, 1, 2, 2, 1, 10, 10, 1}},
        {"3D  C2 K2   s1 p0 5x4x3", {2, 5, 4, 3, 2, 2, 2, 1, 1, 1, 0, 0, 0, 1, 1, 1, 4, 3, 2, 1}},
        {"3D  C2 K3   s2 p1 7x6x5", {2, 7, 6, 5, 3, 3, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1, 4, 3, 3, 2}},
        {"3D  C1 K3x2x1 s1 p1 6x5x4", {1, 6, 5, 4, 3, 2, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 6, 4, 4, 1}},
    };

    for (const Case& cs : cases) {
        const PC& p = cs.p;
        const uint32_t K = p.C * p.KD * p.KH * p.KW;
        const uint32_t OP = p.OD * p.OH * p.OW;
        std::vector<float> in((size_t)p.B * p.C * p.D * p.H * p.W);
        for (auto& x : in) x = dist(rng);

        const uint64_t inBytes = (uint64_t)in.size() * 4;
        const uint64_t colBytes = (uint64_t)p.B * K * OP * 4;

        ofc::gpu::Arena arena;
        arena.init(eng.device(), eng.physDevice(), inBytes + colBytes + (4u << 20), true, false);
        ofc::gpu::BufRef a = arena.alloc(inBytes);
        ofc::gpu::BufRef b = arena.alloc(colBytes);
        eng.uploadNow(a, in.data(), inBytes);

        eng.beginStep();
        eng.dispatch("im2col_nd", {a, b}, &p, ceilDiv((uint32_t)(p.B * K * OP), 256));
        eng.endStep();
        eng.waitStep();

        std::vector<float> got((size_t)p.B * K * OP);
        eng.downloadNow(b, got.data(), colBytes);
        check(cs.name, got, refIm2col(in, p));
        arena.destroy();
    }

    // ---- zero_insert ----
    for (uint32_t trial = 0; trial < 3; ++trial) {
        ZPC z{};
        z.C = 2 + trial;
        z.D = 3 + trial;
        z.H = 4;
        z.W = 5;
        z.SD = 1 + trial;
        z.SH = 2;
        z.SW = 2;
        z.OD = (z.D - 1) * z.SD + 1;
        z.OH = (z.H - 1) * z.SH + 1;
        z.OW = (z.W - 1) * z.SW + 1;
        z.B = 2;
        std::vector<float> in((size_t)z.B * z.C * z.D * z.H * z.W);
        for (auto& x : in) x = dist(rng);
        const uint64_t inBytes = (uint64_t)in.size() * 4;
        const uint64_t outBytes = (uint64_t)z.B * z.C * z.OD * z.OH * z.OW * 4;

        ofc::gpu::Arena arena;
        arena.init(eng.device(), eng.physDevice(), inBytes + outBytes + (4u << 20), true, false);
        ofc::gpu::BufRef a = arena.alloc(inBytes);
        ofc::gpu::BufRef b = arena.alloc(outBytes);
        eng.uploadNow(a, in.data(), inBytes);

        eng.beginStep();
        eng.dispatch("zero_insert", {a, b}, &z, ceilDiv((uint32_t)(z.B * z.C * z.OD * z.OH * z.OW), 256));
        eng.endStep();
        eng.waitStep();

        std::vector<float> got((size_t)z.B * z.C * z.OD * z.OH * z.OW);
        eng.downloadNow(b, got.data(), outBytes);
        char name[96];
        std::snprintf(name, sizeof(name), "zero_insert C%u s%u/%u/%u %ux%ux%u -> %ux%ux%u", z.C, z.SD, z.SH, z.SW,
                      z.D, z.H, z.W, z.OD, z.OH, z.OW);
        check(name, got, refZeroInsert(in, z));
        arena.destroy();
    }

    // ---- conv_transpose = zero_insert + im2col_nd(flipped weight, pad' = (K-1) - P) ----
    {
        const uint32_t Cin = 3, Cout = 2;
        const uint32_t k[3] = {3, 3, 3};
        const uint32_t s[3] = {2, 2, 2};
        const uint32_t pd[3] = {1, 1, 1};
        const uint32_t inSp[3] = {4, 3, 3};
        const uint32_t outSp[3] = {7, 5, 5};

        std::vector<float> in((size_t)Cin * inSp[0] * inSp[1] * inSp[2]);
        for (auto& x : in) x = dist(rng);
        std::vector<float> w((size_t)Cin * Cout * k[0] * k[1] * k[2]);
        for (auto& x : w) x = dist(rng);
        std::vector<float> ref = refConvTranspose(in, w, Cin, Cout, k, s, pd, inSp, outSp);

        // stage 1: zero_insert
        ZPC z{};
        z.C = Cin;
        z.D = inSp[0];
        z.H = inSp[1];
        z.W = inSp[2];
        z.SD = s[0];
        z.SH = s[1];
        z.SW = s[2];
        z.OD = outSp[0];
        z.OH = outSp[1];
        z.OW = outSp[2];
        z.B = 1;

        // stage 2: im2col over the dilated buffer, kernel flipped, pad' = (K-1)*d - P
        PC p{};
        p.C = Cin;
        p.D = z.OD;
        p.H = z.OH;
        p.W = z.OW;
        p.KD = k[0];
        p.KH = k[1];
        p.KW = k[2];
        p.SD = p.SH = p.SW = 1;
        p.PD = (k[0] - 1) - pd[0];
        p.PH = (k[1] - 1) - pd[1];
        p.PW = (k[2] - 1) - pd[2];
        p.DD = p.DH = p.DW = 1;
        p.OD = outSp[0];
        p.OH = outSp[1];
        p.OW = outSp[2];
        p.B = 1;

        const uint32_t K = Cin * k[0] * k[1] * k[2];
        const uint32_t OP = outSp[0] * outSp[1] * outSp[2];

        const uint64_t inBytes = (uint64_t)in.size() * 4;
        const uint64_t ziBytes = (uint64_t)Cin * OP * 4;
        const uint64_t colBytes = (uint64_t)K * OP * 4;
        const uint64_t outBytes = (uint64_t)Cout * OP * 4;

        ofc::gpu::Arena arena;
        arena.init(eng.device(), eng.physDevice(), inBytes + ziBytes + colBytes + outBytes + (4u << 20), true,
                   false);
        ofc::gpu::BufRef aIn = arena.alloc(inBytes);
        ofc::gpu::BufRef aZi = arena.alloc(ziBytes);
        ofc::gpu::BufRef aCol = arena.alloc(colBytes);
        ofc::gpu::BufRef aOut = arena.alloc(outBytes);
        eng.uploadNow(aIn, in.data(), inBytes);

        // host-side flipped weight, laid out [Cout][Cin*kd*kh*kw] for gemm_nt
        std::vector<float> wf((size_t)Cout * K, 0.0f);
        for (uint32_t co = 0; co < Cout; ++co)
            for (uint32_t ci = 0; ci < Cin; ++ci)
                for (uint32_t kd = 0; kd < k[0]; ++kd)
                    for (uint32_t kh = 0; kh < k[1]; ++kh)
                        for (uint32_t kw = 0; kw < k[2]; ++kw) {
                            const uint32_t fk = ((ci * k[0] + (k[0] - 1 - kd)) * k[1] + (k[1] - 1 - kh)) * k[2] +
                                                (k[2] - 1 - kw);
                            const size_t src = (((size_t)ci * Cout + co) * k[0] + kd) * k[1] * k[2] +
                                               kh * k[2] + kw;
                            wf[(size_t)co * K + fk] = w[src];
                        }
        const uint64_t wfBytes = (uint64_t)wf.size() * 4;
        ofc::gpu::BufRef aW = arena.alloc(wfBytes);
        eng.uploadNow(aW, wf.data(), wfBytes);

        eng.beginStep();
        {
            ofc::gpu::ConvNdShape ziShape{};
            ziShape.B = 1;
            ziShape.C = Cin;
            ziShape.D = inSp[0];
            ziShape.H = inSp[1];
            ziShape.W = inSp[2];
            ziShape.SD = s[0];
            ziShape.SH = s[1];
            ziShape.SW = s[2];
            ofc::gpu::zeroInsert(eng, aIn, aZi, ziShape);

            ofc::gpu::ConvNdShape cShape{};
            cShape.B = 1;
            cShape.C = Cin;
            cShape.D = outSp[0];
            cShape.H = outSp[1];
            cShape.W = outSp[2];
            cShape.KD = k[0];
            cShape.KH = k[1];
            cShape.KW = k[2];
            cShape.PD = (k[0] - 1) - pd[0];
            cShape.PH = (k[1] - 1) - pd[1];
            cShape.PW = (k[2] - 1) - pd[2];
            ofc::gpu::im2colNd(eng, aZi, aCol, cShape);
        }
        // out[Cout][OP] = wf[Cout][K] * col[K][OP]
        {
            struct G {
                uint32_t M, N, K, pad0, sA, sB, sC, batch;
                uint32_t p0, p1, p2, p3;
            } g{Cout, OP, K, 0, K, OP, OP, 1, 0, 0, 0, 0};
            eng.dispatch("gemm_nn", {aW, aCol, aOut}, &g, ceilDiv(OP, 64), ceilDiv(Cout, 64));
        }
        eng.endStep();
        eng.waitStep();

        std::vector<float> got((size_t)Cout * OP);
        eng.downloadNow(aOut, got.data(), outBytes);
        check("conv_transpose3d C3->2 K3 s2 p1 4x3x3 -> 7x5x5", got, ref);
        arena.destroy();
    }

    std::printf("\n%s\n", failures ? "FAILURES" : "all operator checks passed");
    return failures ? 1 : 0;
}
