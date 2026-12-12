// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 InferX Open Inference Team
// InferVK - see LICENSE at the repository root. No warranty.
// Z-Image-Turbo: Qwen3 hidden states -> 6B diffusion transformer -> Flux AE.
// The transformer weights stay in GGUF K-quant form and are dequantised in the GEMM shader.
#include "ZImage.hpp"

#include "Eval.hpp"
#include "Modules/GPU/gpu_ops.hpp"
#include "Modules/Lm/LmModel.hpp"
#include "Modules/Model/Gguf.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace ofc {
namespace zimage {

namespace {

using gpu::BufRef;
using gpu::G;

using sdxl::GenParams;
using sdxl::Progress;
using sdxl::ProgressFn;
using sdxl::RunResult;

[[noreturn]] void fail(const std::string& s) { throw std::runtime_error(s); }

uint32_t ceilDiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }
uint64_t align256(uint64_t x) { return (x + 255) / 256 * 256; }

void report(const ProgressFn& fn, Progress::Kind k, int step, int steps, double frac, const std::string& text) {
    if (!fn) return;
    Progress p;
    p.kind = k;
    p.step = step;
    p.steps = steps;
    p.progress = std::max(0.0, std::min(1.0, frac));
    p.text = text;
    fn(p);
}

BufRef viewBytes(const BufRef& b, uint64_t off, uint64_t size) {
    const uint64_t remain = b.size > off ? b.size - off : 0;
    return BufRef{b.buf, b.offset + off, std::min(size, remain)};
}
BufRef viewBytes(const BufRef& b, uint64_t off) { return viewBytes(b, off, b.size > off ? b.size - off : 0); }

BufRef allocF(uint64_t floats) { return G.eng.stepArena().alloc(floats * 4); }
void upload(const BufRef& b, const void* src, uint64_t bytes) { G.eng.uploadNow(b, src, bytes); }
void download(const BufRef& b, void* dst, uint64_t bytes) { G.eng.downloadNow(b, dst, bytes); }

struct Pg {
    uint32_t M, N, K, mode, sA, sB, sC, batch, lda, ldb, ldc, pad;
};

void gemmF32(const BufRef& a, const BufRef& w, const BufRef& c, uint32_t M, uint32_t N, uint32_t K, uint32_t batch = 1,
             uint32_t sA = 0, uint32_t sB = 0, uint32_t sC = 0) {
    Pg pc{M, N, K, 0, sA, sB, sC, batch, 0, 0, 0, 0};
    G.eng.dispatch("gemm_nt", {a, w, c}, &pc, ceilDiv(N, 64), ceilDiv(M, 64), batch);
}

void gemmK(const BufRef& a, const BufRef& w, const BufRef& c, uint32_t M, uint32_t N, uint32_t K, GgmlType type,
           uint32_t batch = 1, uint32_t sA = 0, uint32_t sB = 0, uint32_t sC = 0) {
    Pg pc{M, N, K, 0, sA, sB, sC, batch, 0, 0, 0, (uint32_t)type};
    G.eng.dispatch("gemm_nt_q4k", {a, w, c}, &pc, ceilDiv(N, 64), ceilDiv(M, 64), batch);
}

void gemmNn(const BufRef& a, const BufRef& w, const BufRef& c, uint32_t M, uint32_t N, uint32_t K, uint32_t batch = 1,
            uint32_t sA = 0, uint32_t sB = 0, uint32_t sC = 0) {
    Pg pc{M, N, K, 0, sA, sB, sC, batch, 0, 0, 0, 0};
    G.eng.dispatch("gemm_nn", {a, w, c}, &pc, ceilDiv(N, 64), ceilDiv(M, 64), batch);
}

struct CopyPc {
    uint32_t n, d0, d1, d2, d3;
    uint32_t os0, os1, os2, os3;
    uint32_t ss0, ss1, ss2, ss3;
    uint32_t mode;
    float scale;
};

void copyNd(const BufRef& dst, const BufRef& src, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3, uint32_t os0,
            uint32_t os1, uint32_t os2, uint32_t os3, uint32_t ss0, uint32_t ss1, uint32_t ss2, uint32_t ss3,
            float scale = 1.0f, uint32_t mode = 0) {
    uint64_t n = (uint64_t)d0 * d1 * d2 * d3;
    CopyPc pc{(uint32_t)n, d0, d1, d2, d3, os0, os1, os2, os3, ss0, ss1, ss2, ss3, mode, scale};
    G.eng.dispatch("copy_nd", {dst, src}, &pc, ceilDiv((uint32_t)n, 256), 1, 1);
}

// Retire a block's temporary output into a stable activation before rewinding the bump
// allocator for the next block. The engine's descriptor tracking inserts the needed barrier.
void copyF(const BufRef& dst, const BufRef& src, uint64_t floats) {
    copyNd(dst, src, (uint32_t)floats, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0);
}

// ZIMAGE_DEBUG stage probe. The copy into a persistent scratch buffer is *recorded* here and the
// read-back happens after waitStep(): a mid-step downloadNow returns memory the queued dispatches
// have not written yet, so it silently reports the previous step's contents.
void writeFloatFile(const char* path, const std::vector<float>& v);

struct ProbeSlot {
    std::string tag;
    BufRef buf{};
    bool dump = false;
};
std::vector<ProbeSlot>& probeSlots() {
    static std::vector<ProbeSlot> v;
    return v;
}

void dbgRms(const char* tag, const BufRef& b) {
    static const bool verbose = std::getenv("ZIMAGE_DEBUG") != nullptr;
    if (!verbose) return;
    const uint64_t take = std::min<uint64_t>(b.size / 4, 4096);
    if (!take) return;
    BufRef dst{};
    for (auto& p : probeSlots())
        if (p.tag == tag) dst = p.buf;
    if (!dst.buf) {
        dst = gpu::gScratchAlloc(take * 4);
        probeSlots().push_back(ProbeSlot{tag, dst, false});
    }
    copyNd(dst, b, (uint32_t)take, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0);
}

// ZIMAGE_DUMP=<dir>: stage a full activation into the scratch arena and write it to <dir>/<tag>.f32
// after waitStep(). Used to diff the GPU forward against an independent CPU reference.
void dbgDump(const char* tag, const BufRef& b, uint64_t floats) {
    static const char* dir = std::getenv("ZIMAGE_DUMP");
    if (!dir) return;
    const uint64_t take = std::min<uint64_t>(b.size / 4, floats);
    if (!take) return;
    BufRef dst = gpu::gScratchAlloc(take * 4);
    copyNd(dst, b, (uint32_t)take, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0);
    probeSlots().push_back(ProbeSlot{std::string(dir) + "/" + tag + ".f32", dst, true});
}

void dbgFlushProbes() {
    for (auto& p : probeSlots()) {
        const uint64_t take = p.buf.size / 4;
        std::vector<float> tmp((size_t)take);
        download(p.buf, tmp.data(), take * 4);
        if (p.dump) {
            writeFloatFile(p.tag.c_str(), tmp);
            continue;
        }
        double s = 0.0;
        for (float v : tmp) s += (double)v * (double)v;
        std::printf("z-image probe: %-24s rms %10.4f  n=%llu\n", p.tag.c_str(), std::sqrt(s / (double)take),
                    (unsigned long long)take);
    }
    std::fflush(stdout);
}

struct EwPc {
    uint32_t n, d0, d1, d2, d3;
    uint32_t as0, as1, as2, as3;
    uint32_t bs0, bs1, bs2, bs3;
    uint32_t mode;
};

void ew2(const BufRef& c, const BufRef& a, const BufRef& b, uint32_t rows, uint32_t cols, uint32_t mode,
         bool aRowBroadcast = false, bool bRowBroadcast = false) {
    // Dimension 0 is the fastest-varying index (column), dimension 1 is the row.
    // A row-broadcast operand has stride 0 along dimension 1.
    EwPc pc{(uint32_t)(rows * cols), cols, rows, 1, 1,
            1, aRowBroadcast ? 0u : cols, 0, 0,
            1, bRowBroadcast ? 0u : cols, 0, 0,
            mode};
    G.eng.dispatch("ew2", {c, a, b}, &pc, ceilDiv((uint32_t)(rows * cols), 256), 1, 1);
}

// A Linear output needs the bias broadcast along the FEATURE axis: out[r][c] += bias[c].
// `bias_add.comp` is the NCHW conv helper (x[i] += b[i / P], i.e. channel = row), so using it here
// added bias[row] to every feature of that row and read past the end of the bias vector once
// rows > bias length. The generic elementwise op with a row-broadcast operand is the correct form.
void biasAdd(const BufRef& x, const BufRef& b, uint32_t rows, uint32_t cols) {
    ew2(x, x, b, rows, cols, 0, false, true);
}

void rmsnorm(const BufRef& x, const BufRef& w, const BufRef& y, uint32_t rows, uint32_t d, float eps = 1e-5f) {
    struct PC { uint32_t rows, d; float eps; } pc{rows, d, eps};
    G.eng.dispatch("rmsnorm_fwd", {x, w, y}, &pc, rows, 1, 1);
}

void layernorm(const BufRef& x, const BufRef& y, uint32_t rows, uint32_t d, float eps) {
    BufRef dummy = allocF(d);
    struct PC { uint32_t rows, d; float eps; uint32_t affine; } pc{rows, d, eps, 0};
    G.eng.dispatch("layernorm_fwd", {x, dummy, dummy, y}, &pc, rows, 1, 1);
}

void unary(const BufRef& x, const BufRef& y, uint32_t n, uint32_t mode) {
    struct PC { uint32_t n, mode; } pc{n, mode};
    G.eng.dispatch("unary_fwd", {x, y}, &pc, ceilDiv(n, 256), 1, 1);
}

void addConst(const BufRef& x, uint32_t n, float k) {
    struct PC { uint32_t n; float k; } pc{n, k};
    G.eng.dispatch("add_const", {x}, &pc, ceilDiv(n, 256), 1, 1);
}

void tanhInPlace(const BufRef& x, uint32_t n) {
    struct PC { uint32_t n; } pc{n};
    G.eng.dispatch("tanh_fwd", {x}, &pc, ceilDiv(n, 256), 1, 1);
}

void softmax(const BufRef& s, const BufRef& p, uint32_t rows, uint32_t cols) {
    struct PC { uint32_t rows, cols; } pc{rows, cols};
    G.eng.dispatch("softmax_fwd", {s, p}, &pc, rows, 1, 1);
}

struct RopePc {
    uint32_t n, heads, hd, nBuf, posMode, gridW, off1, off2, fd0, fd1, fd2;
    float base;
};

void ropeQKV(const BufRef& q, const BufRef& k, const BufRef& aux, uint32_t T, uint32_t heads) {
    const uint32_t hd = 128, pairs = hd / 2;
    RopePc pc{T * heads * pairs, heads, hd, 2, 0, 0, 16, 40, 16, 24, 24, 256.0f};
    G.eng.dispatch("rope_axis", {q, k, aux}, &pc, ceilDiv(pc.n, 256), 1, 1);
}

// ---------------------------------------------------------------- GGUF weight table

bool kQuant(GgmlType t) {
    return t == GgmlType::Q4_K || t == GgmlType::Q5_K || t == GgmlType::Q6_K;
}

struct Mat {
    BufRef buf{};
    uint32_t rows = 0, cols = 0;
    GgmlType type = GgmlType::F32;
    bool kv = false;
    uint64_t rowBytes = 0;
};

Mat viewRows(const Mat& m, uint32_t rowOff, uint32_t nrows) {
    Mat v = m;
    v.rows = nrows;
    v.buf = viewBytes(m.buf, m.kv ? rowOff * m.rowBytes : (uint64_t)rowOff * m.cols * 4);
    return v;
}

struct Transformer {
    GgufFile gg;
    std::unordered_map<std::string, Mat> w;

    bool has(const std::string& n) const { return w.find(n) != w.end(); }
    const Mat& get(const std::string& n) const {
        auto it = w.find(n);
        if (it == w.end()) fail("Z-Image tensor missing: " + n);
        return it->second;
    }
    uint64_t planBytes() const {
        uint64_t total = 0;
        for (const auto& t : gg.tensors()) {
            if (kQuant(t.type)) total += align256(t.nbytes);
            else total += align256(t.nElems() * 4);
        }
        return total;
    }
    void loadAll() {
        for (const auto& t : gg.tensors()) {
            Mat m;
            auto sh = t.shape();
            m.rows = (uint32_t)sh.first;
            m.cols = (uint32_t)sh.second;
            m.type = t.type;
            m.kv = kQuant(t.type);
            if (m.kv) {
                if (m.cols % 256) fail("K-quant width not divisible by 256: " + t.name);
                m.rowBytes = (uint64_t)(m.cols / 256) * ggmlTypeBlockBytes(t.type);
                std::vector<uint8_t> raw;
                if (!gg.readRaw(t, raw)) fail("short read " + t.name);
                m.buf = gpu::allocParam(align256(raw.size()));
                upload(m.buf, raw.data(), raw.size());
            } else {
                std::vector<float> f = gg.readFloat(t.name);
                m.buf = gpu::allocParam(align256((uint64_t)f.size() * 4));
                upload(m.buf, f.data(), (uint64_t)f.size() * 4);
            }
            w[t.name] = m;
        }
    }
};

BufRef linear(const Transformer& tr, const BufRef& x, const std::string& prefix, uint32_t rows, bool bias = true) {
    const Mat& m = tr.get(prefix + ".weight");
    BufRef y = allocF((uint64_t)rows * m.rows);
    if (m.kv) gemmK(x, m.buf, y, rows, m.rows, m.cols, m.type);
    else gemmF32(x, m.buf, y, rows, m.rows, m.cols);
    if (bias && tr.has(prefix + ".bias")) biasAdd(y, tr.get(prefix + ".bias").buf, rows, m.rows);
    return y;
}

// ---------------------------------------------------------------- attention

BufRef attention(Transformer& tr, const BufRef& q, const BufRef& k, const BufRef& v, uint32_t T, uint32_t validLen) {
    constexpr uint32_t heads = 30, hd = 128, C = heads * hd;
    BufRef out = allocF((uint64_t)T * C);
    // The reference builds `attn_mask` only when the batch is ragged; with batch=1 every item is
    // the longest, so `_build_unified_sequence` returns None and the pad tokens are attended as
    // ordinary keys. Masking them (the old behaviour) is a different function than the one the
    // checkpoint was trained with, so only build a bias when the caller really wants one.
    const bool padMask = validLen < T;
    BufRef mask{};
    if (padMask) {
        mask = allocF((uint64_t)T * T);
        std::vector<float> mb((size_t)T * T, 0.0f);
        for (uint32_t i = 0; i < T; i++)
            for (uint32_t j = validLen; j < T; j++) mb[(size_t)i * T + j] = -1e30f;
        upload(mask, mb.data(), mb.size() * 4);
    }

    constexpr uint32_t chunk = 1;  // T^2 scores dominate; one head at a time keeps the step arena bounded
    // `out` and `mask` stay live across all heads; everything allocated after this mark is
    // per-head scratch and can be reused by rewinding the bump allocator.
    const uint64_t headMark = G.eng.stepArena().used();
    BufRef qp = allocF((uint64_t)chunk * T * hd);
    BufRef kp = allocF((uint64_t)chunk * T * hd);
    BufRef vp = allocF((uint64_t)chunk * T * hd);
    BufRef S = allocF((uint64_t)chunk * T * T);
    BufRef P = allocF((uint64_t)chunk * T * T);
    BufRef O = allocF((uint64_t)chunk * T * hd);
    const float scale = 1.0f / std::sqrt((float)hd);
    for (uint32_t h0 = 0; h0 < heads; h0 += chunk) {
        uint32_t hc = std::min(chunk, heads - h0);
        copyNd(qp, viewBytes(q, (uint64_t)h0 * hd * 4), hd, T, hc, 1, 1, hd, T * hd, hc * T * hd, 1, C, hd, T * C, scale);
        copyNd(kp, viewBytes(k, (uint64_t)h0 * hd * 4), hd, T, hc, 1, 1, hd, T * hd, hc * T * hd, 1, C, hd, T * C, 1.0f);
        copyNd(vp, viewBytes(v, (uint64_t)h0 * hd * 4), hd, T, hc, 1, 1, hd, T * hd, hc * T * hd, 1, C, hd, T * C, 1.0f);
        gemmF32(qp, kp, S, T, T, hd, hc, T * hd, T * hd, T * T);
        if (padMask) {
            struct PC { uint32_t heads, tq, tk, hstride; } ab{hc, T, T, 0};
            G.eng.dispatch("attn_bias", {S, mask}, &ab, hc * T * T / 256 + 1, 1, 1);
        }
        softmax(S, P, hc * T, T);
        gemmNn(P, vp, O, T, hd, T, hc, T * T, T * hd, T * hd);
        copyNd(viewBytes(out, (uint64_t)h0 * hd * 4), O, hd, T, hc, 1, 1, C, hd, T * C, 1, hd, T * hd, hc * T * hd);
        G.eng.stepArena().rewind(headMark);
    }
    return out;
}

// ---------------------------------------------------------------- transformer blocks

struct BlockCtx {
    Transformer& tr;
    uint32_t T;
    uint32_t valid;
    const BufRef& aux;
    const BufRef* adaln;  // nullptr for context refiner blocks
    const std::string& prefix;
};

BufRef block(const BlockCtx& c, const BufRef& x) {
    constexpr uint32_t C = 3840, heads = 30, hd = 128;
    Transformer& tr = c.tr;
    const std::string& p = c.prefix;

    BufRef x1 = allocF((uint64_t)c.T * C);
    rmsnorm(x, tr.get(p + ".attention_norm1.weight").buf, x1, c.T, C);

    BufRef scaleM{}, gateM{}, scaleF{}, gateF{};
    if (c.adaln) {
        // adaLN_modulation produces 4*C values per BATCH item, not per token. Diffusers broadcasts
        // them with unsqueeze(1); treating them as T*C rows both over-reads the slot and applies
        // the wrong modulation to every token.
        BufRef mod = linear(tr, *c.adaln, p + ".adaLN_modulation.0", 1, true);
        if (mod.size / 4 < (uint64_t)4 * C) fail("short adaLN modulation");
        scaleM = viewBytes(mod, 0);
        addConst(scaleM, C, 1.0f);
        gateM = viewBytes(mod, (uint64_t)C * 4);
        tanhInPlace(gateM, C);
        scaleF = viewBytes(mod, (uint64_t)2 * C * 4);
        addConst(scaleF, C, 1.0f);
        gateF = viewBytes(mod, (uint64_t)3 * C * 4);
        tanhInPlace(gateF, C);
        BufRef tmp = allocF((uint64_t)c.T * C);
        ew2(tmp, x1, scaleM, c.T, C, 1, false, true);
        x1 = tmp;
    }

    BufRef q, k, v;
    std::string qn = p + ".attention.q.weight", kn = p + ".attention.k.weight", vn = p + ".attention.v.weight";
    if (tr.has(qn)) {
        q = linear(tr, x1, p + ".attention.q", c.T, false);
        k = linear(tr, x1, p + ".attention.k", c.T, false);
        v = linear(tr, x1, p + ".attention.v", c.T, false);
    } else {
        const Mat& qkv = tr.get(p + ".attention.qkv.weight");
        if (qkv.rows != 3 * C) fail("unexpected fused qkv rows in " + p);
        auto qm = viewRows(qkv, 0, C), km = viewRows(qkv, C, C), vm = viewRows(qkv, 2 * C, C);
        q = allocF((uint64_t)c.T * C);
        k = allocF((uint64_t)c.T * C);
        v = allocF((uint64_t)c.T * C);
        if (qm.kv) gemmK(x1, qm.buf, q, c.T, C, qm.cols, qm.type); else gemmF32(x1, qm.buf, q, c.T, C, qm.cols);
        if (km.kv) gemmK(x1, km.buf, k, c.T, C, km.cols, km.type); else gemmF32(x1, km.buf, k, c.T, C, km.cols);
        if (vm.kv) gemmK(x1, vm.buf, v, c.T, C, vm.cols, vm.type); else gemmF32(x1, vm.buf, v, c.T, C, vm.cols);
    }
    rmsnorm(q, tr.get(p + ".attention.q_norm.weight").buf, q, c.T * heads, hd);
    rmsnorm(k, tr.get(p + ".attention.k_norm.weight").buf, k, c.T * heads, hd);
    ropeQKV(q, k, c.aux, c.T, heads);

    // The reference never masks with batch=1: `_build_unified_sequence` only allocates an
    // `attn_mask` when the batch is ragged, so the pad tokens are ordinary keys. Pass T so the
    // pad columns take part in the softmax exactly as they do in diffusers.
    BufRef a = attention(tr, q, k, v, c.T, c.T);
    // Z-Image flattens the heads and then applies attention.out; this projection is not biasless
    // by mistake in the checkpoint, it simply has no bias tensor.
    a = linear(tr, a, p + ".attention.out", c.T, false);
    BufRef a2 = allocF((uint64_t)c.T * C);
    rmsnorm(a, tr.get(p + ".attention_norm2.weight").buf, a2, c.T, C);
    if (c.adaln) ew2(a2, a2, gateM, c.T, C, 1, false, true);
    BufRef x2 = allocF((uint64_t)c.T * C);
    ew2(x2, x, a2, c.T, C, 0);

    BufRef f1 = allocF((uint64_t)c.T * C);
    rmsnorm(x2, tr.get(p + ".ffn_norm1.weight").buf, f1, c.T, C);
    if (c.adaln) ew2(f1, f1, scaleF, c.T, C, 1, false, true);
    BufRef w1 = linear(tr, f1, p + ".feed_forward.w1", c.T, false);
    BufRef w3 = linear(tr, f1, p + ".feed_forward.w3", c.T, false);
    unary(w1, w1, (uint32_t)(w1.size / 4), 2);  // SiLU
    ew2(w1, w1, w3, c.T, 10240, 1);
    BufRef ffn = linear(tr, w1, p + ".feed_forward.w2", c.T, false);
    BufRef f2 = allocF((uint64_t)c.T * C);
    rmsnorm(ffn, tr.get(p + ".ffn_norm2.weight").buf, f2, c.T, C);
    if (c.adaln) ew2(f2, f2, gateF, c.T, C, 1, false, true);
    BufRef out = allocF((uint64_t)c.T * C);
    ew2(out, x2, f2, c.T, C, 0);
    return out;
}

// ---------------------------------------------------------------- host-side helpers

std::vector<float> readFloatFile(const char* path) {
    FILE* f = std::fopen(path, "rb");
    if (!f) fail(std::string("cannot open ") + path);
    std::vector<float> out;
    float buf[4096];
    size_t n;
    while ((n = std::fread(buf, 4, 4096, f)) > 0) out.insert(out.end(), buf, buf + n);
    bool bad = std::ferror(f) != 0;
    std::fclose(f);
    if (bad) fail(std::string("short read ") + path);
    return out;
}

void writeFloatFile(const char* path, const std::vector<float>& v) {
    FILE* f = std::fopen(path, "wb");
    if (!f) fail(std::string("cannot write ") + path);
    if (!v.empty() && std::fwrite(v.data(), 4, v.size(), f) != v.size()) {
        std::fclose(f);
        fail(std::string("short write ") + path);
    }
    std::fclose(f);
}

// Diffusers patchifies a 16xHxW latent into row-major 2x2 patches whose 64 floats are ordered
// (ph, pw, channel) with channel fastest: view(C,H/2,2,W/2,2).permute(1,3,2,4,0).
std::vector<float> patchifyLatent(const std::vector<float>& lat, uint32_t Hlat, uint32_t Wlat) {
    const uint32_t Htok = Hlat / 2, Wtok = Wlat / 2;
    std::vector<float> out(lat.size());
    for (uint32_t y = 0; y < Htok; y++) {
        for (uint32_t x = 0; x < Wtok; x++) {
            uint64_t tok = (uint64_t)y * Wtok + x;
            for (uint32_t ph = 0; ph < 2; ph++) {
                for (uint32_t pw = 0; pw < 2; pw++) {
                    for (uint32_t c = 0; c < 16; c++) {
                        uint64_t src = ((uint64_t)c * Hlat + y * 2 + ph) * Wlat + x * 2 + pw;
                        out[tok * 64 + (ph * 2 + pw) * 16 + c] = lat[src];
                    }
                }
            }
        }
    }
    return out;
}

// Inverse of patchifyLatent, fused with the Euler update so no second scratch vector is needed.
// Rectified-flow / FlowMatchEulerDiscrete: the reference pipeline negates the raw network output
// (noise_pred = -noise_pred) and the scheduler then does x += (sigma_next - sigma) * (-V). With
// dt = sigma_next - sigma_cur < 0 that is equivalent to x -= dt * V, which is this line. The
// network's raw output points toward the noise, so integrating with the negative dt removes it.
void updateLatent(std::vector<float>& lat, const std::vector<float>& pred, float dt, uint32_t Hlat, uint32_t Wlat) {
    const uint32_t Htok = Hlat / 2, Wtok = Wlat / 2;
    for (uint32_t y = 0; y < Htok; y++) {
        for (uint32_t x = 0; x < Wtok; x++) {
            uint64_t tok = (uint64_t)y * Wtok + x;
            for (uint32_t ph = 0; ph < 2; ph++) {
                for (uint32_t pw = 0; pw < 2; pw++) {
                    for (uint32_t c = 0; c < 16; c++) {
                        uint64_t dst = ((uint64_t)c * Hlat + y * 2 + ph) * Wlat + x * 2 + pw;
                        lat[dst] -= dt * pred[tok * 64 + (ph * 2 + pw) * 16 + c];
                    }
                }
            }
        }
    }
}

std::vector<int> tokenizeChat(const lm::LmTokenizer& tok, const std::string& prompt) {
    const int imStart = tok.find("<|im_start|>");
    const int imEnd = tok.find("<|im_end|>");
    if (imStart < 0 || imEnd < 0) fail("Qwen tokenizer has no chat special tokens");
    const std::string text = "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n";
    std::vector<int> ids;
    size_t at = 0;
    auto isAt = [&](size_t i, const std::string& s) { return text.compare(i, s.size(), s) == 0; };
    while (at < text.size()) {
        if (isAt(at, "<|im_start|>")) {
            ids.push_back(imStart);
            at += std::strlen("<|im_start|>");
        } else if (isAt(at, "<|im_end|>")) {
            ids.push_back(imEnd);
            at += std::strlen("<|im_end|>");
        } else {
            size_t next = text.find("<|im_", at);
            if (next == std::string::npos) next = text.size();
            std::string chunk = text.substr(at, next - at);
            std::vector<int> c = tok.encode(chunk);
            ids.insert(ids.end(), c.begin(), c.end());
            at = next;
        }
    }
    if (ids.empty()) fail("empty Qwen prompt");
    return ids;
}

std::vector<float> encodePrompt(lm::LmModel& lm, const std::string& prompt) {
    std::string err;
    std::vector<int> ids = tokenizeChat(lm.tokenizer(), prompt);
    int pos = 0;
    std::vector<float> hidden;
    if (!lm.evalHidden(ids, pos, hidden, err)) fail("Qwen encode failed: " + err);
    return hidden;
}

std::vector<float> timestepEmbed(float sigma, const Transformer& tr) {
    constexpr int F = 256, M = 1024, O = 256;
    std::vector<float> freq(F);
    for (int i = 0; i < F / 2; i++) freq[i] = std::exp(-std::log(10000.0f) * (float)i / (float)(F / 2));
    float t = (1.0f - sigma) * 1000.0f;
    std::vector<float> e(F);
    for (int i = 0; i < F / 2; i++) {
        e[i] = std::cos(t * freq[i]);
        e[F / 2 + i] = std::sin(t * freq[i]);
    }
    auto mlp = [&](const std::string& p, const std::vector<float>& in, int nin, int nout, bool silu) {
        std::vector<float> w = tr.gg.readFloat(p + ".weight");
        std::vector<float> b = tr.gg.readFloat(p + ".bias");
        if ((int)w.size() != nin * nout || (int)b.size() != nout) fail("bad t_embedder shape: " + p);
        std::vector<float> y(nout, 0.0f);
        for (int r = 0; r < nout; r++)
            for (int k = 0; k < nin; k++) y[r] += w[(size_t)r * nin + k] * in[k];
        for (int r = 0; r < nout; r++) {
            y[r] += b[r];
            if (silu) y[r] = y[r] / (1.0f + std::exp(-y[r]));
        }
        return y;
    };
    std::vector<float> h = mlp("t_embedder.mlp.0", e, F, M, true);
    return mlp("t_embedder.mlp.2", h, M, O, false);
}

void makeAux(std::vector<uint32_t>& aux, uint32_t tokens, uint32_t valid, uint32_t capPadded, uint32_t capValid,
             uint32_t Htok, uint32_t Wtok, bool unified) {
    aux.assign((size_t)tokens * 4, 0);
    auto set = [&](uint32_t dst, uint32_t a, uint32_t b, uint32_t c) {
        aux[(size_t)dst * 4 + 1] = a;
        aux[(size_t)dst * 4 + 2] = b;
        aux[(size_t)dst * 4 + 3] = c;
    };
    uint32_t at = 0;
    if (unified) {
        // In the unified call the 4th argument (`capPadded`) is actually the padded IMAGE token
        // count (a legacy naming). The reference assigns the caption block to time positions
        // 0..cap-1 and offsets the image block by cap+1. Our physical layout is
        // [image, caption], so we keep image time = imagePad + f and caption time = i, which
        // preserves the same relative RoPE distance between a caption token and the image
        // block as the reference's [caption, image] order.
        const uint32_t imageLen = Htok * Wtok;
        const uint32_t imageTokens = imageLen + ((32 - imageLen % 32) % 32);
        // Reference: caption pos_start=(1,0,0), image pos_start=(cap_len_padded + 1, 0, 0).
        // Both blocks are 1-based, so the image's time axis starts one past the padded caption.
        const uint32_t imageTimeOffset = capPadded + 1;
        for (uint32_t f = 0; f < 1; f++)
            for (uint32_t h = 0; h < Htok; h++)
                for (uint32_t w = 0; w < Wtok; w++, at++) {
                    uint32_t idx = f * Htok * Wtok + h * Wtok + w;
                    if (idx < valid) set(at, imageTimeOffset + f, h, w);
                }
        const uint32_t captionRows = tokens > imageTokens ? tokens - imageTokens : 0;
        for (uint32_t i = 0; i < captionRows; i++) set(imageTokens + i, 1 + i, 0, 0);
    } else if (Htok != 0) {
        // Standalone image block: time starts one past the (conceptual) padded caption block,
        // matching the reference's `pos_start=(cap_len + 1, 0, 0)` for the image.
        const uint32_t capBlock = capPadded + 1;
        for (uint32_t f = 0; f < 1; f++)
            for (uint32_t h = 0; h < Htok; h++)
                for (uint32_t w = 0; w < Wtok; w++, at++) {
                    uint32_t idx = f * Htok * Wtok + h * Wtok + w;
                    if (idx < valid) set(at, capBlock + f, h, w);
                }
    } else {
        // Standalone caption block: `pos_start=(1, 0, 0)`, so token i sits at time i + 1.
        for (uint32_t i = 0; i < capPadded; i++) set(i, 1 + i, 0, 0);
    }
}

BufRef copyRows(const std::vector<float>& src, uint32_t rowLen, uint32_t rows, uint32_t dstStart, uint32_t dstRows) {
    BufRef b = allocF((uint64_t)dstRows * rowLen);
    if (rows > 0) upload(b, src.data(), (uint64_t)rows * rowLen * 4);
    if (dstRows > rows) {
        BufRef tail = viewBytes(b, (uint64_t)rows * rowLen * 4);
        BufRef last = viewBytes(b, (uint64_t)(rows - 1) * rowLen * 4);
        copyNd(tail, last, rowLen, dstRows - rows, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0);
    }
    return b;
}

BufRef fillRows(const BufRef& dst, const std::vector<float>& row, uint32_t first, uint32_t count, uint32_t C) {
    BufRef r = allocF(row.size());
    upload(r, row.data(), row.size() * 4);
    copyNd(viewBytes(dst, (uint64_t)first * C * 4), r, C, count, 1, 1, 1, C, 0, 0, 1, 0, 0, 0);
    return dst;
}

// ---------------------------------------------------------------- one transformer pass

BufRef transformerForward(Transformer& tr, const BufRef& latents, const BufRef& cap, uint32_t capValid,
                          const std::vector<float>& adalnHost, uint32_t Hlat, uint32_t Wlat) {
    constexpr uint32_t C = 3840;
    const uint32_t Htok = Hlat / 2, Wtok = Wlat / 2;
    const uint32_t imageLen = Htok * Wtok;
    const uint32_t imagePad = (32 - imageLen % 32) % 32;
    const uint32_t imageTokens = imageLen + imagePad;
    const uint32_t capPad = (32 - capValid % 32) % 32;
    const uint32_t capTokens = capValid + capPad;
    const uint32_t total = imageTokens + capTokens;
    static const bool verbose = std::getenv("ZIMAGE_DEBUG") != nullptr;
    auto dbg = [](const char* s) {
        if (!verbose) return;
        std::printf("z-image fwd: %s (step arena %.1f MB)\n", s, G.eng.stepArena().used() / 1e6);
        std::fflush(stdout);
    };
    dbg("start");

    BufRef t = allocF(adalnHost.size() * 4);
    upload(t, adalnHost.data(), adalnHost.size() * 4);
    dbgRms("adaln(t_embedder)", t);

    BufRef x = allocF((uint64_t)imageTokens * C);
    {
        uint64_t mark = G.eng.stepArena().used();
        Mat xe = tr.get("x_embedder.weight");
        BufRef y = allocF((uint64_t)imageTokens * C);
        if (xe.kv) gemmK(latents, xe.buf, y, imageTokens, C, xe.cols, xe.type);
        else gemmF32(latents, xe.buf, y, imageTokens, C, xe.cols);
        biasAdd(y, tr.get("x_embedder.bias").buf, imageTokens, C);
        copyF(x, y, (uint64_t)imageTokens * C);
        G.eng.stepArena().rewind(mark);
    }
    dbg("x embed");
    std::vector<float> padC = tr.gg.readFloat("x_pad_token");
    if (padC.size() != C) fail("bad x_pad_token");
    fillRows(x, padC, imageLen, imagePad, C);
    dbgRms("x embed", x);
    dbgDump("x_embed", x, (uint64_t)imageTokens * C);

    BufRef capIn = allocF((uint64_t)capTokens * 2560);
    {
        // copyRows uploaded the unpadded hidden states; pad by repeating the final row.
        BufRef src = cap;
        copyNd(capIn, src, 2560, capValid, 1, 1, 1, 2560, 0, 0, 1, 2560, 0, 0);
        if (capPad) {
            BufRef tail = viewBytes(capIn, (uint64_t)capValid * 2560 * 4);
            BufRef last = viewBytes(capIn, (uint64_t)(capValid - 1) * 2560 * 4);
            copyNd(tail, last, 2560, capPad, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0);
        }
    }
    BufRef capn = allocF((uint64_t)capTokens * 2560);
    rmsnorm(capIn, tr.get("cap_embedder.0.weight").buf, capn, capTokens, 2560);
    BufRef ce = allocF((uint64_t)capTokens * C);
    {
        uint64_t mark = G.eng.stepArena().used();
        BufRef ceTmp = linear(tr, capn, "cap_embedder.1", capTokens, true);
        copyF(ce, ceTmp, (uint64_t)capTokens * C);
        G.eng.stepArena().rewind(mark);
    }
    std::vector<float> capPadTok = tr.gg.readFloat("cap_pad_token");
    if (capPadTok.size() != C) fail("bad cap_pad_token");
    fillRows(ce, capPadTok, capValid, capPad, C);
    dbgRms("cap embed", ce);

    // The 30-layer unified stack lays the sequence out as [image, caption]. The reference offsets the
    // image block's RoPE *time* by the padded CAPTION length so image and caption stay adjacent in
    // position space; passing the padded IMAGE length here (the old bug) pushed the image ~1000
    // positions past the caption and wrecked the cross-attention conditioning.
    std::vector<uint32_t> auxImg, auxCap, auxUni;
    makeAux(auxImg, imageTokens, imageLen, capTokens, capValid, Htok, Wtok, false);
    makeAux(auxCap, capTokens, capValid, capTokens, capValid, 0, 0, false);
    makeAux(auxUni, total, imageLen + capValid, capTokens, capValid, Htok, Wtok, true);
    BufRef auxIB = allocF(auxImg.size() * 4), auxCB = allocF(auxCap.size() * 4), auxUB = allocF(auxUni.size() * 4);
    upload(auxIB, auxImg.data(), auxImg.size() * 4);
    upload(auxCB, auxCap.data(), auxCap.size() * 4);
    upload(auxUB, auxUni.data(), auxUni.size() * 4);
    dbg("aux");

    // Everything above is live for the whole pass. Each block only needs its own temporaries,
    // so retire its output into the stable activation and reclaim the bump space immediately.
    uint64_t blockMark = G.eng.stepArena().used();
    for (int i = 0; i < 2; i++) {
        std::string p = "noise_refiner." + std::to_string(i);
        BlockCtx bc{tr, imageTokens, imageLen, auxIB, &t, p};
        BufRef out = block(bc, x);
        copyF(x, out, (uint64_t)imageTokens * C);
        G.eng.stepArena().rewind(blockMark);
        dbg((std::string("noise refiner ") + std::to_string(i)).c_str());
    }
    dbgRms("after noise refiner", x);
    dbgDump("x_refiner", x, (uint64_t)imageTokens * C);
    for (int i = 0; i < 2; i++) {
        std::string p = "context_refiner." + std::to_string(i);
        BlockCtx bc{tr, capTokens, capValid, auxCB, nullptr, p};
        BufRef out = block(bc, ce);
        copyF(ce, out, (uint64_t)capTokens * C);
        G.eng.stepArena().rewind(blockMark);
        dbg((std::string("context refiner ") + std::to_string(i)).c_str());
    }
    dbgRms("after ctx refiner", ce);

    BufRef uni = allocF((uint64_t)total * C);
    copyNd(uni, x, C, imageTokens, 1, 1, 1, C, 0, 0, 1, C, 0, 0);
    copyNd(viewBytes(uni, (uint64_t)imageTokens * C * 4), ce, C, capTokens, 1, 1, 1, C, 0, 0, 1, C, 0, 0);
    dbgRms("unified [img|cap]", uni);
    dbgDump("ce", ce, (uint64_t)capTokens * C);
    dbgDump("uni0", uni, (uint64_t)total * C);

    blockMark = G.eng.stepArena().used();
    for (int i = 0; i < 30; i++) {
        std::string p = "layers." + std::to_string(i);
        BlockCtx bc{tr, total, imageLen + capValid, auxUB, &t, p};
        BufRef out = block(bc, uni);
        copyF(uni, out, (uint64_t)total * C);
        G.eng.stepArena().rewind(blockMark);
        if (i == 0 || i == 9 || i == 19 || i == 29) {
            char tag[48];
            std::snprintf(tag, sizeof tag, "after layer %d", i);
            dbgRms(tag, uni);
        }
    }

    BufRef fn = allocF((uint64_t)total * C);
    layernorm(uni, fn, total, C, 1e-6f);
    dbgDump("uni29", uni, (uint64_t)total * C);
    dbgDump("fn", fn, (uint64_t)total * C);
    // FinalLayer.adaLN_modulation is Sequential(SiLU(), Linear(...)); the block modulations are
    // plain Linear layers. Applying the activation here avoids a systematic output-scale error.
    BufRef tAct = allocF(adalnHost.size());
    // unary(x, y, ...) reads x and writes y — the arguments were reversed here, so the SiLU was
    // computed from uninitialised arena memory and written back over `t`, while `tAct` kept stale
    // data. The block FFN SiLU is in-place (`unary(w1, w1, ...)`) which is why it never showed.
    unary(t, tAct, (uint32_t)adalnHost.size(), 2);
    BufRef scale = linear(tr, tAct, "final_layer.adaLN_modulation.1", 1, true);
    addConst(scale, C, 1.0f);
    dbgDump("fscale", scale, C);
    BufRef fscaled = allocF((uint64_t)total * C);
    ew2(fscaled, fn, scale, total, C, 1, false, true);
    dbgRms("final fn", fn);
    dbgRms("final scale", scale);
    dbgRms("final fscaled", fscaled);
    BufRef out = linear(tr, fscaled, "final_layer.linear", total, true);
    dbgRms("final velocity", out);
    dbgDump("final_out", out, out.size / 4);
    dbg("final");
    return viewBytes(out, 0, (uint64_t)imageLen * 64 * 4);
}

}  // namespace

bool run(const GenParams& in, const ProgressFn& onProgress, RunResult& res) {
    GenParams p = in;
    auto tStart = std::chrono::steady_clock::now();
    try {
        if (p.spvDir.empty()) p.spvDir = "shaders";
        if (p.models.unet.empty()) fail("Z-Image needs --unet <transformer.gguf>");
        const char* capIn = std::getenv("ZIMAGE_CAP_IN");
        if (p.models.qwen.empty() && !capIn) fail("Z-Image needs --qwen <Qwen3-4B.gguf> (or ZIMAGE_CAP_IN)");
        if (p.models.vae.empty()) fail("Z-Image needs --vae <ae.safetensors>");

        // ---- Qwen3 prompt encoding. The encoder and the 3.6 GB transformer cannot coexist.
        // ZIMAGE_CAP_IN/OUT let a low-RAM machine reuse one encoding across many sampler runs.
        std::vector<float> capPos, capNeg;
        const bool useCfg = p.cfg > 1.0f;
        std::string err;
        if (capIn) {
            capPos = readFloatFile(capIn);
            if (capPos.empty() || capPos.size() % 2560) fail("cached conditioning is not 2560-wide rows");
            if (useCfg) fail("ZIMAGE_CAP_IN supports CFG 1 only");
            report(onProgress, Progress::Kind::Encode, 0, 0, 0.10, "loaded cached Qwen conditioning");
        } else {
            report(onProgress, Progress::Kind::Encode, 0, 0, 0.02, "loading Qwen3 text encoder");
            lm::LmModel lm;
            lm::LmModel::Options lo;
            lo.ctx = 1024;
            lo.chunk = 128;
            lo.stageMb = 128;
            if (!lm.load(p.models.qwen, p.spvDir, lo, err)) fail("Qwen3 load failed: " + err);
            report(onProgress, Progress::Kind::Encode, 0, 0, 0.10, "encoding prompt");
            capPos = encodePrompt(lm, p.prompt);
            if (useCfg) capNeg = encodePrompt(lm, p.negative);
            lm.reset();
            {
                lm::LmModel dead;
                lm = std::move(dead);
            }
            gpu::gShutdown();
        }
        if (const char* capOut = std::getenv("ZIMAGE_CAP_OUT")) writeFloatFile(capOut, capPos);

        // ---- Transformer
        report(onProgress, Progress::Kind::Load, 0, 0, 0.14, "loading Z-Image transformer");
        Transformer tr;
        if (!tr.gg.open(p.models.unet, &err)) fail("cannot open transformer: " + err);
        G.eng.setDeviceIndex(p.device < 0 ? 0 : p.device);
        // The 3.9 GiB weight arena is already right at the RX 580's single-allocation ceiling.
        // planBytes() includes the per-tensor 256-byte padding, so the old +256 MB margin pushed the
        // request past 4 GiB and made the driver refuse the whole pool.
        G.paramBytes = tr.planBytes();
        G.allocGradArena = false;
        // 512 px only needs ~34 MB of live step tensors after per-block rewinds; let callers
        // trade the default headroom for a smaller device-local commit when system RAM is tight.
        G.stepBytes = (uint64_t)(p.stepMb ? p.stepMb : 384) << 20;
        G.scratchBytes = (uint64_t)(p.scratchMb ? p.scratchMb : 128) << 20;
        gpu::gInit(p.spvDir);
        tr.loadAll();
        std::printf("z-image: %zu tensors, %.2f GB weights\n", tr.w.size(), tr.planBytes() / (double)(1ull << 30));
        std::fflush(stdout);

        uint32_t W = p.width, H = p.heightOrWidth();
        const uint32_t Hlat = H / 8, Wlat = W / 8;
        if (Hlat < 8 || Wlat < 8 || Hlat % 2 || Wlat % 2) fail("Z-Image needs dimensions divisible by 16");
        // ---- Latents
        std::mt19937 rng(p.seed ? p.seed : 1234);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> lat((size_t)16 * Hlat * Wlat);
        for (float& v : lat) v = nd(rng);
        std::vector<float> latPatch = patchifyLatent(lat, Hlat, Wlat);

        static const bool verbose = std::getenv("ZIMAGE_DEBUG") != nullptr;
        const int steps = std::max(1, p.steps);
        // Match the diffusers Z-Image pipeline exactly: base sigmas linspace(1, 1/N, N) with a
        // resolution-dependent *exponential* time-shift (mu from calculate_shift), not a fixed
        // linear shift. The shifted sigmas feed both the ODE step and the timestep embedder.
        const uint32_t imageSeqLen = (Hlat / 2) * (Wlat / 2);
        const double m = (1.15 - 0.5) / (4096.0 - 256.0);
        const double mu = imageSeqLen * m + (0.5 - m * 256.0);
        const double emu = std::exp(mu);
        // Reference: sigmas = time_shift(mu, 1.0, base) where base = linspace(1, 1/N, N); the
        // exponential shift is exp(mu)/(exp(mu) + (1/t - 1) ** 1.0). The exponent is 1.0 (the
        // scheduler's sigma arg), NOT 3 — 3 collapses the schedule to ~0.004 far too fast.
        std::vector<float> sig(steps + 1);
        // linspace(1, 1/N, N); the step is precomputed so --steps 1 does not evaluate 0/0.
        const double baseStep = steps > 1 ? (1.0 - 1.0 / steps) / (steps - 1) : 0.0;
        for (int i = 0; i < steps; i++) {
            double s = 1.0 - (double)i * baseStep;
            sig[i] = (float)(emu / (emu + (1.0 / s - 1.0)));
        }
        sig[steps] = 0.0f;

        for (int i = 0; i < steps; i++) {
            auto tStep = std::chrono::steady_clock::now();
            std::vector<float> adaln = timestepEmbed(sig[i], tr);
            if (const char* dd = std::getenv("ZIMAGE_DUMP")) {
                if (i == 0) {
                    writeFloatFile((std::string(dd) + "/lat_in.f32").c_str(), latPatch);
                    writeFloatFile((std::string(dd) + "/adaln.f32").c_str(), adaln);
                }
            }
            const uint32_t capValid = (uint32_t)(capPos.size() / 2560);
            const uint32_t capPad = (32 - capValid % 32) % 32;
            const uint32_t capTokens = capValid + capPad;
            std::vector<float> predPos;

            // One step arena per branch: 30 layers of 128-wide joint attention fill it quickly.
            G.eng.beginStep();
            {
                BufRef capB = copyRows(capPos, 2560, capValid, 0, capTokens);
                BufRef latB = allocF(latPatch.size());
                upload(latB, latPatch.data(), latPatch.size() * 4);
                BufRef out = transformerForward(tr, latB, capB, capValid, adaln, Hlat, Wlat);
                G.eng.endStep();
                G.eng.waitStep();
                dbgFlushProbes();
                predPos.resize(out.size / 4);
                download(out, predPos.data(), out.size);
            }
            if (useCfg) {
                const uint32_t negValid = (uint32_t)(capNeg.size() / 2560);
                const uint32_t negTokens = negValid + ((32 - negValid % 32) % 32);
                G.eng.beginStep();
                BufRef capNB = copyRows(capNeg, 2560, negValid, 0, negTokens);
                BufRef latB = allocF(latPatch.size());
                upload(latB, latPatch.data(), latPatch.size() * 4);
                BufRef out = transformerForward(tr, latB, capNB, negValid, adaln, Hlat, Wlat);
                G.eng.endStep();
                G.eng.waitStep();
                std::vector<float> predNeg(out.size / 4);
                download(out, predNeg.data(), out.size);
                for (size_t k = 0; k < predPos.size() && k < predNeg.size(); k++)
                    predPos[k] += p.cfg * (predPos[k] - predNeg[k]);
            }

            if (verbose) {
                double l2 = 0, p2 = 0, dot = 0;
                for (float v : lat) l2 += v * v;
                for (float v : predPos) p2 += v * v;
                // latPatch is in the same (token, patch, channel) order as predPos; dotting `lat`
                // against `predPos` directly would compare two different permutations.
                const size_t n = std::min(latPatch.size(), predPos.size());
                for (size_t k = 0; k < n; k++) dot += (double)latPatch[k] * (double)predPos[k];
                const double lr = std::sqrt(l2 / lat.size()), pr = std::sqrt(p2 / std::max<size_t>(1, predPos.size()));
                // Flow matching: x_t = (1-s)*x0 + s*eps, and the network should emit v = x0 - eps,
                // i.e. a velocity ANTI-correlated with the noise. A positive correlation means the
                // forward pass is returning -v and the sampler walks away from the manifold.
                const double corr = (lr > 0 && pr > 0) ? dot / ((double)n * lr * pr) : 0.0;
                std::printf("z-image step %d: sigma %.4f dt %.4f lat_rms %.4f pred_rms %.4f corr(lat,pred) %+.3f\n",
                            i, sig[i], sig[i + 1] - sig[i], lr, pr, corr);
                std::fflush(stdout);
            }
            float dt = sig[i + 1] - sig[i];
            updateLatent(lat, predPos, dt, Hlat, Wlat);
            latPatch = patchifyLatent(lat, Hlat, Wlat);

            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tStep).count();
            char txt[128];
            std::snprintf(txt, sizeof txt, "Z-Image step %d/%d  %.0f ms", i + 1, steps, ms);
            report(onProgress, Progress::Kind::Step, i + 1, steps, 0.15 + 0.75 * (i + 1) / steps, txt);
        }

        std::printf("z-image: sampling done, releasing transformer weights\n");
        std::fflush(stdout);
        if (const char* dd = std::getenv("ZIMAGE_DUMP"))
            writeFloatFile((std::string(dd) + "/lat_out.f32").c_str(), lat);
        const std::string deviceName = G.eng.deviceName();
        report(onProgress, Progress::Kind::Decode, 0, 0, 0.93, "decoding VAE");
        // Keep the engine alive: the shared VAE decoder re-initialises its own arenas and needs a
        // live VkDevice. Only the 3.89 GB transformer pool has to go before it asks for ~3 GB.
        G.paramArena.destroy();
        for (auto& a : G.paramSpillArenas) a.destroy();
        G.paramSpillArenas.clear();
        std::printf("z-image: weights released, decoding VAE\n");
        std::fflush(stdout);
        // The shared decoder takes *latent* geometry, not canvas pixels; Flux passes Hl/Wl here too.
        std::vector<float> rgb = sdxl::vaeDecodeLatent(p, lat, Hlat, Wlat, 16, 0.3611f, 0.1159f);
        std::printf("z-image: VAE decoded %zu floats\n", rgb.size());
        std::fflush(stdout);
        G.eng.profileDump();

        res.image.width = W;
        res.image.height = H;
        res.image.rgb = std::move(rgb);
        res.outPath = p.outPath;
        res.modelName = "Z-Image-Turbo";
        res.device = deviceName;
        res.seed = p.seed;
        res.width = W;
        res.height = H;
        res.steps = steps;
        res.totalMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tStart).count();
        if (!sdxl::writeImageOut(p.outPath, res.image.rgb, W, H, p.pngCompress,
                                 p.infoOut ? sdxl::infoText(p, res.modelName, res.device) : std::string(),
                                 "Z-Image-Turbo", p.watermark, p))
            fail("cannot write " + p.outPath);
        report(onProgress, Progress::Kind::Done, steps, steps, 1.0, "done");
        return true;
    } catch (const std::exception& e) {
        res.ok = false;
        res.error = e.what();
        return false;
    }
}

}  // namespace zimage
}  // namespace ofc
