// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 InferX Open Inference Team
// InferVK - see LICENSE at the repository root. No warranty.
// Krea2 (pig GGUF) SingleStreamDiT. Mirrors comfy/ldm/krea2/model.py; every stage is dumped under
// KREA2_DUMP so it can be diffed against tools/krea2_ref.py one tensor at a time.
#include "Krea2.hpp"

#include "Krea2Te.hpp"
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
#include <stdexcept>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace ofc {
namespace krea2 {

namespace {

using gpu::BufRef;
using gpu::G;

[[noreturn]] void fail(const std::string& s) { throw std::runtime_error(s); }
uint32_t ceilDiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }
uint64_t align256(uint64_t x) { return (x + 255) / 256 * 256; }

BufRef viewBytes(const BufRef& b, uint64_t off, uint64_t size) {
    const uint64_t remain = b.size > off ? b.size - off : 0;
    return BufRef{b.buf, b.offset + off, std::min(size, remain)};
}
BufRef viewBytes(const BufRef& b, uint64_t off) { return viewBytes(b, off, b.size > off ? b.size - off : 0); }
BufRef allocF(uint64_t floats) { return G.eng.stepArena().alloc(floats * 4); }
void upload(const BufRef& b, const void* src, uint64_t bytes) { G.eng.uploadNow(b, src, bytes); }
void download(const BufRef& b, void* dst, uint64_t bytes) { G.eng.downloadNow(b, dst, bytes); }

// ---------------------------------------------------------------- primitives

struct Pg {
    uint32_t M, N, K, mode, sA, sB, sC, batch, lda, ldb, ldc, pad;
};

void gemmF32(const BufRef& a, const BufRef& w, const BufRef& c, uint32_t M, uint32_t N, uint32_t K,
             uint32_t batch = 1, uint32_t sA = 0, uint32_t sB = 0, uint32_t sC = 0, uint32_t lda = 0,
             uint32_t ldc = 0) {
    Pg pc{M, N, K, 0, sA, sB, sC, batch, lda, 0, ldc, 0};
    G.eng.dispatch("gemm_nt", {a, w, c}, &pc, ceilDiv(N, 64), ceilDiv(M, 64), batch);
}

void gemmK(const BufRef& a, const BufRef& w, const BufRef& c, uint32_t M, uint32_t N, uint32_t K,
           GgmlType type, uint32_t batch = 1, uint32_t sA = 0, uint32_t sB = 0, uint32_t sC = 0,
           uint32_t lda = 0, uint32_t ldc = 0) {
    Pg pc{M, N, K, 0, sA, sB, sC, batch, lda, 0, ldc, (uint32_t)type};
    G.eng.dispatch("gemm_nt_q4k", {a, w, c}, &pc, ceilDiv(N, 64), ceilDiv(M, 64), batch);
}

void gemmNn(const BufRef& a, const BufRef& w, const BufRef& c, uint32_t M, uint32_t N, uint32_t K,
            uint32_t batch = 1, uint32_t sA = 0, uint32_t sB = 0, uint32_t sC = 0) {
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

void copyNd(const BufRef& dst, const BufRef& src, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3,
            uint32_t os0, uint32_t os1, uint32_t os2, uint32_t os3, uint32_t ss0, uint32_t ss1, uint32_t ss2,
            uint32_t ss3, float scale = 1.0f, uint32_t mode = 0) {
    uint64_t n = (uint64_t)d0 * d1 * d2 * d3;
    CopyPc pc{(uint32_t)n, d0, d1, d2, d3, os0, os1, os2, os3, ss0, ss1, ss2, ss3, mode, scale};
    G.eng.dispatch("copy_nd", {dst, src}, &pc, ceilDiv((uint32_t)n, 256), 1, 1);
}

void copyF(const BufRef& dst, const BufRef& src, uint64_t floats) {
    copyNd(dst, src, (uint32_t)floats, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0);
}

struct EwPc {
    uint32_t n, d0, d1, d2, d3;
    uint32_t as0, as1, as2, as3;
    uint32_t bs0, bs1, bs2, bs3;
    uint32_t mode;
};

void ew2(const BufRef& c, const BufRef& a, const BufRef& b, uint32_t rows, uint32_t cols, uint32_t mode,
         bool aRowBroadcast = false, bool bRowBroadcast = false) {
    EwPc pc{(uint32_t)(rows * cols), cols, rows, 1, 1, 1, aRowBroadcast ? 0u : cols, 0, 0, 1,
            bRowBroadcast ? 0u : cols, 0, 0, mode};
    G.eng.dispatch("ew2", {c, a, b}, &pc, ceilDiv((uint32_t)(rows * cols), 256), 1, 1);
}

void biasAdd(const BufRef& x, const BufRef& b, uint32_t rows, uint32_t cols) {
    ew2(x, x, b, rows, cols, 0, false, true);
}

void rmsnorm(const BufRef& x, const BufRef& w, const BufRef& y, uint32_t rows, uint32_t d, float eps = 1e-5f) {
    struct PC { uint32_t rows, d; float eps; } pc{rows, d, eps};
    G.eng.dispatch("rmsnorm_fwd", {x, w, y}, &pc, rows, 1, 1);
}

void unary(const BufRef& x, const BufRef& y, uint32_t n, uint32_t mode) {
    struct PC { uint32_t n, mode; } pc{n, mode};
    G.eng.dispatch("unary_fwd", {x, y}, &pc, ceilDiv(n, 256), 1, 1);
}

void addConst(const BufRef& x, uint32_t n, float k) {
    struct PC { uint32_t n; float k; } pc{n, k};
    G.eng.dispatch("add_const", {x}, &pc, ceilDiv(n, 256), 1, 1);
}

void softmax(const BufRef& s, const BufRef& p, uint32_t rows, uint32_t cols) {
    struct PC { uint32_t rows, cols; } pc{rows, cols};
    G.eng.dispatch("softmax_fwd", {s, p}, &pc, rows, 1, 1);
}

struct RopePc {
    uint32_t n, heads, hd, nBuf, posMode, gridW, off1, off2, fd0, fd1, fd2;
    float base;
};

// Krea2 splits the 128-wide head into axes [32,48,48] => 16/24/24 pairs at offsets 0/16/40, and
// rotates with theta 1000. Positions come from an aux table (posMode 0): text tokens are all zero,
// image tokens carry (0, row, col).
void ropeOne(const BufRef& buf, const BufRef& aux, uint32_t T, uint32_t heads) {
    const uint32_t hd = 128, pairs = hd / 2;
    RopePc pc{T * heads * pairs, heads, hd, 1, 0, 0, 16, 40, 16, 24, 24, 1000.0f};
    G.eng.dispatch("rope_axis", {buf, buf, aux}, &pc, ceilDiv(pc.n, 256), 1, 1);
}

// ---------------------------------------------------------------- GGUF weight table

// Q2_K is the format the Krea2 DiT ships in; gemm_nt_q4k.comp dequantises it in-shader (type 10).
bool kQuant(GgmlType t) {
    return t == GgmlType::Q2_K || t == GgmlType::Q4_K || t == GgmlType::Q5_K || t == GgmlType::Q6_K;
}

struct Mat {
    BufRef buf{};
    uint32_t rows = 0, cols = 0;
    GgmlType type = GgmlType::F32;
    bool kv = false;
    uint64_t rowBytes = 0;
};

struct Transformer {
    GgufFile gg;
    std::unordered_map<std::string, Mat> w;

    bool has(const std::string& n) const { return w.find(n) != w.end(); }
    const Mat& get(const std::string& n) const {
        auto it = w.find(n);
        if (it == w.end()) fail("Krea2 tensor missing: " + n);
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
                // Krea2's RMSNorm stores a zero-centred scale and applies (1 + scale). Folding the
                // +1 in at load time keeps the shader on the plain weighted-RMSNorm form.
                const bool unitOffset = t.name.size() > 6 && t.name.compare(t.name.size() - 6, 6, ".scale") == 0;
                if (unitOffset)
                    for (float& v : f) v += 1.0f;
                m.buf = gpu::allocParam(align256((uint64_t)f.size() * 4));
                upload(m.buf, f.data(), (uint64_t)f.size() * 4);
            }
            w[t.name] = m;
        }
    }
};

// y = x @ W^T (+ bias). `batch` repeats the same weight over `batch` consecutive x slabs.
BufRef linearB(const Transformer& tr, const BufRef& x, const std::string& prefix, uint32_t rows, bool bias,
               uint32_t batch = 1, uint32_t sA = 0, uint32_t sC = 0) {
    const Mat& m = tr.get(prefix + ".weight");
    BufRef y = allocF((uint64_t)rows * m.rows * batch);
    if (m.kv) gemmK(x, m.buf, y, rows, m.rows, m.cols, m.type, batch, sA, 0, sC);
    else gemmF32(x, m.buf, y, rows, m.rows, m.cols, batch, sA, 0, sC);
    if (bias && tr.has(prefix + ".bias")) {
        const BufRef bb = tr.get(prefix + ".bias").buf;
        for (uint32_t b = 0; b < batch; b++)
            biasAdd(viewBytes(y, (uint64_t)b * rows * m.rows * 4), bb, rows, m.rows);
    }
    return y;
}

// ---------------------------------------------------------------- attention

// Full (unmasked) attention with grouped KV. q is (T, heads*hd), k/v are (T, kvheads*hd).
// `batch` slabs of q/k/v/out are processed together; all four share the same per-slab layout.
BufRef attentionB(const BufRef& q, const BufRef& k, const BufRef& v, uint32_t batch, uint32_t T, uint32_t heads,
                  uint32_t kvheads, uint32_t hd) {
    const uint32_t C = heads * hd, CKV = kvheads * hd;
    BufRef out = allocF((uint64_t)batch * T * C);
    const uint64_t mark = G.eng.stepArena().used();
    BufRef qp = allocF((uint64_t)batch * T * hd);
    BufRef kp = allocF((uint64_t)batch * T * hd);
    BufRef vp = allocF((uint64_t)batch * T * hd);
    BufRef S = allocF((uint64_t)batch * T * T);
    BufRef P = allocF((uint64_t)batch * T * T);
    BufRef O = allocF((uint64_t)batch * T * hd);
    const float scale = 1.0f / std::sqrt((float)hd);
    const uint32_t rep = heads / kvheads;
    for (uint32_t h = 0; h < heads; h++) {
        const uint32_t kh = h / rep;
        copyNd(qp, viewBytes(q, (uint64_t)h * hd * 4), hd, T, 1, batch, 1, hd, T * hd, T * hd, 1, C, 0, T * C,
               scale);
        copyNd(kp, viewBytes(k, (uint64_t)kh * hd * 4), hd, T, 1, batch, 1, hd, T * hd, T * hd, 1, CKV, 0,
               T * CKV, 1.0f);
        copyNd(vp, viewBytes(v, (uint64_t)kh * hd * 4), hd, T, 1, batch, 1, hd, T * hd, T * hd, 1, CKV, 0,
               T * CKV, 1.0f);
        gemmF32(qp, kp, S, T, T, hd, batch, T * hd, T * hd, T * T);
        softmax(S, P, batch * T, T);
        gemmNn(P, vp, O, T, hd, T, batch, T * T, T * hd, T * hd);
        copyNd(viewBytes(out, (uint64_t)h * hd * 4), O, hd, T, 1, batch, 1, C, T * C, T * C, 1, hd, 0, T * hd);
        G.eng.stepArena().rewind(mark);
    }
    return out;
}

// ---------------------------------------------------------------- text fusion

// Stage probes for the text-fusion block (KREA2_DUMP only). Deferred like Dit::dumpStage.
struct TfDbg {
    void (*fn)(void*, const char*, const BufRef&, uint64_t) = nullptr;
    void* self = nullptr;
};
#define DMP(tag, buf, cnt)                                        \
    do {                                                          \
        if (dbg) {                                                \
            auto* d_ = static_cast<TfDbg*>(dbg);                   \
            d_->fn(d_->self, tag, buf, (uint64_t)(cnt));           \
        }                                                         \
    } while (0)

// TextFusionBlock over `batch` independent sequences of length T (features C, heads == kvheads).
BufRef tfBlock(const Transformer& tr, const BufRef& x, const std::string& p, uint32_t batch, uint32_t T,
               uint32_t C, uint32_t heads, void* dbg = nullptr) {
    const uint32_t hd = C / heads;
    const uint64_t n = (uint64_t)batch * T * C;
    BufRef xn = allocF(n);
    rmsnorm(x, tr.get(p + ".prenorm.scale").buf, xn, batch * T, C);
    DMP("tfprenorm", xn, n);

    BufRef q = linearB(tr, xn, p + ".attn.wq", T, false, batch, T * C, T * C);
    DMP("tfq", q, n);
    BufRef k = linearB(tr, xn, p + ".attn.wk", T, false, batch, T * C, T * C);
    BufRef v = linearB(tr, xn, p + ".attn.wv", T, false, batch, T * C, T * C);
    BufRef g = linearB(tr, xn, p + ".attn.gate", T, false, batch, T * C, T * C);
    rmsnorm(q, tr.get(p + ".attn.qknorm.qnorm.scale").buf, q, batch * T * heads, hd);
    rmsnorm(k, tr.get(p + ".attn.qknorm.knorm.scale").buf, k, batch * T * heads, hd);
    DMP("tfqn", q, n);
    // No RoPE here: TextFusionBlock calls attn(x) with freqs=None.
    BufRef a = attentionB(q, k, v, batch, T, heads, heads, hd);
    DMP("tfattn", a, n);
    BufRef sg = allocF(n);
    unary(g, sg, (uint32_t)n, 1);  // sigmoid
    ew2(a, a, sg, batch * T, C, 1);
    a = linearB(tr, a, p + ".attn.wo", T, false, batch, T * C, T * C);
    DMP("tfwo", a, n);
    BufRef x1 = allocF(n);
    ew2(x1, x, a, batch * T, C, 0);

    BufRef xn2 = allocF(n);
    rmsnorm(x1, tr.get(p + ".postnorm.scale").buf, xn2, batch * T, C);
    BufRef h = linearB(tr, xn2, p + ".mlp.gate", T, false, batch, T * C, T * C);
    BufRef u = linearB(tr, xn2, p + ".mlp.up", T, false, batch, T * C, T * C);
    // The SwiGLU hidden width is the gate projection's row count (6912 here), not the model
    // width: sizing this by C left the tail of the activation unmodified.
    const uint32_t MLP = tr.get(p + ".mlp.gate.weight").rows;
    unary(h, h, batch * T * MLP, 2);  // SiLU
    ew2(h, h, u, batch * T, MLP, 1);
    BufRef m = linearB(tr, h, p + ".mlp.down", T, false, batch, T * MLP, T * C);
    BufRef out = allocF(n);
    ew2(out, x1, m, batch * T, C, 0);
    return out;
}

// ---------------------------------------------------------------- stage dumps

void writeF32(const std::string& path, const std::vector<float>& v) {
    if (FILE* f = std::fopen(path.c_str(), "wb")) {
        std::fwrite(v.data(), 4, v.size(), f);
        std::fclose(f);
    }
}

// ---------------------------------------------------------------- one DiT pass

struct Dit {
    Transformer tr;
    uint32_t seq = 0;      // text tokens
    uint32_t h = 0, w = 0; // latent grid (already divided by the patch size)
    uint32_t T = 0;        // text + image tokens
    std::string dump;

    BufRef aux;  // rope position table, 4 uints per token
    struct Pending { std::string tag; BufRef buf; uint64_t floats; };
    std::vector<Pending> pending;

    // A downloadNow issued while dispatches are still queued returns memory the GPU has not
    // written yet. So a stage dump is *recorded* into a persistent buffer and read back after
    // waitStep().
    void dumpStage(const std::string& tag, const BufRef& b, uint64_t floats) {
        if (dump.empty()) return;
        BufRef dst = gpu::allocParam(align256(floats * 4));
        copyF(dst, b, floats);
        pending.push_back({tag, dst, floats});
    }

    static void tfDumpThunk(void* self, const char* tag, const BufRef& b, uint64_t n) {
        static_cast<Dit*>(self)->dumpStage(tag, b, n);
    }

    void flushDumps() {
        for (auto& p : pending) {
            std::vector<float> v((size_t)p.floats);
            download(p.buf, v.data(), p.floats * 4);
            writeF32(dump + "/" + p.tag + ".f32", v);
        }
        pending.clear();
    }

    // x is the combined stream (T, 6144); tvec is (1, 6*6144); t is (1, 6144).
    bool probe = false;

    BufRef block(const BufRef& x, const BufRef& tvec, uint32_t i, const std::string& prefix) {
        constexpr uint32_t C = 6144, heads = 48, kvheads = 12, hd = 128, MLP = 16384;
        const uint64_t n = (uint64_t)T * C;

        BufRef mod = allocF(6 * (uint64_t)C);
        copyF(mod, tvec, 6 * (uint64_t)C);
        ew2(mod, mod, tr.get(prefix + ".mod.lin").buf, 1, 6 * C, 0);
        BufRef prescale = viewBytes(mod, 0);
        BufRef preshift = viewBytes(mod, (uint64_t)C * 4);
        BufRef pregate = viewBytes(mod, (uint64_t)2 * C * 4);
        BufRef postscale = viewBytes(mod, (uint64_t)3 * C * 4);
        BufRef postshift = viewBytes(mod, (uint64_t)4 * C * 4);
        BufRef postgate = viewBytes(mod, (uint64_t)5 * C * 4);
        addConst(prescale, C, 1.0f);
        addConst(postscale, C, 1.0f);
        if (probe) dumpStage("b0_mod", mod, 6 * (uint64_t)C);

        BufRef pre = allocF(n);
        rmsnorm(x, tr.get(prefix + ".prenorm.scale").buf, pre, T, C);
        ew2(pre, pre, prescale, T, C, 1, false, true);
        ew2(pre, pre, preshift, T, C, 0, false, true);

        if (probe) dumpStage("b0_pre", pre, n);
        BufRef q = linearB(tr, pre, prefix + ".attn.wq", T, false);
        BufRef k = linearB(tr, pre, prefix + ".attn.wk", T, false);
        BufRef v = linearB(tr, pre, prefix + ".attn.wv", T, false);
        BufRef g = linearB(tr, pre, prefix + ".attn.gate", T, false);
        if (probe) dumpStage("b0_q", q, n);
        rmsnorm(q, tr.get(prefix + ".attn.qknorm.qnorm.scale").buf, q, T * heads, hd);
        rmsnorm(k, tr.get(prefix + ".attn.qknorm.knorm.scale").buf, k, T * kvheads, hd);
        ropeOne(q, aux, T, heads);
        ropeOne(k, aux, T, kvheads);
        if (probe) dumpStage("b0_qrope", q, n);
        BufRef a = attentionB(q, k, v, 1, T, heads, kvheads, hd);
        if (probe) dumpStage("b0_attn", a, n);
        BufRef sg = allocF(n);
        unary(g, sg, (uint32_t)n, 1);
        if (probe) dumpStage("b0_sg", sg, n);
        ew2(a, a, sg, T, C, 1);
        if (probe) dumpStage("b0_gs", a, n);
        a = linearB(tr, a, prefix + ".attn.wo", T, false);
        if (probe) dumpStage("b0_wo", a, n);
        ew2(a, a, pregate, T, C, 1, false, true);
        BufRef x1 = allocF(n);
        ew2(x1, x, a, T, C, 0);
        if (probe) dumpStage("b0_x1", x1, n);

        BufRef post = allocF(n);
        rmsnorm(x1, tr.get(prefix + ".postnorm.scale").buf, post, T, C);
        ew2(post, post, postscale, T, C, 1, false, true);
        ew2(post, post, postshift, T, C, 0, false, true);
        BufRef hbuf = linearB(tr, post, prefix + ".mlp.gate", T, false);
        BufRef ubuf = linearB(tr, post, prefix + ".mlp.up", T, false);
        unary(hbuf, hbuf, T * MLP, 2);
        ew2(hbuf, hbuf, ubuf, T, MLP, 1);
        BufRef mbuf = linearB(tr, hbuf, prefix + ".mlp.down", T, false);
        ew2(mbuf, mbuf, postgate, T, C, 1, false, true);
        BufRef out = allocF(n);
        ew2(out, x1, mbuf, T, C, 0);
        return out;
    }
};

// timestep_embedding(t, 256) -> cos/sin halves, matching comfy.ldm.flux.layers.timestep_embedding.
std::vector<float> timestepEmbedding(float t, int dim) {
    const int half = dim / 2;
    std::vector<float> out((size_t)dim);
    for (int i = 0; i < half; i++) {
        const double freq = std::exp(-std::log(10000.0) * (double)i / (double)half);
        const double a = (double)t * freq;
        out[(size_t)i] = (float)std::cos(a);
        out[(size_t)half + i] = (float)std::sin(a);
    }
    return out;
}

}  // namespace

// ---------------------------------------------------------------- one session

namespace {

// A sampling session keeps the DiT resident for the whole run. The earlier shape called
// ditForward() once per step, which tore the device down and re-committed the 4.2 GB weight pool
// eight times per image; that second commit is also what failed right after the 4.08 GiB text
// encoder had run in the same process (WDDM mirrors every device-local buffer in system RAM).
struct Session {
    Dit d;
    std::vector<uint32_t> auxHost;  // rope position table, 4 uints per token
    BufRef tx;                      // (seq, 6144) text stream; timestep-independent, computed once
    BufRef outStage;                // (T, 64) read-back staging; the scratch arena survives beginStep()
    bool ready = false;

    bool begin(const std::string& ditGguf, const std::string& spvDir, const std::vector<float>& cond,
               int condSeq, int h, int w, std::string& err);
    bool forward(float timestep, const std::vector<float>& latent, std::vector<float>& out, std::string& err);
    void close() {
        if (!ready) return;
        ready = false;
        d.tr.w.clear();
        gpu::gShutdown();
    }
};

// Opens the GGUF, brings the device up, loads the weights once and runs the text tower once.
bool Session::begin(const std::string& ditGguf, const std::string& spvDir, const std::vector<float>& cond,
                     int condSeq, int h, int w, std::string& err) {
    constexpr uint32_t C = 6144, TXTD = 2560, TXTL = 12, PATCH = 2;
    try {
        if (condSeq <= 0 || cond.size() != (size_t)condSeq * TXTL * TXTD)
            fail("conditioning is not (seq, 12*2560)");
        if (h % PATCH || w % PATCH) fail("latent grid must be divisible by the patch size");
        const uint32_t hh = h / PATCH, ww = w / PATCH;
        const uint32_t imgTok = hh * ww;

        d.seq = (uint32_t)condSeq;
        d.h = hh;
        d.w = ww;
        d.T = d.seq + imgTok;
        if (const char* dd = std::getenv("KREA2_DUMP")) d.dump = dd;

        if (!d.tr.gg.open(ditGguf, &err)) fail("cannot open " + ditGguf + ": " + err);
        G.paramBytes = d.tr.planBytes();
        G.allocGradArena = false;
        // Keep the step/scratch arenas modest: under WDDM every device-local buffer is mirrored in
        // system RAM, so an oversized arena fails to commit even when VRAM is free.
        G.stepBytes = (uint64_t)(std::getenv("KREA2_STEP_MB") ? std::atoi(std::getenv("KREA2_STEP_MB")) : 256) << 20;

        // tx and outStage live in the scratch arena (beginStep() only resets step/staging), so the
        // scratch arena has to be at least large enough to hold both.
        const uint64_t txBytes = align256((uint64_t)d.seq * C * 4);
        const uint64_t outBytes = align256((uint64_t)d.T * 64 * 4);
        uint64_t scr = (uint64_t)(std::getenv("KREA2_SCRATCH_MB") ? std::atoi(std::getenv("KREA2_SCRATCH_MB")) : 96) << 20;
        if (scr < txBytes + outBytes + (8ull << 20)) scr = txBytes + outBytes + (8ull << 20);
        G.scratchBytes = scr;

        gpu::gInit(spvDir);
        ready = true;  // from here on close() may tear the device down
        d.tr.loadAll();
        tx = gpu::gScratchAlloc(txBytes);
        outStage = gpu::gScratchAlloc(outBytes);

        const uint32_t T = d.T;
        G.eng.beginStep();

        // ---- text tower (timestep-independent: run once, keep the result for every step)
        BufRef ctx = allocF((uint64_t)d.seq * TXTL * TXTD);
        upload(ctx, cond.data(), cond.size() * 4);
        TfDbg dbg{&Dit::tfDumpThunk, &d};
        BufRef tt = tfBlock(d.tr, ctx, "txtfusion.layerwise_blocks.0", d.seq, TXTL, TXTD, 20, &dbg);
        d.dumpStage("01_lw0", tt, (uint64_t)d.seq * TXTL * TXTD);
        tt = tfBlock(d.tr, tt, "txtfusion.layerwise_blocks.1", d.seq, TXTL, TXTD, 20);
        d.dumpStage("01_lw1", tt, (uint64_t)d.seq * TXTL * TXTD);

        // rearrange (seq, 12, 2560) -> (seq, 2560, 12), then the 12->1 projector
        {
            BufRef t2 = allocF((uint64_t)d.seq * TXTL * TXTD);
            // (seq, n=12, d=2560) -> (seq, d=2560, n=12): the innermost axis becomes n, so its
            // destination stride is 1 and its source stride is the source row length (2560).
            copyNd(t2, tt, TXTL, TXTD, 1, d.seq, 1, TXTL, 0, TXTD * TXTL, TXTD, 1, 0, TXTD * TXTL);
            BufRef proj = d.tr.get("txtfusion.projector.weight").buf;
            BufRef t3 = allocF((uint64_t)d.seq * TXTD);
            gemmF32(t2, proj, t3, TXTD, 1, TXTL, d.seq, TXTD * TXTL, 0, TXTD);
            tt = t3;
            d.dumpStage("01_proj", tt, (uint64_t)d.seq * TXTD);
        }
        tt = tfBlock(d.tr, tt, "txtfusion.refiner_blocks.0", 1, d.seq, TXTD, 20);
        d.dumpStage("01_rf0", tt, (uint64_t)d.seq * TXTD);
        tt = tfBlock(d.tr, tt, "txtfusion.refiner_blocks.1", 1, d.seq, TXTD, 20);
        d.dumpStage("01_rf1", tt, (uint64_t)d.seq * TXTD);
        d.dumpStage("01_txtfusion", tt, (uint64_t)d.seq * TXTD);

        // ---- txtmlp: RMSNorm(2560) -> 2560->6144 -> GELU -> 6144->6144
        {
            BufRef xn = allocF((uint64_t)d.seq * TXTD);
            rmsnorm(tt, d.tr.get("txtmlp.0.scale").buf, xn, d.seq, TXTD);
            BufRef y = linearB(d.tr, xn, "txtmlp.1", d.seq, true);
            unary(y, y, d.seq * C, 0);
            y = linearB(d.tr, y, "txtmlp.3", d.seq, true);
            tt = y;
        }
        d.dumpStage("02_txtmlp", tt, (uint64_t)d.seq * C);
        copyF(tx, tt, (uint64_t)d.seq * C);

        // ---- rope aux table: text tokens sit at the origin, image tokens carry (0, row, col)
        auxHost.assign((size_t)T * 4, 0);
        for (uint32_t i = 0; i < imgTok; i++) {
            auxHost[((size_t)d.seq + i) * 4 + 2] = i / ww;  // axis 1 = row
            auxHost[((size_t)d.seq + i) * 4 + 3] = i % ww;  // axis 2 = col
        }

        G.eng.endStep();
        G.eng.waitStep();
        d.flushDumps();
        return true;
    } catch (const std::exception& ex) {
        err = ex.what();
        close();
        return false;
    }
}

// One denoising step: latent (16,h,w) + timestep -> velocity (16,h,w). Reuses the resident weights
// and the cached text stream; only the timestep tower, the patchify and the 28 blocks run here.
bool Session::forward(float timestep, const std::vector<float>& latent, std::vector<float>& out,
                      std::string& err) {
    constexpr uint32_t C = 6144, PATCH = 2, CH = 16;
    try {
        if (!ready) fail("sampling session is not open");
        if (latent.size() != (size_t)CH * d.h * PATCH * d.w * PATCH) fail("latent is not (16,2h,2w)");
        const uint32_t T = d.T, h = d.h * PATCH, w = d.w * PATCH, hh = d.h, ww = d.w;
        const uint32_t imgTok = hh * ww;

        G.eng.beginStep();

        BufRef x = allocF((uint64_t)T * C);
        copyF(x, tx, (uint64_t)d.seq * C);

        // ---- image tower: patchify 2x2 -> Linear(64,6144)
        {
            // Patchify is a host-side gather: (ch, hh, patch, ww, patch) -> (hh*ww, ch*patch*patch).
            std::vector<float> pf((size_t)imgTok * CH * PATCH * PATCH);
            for (uint32_t yy = 0; yy < hh; yy++)
                for (uint32_t xx = 0; xx < ww; xx++)
                    for (uint32_t c = 0; c < CH; c++)
                        for (uint32_t py = 0; py < PATCH; py++)
                            for (uint32_t px = 0; px < PATCH; px++)
                                pf[(((size_t)yy * ww + xx) * CH + c) * PATCH * PATCH + py * PATCH + px] =
                                    latent[((size_t)c * h + (yy * PATCH + py)) * w + (xx * PATCH + px)];
            BufRef pfd = allocF(pf.size());
            upload(pfd, pf.data(), pf.size() * 4);
            BufRef imgTok2 = linearB(d.tr, pfd, "first", imgTok, true);
            d.dumpStage("03_first", imgTok2, (uint64_t)imgTok * C);
            copyF(viewBytes(x, (uint64_t)d.seq * C * 4), imgTok2, (uint64_t)imgTok * C);
        }
        d.dumpStage("05_combined", x, (uint64_t)T * C);

        // ---- timestep tower (per step)
        std::vector<float> teHost = timestepEmbedding(timestep, 256);
        BufRef te = allocF(256);
        upload(te, teHost.data(), teHost.size() * 4);
        BufRef t = linearB(d.tr, te, "tmlp.0", 1, true);
        unary(t, t, C, 0);
        t = linearB(d.tr, t, "tmlp.2", 1, true);
        BufRef tgel = allocF(C);
        unary(t, tgel, C, 0);
        BufRef tvec = linearB(d.tr, tgel, "tproj.1", 1, true);
        d.dumpStage("04_tvec", tvec, 6 * (uint64_t)C);

        d.aux = allocF((uint64_t)T * 4);
        upload(d.aux, auxHost.data(), auxHost.size() * 4);

        // ---- 28 single-stream blocks
        for (uint32_t i = 0; i < 28; i++) {
            const uint64_t mark = G.eng.stepArena().used();
            d.probe = (i == 0 && !d.dump.empty());
            BufRef y = d.block(x, tvec, i, "blocks." + std::to_string(i));
            copyF(x, y, (uint64_t)T * C);
            G.eng.stepArena().rewind(mark);
            if (!d.dump.empty() && (i < 2 || i == 13 || i == 27)) {
                char tag[32];
                std::snprintf(tag, sizeof tag, "block%02u", i);
                d.dumpStage(tag, x, (uint64_t)T * C);
            }
        }

        // ---- last: (1+scale)*rmsnorm(x) + shift, project to 64, image slice, unpatchify
        BufRef xn = allocF((uint64_t)T * C);
        rmsnorm(x, d.tr.get("last.norm.scale").buf, xn, T, C);
        // SimpleModulation adds the timestep vector to *both* rows of its (2, C) table, so the
        // modulation buffer is two copies of t plus the table - not one row of 2C.
        BufRef mod = allocF(2 * (uint64_t)C);
        copyF(mod, t, (uint64_t)C);
        copyF(viewBytes(mod, (uint64_t)C * 4), t, (uint64_t)C);
        ew2(mod, mod, d.tr.get("last.modulation.lin").buf, 2, C, 0);
        BufRef lscale = viewBytes(mod, 0), lshift = viewBytes(mod, (uint64_t)C * 4);
        addConst(lscale, C, 1.0f);
        ew2(xn, xn, lscale, T, C, 1, false, true);
        ew2(xn, xn, lshift, T, C, 0, false, true);
        BufRef fin = linearB(d.tr, xn, "last.linear", T, true);
        d.dumpStage("06_last", fin, (uint64_t)T * 64);

        // ---- unpatchify. The read-back must happen after waitStep(), so `fin` is staged into a
        // buffer that survives the step teardown.
        copyF(outStage, fin, (uint64_t)T * 64);

        G.eng.endStep();
        G.eng.waitStep();
        d.flushDumps();

        std::vector<float> finHost((size_t)T * 64);
        download(outStage, finHost.data(), finHost.size() * 4);
        out.assign((size_t)CH * h * w, 0.0f);
        for (uint32_t yy = 0; yy < hh; yy++)
            for (uint32_t xx = 0; xx < ww; xx++)
                for (uint32_t c = 0; c < CH; c++)
                    for (uint32_t py = 0; py < PATCH; py++)
                        for (uint32_t px = 0; px < PATCH; px++)
                            out[((size_t)c * h + (yy * PATCH + py)) * w + (xx * PATCH + px)] =
                                finHost[((size_t)d.seq + yy * ww + xx) * 64 + (c * PATCH + py) * PATCH + px];
        return true;
    } catch (const std::exception& ex) {
        err = ex.what();
        close();
        return false;
    }
}

}  // namespace

bool ditForward(const std::string& ditGguf, const std::string& spvDir, const std::vector<float>& cond,
                int condSeq, const std::vector<float>& latent, int h, int w, float timestep,
                std::vector<float>& out, std::string& err) {
    Session s;
    if (!s.begin(ditGguf, spvDir, cond, condSeq, h, w, err)) return false;
    const bool ok = s.forward(timestep, latent, out, err);
    s.close();
    return ok;
}

// ---------------------------------------------------------------- sampler

bool sample(const std::string& ditGguf, const std::string& spvDir, const std::vector<float>& cond, int condSeq,
            int h, int w, int steps, float shift, unsigned seed, std::vector<float>& latent, std::string& err) {
    // Flow matching, euler, cfg 1. Krea2-Turbo is step-distilled: 8 steps and *no* classifier-free
    // guidance (the negative branch is not evaluated at all, not merely weighted to 1).
    try {
        if (steps < 1) steps = 8;
        if (shift <= 0.0f) shift = 1.15f;
        std::vector<float> sig((size_t)steps + 1);
        for (int i = 0; i <= steps; i++) {
            const float s = 1.0f - (float)i / (float)steps;   // 1 -> 0
            sig[(size_t)i] = shift * s / (1.0f + (shift - 1.0f) * s);
        }
        std::mt19937 rng(seed ? seed : 1234u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        latent.assign((size_t)16 * h * w, 0.0f);
        for (float& v : latent) v = nd(rng);

        // One session for the whole trajectory: the 4.2 GB weight pool commits once instead of
        // once per step, and the text tower runs a single time.
        Session s;
        if (!s.begin(ditGguf, spvDir, cond, condSeq, h, w, err)) return false;
        const bool verbose = std::getenv("KREA2_DEBUG") != nullptr;
        for (int i = 0; i < steps; i++) {
            const auto t0 = std::chrono::steady_clock::now();
            std::vector<float> vel;
            // ComfyUI's flow models are driven with timestep = sigma * 1000.
            if (!s.forward(sig[(size_t)i] * 1000.0f, latent, vel, err)) {
                s.close();
                return false;
            }
            const float d = sig[(size_t)i + 1] - sig[(size_t)i];
            for (size_t k = 0; k < latent.size() && k < vel.size(); k++) latent[k] += d * vel[k];
            if (verbose) {
                double lr = 0, vr = 0;
                for (float v : latent) lr += (double)v * v;
                for (float v : vel) vr += (double)v * v;
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                std::printf("  step %d/%d sigma %.4f lat_rms %.4f vel_rms %.4f %.0f ms\n", i + 1, steps,
                            sig[(size_t)i], std::sqrt(lr / (double)latent.size()),
                            std::sqrt(vr / (double)vel.size()), ms);
                std::fflush(stdout);
            }
        }
        s.close();
        return true;
    } catch (const std::exception& ex) {
        err = ex.what();
        return false;
    }
}

}  // namespace krea2
}  // namespace ofc
