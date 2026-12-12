// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 InferX Open Inference Team
// InferVK - see LICENSE at the repository root. No warranty.
#include "SparseDit.hpp"

#include "Modules/Diffusion/Safetensors.hpp"
#include "Modules/GPU/gpu_ops.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using namespace ofc;
using namespace ofc::gpu;

namespace ofc {
namespace spdit {
namespace {

[[noreturn]] void fail(const std::string& m) { throw std::runtime_error(m); }

std::string lower(std::string s) {
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

uint32_t ceilDiv(uint64_t a, uint32_t b) { return (uint32_t)((a + b - 1) / b); }

long long numberAfterKey(const std::string& text, const char* key) {
    std::string plain = key, quoted = "\"" + plain + "\"";
    size_t at = text.find(quoted), after;
    if (at != std::string::npos) after = at + quoted.size();
    else {
        at = text.find(plain);
        if (at == std::string::npos) return 0;
        after = at + plain.size();
    }
    size_t colon = text.find(':', after);
    if (colon == std::string::npos) return 0;
    size_t i = colon + 1;
    while (i < text.size()) {
        char c = text[i];
        if (std::isdigit((unsigned char)c) || c == '-' || c == '+') break;
        if (c == '\n' || c == '{' || c == '[') return 0;
        i++;
    }
    return i < text.size() ? std::strtoll(text.c_str() + i, nullptr, 10) : 0;
}

float floatAfterKey(const std::string& text, const char* key) {
    std::string plain = key, quoted = "\"" + plain + "\"";
    size_t at = text.find(quoted), after;
    if (at != std::string::npos) after = at + quoted.size();
    else {
        at = text.find(plain);
        if (at == std::string::npos) return 0.0f;
        after = at + plain.size();
    }
    size_t colon = text.find(':', after);
    if (colon == std::string::npos) return 0.0f;
    return std::strtof(text.c_str() + colon + 1, nullptr);
}

uint64_t numelOf(const STTensor& t) {
    uint64_t n = 1;
    for (auto d : t.shape) n *= d;
    return n;
}

// ---------------------------------------------------------------- tensor source

struct WT {
    int shard = -1;
    const STTensor* t = nullptr;
};

struct Source {
    std::vector<std::unique_ptr<Safetensors>> shards;
    std::map<std::string, WT> map;
    std::vector<std::string> paths;

    const WT* find(const std::string& n) const {
        auto it = map.find(n);
        return it == map.end() ? nullptr : &it->second;
    }
    bool has(const std::string& n) const { return map.count(n) != 0; }
};

bool openSource(Source& s, const std::string& path, std::string& err) {
    s = Source();
    s.paths.push_back(path);
    auto st = std::make_unique<Safetensors>();
    if (!st->open(path)) {
        err = "cannot open denoiser " + path + ": " + st->error();
        return false;
    }
    for (auto& t : st->tensors()) s.map[t.name] = WT{0, &t};
    s.shards.push_back(std::move(st));
    if (s.map.empty()) {
        err = "denoiser has no tensors: " + path;
        return false;
    }
    return true;
}

std::vector<float> readF32(const Source& s, const std::string& name) {
    const WT* w = s.find(name);
    if (!w) fail("missing tensor " + name);
    const STTensor& t = *w->t;
    uint64_t n = numelOf(t);
    std::vector<float> out((size_t)n);
    if (t.dtype == "F32") {
        if (!s.shards[w->shard]->read(t, out.data(), n * 4)) fail("short read " + name);
    } else if (t.dtype == "F16" || t.dtype == "BF16") {
        std::vector<uint16_t> raw((size_t)n);
        if (!s.shards[w->shard]->read(t, raw.data(), n * 2)) fail("short read " + name);
        for (uint64_t i = 0; i < n; i++) {
            uint32_t h = raw[(size_t)i];
            if (t.dtype == "BF16") {
                uint32_t bits = h << 16;
                std::memcpy(&out[(size_t)i], &bits, 4);
            } else {
                uint32_t sgn = (h >> 15) & 1u, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
                float v;
                if (e == 0) v = (float)m * std::exp2(-24.0f);
                else if (e == 31) v = m ? std::numeric_limits<float>::quiet_NaN()
                                        : std::numeric_limits<float>::infinity();
                else v = (1.0f + (float)m / 1024.0f) * std::exp2((float)e - 15.0f);
                out[(size_t)i] = sgn ? -v : v;
            }
        }
    } else {
        fail("unsupported tensor dtype: " + t.dtype + " (" + name + ")");
    }
    return out;
}

// Raw w8g32 payload for the resident path: int8 bytes plus the group scales, left quantised so
// the GEMM shader can dequantise on the fly. The 14.7 GB checkpoint is int8 already; expanding it
// to fp32 costs 3.3 GB of VRAM that the 512^3 sampling run cannot spare.
bool loadWeightQ8Raw(const Source& src, const std::string& name, std::vector<int8_t>& raw, std::vector<float>& sc,
                     uint32_t& rows, uint32_t& cols, std::string& err) {
    // A/B switch: force the old fp32-expanded resident set to compare numerics.
    if (std::getenv("INFERVK_SPDIT_FP32")) return false;
    const WT* q = src.find(name + ".q8");
    const WT* s = src.find(name + ".s");
    if (std::getenv("INFERVK_SPDIT_TRACE"))
        std::printf("    q8probe %s q=%d s=%d\n", name.c_str(), q ? 1 : 0, s ? 1 : 0);
    if (!q || !s) { err = "no quantised payload for " + name; return false; }
    const STTensor& tq = *q->t;
    const STTensor& ts = *s->t;
    if (tq.dtype != "I8" || ts.dtype != "F32" || tq.shape.size() != 2 || ts.shape.size() != 2) return false;
    const uint64_t r = tq.shape[0], in = tq.shape[1], groups = ts.shape[1];
    if (!r || !in || ts.shape[0] != r || in % groups) return false;
    // gemm_nt_q8_v dequantises with a hard-wired 32-element group and reads scales as k >> 5.
    if (in / groups != 32 || in % 32) return false;
    if (std::getenv("INFERVK_SPDIT_TRACE"))
        std::printf("    q8 %s %llux%llu groups %llu\n", name.c_str(), (unsigned long long)r,
                    (unsigned long long)in, (unsigned long long)groups);
    raw.resize((size_t)(r * in));
    if (!src.shards[q->shard]->read(tq, raw.data(), r * in)) { err = "short read " + name + ".q8"; return false; }
    sc.resize((size_t)(r * groups));
    if (!src.shards[s->shard]->read(ts, sc.data(), r * groups * 4)) { err = "short read " + name + ".s"; return false; }
    rows = (uint32_t)r;
    cols = (uint32_t)in;
    return true;
}

// Load one logical weight into fp32. Accepts the plain F32/F16/BF16 tensor and the w8g32
// quantised layout used by the int8 repack (`<name>.q8` int8 + `<name>.s` fp32 group scales,
// one group per `in / groups` consecutive input weights). Returns the GEMM shape in rows/cols.
bool loadWeight(const Source& src, const std::string& name, std::vector<float>& out, uint32_t& rows,
                uint32_t& cols, std::string& err) {
    if (const WT* w = src.find(name)) {
        const STTensor& t = *w->t;
        if (std::getenv("INFERVK_SPDIT_TRACE"))
            std::printf("    direct %s %s n=%llu bytes=%llu\n", name.c_str(), t.dtype.c_str(),
                        (unsigned long long)numelOf(t), (unsigned long long)(t.end - t.begin));
        out = readF32(src, name);
        rows = t.shape.size() >= 2 ? (uint32_t)t.shape[0] : (uint32_t)out.size();
        cols = t.shape.size() >= 2 ? (uint32_t)t.shape[1] : 1;
        return true;
    }
    const WT* q = src.find(name + ".q8");
    const WT* s = src.find(name + ".s");
    if (!q || !s) { err = "missing tensor " + name; return false; }
    const STTensor& tq = *q->t;
    const STTensor& ts = *s->t;
    if (tq.dtype != "I8" || ts.dtype != "F32" || tq.shape.size() != 2 || ts.shape.size() != 2) {
        err = "unsupported quantised layout for " + name;
        return false;
    }
    const uint64_t r = tq.shape[0], in = tq.shape[1], groups = ts.shape[1];
    if (ts.shape[0] != r || groups == 0 || in % groups) { err = "scale shape does not match " + name; return false; }
    const uint64_t g = in / groups;
    std::vector<int8_t> raw((size_t)(r * in));
    if (!src.shards[q->shard]->read(tq, raw.data(), r * in)) { err = "short read " + name + ".q8"; return false; }
    std::vector<float> sc((size_t)(r * groups));
    if (!src.shards[s->shard]->read(ts, sc.data(), r * groups * 4)) { err = "short read " + name + ".s"; return false; }
    out.resize((size_t)(r * in));
    for (uint64_t row = 0; row < r; row++)
        for (uint64_t gi = 0; gi < groups; gi++) {
            const float k = sc[(size_t)(row * groups + gi)];
            const int8_t* qi = raw.data() + row * in + gi * g;
            float* oi = out.data() + row * in + gi * g;
            for (uint64_t j = 0; j < g; j++) oi[j] = (float)qi[j] * k;
        }
    rows = (uint32_t)r;
    cols = (uint32_t)in;
    return true;
}

// ---------------------------------------------------------------- dispatch helpers

struct Pg {
    uint32_t M, N, K, mode, sA, sB, sC, batch, lda, ldb, ldc, pad;
};
struct Pnd {
    uint32_t n, d0, d1, d2, d3, os0, os1, os2, os3, ss0, ss1, ss2, ss3, mode;
    float scale;
};
struct P2 {
    uint32_t a, b;
};

BufRef allocF(uint64_t nFloats) { return G.eng.stepArena().alloc(nFloats * 4); }
BufRef allocS(uint64_t bytes) { return G.eng.scratchArena().alloc((bytes + kAlign - 1) / kAlign * kAlign); }

uint64_t used() { return G.eng.stepArena().used(); }
void rewind(uint64_t bytes) { G.eng.stepArena().rewind(bytes); }

bool gDbgSpdit = std::getenv("INFERVK_SPDIT_DEBUG") != nullptr;
std::string gPhase = "start";  // last completed step, reported when an exception escapes forward()
struct DumpEntry {
    std::string name;
    BufRef buf;
    size_t n;
};
std::vector<DumpEntry> gDumps;
struct UIntDumpEntry {
    std::string name;
    BufRef buf;
    size_t n;
};
std::vector<UIntDumpEntry> gUIntDumps;

void capture(const char* tag, const BufRef& b, size_t n) {
    if (!gDbgSpdit) return;
    size_t keep = std::min(n, (size_t)16);
    BufRef c = allocS(keep * 4);
    if (std::strstr(tag, "att_") || std::strcmp(tag, "attw") == 0)
        std::printf("dump %s src off=%llu dst off=%llu\n", tag, (unsigned long long)b.offset,
                    (unsigned long long)c.offset);
    G.eng.copyBuf(c, BufRef{b.buf, b.offset, keep * 4});
    gDumps.push_back({tag, c, keep});
}

std::string gDumpDir;
std::vector<DumpEntry> gFullDumps;

// Deferred full-precision dump of a whole tensor to <dir>/<tag>.bin (raw f32 LE).
void captureFull(const char* tag, const BufRef& b, size_t n) {
    if (!gDbgSpdit || gDumpDir.empty() || !n) return;
    BufRef c = allocS(n * 4);
    G.eng.copyBuf(c, BufRef{b.buf, b.offset, n * 4});
    gFullDumps.push_back({tag, c, n});
}

void disp(const char* kernel, const std::vector<BufRef>& bufs, const void* push, uint32_t gx, uint32_t gy = 1,
          uint32_t gz = 1) {
    G.eng.dispatch(kernel, bufs, push, gx, gy, gz);
}

BufRef viewBytes(const BufRef& b, uint64_t byteOff) {
    return BufRef{b.buf, b.offset + byteOff, b.size > byteOff ? b.size - byteOff : 0};
}

BufRef uploadF(const std::vector<float>& v) {
    BufRef b = allocF(v.size());
    if (!v.empty()) G.eng.uploadNow(b, v.data(), v.size() * 4);
    return b;
}

BufRef uploadU32(const std::vector<uint32_t>& v) {
    BufRef b = G.eng.stepArena().alloc((uint64_t)v.size() * 4);
    if (!v.empty()) G.eng.uploadNow(b, v.data(), v.size() * 4);
    return b;
}

void copyNd(const BufRef& dst, const BufRef& src, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3, uint32_t os0,
            uint32_t os1, uint32_t os2, uint32_t os3, uint32_t ss0, uint32_t ss1, uint32_t ss2, uint32_t ss3,
            float scale = 1.0f) {
    Pnd pc{d0 * d1 * d2 * d3, d0, d1, d2, d3, os0, os1, os2, os3, ss0, ss1, ss2, ss3, 0, scale};
    disp("copy_nd", {dst, src}, &pc, ceilDiv(pc.n, 256));
}

// In-place accumulate a += b. Residual streams live across arena rewinds (the block/decoder loops
// free their temporaries while the running sum is still read on the next line), so the running sum
// must never be a fresh allocation between a rewind and its next reader.
void add2Into(const BufRef& a, const BufRef& b, uint64_t n) {
    P2 pc{(uint32_t)n, 0};
    disp("add2", {a, a, b}, &pc, ceilDiv(n, 256));
}

BufRef geluExact(const BufRef& x, uint64_t n) {
    BufRef y = allocF(n);
    P2 pc{(uint32_t)n, 4};
    disp("unary_fwd", {x, y}, &pc, ceilDiv(n, 256));
    return y;
}

BufRef silu(const BufRef& x, uint64_t n) {
    BufRef y = allocF(n);
    P2 pc{(uint32_t)n, 2};
    disp("unary_fwd", {x, y}, &pc, ceilDiv(n, 256));
    return y;
}

BufRef rmsNorm(const BufRef& x, const BufRef& w, uint32_t rows, uint32_t d, float eps = 1e-6f) {
    struct {
        uint32_t rows, d;
        float eps;
    } pc{rows, d, eps};
    BufRef out = allocF((uint64_t)rows * d);
    disp("rmsnorm_fwd", {x, w, out}, &pc, rows);
    return out;
}

BufRef layerNormAffine(const BufRef& x, const BufRef& w, const BufRef& b, uint32_t rows, uint32_t d,
                       float eps = 1e-6f) {
    struct {
        uint32_t rows, d;
        float eps;
        uint32_t affine;
    } pc{rows, d, eps, 1};
    BufRef out = allocF((uint64_t)rows * d);
    disp("layernorm_fwd", {x, w, b, out}, &pc, rows);
    return out;
}

BufRef layerNormNoAffine(const BufRef& x, const BufRef& ones, const BufRef& zeros, uint32_t rows, uint32_t d,
                         float eps = 1e-6f) {
    struct {
        uint32_t rows, d;
        float eps;
        uint32_t affine;
    } pc{rows, d, eps, 1};
    BufRef out = allocF((uint64_t)rows * d);
    disp("layernorm_fwd", {x, ones, zeros, out}, &pc, rows);
    return out;
}

void biasAdd(const BufRef& y, const BufRef& b, uint32_t rows, uint32_t d) {
    struct {
        uint32_t n, d0, d1, d2, d3, as0, as1, as2, as3, bs0, bs1, bs2, bs3, mode;
    } pc{};
    pc.n = rows * d;
    pc.d0 = d;
    pc.d1 = rows;
    pc.as0 = 1;
    pc.as1 = d;  // row stride of y: without it every row reads row 0 and the bias is broadcast
    pc.bs0 = 1;  // the bias itself is broadcast over rows
    pc.mode = 0;
    disp("ew2", {y, y, b}, &pc, ceilDiv((uint64_t)rows * d, 256));
}

// mode 0: y = (1+scale)*x + shift; mode 1: y = scale*x
BufRef modulate(const BufRef& x, const BufRef& scale, const BufRef& shift, uint32_t rows, uint32_t d, uint32_t mode) {
    struct {
        uint32_t n, d, rowsPerBatch, mode;
        uint32_t offS, bs, offB, pad;
    } pc{rows * d, d, rows, mode, 0u, d, 0u, 0u};
    BufRef out = allocF((uint64_t)rows * d);
    disp("modulate", {x, scale, shift, out}, &pc, ceilDiv((uint64_t)rows * d, 256));
    return out;
}

void gemmNt(const BufRef& A, const BufRef& B, const BufRef& C, uint32_t M, uint32_t N, uint32_t K, uint32_t batch,
            uint32_t sA, uint32_t sB, uint32_t sC) {
    Pg pc{M, N, K, 0, sA, sB, sC, batch, 0, 0, 0, 0};
    disp("gemm_nt", {A, B, C}, &pc, ceilDiv(N, 64), ceilDiv(M, 64), batch);
}

void gemmNn(const BufRef& A, const BufRef& B, const BufRef& C, uint32_t M, uint32_t N, uint32_t K, uint32_t batch,
            uint32_t sA, uint32_t sB, uint32_t sC) {
    Pg pc{M, N, K, 0, sA, sB, sC, batch, 0, 0, 0, 0};
    disp("gemm_nn", {A, B, C}, &pc, ceilDiv(N, 64), ceilDiv(M, 64), batch);
}

// C[M,N] = A[M,K] * Wq[N,K]^T with the int8 weight and its group-32 scales dequantised in-shader.
void gemmNtQ8(const BufRef& A, const BufRef& Wq, const BufRef& C, const BufRef& Ws, uint32_t M, uint32_t N,
              uint32_t K) {
    Pg pc{M, N, K, 0, 0, 0, 0, 1, 0, 0, 0, 0};
    if (M >= 1024)
        disp("gemm_nt_q8_v_bm128", {A, Wq, C, Ws}, &pc, ceilDiv(N, 64), ceilDiv(M, 128), 1);
    else
        disp("gemm_nt_q8_v", {A, Wq, C, Ws}, &pc, ceilDiv(N, 64), ceilDiv(M, 64), 1);
}

void packHeads(const BufRef& dst, const BufRef& src, uint32_t B, uint32_t T, uint32_t C, uint32_t heads, uint32_t h0,
               uint32_t hc, float scale) {
    uint32_t hd = C / heads;
    copyNd(dst, viewBytes(src, (uint64_t)h0 * hd * 4), hd, T, hc, B, 1, hd, T * hd, hc * T * hd, 1, C, hd, T * C,
           scale);
}

void unpackHeads(const BufRef& dst, const BufRef& src, uint32_t B, uint32_t T, uint32_t C, uint32_t heads, uint32_t h0,
                 uint32_t hc) {
    uint32_t hd = C / heads;
    copyNd(viewBytes(dst, (uint64_t)h0 * hd * 4), src, hd, T, hc, B, 1, C, hd, T * C, 1, hd, T * hd, hc * T * hd);
}

// out = softmax(q k^T / sqrt(hd)) v, chunked over heads to bound the score tile.
BufRef attention(const BufRef& q, const BufRef& k, const BufRef& v, uint32_t B, uint32_t Tq, uint32_t Tk, uint32_t C,
                 uint32_t heads) {
    uint32_t hd = C / heads;
    uint64_t per = (uint64_t)B * Tq * Tk;
    uint32_t chunk = (uint32_t)std::max<uint64_t>(1, std::min<uint64_t>(heads, (28ull << 20) / std::max<uint64_t>(1, per)));
    float scale = 1.0f / std::sqrt((float)hd);
    BufRef out = allocF((uint64_t)B * Tq * C);
    for (uint32_t h0 = 0; h0 < heads; h0 += chunk) {
        uint32_t hc = std::min(chunk, heads - h0);
        uint64_t mark = used();
        BufRef qp = allocF((uint64_t)B * hc * Tq * hd);
        BufRef kp = allocF((uint64_t)B * hc * Tk * hd);
        BufRef vp = allocF((uint64_t)B * hc * Tk * hd);
        packHeads(qp, q, B, Tq, C, heads, h0, hc, scale);
        packHeads(kp, k, B, Tk, C, heads, h0, hc, 1.0f);
        packHeads(vp, v, B, Tk, C, heads, h0, hc, 1.0f);
        BufRef S = allocF((uint64_t)B * hc * Tq * Tk);
        gemmNt(qp, kp, S, Tq, Tk, hd, B * hc, Tq * hd, Tk * hd, Tq * Tk);
        if (gDbgSpdit && Tk > 500 && h0 == 0) {
            capture("S300", S, 16);
            captureFull("S_r0", S, Tk);
        }
        if (gDbgSpdit && Tq == 3 && Tk == 3 && h0 == 0) {
            capture("att_qp", qp, (size_t)B * hc * Tq * hd);
            capture("att_kp", kp, (size_t)B * hc * Tk * hd);
            capture("att_S", S, (size_t)B * hc * Tq * Tk);
        }
        BufRef P = allocF((uint64_t)B * hc * Tq * Tk);
        P2 ps{B * hc * Tq, Tk};
        disp("softmax_fwd", {S, P}, &ps, B * hc * Tq);
        if (gDbgSpdit && Tq == 3 && Tk == 3 && h0 == 0) capture("att_P", P, (size_t)B * hc * Tq * Tk);
        BufRef O = allocF((uint64_t)B * hc * Tq * hd);
        gemmNn(P, vp, O, Tq, hd, Tk, B * hc, Tq * Tk, Tk * hd, Tq * hd);
        if (gDbgSpdit && Tq == 3 && Tk == 3 && h0 == 0) {
            capture("att_vp", vp, (size_t)B * hc * Tk * hd);
            capture("att_O", O, (size_t)B * hc * Tq * hd);
        }
        unpackHeads(out, O, B, Tq, C, heads, h0, hc);
        if (gDbgSpdit && Tq == 3 && Tk == 3 && h0 == 0) capture("att_out", out, (size_t)B * Tq * C);
        rewind(mark);
    }
    return out;
}

void applyRope(const BufRef& q, const BufRef& k, const BufRef& coords, uint32_t tokens, uint32_t heads,
               uint32_t headDim) {
    // three equal axes, positions from the coordinate array
    const uint32_t fd = headDim / 6u;
    struct {
        uint32_t n, heads, hd, nBuf, posMode, gridW, off1, off2, fd0, fd1, fd2;
        float base;
    } pc{tokens * heads * (headDim / 2u), heads, headDim, 2u, 0u, 0u,
         fd, 2u * fd, fd, fd, fd, 10000.0f};
    disp("rope_axis", {q, k, coords}, &pc, ceilDiv((uint64_t)tokens * heads * (headDim / 2u), 256));
}

// Direct3D-V3 packs six adaLN outputs per patch: (shift, scale, gate) for the attention half and
// again for the MLP half. mode selects which of those this call consumes; the group index is not
// the mode number because the gates sit at 2 and 5, not 1 and 3.
void pixelModulate(const BufRef& x, const BufRef& mod, BufRef out, uint32_t tokens, uint32_t patches,
                   uint32_t channels, uint32_t mode) {
    const uint32_t gate = (mode == 1u) ? 2u : 5u;
    const uint32_t sGrp = (mode == 2u) ? 4u : 1u;
    const uint32_t bGrp = (mode == 2u) ? 3u : 0u;
    const bool gated = (mode == 1u || mode == 3u);
    struct {
        uint32_t n, d, rowsPerBatch, mode;
        uint32_t offS, bs, offB, pad;
    } pc{tokens * patches * channels, channels, 1u, gated ? 1u : 0u,
         (gated ? gate : sGrp) * channels, 6u * channels, bGrp * channels, 0u};
    disp("modulate", {x, mod, mod, out}, &pc, ceilDiv((uint64_t)tokens * patches * channels, 256));
}

BufRef pixelModulate(const BufRef& x, const BufRef& mod, uint32_t tokens, uint32_t patches, uint32_t channels,
                     uint32_t mode) {
    BufRef out = allocF((uint64_t)tokens * patches * channels);
    pixelModulate(x, mod, out, tokens, patches, channels, mode);
    return out;
}

// ---------------------------------------------------------------- weight slot

struct Slot {
    BufRef buf;
    uint64_t cap = 0;
    std::unordered_map<std::string, BufRef> f;
    std::unordered_map<std::string, std::pair<uint32_t, uint32_t>> dims;
    // Weights kept quantised on the device: logical name -> (int8 payload, group-32 scales).
    std::unordered_map<std::string, std::pair<BufRef, BufRef>> q8;
};

std::vector<uint8_t> gHost;

// Build one slot from the checkpoint: dequantise every tensor into host memory, allocate exactly
// that many bytes from the (persistent) scratch arena and upload in a single copy. Uploads must
// happen outside a step: in-step uploads go through the 256 MB staging ring, and one block slot is
// already ~215 MB, so streaming 17 of them per step cannot fit any ring.
void slotBuild(Slot& s, const Source& src, const std::vector<std::string>& names) {
    s.f.clear();
    s.dims.clear();
    s.q8.clear();
    gHost.clear();
    struct Ent {
        std::string name;
        uint64_t off, bytes;
        bool quant;      // part of a q8 pair
        int part;        // 0 = int8 payload, 1 = scales
    };
    std::vector<Ent> ents;
    const bool trace = std::getenv("INFERVK_SPDIT_TRACE") != nullptr;
    for (const auto& n : names) {
        if (trace) { std::printf("  load %s ...\n", n.c_str()); std::fflush(stdout); }
        std::string err;
        uint32_t rows = 0, cols = 0;
        // Keep the int8 payload as-is when the checkpoint ships it: the GEMM dequantises in the
        // shader, which keeps the resident set at ~1.4 GB instead of ~4.8 GB.
        std::vector<int8_t> raw;
        std::vector<float> sc;
        if (loadWeightQ8Raw(src, n, raw, sc, rows, cols, err)) {
            while (gHost.size() % 256) gHost.push_back(0);
            ents.push_back({n, (uint64_t)gHost.size(), (uint64_t)raw.size(), true, 0});
            size_t at = gHost.size();
            gHost.resize(at + raw.size());
            std::memcpy(&gHost[at], raw.data(), raw.size());
            while (gHost.size() % 256) gHost.push_back(0);
            ents.push_back({n, (uint64_t)gHost.size(), (uint64_t)sc.size() * 4, true, 1});
            at = gHost.size();
            gHost.resize(at + sc.size() * 4);
            std::memcpy(&gHost[at], sc.data(), sc.size() * 4);
            s.dims[n] = {rows, cols};
            continue;
        }
        std::vector<float> v;
        if (!loadWeight(src, n, v, rows, cols, err)) {
            // qkv_bias = false checkpoints ship no to_q/to_k/to_v bias; the projection is then
            // a plain GEMM, which linearSlot already handles when the tensor is absent.
            const bool optionalBias = n.size() > 5 && n.compare(n.size() - 5, 5, ".bias") == 0;
            if (optionalBias) continue;
            fail(err);
        }
        while (gHost.size() % 256) gHost.push_back(0);
        ents.push_back({n, (uint64_t)gHost.size(), (uint64_t)v.size() * 4, false, 0});
        size_t at = gHost.size();
        gHost.resize(at + v.size() * 4);
        std::memcpy(&gHost[at], v.data(), v.size() * 4);
        s.dims[n] = {rows, cols};
    }
    s.cap = (gHost.size() + 255) / 256 * 256;
    // The driver caps one allocation (4 GiB here) while the whole denoiser needs more, so the
    // overflow spills into the scratch pool instead of failing the load.
    try {
        s.buf = G.eng.weightArena(0).alloc(s.cap);
    } catch (const OomError&) {
        s.buf = allocS(s.cap);
        std::fprintf(stderr, "[vk] weight arena full, %llu MB of weights moved to scratch\n",
                     (unsigned long long)(s.cap >> 20));
    }
    G.eng.uploadNow(s.buf, gHost.data(), gHost.size());
    for (const auto& e : ents) {
        BufRef r{s.buf.buf, s.buf.offset + e.off, e.bytes};
        if (!e.quant) {
            s.f[e.name] = r;
        } else if (e.part == 0) {
            s.q8[e.name].first = r;
        } else {
            s.q8[e.name].second = r;
        }
    }
    gHost.clear();
    gHost.shrink_to_fit();  // one block holds ~215 MB; do not keep all 17 at once
}

std::vector<std::string> blockNames(int i, bool skip, bool decoder);
std::vector<std::string> globalNames();

// The whole denoiser stays resident in VRAM across sampling steps. Reloading it every forward
// re-read and re-uploaded ~3.7 GB, which dominated the runtime, and per-step re-upload is what the
// staging ring cannot absorb anyway.
struct WeightCache {
    std::string key;
    Slot glob;
    std::vector<Slot> blocks;
    std::vector<Slot> decoders;
    bool ready = false;
};
WeightCache gCache;

// Bytes the resident copy will need in VRAM: int8 weights stay one byte each but their group
// scales and every non-quantised tensor expand to fp32.
uint64_t weightBytes(const Source& src, const Config& cfg) {
    std::vector<std::string> names = globalNames();
    for (int i = 0; i < cfg.depth; i++) {
        auto v = blockNames(i, i > cfg.depth / 2, false);
        names.insert(names.end(), v.begin(), v.end());
    }
    for (int i = 0; i < cfg.decoderBlocks; i++) {
        auto v = blockNames(i, false, true);
        names.insert(names.end(), v.begin(), v.end());
    }
    uint64_t total = 0;
    for (const auto& n : names) {
        if (const WT* w = src.find(n)) {
            total += numelOf(*w->t) * 4;
        } else if (const WT* q = src.find(n + ".q8")) {
            const WT* sc = src.find(n + ".s");
            const bool group32 = sc && sc->t->shape.size() == 2 && q->t->shape.size() == 2 &&
                                 q->t->shape[1] % 32 == 0 && q->t->shape[1] / sc->t->shape[1] == 32;
            if (group32) {
                total += numelOf(*q->t) + numelOf(*sc->t) * 4;
            } else {
                total += numelOf(*q->t) * 4;  // no in-shader dequant path: expanded to fp32
            }
        }
    }
    return total + (16ull << 20);
}

void ensureWeights(const Source& src, const Config& cfg, const std::string& path) {
    const std::string key = path + "|" + std::to_string(cfg.depth) + "x" + std::to_string(cfg.hidden) + "p" +
                            std::to_string(cfg.patch) + "d" + std::to_string(cfg.decoderBlocks);
    if (gCache.ready && gCache.key == key) return;
    gCache = WeightCache();
    gCache.key = key;
    const uint64_t need = weightBytes(src, cfg);
    G.eng.weightArena(need);  // one allocation if the driver allows it, split loads handle the rest
    slotBuild(gCache.glob, src, globalNames());
    gCache.blocks.resize((size_t)cfg.depth);
    for (int i = 0; i < cfg.depth; i++)
        slotBuild(gCache.blocks[(size_t)i], src, blockNames(i, i > cfg.depth / 2, false));
    gCache.decoders.resize((size_t)(cfg.decoderBlocks > 0 ? cfg.decoderBlocks : 1));
    for (int i = 0; i < cfg.decoderBlocks; i++)
        slotBuild(gCache.decoders[(size_t)i], src, blockNames(i, false, true));
    uint64_t resident = gCache.glob.cap;
    for (const auto& b : gCache.blocks) resident += b.cap;
    for (const auto& d : gCache.decoders) resident += d.cap;
    std::printf("weights resident: %llu MB in VRAM (needs INFERVK_SPDIT_SCRATCH_MB >= %llu)\n",
                (unsigned long long)(resident >> 20), (unsigned long long)((resident >> 20) + 64));
    std::fflush(stdout);
    gCache.ready = true;
}

const BufRef& slotF(const Slot& s, const std::string& n) {
    auto it = s.f.find(n);
    if (it == s.f.end()) fail("tensor not in slot: " + n);
    return it->second;
}

std::pair<uint32_t, uint32_t> slotDims(const Slot& s, const std::string& n) {
    auto it = s.dims.find(n);
    if (it == s.dims.end()) fail("no dims for " + n);
    return it->second;
}

BufRef linearSlot(const Slot& s, const BufRef& x, const std::string& p, uint32_t rows, bool bias = true) {
    auto d = slotDims(s, p + ".weight");
    BufRef y = allocF((uint64_t)rows * d.first);
    auto q = s.q8.find(p + ".weight");
    if (q != s.q8.end())
        gemmNtQ8(x, q->second.first, y, q->second.second, rows, d.first, d.second);
    else
        gemmNt(x, slotF(s, p + ".weight"), y, rows, d.first, d.second, 1, 0, 0, 0);
    if (bias && s.f.count(p + ".bias")) biasAdd(y, slotF(s, p + ".bias"), rows, d.first);
    return y;
}

// ---------------------------------------------------------------- device / device state

bool gArenasReady = false;

bool ensureGpu(std::string& err) {
    if (G.eng.alive()) return true;
    std::vector<std::string> dirs;
    if (const char* e = std::getenv("INFERVK_SPV")) dirs.push_back(e);
    dirs.push_back("shaders");
    dirs.push_back("build/shaders");
    for (const auto& d : dirs) {
        if (ofc::sdxl::ensureDevice(d, err)) {
            // A 4 GiB+ resident weight block has to be reserved before the smaller pools: once the
            // step/scratch/staging buffers are placed the driver has no contiguous span left.
            if (const char* e = std::getenv("INFERVK_SPDIT_WRES_MB")) {
                const uint64_t want = std::strtoull(e, nullptr, 10) << 20;
                if (want) G.eng.weightArena(want);
            }
            uint64_t stepMB = 1024, scratchMB = 4096;
            if (const char* e = std::getenv("INFERVK_SPDIT_STEP_MB")) stepMB = std::strtoull(e, nullptr, 10);
            if (const char* e = std::getenv("INFERVK_SPDIT_SCRATCH_MB")) scratchMB = std::strtoull(e, nullptr, 10);
            G.eng.initArenas(stepMB << 20, scratchMB << 20);
            gArenasReady = true;
            return true;
        }
    }
    return false;
}

std::vector<float> timestepEmbed(float t, uint32_t dim) {
    uint32_t half = dim / 2;
    std::vector<float> out(dim);
    double logMax = std::log(10000.0);
    for (uint32_t i = 0; i < half; i++) {
        double e = std::exp(-logMax * (double)i / (double)half);
        double a = (double)t * e;
        out[i] = (float)std::sin(a);
        out[half + i] = (float)std::cos(a);
    }
    if (dim % 2) out[dim - 1] = 0.0f;
    return out;
}

// ---------------------------------------------------------------- sparse self-attention

void sparseSelfAttn(const BufRef& out, const BufRef& q, const BufRef& k, const BufRef& v, const BufRef& fwd,
                    const std::vector<uint32_t>& seqLens, uint32_t tokens, uint32_t heads, uint32_t headDim,
                    uint32_t headStart) {
    uint64_t tmpMark = used();
    const uint32_t stride3 = 3 * heads * headDim;
    BufRef qkv = allocF((uint64_t)tokens * stride3);
    for (uint32_t part = 0; part < 3; part++) {
        const BufRef& src = part == 0 ? q : (part == 1 ? k : v);
        copyNd(viewBytes(qkv, (uint64_t)part * heads * headDim * 4), src, headDim, heads, tokens, 1, 1, headDim,
               stride3, 0, 1, headDim, heads * headDim, 0);
    }
    BufRef gathered = allocF((uint64_t)tokens * stride3);
    struct {
        uint32_t n, d;
    } gp{tokens, stride3};
    disp("gather_rows", {qkv, fwd, gathered}, &gp, ceilDiv((uint64_t)tokens * stride3, 256));
    if (gDbgSpdit) {
        capture("qkv", qkv, (size_t)tokens * stride3);
    }

    uint32_t half = heads / 2;
    uint32_t start = 0;
    for (uint32_t len : seqLens) {
        if (!len) continue;
        uint64_t mark = used();
        BufRef qh = allocF((uint64_t)len * half * headDim);
        BufRef kh = allocF((uint64_t)len * half * headDim);
        BufRef vh = allocF((uint64_t)len * half * headDim);
        for (uint32_t part = 0; part < 3; part++) {
            // This pass owns heads [headStart, headStart + half): the copy has to start at that
            // head, not at head 0, or the shifted pass silently recomputes the first half and
            // scatters it into the second.
            uint64_t srcOff = ((uint64_t)start * 3 + part) * heads * headDim + (uint64_t)headStart * headDim;
            BufRef dst = part == 0 ? qh : (part == 1 ? kh : vh);
            copyNd(dst, viewBytes(gathered, srcOff * 4), headDim, half, len, 1, 1, headDim,
                   (uint64_t)half * headDim, 0, 1, headDim, (uint64_t)3 * heads * headDim, 0);
        }
        if (gDbgSpdit && headStart == 0 && start == 0) {
            capture("qh", qh, (size_t)len * half * headDim);
            capture("kh", kh, (size_t)len * half * headDim);
            capture("vh", vh, (size_t)len * half * headDim);
        }
        BufRef att = attention(qh, kh, vh, 1, len, len, half * headDim, half);
        if (gDbgSpdit && headStart == 0 && start == 0) capture("attw", att, (size_t)len * half * headDim);
        struct {
            uint32_t n, hcHD, headsHD, h0, pad;
        } sp{len, half * headDim, heads * headDim, headStart * headDim, 0};
        disp("spdit_scatter_heads", {att, out, viewBytes(fwd, (uint64_t)start * 4)}, &sp,
             ceilDiv((uint64_t)len * half * headDim, 256));
        start += len;
        rewind(mark);
    }
    rewind(tmpMark);
}

std::vector<std::string> blockNames(int i, bool skip, bool decoder) {
    std::string p = decoder ? "decoder.res_blocks." + std::to_string(i) + "."
                            : "blocks." + std::to_string(i) + ".";
    std::vector<std::string> n;
    auto add = [&](const char* s) { n.push_back(p + s); };
    add("norm1.weight");
    add("norm1.bias");
    add("attn1.to_q.weight");
    add("attn1.to_q.bias");
    add("attn1.to_k.weight");
    add("attn1.to_k.bias");
    add("attn1.to_v.weight");
    add("attn1.to_v.bias");
    add("attn1.q_norm.weight");
    add("attn1.k_norm.weight");
    add("attn1.out_proj.weight");
    add("attn1.out_proj.bias");
    if (!decoder) {
        add("norm2.weight");
        add("norm2.bias");
        add("attn2.to_q.weight");
        add("attn2.to_q.bias");
        add("attn2.to_k.weight");
        add("attn2.to_k.bias");
        add("attn2.to_v.weight");
        add("attn2.to_v.bias");
        add("attn2.q_norm.weight");
        add("attn2.k_norm.weight");
        add("attn2.out_proj.weight");
        add("attn2.out_proj.bias");
        add("norm3.weight");
        add("norm3.bias");
    } else {
        add("norm2.weight");
        add("norm2.bias");
        add("compact_proj.weight");
        add("compact_proj.bias");
        add("compact_unproj.weight");
        add("compact_unproj.bias");
    }
    add("mlp.fc1.weight");
    add("mlp.fc1.bias");
    add("mlp.fc2.weight");
    add("mlp.fc2.bias");
    add("adaLN_modulation.1.weight");
    add("adaLN_modulation.1.bias");
    if (skip) {
        add("skip_norm.weight");
        add("skip_norm.bias");
        add("skip_linear.weight");
        add("skip_linear.bias");
    }
    return n;
}

std::vector<std::string> globalNames() {
    return {"x_embedder.weight",
            "x_embedder.bias",
            "t_embedder.mlp.0.weight",
            "t_embedder.mlp.0.bias",
            "t_embedder.mlp.2.weight",
            "t_embedder.mlp.2.bias",
            "decoder.input_proj.weight",
            "decoder.input_proj.bias",
            "decoder.final_layer.linear.weight",
            "decoder.final_layer.linear.bias"};
}

}  // namespace

bool loadConfig(const std::string& configPath, Config& out, std::string& err) {
    std::ifstream f(configPath, std::ios::binary);
    if (!f) {
        err = "cannot open " + configPath;
        return false;
    }
    std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    out = Config();
    out.resolution = (int)numberAfterKey(text, "resolution");
    out.mcThreshold = floatAfterKey(text, "mc_threshold");
    out.imageSize = (int)numberAfterKey(text, "image_size");
    out.inChannels = (int)numberAfterKey(text, "in_channels");
    out.hidden = (int)numberAfterKey(text, "hidden_size");
    out.contextDim = (int)numberAfterKey(text, "context_dim");
    out.depth = (int)numberAfterKey(text, "depth");
    out.heads = (int)numberAfterKey(text, "num_heads");
    out.patch = (int)numberAfterKey(text, "patch_size");
    out.decoderChannels = (int)numberAfterKey(text, "decoder_hidden_size");
    out.decoderBlocks = (int)numberAfterKey(text, "num_decoder_blocks");
    out.windowSize = (int)numberAfterKey(text, "window_size");
    out.shiftWindow = (int)numberAfterKey(text, "shift_window");
    out.timeFactor = floatAfterKey(text, "time_factor");
    std::string qk = lower(text);
    out.qkNorm = qk.find("\"qk_norm\": true") != std::string::npos ||
                 qk.find("qk_norm: true") != std::string::npos;
    if (out.hidden <= 0 || out.depth <= 0 || out.heads <= 0 || out.patch <= 0) {
        err = "incomplete denoiser config: " + configPath;
        return false;
    }
    if (out.contextDim <= 0) out.contextDim = 5120;
    if (out.windowSize <= 0) out.windowSize = 32;
    if (out.timeFactor <= 0) out.timeFactor = 1000.0f;
    if (out.mcThreshold <= 0) out.mcThreshold = 0.1f;
    if (out.imageSize <= 0) out.imageSize = 512;
    return true;
}

void calcWindowPartition(const std::vector<Coord>& coords, int windowSize, int shift, WindowCache& out,
                         int voxelScale) {
    out = WindowCache();
    const size_t L = coords.size();
    if (!L) return;
    // window_size / shift_window in config.json are voxel units, while coords are patch indices,
    // so a token sits at coord * patch inside the grid. Partitioning on the raw patch index put
    // 32 patches (= 256 voxels) in one window: two windows per axis for a 512 grid, which is not
    // the attention pattern the checkpoint was trained with.
    if (voxelScale < 1) voxelScale = 1;
    int32_t mx = 0, my = 0, mz = 0;
    for (const auto& c : coords) {
        mx = std::max<int32_t>(mx, c.x * voxelScale + shift);
        my = std::max<int32_t>(my, c.y * voxelScale + shift);
        mz = std::max<int32_t>(mz, c.z * voxelScale + shift);
    }
    int nx = (mx + 1 + windowSize - 1) / windowSize;
    int ny = (my + 1 + windowSize - 1) / windowSize;
    int nz = (mz + 1 + windowSize - 1) / windowSize;
    if (nx < 1) nx = 1;
    if (ny < 1) ny = 1;
    if (nz < 1) nz = 1;
    const int64_t off[4] = {(int64_t)nx * ny * nz, (int64_t)ny * nz, (int64_t)nz, 1};
    std::vector<int64_t> key(L);
    for (size_t i = 0; i < L; i++) {
        int32_t cx = (coords[i].x * voxelScale + shift) / windowSize;
        int32_t cy = (coords[i].y * voxelScale + shift) / windowSize;
        int32_t cz = (coords[i].z * voxelScale + shift) / windowSize;
        key[i] = off[0] * coords[i].batch + off[1] * cx + off[2] * cy + off[3] * cz;
    }
    out.fwd.resize(L);
    std::iota(out.fwd.begin(), out.fwd.end(), 0u);
    std::stable_sort(out.fwd.begin(), out.fwd.end(), [&](uint32_t a, uint32_t b) { return key[a] < key[b]; });
    out.bwd.resize(L);
    for (uint32_t pos = 0; pos < L; pos++) out.bwd[out.fwd[pos]] = pos;
    for (uint32_t pos = 0; pos < L;) {
        uint32_t end = pos + 1;
        while (end < L && key[out.fwd[end]] == key[out.fwd[pos]]) end++;
        out.seqLens.push_back(end - pos);
        pos = end;
    }
}

ForwardResult forward(const Config& cfg, const std::string& weightsPath, const std::vector<float>& latents,
                      const std::vector<Coord>& coords, float t, const std::vector<float>& cond,
                      std::vector<float>& sdfOut) {
    ForwardResult r;
    try {
        gDumps.clear();
        gUIntDumps.clear();
        gFullDumps.clear();
        if (const char* dd = std::getenv("INFERVK_SPDIT_DUMP_DIR")) gDumpDir = dd;
        std::string err;
        if (!ensureGpu(err)) {
            r.error = err;
            return r;
        }
        const uint32_t tokens = (uint32_t)coords.size();
        const uint32_t patches = (uint32_t)cfg.patch * cfg.patch * cfg.patch;
        const uint32_t inCh = (uint32_t)cfg.inChannels;
        const uint32_t hidden = (uint32_t)cfg.hidden;
        const uint32_t heads = (uint32_t)cfg.heads;
        const uint32_t headDim = hidden / heads;
        const uint32_t cTokens = (uint32_t)(cond.size() / (size_t)cfg.contextDim);
        if (!tokens || !heads || headDim == 0 || hidden % heads) fail("invalid SparseDiT config");
        if (latents.size() != (size_t)tokens * patches * inCh) fail("latents shape mismatch");
        if (cond.size() != (size_t)cTokens * cfg.contextDim) fail("condition shape mismatch");
        if (!cTokens) fail("empty DINOv3 condition");

        gPhase = "open weights";
        Source src;
        if (!openSource(src, weightsPath, err)) {
            r.error = err;
            return r;
        }

        gPhase = "preload weights";
        const bool legacyUpload = std::getenv("INFERVK_SPDIT_LEGACY_UPLOAD") != nullptr;
        if (!legacyUpload) ensureWeights(src, cfg, weightsPath);
        Slot& glob = gCache.glob;
        gPhase = "weights resident";

        G.eng.beginStep();
        if (legacyUpload) ensureWeights(src, cfg, weightsPath);  // A/B: upload inside the step
        BufRef x = uploadF(latents);
        BufRef condBuf = uploadF(cond);
        std::vector<int32_t> ci;
        ci.reserve((size_t)tokens * 4);
        for (const auto& c : coords) {
            ci.push_back(c.batch);
            ci.push_back(c.x);
            ci.push_back(c.y);
            ci.push_back(c.z);
        }
        std::vector<uint32_t> cu(ci.size());
        for (size_t i = 0; i < ci.size(); i++) cu[i] = (uint32_t)ci[i];
        BufRef coordBuf = uploadU32(cu);
        // The checkpoint was trained with RoPE angles built from patch-grid coordinates
        // (0..grid-1). Voxelising a patch centre or multiplying by the patch side changes the
        // angular frequency and the model can no longer distinguish neighbouring patches.
        BufRef ropeCoordBuf = coordBuf;
        if (gDbgSpdit) {
            std::printf("cpu coords");
            for (uint32_t v : cu) std::printf(" %u", v);
            std::printf("\n");
            BufRef c = allocS(cu.size() * 4);
            G.eng.copyBuf(c, coordBuf);
            gUIntDumps.push_back({"coords", c, cu.size()});
        }

        // Window partitioning operates in patch-grid coordinates: the reference
        // `calc_window_partition` uses the raw coordinate values, not voxel positions.
        WindowCache wc0, wc1;
        calcWindowPartition(coords, cfg.windowSize, 0, wc0, 1);
        calcWindowPartition(coords, cfg.windowSize, cfg.shiftWindow, wc1, 1);
        BufRef fwd0 = uploadU32(wc0.fwd);
        BufRef fwd1 = uploadU32(wc1.fwd);

        std::vector<float> ones(8192, 1.0f), zeros(8192, 0.0f);
        BufRef oneBuf = uploadF(ones), zeroBuf = uploadF(zeros);

        std::vector<float> tv = timestepEmbed(t * cfg.timeFactor, hidden);
        BufRef c = uploadF(tv);
        c = linearSlot(glob, c, "t_embedder.mlp.0", 1);
        c = geluExact(c, 6144);
        c = linearSlot(glob, c, "t_embedder.mlp.2", 1);
        capture("t_embed", c, hidden);

        BufRef s = linearSlot(glob, x, "x_embedder", tokens);
        capture("x_embed", s, (size_t)tokens * hidden);

        // Every block rewinds its temporaries at the end, so the block output and the skip stack have
        // to live in buffers allocated before the loop. Holding them inside the loop let the next
        // block reuse the freed span and overwrite the previous result.
        BufRef sPool[2] = {allocF((uint64_t)tokens * hidden), allocF((uint64_t)tokens * hidden)};
        G.eng.copyBuf(sPool[0], s);
        s = sPool[0];
        uint32_t sIdx = 0;
        const uint32_t skipCount = (uint32_t)cfg.depth / 2;
        std::vector<BufRef> skipStore;
        skipStore.reserve(skipCount);
        for (uint32_t i = 0; i < skipCount; i++) skipStore.push_back(allocF((uint64_t)tokens * hidden));
        uint32_t skipTop = 0;

        for (uint32_t layer = 0; layer < (uint32_t)cfg.depth; layer++) {
            uint64_t mark = used();
            std::string p = "blocks." + std::to_string(layer) + ".";
            bool skip = layer > (uint32_t)cfg.depth / 2;
            gPhase = "block " + std::to_string(layer);
            Slot& block = gCache.blocks[(size_t)layer];

            BufRef cur = s;
            if (skip) {
                BufRef cat = allocF((uint64_t)tokens * hidden * 2);
                // cat is [tokens][2*hidden]; the per-token destination stride is 2*hidden.
                copyNd(viewBytes(cat, 0), skipStore[--skipTop], hidden, 1, tokens, 1, 1, hidden, 2 * hidden, 0, 1,
                       hidden, hidden, 0);
                copyNd(viewBytes(cat, (uint64_t)hidden * 4), cur, hidden, 1, tokens, 1, 1, hidden, 2 * hidden, 0, 1,
                       hidden, hidden, 0);
                cur = linearSlot(block, cat, p + "skip_linear", tokens);
                cur = layerNormAffine(cur, slotF(block, p + "skip_norm.weight"),
                                      slotF(block, p + "skip_norm.bias"), tokens, hidden);
                if (gDbgSpdit && layer == 9) {
                    captureFull("skipcat_b9", cat, (size_t)tokens * hidden * 2);
                    captureFull("skipout_b9", cur, (size_t)tokens * hidden);
                }
            }

            BufRef cAct = silu(c, hidden);
            BufRef mod = linearSlot(block, cAct, p + "adaLN_modulation.1", 1);
            capture("adaln", mod, 6 * (size_t)hidden);
            BufRef mShiftA = viewBytes(mod, 0);
            BufRef mScaleA = viewBytes(mod, (uint64_t)hidden * 4);
            BufRef mGateA = viewBytes(mod, (uint64_t)hidden * 8);
            BufRef mShiftM = viewBytes(mod, (uint64_t)hidden * 12);
            BufRef mScaleM = viewBytes(mod, (uint64_t)hidden * 16);
            BufRef mGateM = viewBytes(mod, (uint64_t)hidden * 20);

            BufRef xn = layerNormAffine(cur, slotF(block, p + "norm1.weight"), slotF(block, p + "norm1.bias"),
                                        tokens, hidden);
            xn = modulate(xn, mScaleA, mShiftA, tokens, hidden, 0);
            capture("attn_in", xn, (size_t)tokens * hidden);

            BufRef q = linearSlot(block, xn, p + "attn1.to_q", tokens);
            BufRef k = linearSlot(block, xn, p + "attn1.to_k", tokens);
            BufRef v = linearSlot(block, xn, p + "attn1.to_v", tokens);
            capture("q_raw", q, (size_t)tokens * hidden);
            applyRope(q, k, ropeCoordBuf, tokens, heads, headDim);
            capture("q_rope", q, (size_t)tokens * hidden);
            q = rmsNorm(q, slotF(block, p + "attn1.q_norm.weight"), tokens * heads, headDim);
            k = rmsNorm(k, slotF(block, p + "attn1.k_norm.weight"), tokens * heads, headDim);
            capture("q", q, (size_t)tokens * hidden);
            capture("k", k, (size_t)tokens * hidden);
            BufRef att = allocF((uint64_t)tokens * hidden);
            sparseSelfAttn(att, q, k, v, fwd0, wc0.seqLens, tokens, heads, headDim, 0);
            sparseSelfAttn(att, q, k, v, fwd1, wc1.seqLens, tokens, heads, headDim, heads / 2);
            capture("att_raw", att, (size_t)tokens * hidden);
            att = linearSlot(block, att, p + "attn1.out_proj", tokens);
            capture("att", att, (size_t)tokens * hidden);
            uint64_t aMark = used();
            att = modulate(att, mGateA, mGateA, tokens, hidden, 1);
            capture("selfatt_gate", att, (size_t)tokens * hidden);
            add2Into(cur, att, (uint64_t)tokens * hidden);
            rewind(aMark);

            xn = layerNormAffine(cur, slotF(block, p + "norm2.weight"), slotF(block, p + "norm2.bias"), tokens,
                                 hidden);
            BufRef cq = linearSlot(block, xn, p + "attn2.to_q", tokens);
            BufRef ck = linearSlot(block, condBuf, p + "attn2.to_k", cTokens);
            BufRef cv = linearSlot(block, condBuf, p + "attn2.to_v", cTokens);
            if (gDbgSpdit) {
                capture("cq", cq, (size_t)tokens * hidden);
                capture("ck", ck, (size_t)cTokens * hidden);
                capture("cv", cv, (size_t)cTokens * hidden);
                if (layer == 0) {
                    captureFull("cq_b0", cq, (size_t)tokens * hidden);
                    captureFull("ck_b0", ck, (size_t)cTokens * hidden);
                    captureFull("cv_b0", cv, (size_t)cTokens * hidden);
                }
            }
            cq = rmsNorm(cq, slotF(block, p + "attn2.q_norm.weight"), tokens * heads, headDim);
            ck = rmsNorm(ck, slotF(block, p + "attn2.k_norm.weight"), cTokens * heads, headDim);
            if (gDbgSpdit) {
                capture("cqn", cq, (size_t)tokens * hidden);
                capture("ckn", ck, (size_t)cTokens * hidden);
                if (layer == 0) {
                    captureFull("cqn_b0", cq, (size_t)tokens * hidden);
                    captureFull("ckn_b0", ck, (size_t)cTokens * hidden);
                }
            }
            BufRef cross = attention(cq, ck, cv, 1, tokens, cTokens, hidden, heads);
            if (gDbgSpdit && layer == 0) captureFull("cctx_b0", cross, (size_t)tokens * hidden);
            cross = linearSlot(block, cross, p + "attn2.out_proj", tokens);
            capture("cross", cross, (size_t)tokens * hidden);
            if (gDbgSpdit && layer == 0) captureFull("cross_b0", cross, (size_t)tokens * hidden);
            add2Into(cur, cross, (uint64_t)tokens * hidden);

            xn = layerNormAffine(cur, slotF(block, p + "norm3.weight"), slotF(block, p + "norm3.bias"), tokens,
                                 hidden);
            capture("ln3", xn, (size_t)tokens * hidden);
            xn = modulate(xn, mScaleM, mShiftM, tokens, hidden, 0);
            capture("mlp_in", xn, (size_t)tokens * hidden);
            BufRef f1 = linearSlot(block, xn, p + "mlp.fc1", tokens);
            f1 = geluExact(f1, (uint64_t)tokens * slotDims(block, p + "mlp.fc1.weight").first);
            BufRef f2 = linearSlot(block, f1, p + "mlp.fc2", tokens);
            capture("ff", f2, (size_t)tokens * hidden);
            f2 = modulate(f2, mGateM, mGateM, tokens, hidden, 1);
            add2Into(cur, f2, (uint64_t)tokens * hidden);

            if (layer < (uint32_t)cfg.depth / 2) G.eng.copyBuf(skipStore[skipTop++], cur);
            const uint32_t nxt = 1u - sIdx;
            G.eng.copyBuf(sPool[nxt], cur);
            s = sPool[nxt];
            sIdx = nxt;
            capture("block_end", s, (size_t)tokens * hidden);
            if (gDbgSpdit) captureFull(("block_end_b" + std::to_string(layer)).c_str(), s, (size_t)tokens * hidden);
            rewind(mark);
        }

        gPhase = "decoder";
        BufRef xd = linearSlot(glob, x, "decoder.input_proj", (uint64_t)tokens * patches * inCh);
        const uint32_t channels = (uint32_t)cfg.decoderChannels;
        for (uint32_t layer = 0; layer < (uint32_t)cfg.decoderBlocks; layer++) {
            uint64_t mark = used();
            std::string p = "decoder.res_blocks." + std::to_string(layer) + ".";
            Slot& dec = gCache.decoders[(size_t)layer];

            BufRef sAct = silu(s, (uint64_t)tokens * hidden);
            BufRef mod = linearSlot(dec, sAct, p + "adaLN_modulation.1", tokens);
            BufRef xn = layerNormAffine(xd, slotF(dec, p + "norm1.weight"), slotF(dec, p + "norm1.bias"),
                                        (uint64_t)tokens * patches, channels);
            BufRef xm = pixelModulate(xn, mod, tokens, patches, channels, 0);
            BufRef compact = linearSlot(dec, xm, p + "compact_proj", tokens);
            if (gDbgSpdit) {
                capture("dec_xd0", xd, (size_t)tokens * patches * channels);
                capture("dec_mod", mod, 32);
                capture("dec_xn", xn, (size_t)tokens * patches * channels);
                capture("dec_xm", xm, (size_t)tokens * patches * channels);
                capture("dec_compact", compact, (size_t)tokens * hidden);
            }

            BufRef q = linearSlot(dec, compact, p + "attn1.to_q", tokens);
            BufRef k = linearSlot(dec, compact, p + "attn1.to_k", tokens);
            BufRef v = linearSlot(dec, compact, p + "attn1.to_v", tokens);
            applyRope(q, k, ropeCoordBuf, tokens, heads, headDim);
            q = rmsNorm(q, slotF(dec, p + "attn1.q_norm.weight"), tokens * heads, headDim);
            k = rmsNorm(k, slotF(dec, p + "attn1.k_norm.weight"), tokens * heads, headDim);
            BufRef att = allocF((uint64_t)tokens * hidden);
            sparseSelfAttn(att, q, k, v, fwd0, wc0.seqLens, tokens, heads, headDim, 0);
            sparseSelfAttn(att, q, k, v, fwd1, wc1.seqLens, tokens, heads, headDim, heads / 2);
            uint64_t am = used();
            att = linearSlot(dec, att, p + "attn1.out_proj", tokens);
            BufRef up = linearSlot(dec, att, p + "compact_unproj", tokens);
            BufRef gated = pixelModulate(up, mod, tokens, patches, channels, 1);
            if (gDbgSpdit) {
                capture("dec_att", att, (size_t)tokens * hidden);
                capture("dec_up", up, (size_t)tokens * patches * channels);
                capture("dec_gated", gated, (size_t)tokens * patches * channels);
            }
            add2Into(xd, gated, (uint64_t)tokens * patches * channels);
            rewind(am);

            xn = layerNormAffine(xd, slotF(dec, p + "norm2.weight"), slotF(dec, p + "norm2.bias"),
                                 (uint64_t)tokens * patches, channels);
            xm = pixelModulate(xn, mod, tokens, patches, channels, 2);
            BufRef m1 = linearSlot(dec, xm, p + "mlp.fc1", (uint64_t)tokens * patches);
            m1 = geluExact(m1, (uint64_t)tokens * patches * channels * 4);
            BufRef m2 = linearSlot(dec, m1, p + "mlp.fc2", (uint64_t)tokens * patches);
            BufRef gatedMlp = pixelModulate(m2, mod, tokens, patches, channels, 3);
            add2Into(xd, gatedMlp, (uint64_t)tokens * patches * channels);
            rewind(mark);
        }

        if (gDbgSpdit) {
            capture("dec_xd", xd, (size_t)tokens * patches * channels);
        }
        gPhase = "decoder output";
        BufRef xf = layerNormNoAffine(xd, oneBuf, zeroBuf, (uint64_t)tokens * patches, channels);
        BufRef outBuf = linearSlot(glob, xf, "decoder.final_layer.linear", (uint64_t)tokens * patches);
        gPhase = "readback";
        sdfOut.assign((size_t)tokens * patches, 0.0f);
        G.eng.endStep();
        G.eng.waitStep();
        G.eng.downloadNow(outBuf, sdfOut.data(), sdfOut.size() * 4);
        if (gDbgSpdit) {
            for (const auto& d : gDumps) {
                std::vector<float> v(d.n);
                G.eng.downloadNow(d.buf, v.data(), d.n * 4);
                std::printf("%-16s", d.name.c_str());
                for (float f : v) std::printf(" %+.5f", f);
                std::printf("\n");
            }
            for (const auto& d : gUIntDumps) {
                std::vector<uint32_t> v(d.n);
                G.eng.downloadNow(d.buf, v.data(), d.n * 4);
                std::printf("%-16s", d.name.c_str());
                for (uint32_t u : v) std::printf(" %u", u);
                std::printf("\n");
            }
            for (const auto& d : gFullDumps) {
                std::vector<float> v(d.n);
                G.eng.downloadNow(d.buf, v.data(), d.n * 4);
                std::string path = gDumpDir + "/" + d.name + ".bin";
                if (FILE* f = std::fopen(path.c_str(), "wb")) {
                    std::fwrite(v.data(), 4, v.size(), f);
                    std::fclose(f);
                    std::printf("wrote %s (%zu floats)\n", path.c_str(), v.size());
                } else {
                    std::printf("FAILED to write %s\n", path.c_str());
                }
            }
        }
        for (float& f : sdfOut) f = std::max(-1.0f, std::min(1.0f, f));
        r.ok = true;
    } catch (const std::exception& e) {
        r.error = std::string(e.what()) + " [at " + gPhase + "]";
    }
    return r;
}

Inspect inspect(const Config& cfg, const std::string& weightsPath) {
    Inspect r;
    std::string err;
    Source src;
    if (!openSource(src, weightsPath, err)) { r.error = err; return r; }
    std::vector<std::string> names = globalNames();
    for (int i = 0; i < cfg.depth; i++) {
        auto v = blockNames(i, i > cfg.depth / 2, false);
        names.insert(names.end(), v.begin(), v.end());
    }
    for (int i = 0; i < cfg.decoderBlocks; i++) {
        auto v = blockNames(i, false, true);
        names.insert(names.end(), v.begin(), v.end());
    }
    std::vector<float> v;
    uint32_t rows = 0, cols = 0;
    for (const auto& n : names) {
        const bool direct = src.find(n) != nullptr;
        const bool quantised = !direct && src.find(n + ".q8") && src.find(n + ".s");
        if (!direct && !quantised) {
            const bool optionalBias = n.size() > 5 && n.compare(n.size() - 5, 5, ".bias") == 0;
            if (optionalBias) r.optionalAbsent++;
            else r.missing.push_back(n);
            continue;
        }
        r.resolved++;
        if (quantised) r.quantised++;
        // measure one fc1: a single wide projection is enough to catch a swapped or transposed
        // scale layout
        if (quantised && r.sample.empty() && n.find("mlp.fc1.weight") != std::string::npos) {
            if (!loadWeight(src, n, v, rows, cols, err)) { r.error = err; return r; }
            double sum = 0;
            for (float x : v) {
                const float a = std::fabs(x);
                r.sampleMaxAbs = std::max(r.sampleMaxAbs, a);
                sum += a;
            }
            r.sample = n;
            r.sampleRows = rows;
            r.sampleCols = cols;
            r.sampleMeanAbs = (float)(sum / (double)v.size());
        }
    }
    if (r.missing.size()) r.error = "missing " + std::to_string(r.missing.size()) + " required tensors";
    return r;
}

std::string gLastSampleError;

void sampleX0(const Config& cfg, const std::string& weightsPath, const std::vector<Coord>& coords,
              const std::vector<float>& cond, int steps, float guidance, float cfgLo, float cfgHi,
              unsigned seed,
              const std::vector<float>& noise, std::vector<float>& out,
              const std::function<void(int, int)>& onStep) {
    gLastSampleError.clear();
    out = noise;
    if (steps <= 0) return;
    const size_t n = noise.size();
    std::vector<float> uncond;
    if (guidance > 1.0f) uncond.assign(cond.size(), 0.0f);
    std::vector<float> xCond, xUncond;

    // Official Direct3D-V3 x0-prediction sampler:
    //   timesteps = linspace(0, 1, steps+1),  t runs 0 -> 1 (pure noise -> clean data)
    //   at each step: x0 = model(x, t, cond);  x_next = x0 * t_next + eps * (1 - t_next)
    // where eps is a fresh standard normal draw each step, seeded deterministically.
    for (int i = 0; i < steps; i++) {
        float t  = (float)i / (float)steps;           // 0 -> 1
        float tn = (float)(i + 1) / (float)steps;
        ForwardResult a = forward(cfg, weightsPath, out, coords, t, cond, xCond);
        if (!a.ok) {
            gLastSampleError = a.error;
            if (onStep) onStep(i + 1, steps);
            return;
        }
        std::vector<float>& x0 = xCond;
        if (guidance > 1.0f) {
            ForwardResult b = forward(cfg, weightsPath, out, coords, t, uncond, xUncond);
            if (!b.ok) {
                gLastSampleError = b.error;
                if (onStep) onStep(i + 1, steps);
                return;
            }
            // cfg_interval: guidance active when t > lo (or lo==0) AND t < hi, matching the
            // official mask: (t < high) & ((low == 0) | (t > low))
            const bool inInterval = (t < cfgHi) && ((cfgLo == 0.0f) || (t > cfgLo));
            const float g = inInterval ? guidance : 1.0f;
            for (size_t k = 0; k < n; k++) x0[k] = xUncond[k] + g * (xCond[k] - xUncond[k]);
        }
        for (float& f : x0) f = std::max(-1.0f, std::min(1.0f, f));
        // Fresh noise draw for this step; seed + step index keeps it reproducible.
        std::mt19937 rng(seed + (unsigned)i);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> eps(n);
        for (size_t k = 0; k < n; k++) eps[k] = nd(rng);
        // Official update: x_next = x0 * t_next + eps * (1 - t_next)
        for (size_t k = 0; k < n; k++) out[k] = x0[k] * tn + eps[k] * (1.0f - tn);
        if (onStep) onStep(i + 1, steps);
    }
}

}  // namespace spdit
}  // namespace ofc
