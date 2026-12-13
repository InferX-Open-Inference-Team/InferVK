// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 InferX Open Inference Team
// InferVK - see LICENSE at the repository root. No warranty.
//
// Joint-attention diffusion transformer executor (Flux.1, SD3/3.5).
//
// Why this is a separate module: the SDXL path is a UNet with a fixed block layout, cross-attention
// against a 2048-wide CLIP context and a 4-channel VAE. A modern DiT shares almost nothing with it
// except the GEMM kernels -- the conditioning is a token sequence (T5 + CLIP) concatenated with the
// image tokens, attention is joint, the sampler is rectified flow and the VAE is 16-channel. Rather
// than grow `infervk.cpp` by another two thousand lines, the DiT gets its own executor that reads
// the shape of the model from the checkpoint (probe()) and streams one block of weights at a time.
//
// Memory model: an 11.9 GB fp8 Flux dev does not fit an 8 GB card, so weights are not resident.
// Each block is read from disk into one device slot, used, then overwritten by the next block.
// Activations live in the persistent scratch arena; per-block temporaries use the step arena.
//
#include "Mmdit.hpp"

#include "Modules/Audio/SaTokenizer.hpp"
#include "Modules/Diffusion/ClipTokenizer.hpp"
#include "Modules/Diffusion/Safetensors.hpp"
#include "Modules/GPU/fused_attn.hpp"
#include "Modules/GPU/gpu_ops.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace ofc;
using namespace ofc::gpu;
using ofc::sdxl::GenParams;
using ofc::sdxl::Progress;
using ofc::sdxl::ProgressFn;
using ofc::sdxl::RunResult;

namespace ofc {
namespace mmdit {
namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

[[noreturn]] void fail(const std::string& m) { throw std::runtime_error(m); }

bool endsWith(const std::string& s, const std::string& suf) {
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}
std::string lower(std::string s) {
    for (auto& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}
uint64_t numelOf(const STTensor& t) {
    uint64_t n = 1;
    for (auto d : t.shape) n *= d;
    return n;
}
uint32_t ceilDiv(uint64_t a, uint32_t b) { return (uint32_t)((a + b - 1) / b); }

// ---------------------------------------------------------------- fp8 / bf16 decoding

float e4m3ToF(uint32_t b) {
    uint32_t s = (b >> 7) & 1u, e = (b >> 3) & 0xFu, m = b & 0x7u;
    float v;
    if (e == 0) v = (float)m * (1.0f / 8.0f) * std::exp2(-6.0f);
    else v = (1.0f + (float)m / 8.0f) * std::exp2((float)e - 7.0f);
    return s ? -v : v;
}
float bf16ToF(uint16_t h) {
    uint32_t bits = (uint32_t)h << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}
// ComfyUI SD3 all-in-one checkpoints store CLIP-L/G as F16. Manual expansion avoids depending on
// FP16 hardware conversion being available on the host.
float f16ToF(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) & 1u, e = (uint32_t)(h >> 10) & 0x1Fu, m = (uint32_t)h & 0x3FFu;
    float v;
    if (e == 0) v = (float)m * std::exp2(-24.0f);
    else if (e == 31) v = m ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
    else v = (1.0f + (float)m / 1024.0f) * std::exp2((float)e - 15.0f);
    return s ? -v : v;
}

// ---------------------------------------------------------------- tensor sources

struct WT {
    int shard = -1;
    const STTensor* t = nullptr;
};

struct Source {
    std::vector<std::unique_ptr<Safetensors>> shards;
    std::map<std::string, WT> map;
    uint64_t bytes = 0;
    std::vector<std::string> paths;

    const WT* find(const std::string& n) const {
        auto it = map.find(n);
        return it == map.end() ? nullptr : &it->second;
    }
    bool has(const std::string& n) const { return map.count(n) != 0; }
};

// ComfyUI all-in-one checkpoints keep every submodel under its own prefix. Register bare aliases
// as well, so the same file can be handed to the DiT/T5/CLIP loaders unchanged. Exact names always
// win; the aliases only add keys, they never rename or duplicate tensor data.
static size_t aliasPrefixLen(const std::string& n) {
    static const char* kPrefixes[] = {"model.diffusion_model.", "text_encoders.t5xxl.transformer.",
                                      "text_encoders.clip_l.transformer.", "text_encoders.clip_g.transformer."};
    for (const char* p : kPrefixes) {
        size_t k = std::strlen(p);
        if (n.compare(0, k, p) == 0) return k;
    }
    return 0;
}

// Bytes the tensor actually occupies in the file. A packed W4 payload declares the logical
// element count (shape [N, K]) while storing half as many bytes, so dtype x numel overstates it
// by 2x and made the probe report 22.9 GB for a 6.3 GB checkpoint.
uint64_t storedBytes(const STTensor& t) {
    if (t.end > t.begin) return t.end - t.begin;
    uint64_t per = t.dtype == "F32" ? 4 : (t.dtype == "F8_E4M3" || t.dtype == "U8" || t.dtype == "I8" ? 1 : 2);
    return numelOf(t) * per;
}

// Bytes one tensor occupies inside a block slot, mirroring slotLoad(): packed W4 payloads and
// their scales keep their stored size, 1-D tensors are widened to fp32, the rest stay as they are.
uint64_t slotBytesFor(const STTensor& t) {
    if (endsWith(t.name, ".q4") || endsWith(t.name, ".s")) return storedBytes(t);
    uint64_t nel = numelOf(t);
    bool f32 = t.dtype != "F8_E4M3" || t.shape.size() <= 1;
    return f32 ? nel * 4 : nel;
}

// Largest single block of weights in a checkpoint, i.e. the slot the streaming path must fit.
// Tensor names group by their first two dotted fields (double_blocks.7.*, encoder.block.11.*).
// The alias prefixes are stripped first — otherwise every "text_encoders.t5xxl.transformer.*"
// tensor collapses into one 4.6 GB group — and each base name is counted once, because the map
// holds both the prefixed and the stripped spelling.
uint64_t biggestBlock(const Source& src) {
    auto isIndex = [](const std::string& f) {
        if (f.empty() || f.size() > 6) return false;
        for (char c : f)
            if (!std::isdigit((unsigned char)c)) return false;
        return true;
    };
    std::unordered_map<std::string, uint64_t> per;
    std::unordered_set<std::string> seen;
    for (auto& kv : src.map) {
        const std::string& n = kv.first;
        size_t off = aliasPrefixLen(n);
        std::string base = off ? n.substr(off) : n;
        if (!seen.insert(base).second) continue;
        // key = everything up to and including the first numeric field: double_blocks.7,
        // encoder.block.11, single_blocks.3
        std::string key;
        size_t pos = 0;
        while (pos < base.size()) {
            size_t dot = base.find('.', pos);
            std::string f = base.substr(pos, dot == std::string::npos ? std::string::npos : dot - pos);
            if (!key.empty()) key += '.';
            key += f;
            if (isIndex(f) || dot == std::string::npos) break;
            pos = dot + 1;
        }
        per[key] += slotBytesFor(*kv.second.t) + 256;  // +256 mirrors slotLoad padding
    }
    uint64_t best = 0;
    for (auto& kv : per) best = std::max(best, kv.second);
    return best + (2ull << 20);  // a couple of MB of slack: the estimate must never be the thing that fails
}

// "dit-fp8-00001-of-00004.safetensors" -> all four paths in order; a single file stays as is.
std::vector<std::string> shardSet(const std::string& path) {
    std::vector<std::string> one{path};
    if (!endsWith(lower(path), ".safetensors")) return one;
    std::string stem = path.substr(0, path.size() - 12);
    size_t of = stem.rfind("-of-");
    if (of == std::string::npos) return one;
    size_t dash = stem.rfind('-', of - 1);
    if (dash == std::string::npos) return one;
    std::string idxStr = stem.substr(dash + 1, of - dash - 1);
    std::string cntStr = stem.substr(of + 4);
    if (idxStr.empty() || cntStr.empty() || idxStr.size() > 6 || cntStr.size() > 6) return one;
    for (char c : idxStr + cntStr)
        if (!std::isdigit((unsigned char)c)) return one;
    int n = std::atoi(cntStr.c_str());
    if (n <= 0 || n > 256) return one;
    std::vector<std::string> out;
    for (int i = 1; i <= n; i++) {
        char buf[32];
        std::snprintf(buf, sizeof buf, "%0*d", (int)idxStr.size(), i);
        std::string p = stem.substr(0, dash + 1) + buf + "-of-" + cntStr + ".safetensors";
        std::error_code ec;
        if (!fs::is_regular_file(p, ec)) return one;
        out.push_back(p);
    }
    return out;
}

bool openSource(Source& s, const std::string& path, std::string& err, const char* what) {
    s = Source();
    s.paths = shardSet(path);
    for (size_t i = 0; i < s.paths.size(); i++) {
        auto st = std::make_unique<Safetensors>();
        if (!st->open(s.paths[i])) {
            err = std::string("cannot open ") + what + " " + s.paths[i] + ": " + st->error();
            return false;
        }
        for (auto& t : st->tensors()) {
            WT w{(int)i, &t};
            s.map[t.name] = w;
            size_t al = aliasPrefixLen(t.name);
            if (al) s.map[t.name.substr(al)] = w;
            s.bytes += storedBytes(t);
        }
        s.shards.push_back(std::move(st));
    }
    if (s.map.empty()) {
        err = std::string(what) + " has no tensors: " + path;
        return false;
    }
    return true;
}

// Whole tensor as fp32 (scales, embeddings, small vectors).
std::vector<float> readF32(const Source& s, const std::string& name) {
    const WT* w = s.find(name);
    if (!w) fail("missing tensor " + name);
    const STTensor& t = *w->t;
    uint64_t n = numelOf(t);
    std::vector<float> out((size_t)n);
    if (t.dtype == "F32") {
        if (!s.shards[w->shard]->read(t, out.data(), n * 4)) fail("short read " + name);
    } else if (t.dtype == "F8_E4M3") {
        std::vector<uint8_t> raw((size_t)n);
        if (!s.shards[w->shard]->read(t, raw.data(), n)) fail("short read " + name);
        for (uint64_t i = 0; i < n; i++) out[(size_t)i] = e4m3ToF(raw[(size_t)i]);
    } else {
        std::vector<uint16_t> raw((size_t)n);
        if (!s.shards[w->shard]->read(t, raw.data(), n * 2)) fail("short read " + name);
        for (uint64_t i = 0; i < n; i++) {
            if (t.dtype == "BF16") out[(size_t)i] = bf16ToF(raw[(size_t)i]);
            else if (t.dtype == "F16") out[(size_t)i] = f16ToF(raw[(size_t)i]);
            else fail("unsupported tensor dtype: " + t.dtype + " (" + name + ")");
        }
    }
    return out;
}

// Rows [row, row+rows) of a 2-D tensor as fp32 -- lets a 500 MB embedding table stay on disk.
std::vector<float> readRows(const Source& s, const std::string& name, uint64_t row, uint64_t rows) {
    const WT* w = s.find(name);
    if (!w) fail("missing tensor " + name);
    const STTensor& t = *w->t;
    if (t.shape.size() != 2) fail(name + " is not 2-D");
    uint64_t cols = t.shape[1];
    uint64_t per = t.dtype == "F32" ? 4 : (t.dtype == "F8_E4M3" ? 1 : 2);
    STTensor sub = t;
    sub.begin = t.begin + row * cols * per;
    sub.end = sub.begin + rows * cols * per;
    std::vector<float> out((size_t)(rows * cols));
    if (t.dtype == "F32") {
        if (!s.shards[w->shard]->read(sub, out.data(), rows * cols * 4)) fail("short read " + name);
    } else if (t.dtype == "F8_E4M3") {
        std::vector<uint8_t> raw((size_t)(rows * cols));
        if (!s.shards[w->shard]->read(sub, raw.data(), raw.size())) fail("short read " + name);
        for (size_t i = 0; i < raw.size(); i++) out[i] = e4m3ToF(raw[i]);
    } else {
        std::vector<uint16_t> raw((size_t)(rows * cols));
        if (!s.shards[w->shard]->read(sub, raw.data(), raw.size() * 2)) fail("short read " + name);
        for (size_t i = 0; i < raw.size(); i++)
            out[i] = t.dtype == "F16" ? f16ToF(raw[i]) : bf16ToF(raw[i]);
    }
    return out;
}

Source gDit, gT5, gClip;

// ---------------------------------------------------------------- resident W4A16 weights
//
// A quantised checkpoint keeps every DiT tensor in a device-local pool for the whole run.
// The slot layer still exposes the same [<name>, BufRef] view, so the block code does not know
// whether a matrix was streamed from disk or is already sitting in VRAM.
//
// The pool is carved into <=3 GB chunks rather than one allocation: this driver refuses a single
// device-local allocation much past 4 GB, and WDDM mirrors every one of them in system RAM, so a
// 6.4 GB request fails outright on a 16 GB machine even though the card reports 7936 MB.

struct ResidentWeights {
    bool active = false;
    uint64_t bytes = 0;
    std::vector<std::unique_ptr<Arena>> pools;
    std::unordered_map<std::string, BufRef> map;
};
ResidentWeights gRes;

bool quantizedDit(const Source& s) {
    return s.has("img_in.weight.q4") || s.has("x_embedder.proj.weight.q4");
}

uint64_t align256(uint64_t n) { return (n + 255) & ~255ull; }

uint64_t residentTensorBytes(const STTensor& t) {
    uint64_t raw = t.end > t.begin ? t.end - t.begin : numelOf(t);
    bool q = endsWith(t.name, ".q4") || endsWith(t.name, ".s");
    bool small = t.shape.size() <= 1 && t.dtype != "F32";
    return align256(q || !small ? raw : numelOf(t) * 4);
}

uint64_t residentWeightBytes(const Source& src) {
    uint64_t total = 0;
    for (const auto& st : src.shards)
        for (const auto& t : st->tensors()) total += residentTensorBytes(t);
    return total;
}

void releaseResident() {
    gRes.pools.clear();
    gRes.map.clear();
    gRes.bytes = 0;
    gRes.active = false;
}

// Chunked allocation in 64 MB pieces. Measured on this RX 580 / 8 GB: a single allocation above
// 4 GiB is refused outright, and the total available device-local budget lands at 6.0-6.2 GB
// regardless of chunk size — so 64 MB pieces simply use up whatever is left instead of guessing.
// Allocation stops at the first failure and keeps what it got: partial residency is the point,
// the remaining tensors keep streaming from disk (see slotLoad).
bool allocResidentPools(uint64_t need, uint64_t cap) {
    need = std::min(need, cap);
    const uint64_t kChunk = 64ull << 20;
    // Hold a slice of the budget back while the pools are sized, then hand it back: the staging
    // rings are host-visible and come out of the same pot, and without this the first download
    // after a full fill dies with OUT_OF_DEVICE_MEMORY.
    const uint64_t kReserve = 768ull << 20;
    std::unique_ptr<Arena> hold;
    try {
        hold = std::make_unique<Arena>();
        hold->init(G.eng.device(), G.eng.physDevice(), kReserve, false, true);
    } catch (const OomError&) {
        hold.reset();
    }
    uint64_t got = 0;
    while (got < need) {
        uint64_t want = std::min(kChunk, need - got);
        auto a = std::make_unique<Arena>();
        try {
            a->init(G.eng.device(), G.eng.physDevice(), want, true, false);
        } catch (const OomError&) {
            break;
        }
        gRes.pools.push_back(std::move(a));
        got += want;
    }
    if (hold) hold->destroy();
    // below ~256 MB the leftover is not worth a second code path; stream everything instead
    if (got < (256ull << 20)) {
        releaseResident();
        return false;
    }
    return true;
}

// Fills the pools in tensor order and reports how much of the checkpoint made it. Tensors that
// do not fit are left out of gRes.map; slotLoad streams exactly those from disk every step.
bool loadResidentWeights(const Source& src, uint64_t cap) {
    uint64_t need = residentWeightBytes(src);
    if (!allocResidentPools(need, cap)) return false;
    uint64_t capTotal = 0;
    for (auto& p : gRes.pools) capTotal += p->cap();
    std::printf("[resident] %.2f GB of W4A16 weights fit in %.2f GB of VRAM (%zu pool(s), %.2f GB streamed)\n",
                std::min(need, capTotal) / 1073741824.0, capTotal / 1073741824.0, gRes.pools.size(),
                need > capTotal ? (need - capTotal) / 1073741824.0 : 0.0);
    uint64_t pending = 0;
    size_t pi = 0;
    for (size_t si = 0; si < src.shards.size(); si++) {
        for (const auto& t : src.shards[si]->tensors()) {
            uint64_t bytes = residentTensorBytes(t);
            while (pi < gRes.pools.size() && gRes.pools[pi]->used() + bytes > gRes.pools[pi]->cap()) pi++;
            if (pi == gRes.pools.size()) continue;  // no room left: this tensor keeps streaming
            BufRef dst = gRes.pools[pi]->alloc(bytes);
            void* p = G.eng.beginUpload(dst, bytes);
            bool small = t.shape.size() <= 1 && t.dtype != "F32";
            if (small && !endsWith(t.name, ".s")) {
                std::vector<float> v = readF32(src, t.name);
                std::memcpy(p, v.data(), v.size() * 4);
            } else if (!src.shards[si]->read(t, p, bytes)) {
                fail("short read " + t.name);
            }
            gRes.map[t.name] = BufRef{dst.buf, dst.offset, bytes};
            pending += bytes;
            if (pending >= (64ull << 20)) {
                G.eng.flushUploads();
                pending = 0;
            }
        }
    }
    G.eng.flushUploads();
    gRes.bytes = need;
    gRes.active = true;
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

// Scratch allocations that live across sampler steps must be reused: the scratch arena is never
// reset between steps, so calling allocS() inside ditForward once per step leaked ~35 MB per step
// at 768px and OOM'd on step 16 of a 28-step run.
static std::map<uint64_t, BufRef> gStepScratch;
BufRef reuseStepScratch(uint64_t bytes) {
    uint64_t key = (bytes + kAlign - 1) / kAlign * kAlign;
    auto it = gStepScratch.find(key);
    if (it != gStepScratch.end()) return it->second;
    BufRef b = G.eng.scratchArena().alloc(key);
    gStepScratch.emplace(key, b);
    return b;
}

void disp(const char* kernel, const std::vector<BufRef>& bufs, const void* push, uint32_t gx, uint32_t gy = 1,
          uint32_t gz = 1) {
    G.eng.dispatch(kernel, bufs, push, gx, gy, gz);
}

BufRef viewBytes(const BufRef& b, uint64_t byteOff) {
    return BufRef{b.buf, b.offset + byteOff, b.size > byteOff ? b.size - byteOff : 0};
}

void copyNd(const BufRef& dst, const BufRef& src, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3, uint32_t os0,
            uint32_t os1, uint32_t os2, uint32_t os3, uint32_t ss0, uint32_t ss1, uint32_t ss2, uint32_t ss3,
            float scale = 1.0f) {
    Pnd pc{d0 * d1 * d2 * d3, d0, d1, d2, d3, os0, os1, os2, os3, ss0, ss1, ss2, ss3, 0, scale};
    disp("copy_nd", {dst, src}, &pc, ceilDiv(pc.n, 256));
}

BufRef add2(const BufRef& a, const BufRef& b, uint64_t n) {
    BufRef c = allocF(n);
    P2 pc{(uint32_t)n, 0};
    disp("add2", {c, a, b}, &pc, ceilDiv(n, 256));
    return c;
}

BufRef gelu(const BufRef& x, uint64_t n) {
    BufRef y = allocF(n);
    P2 pc{(uint32_t)n, 0};  // mode 0 = tanh-approximation GELU, what Flux/SD3/T5 v1.1 use
    disp("unary_fwd", {x, y}, &pc, ceilDiv(n, 256));
    return y;
}

BufRef silu(const BufRef& x, uint64_t n) {
    BufRef y = allocF(n);
    P2 pc{(uint32_t)n, 2};
    disp("unary_fwd", {x, y}, &pc, ceilDiv(n, 256));
    return y;
}

BufRef siluInto(const BufRef& x, uint64_t n, const BufRef& y) {
    P2 pc{(uint32_t)n, 2};
    disp("unary_fwd", {x, y}, &pc, ceilDiv(n, 256));
    return y;
}

BufRef mul2(const BufRef& a, const BufRef& b, uint64_t n) {
    BufRef c = allocF(n);
    struct {
        uint32_t n, d0, d1, d2, d3, as0, as1, as2, as3, bs0, bs1, bs2, bs3, mode;
    } pc;
    std::memset(&pc, 0, sizeof pc);
    pc.n = (uint32_t)n;
    pc.d0 = (uint32_t)n;
    pc.d1 = 1;
    pc.d2 = 1;
    pc.d3 = 1;
    pc.as0 = 1;
    pc.bs0 = 1;
    pc.mode = 1;
    disp("ew2", {c, a, b}, &pc, ceilDiv(n, 256));
    return c;
}

BufRef rmsNorm(const BufRef& x, const BufRef& w, uint32_t rows, uint32_t d, float eps) {
    struct {
        uint32_t rows, d;
        float eps;
    } pc{rows, d, eps};
    BufRef out = allocF((uint64_t)rows * d);
    disp("rmsnorm_fwd", {x, w, out}, &pc, rows);
    return out;
}

BufRef layerNormNoAffine(const BufRef& x, uint32_t rows, uint32_t d, float eps, const BufRef& ones,
                         const BufRef& zeros) {
    BufRef y = allocF((uint64_t)rows * d);
    struct {
        uint32_t rows, d;
        float eps;
        uint32_t affine;
    } pc{rows, d, eps, 1};
    disp("layernorm_fwd", {x, ones, zeros, y}, &pc, rows);
    return y;
}

BufRef layerNormAffine(const BufRef& x, const BufRef& w, const BufRef& b, uint32_t rows, uint32_t d, float eps) {
    BufRef y = allocF((uint64_t)rows * d);
    struct {
        uint32_t rows, d;
        float eps;
        uint32_t affine;
    } pc{rows, d, eps, 1};
    disp("layernorm_fwd", {x, w, b, y}, &pc, rows);
    return y;
}

void biasAdd(const BufRef& y, const BufRef& b, uint32_t rows, uint32_t d) {
    struct {
        uint32_t n, d0, d1, d2, d3, as0, as1, as2, as3, bs0, bs1, bs2, bs3, mode;
    } pc;
    std::memset(&pc, 0, sizeof pc);
    pc.n = rows * d;
    pc.d0 = d;
    pc.d1 = rows;
    pc.d2 = 1;
    pc.d3 = 1;
    pc.as0 = 1;
    pc.as1 = d;
    pc.bs0 = 1;
    pc.mode = 0;
    disp("ew2", {y, y, b}, &pc, ceilDiv((uint64_t)rows * d, 256));
}

// mode 0: y = (1+scale)*x + shift      mode 1: y = scale*x   (gate a residual branch)
BufRef modulate(const BufRef& x, const BufRef& scale, const BufRef& shift, uint32_t rows, uint32_t d,
                uint32_t rowsPerBatch, uint32_t bs, uint32_t mode) {
    struct {
        uint32_t n, d, rowsPerBatch, mode;
        uint32_t offS, bs, offB, pad;
    } pc{rows * d, d, rowsPerBatch, mode, 0u, bs, 0u, 0u};
    BufRef out = allocF((uint64_t)rows * d);
    disp("modulate", {x, scale, shift, out}, &pc, ceilDiv((uint64_t)rows * d, 256));
    return out;
}

void gemmNt(const BufRef& A, const BufRef& B, const BufRef& C, uint32_t M, uint32_t N, uint32_t K, uint32_t batch,
            uint32_t sA, uint32_t sB, uint32_t sC) {
    Pg pc{M, N, K, 0, sA, sB, sC, batch, 0, 0, 0, 0};
    disp("gemm_nt", {A, B, C}, &pc, ceilDiv(N, 64), ceilDiv(M, 64), batch);
}

void gemmNtFp8(const BufRef& A, const BufRef& B, const BufRef& C, uint32_t M, uint32_t N, uint32_t K, uint32_t batch,
               uint32_t sA, uint32_t sB, uint32_t sC, float wScale = 1.0f) {
    Pg pc{M, N, K, 0, sA, sB, sC, batch, 0, 0, 0, 0};
    // `pad` is unused by gemm_nt_fp8; carry the per-tensor fp8 multiplier through it. 0 means "no
    // scale" to the shader, which a real multiplier can never be, so the sentinel is unambiguous.
    if (wScale != 1.0f) {
        uint32_t bits;
        std::memcpy(&bits, &wScale, 4);
        pc.pad = bits;
    }
    disp("gemm_nt_fp8", {A, B, C}, &pc, ceilDiv(N, 64), ceilDiv(M, 64), batch);
}

void gemmNtQ4(const BufRef& A, const BufRef& B, const BufRef& C, const BufRef& S, uint32_t M, uint32_t N, uint32_t K,
              uint32_t batch, uint32_t sA, uint32_t sB, uint32_t sC) {
    Pg pc{M, N, K, 0, sA, sB, sC, batch, 0, 0, 0, 0};
    // The 128x128 schedule dequantises a whole 32-bit word (eight nibbles) with the single F16
    // scale that covers it, so the packed row has to be word aligned: K % 32 == 0 puts every
    // eight-nibble group inside one quantization group. Everything else falls back to the 64x64
    // scalar-dequant kernel, which only needs K to be even. INFERVK_Q4_SCALAR forces the old
    // schedule so the two can be A/B'd on a real run.
    static const bool q4Scalar = std::getenv("INFERVK_Q4_SCALAR") != nullptr;
    if (K % 32u == 0u && !q4Scalar)
        disp("gemm_nt_q4g32_bm128", {A, B, C, S}, &pc, ceilDiv(N, 128), ceilDiv(M, 128), batch);
    else
        disp("gemm_nt_q4g32", {A, B, C, S}, &pc, ceilDiv(N, 64), ceilDiv(M, 64), batch);
}

void gemmNn(const BufRef& A, const BufRef& B, const BufRef& C, uint32_t M, uint32_t N, uint32_t K, uint32_t batch,
            uint32_t sA, uint32_t sB, uint32_t sC) {
    Pg pc{M, N, K, 0, sA, sB, sC, batch, 0, 0, 0, 0};
    disp("gemm_nn", {A, B, C}, &pc, ceilDiv(N, 64), ceilDiv(M, 64), batch);
}

// ---------------------------------------------------------------- weight slot
//
// One device buffer holds every tensor of the block being executed. The host reads them straight
// out of the shard (fp8 stays fp8, one byte per weight) and uploads in a single transfer.

struct Slot {
    BufRef buf;
    uint64_t cap = 0;
    std::unordered_map<std::string, BufRef> w;  // quantized payloads
    std::unordered_map<std::string, BufRef> f;  // fp32 vectors (biases, norm scales)
    // Per-tensor fp8 multiplier from a Comfy-Org "fp8_scaled" export (<name>.scale_weight). Absent
    // for a plain diffusers fp8 export, where the stored bytes already carry the true magnitude.
    std::unordered_map<std::string, float> wscale;
    std::unordered_map<std::string, std::pair<uint32_t, uint32_t>> dims;
};
std::vector<uint8_t> gHost;

// `name` is "<prefix>.weight"; a Comfy-Org fp8_scaled export puts the multiplier next to it as
// "<prefix>.scale_weight" (NOT "<name>.scale_weight"). A plain diffusers fp8 export has no such
// tensor, in which case the stored bytes already carry the true magnitude and 1.0 is correct.
float fp8WeightScale(const Source& src, const std::string& name) {
    static const std::string kDotW = ".weight";
    std::string base = name;
    if (base.size() > kDotW.size() && base.compare(base.size() - kDotW.size(), kDotW.size(), kDotW) == 0)
        base.resize(base.size() - kDotW.size());
    const WT* sw = src.find(base + ".scale_weight");
    if (!sw) return 1.0f;
    std::vector<float> v = readF32(src, base + ".scale_weight");
    return v.empty() ? 1.0f : v[0];
}

void slotInit(Slot& s, uint64_t bytes) {
    s.cap = (bytes + 4095) / 4096 * 4096 + (1ull << 20);
    s.buf = allocS(s.cap);
}

void slotLoad(Slot& s, const Source& src, const std::vector<std::string>& names) {
    s.w.clear();
    s.f.clear();
    s.wscale.clear();
    s.dims.clear();
    // Partially resident checkpoints: bind whatever the weight pools already hold, then let the
    // streaming loop below fetch the tensors that did not fit. Both kinds of BufRef live in the
    // same slot maps, so nothing downstream knows the difference.
    if (gRes.active && &src == &gDit) {
        for (const auto& n : names) {
            const WT* shapeW = src.find(n + ".q4");
            const WT* plain = shapeW ? nullptr : src.find(n);
            if (!shapeW && !plain) fail("missing tensor " + n);
            const STTensor& t = shapeW ? *shapeW->t : *plain->t;
            uint32_t rows = t.shape.size() >= 2 ? (uint32_t)t.shape[0] : (uint32_t)numelOf(t);
            uint32_t cols = t.shape.size() >= 2 ? (uint32_t)t.shape[1] : 1;
            s.dims[n] = {rows, cols};
            auto q4 = gRes.map.find(n + ".q4");
            if (q4 != gRes.map.end()) {
                auto sc = gRes.map.find(n + ".s");
                if (sc == gRes.map.end()) fail("missing scales for " + n);
                s.w[n] = q4->second;
                s.f[n + ".s"] = sc->second;
                continue;
            }
            auto r = gRes.map.find(n);
            if (r == gRes.map.end()) continue;  // did not fit in the pools: streamed below
            if (t.shape.size() >= 2 && t.dtype == "F8_E4M3") {
                s.w[n] = r->second;
                float sc = fp8WeightScale(src, n);
                if (sc != 1.0f) s.wscale[n] = sc;
            } else {
                s.f[n] = r->second;
            }
        }
    }
    gHost.clear();
    gHost.reserve((size_t)s.cap);
    struct Ent {
        std::string name;
        uint64_t off, bytes;
        bool f32;
    };
    std::vector<Ent> ents;
    for (auto& n : names) {
        if (s.w.count(n) || s.f.count(n)) continue;  // already bound from the resident pools
        // A W4A16 checkpoint stores the matrix as <n>.q4 (packed nibbles, half the bytes its
        // declared [N, K] shape implies) plus <n>.s (F16 scales, one per 32 weights). Both go
        // into the same slot; linearSlot() then dispatches gemmNtQ4 on the pair.
        const WT* q4w = src.find(n + ".q4");
        if (q4w) {
            const WT* sw = src.find(n + ".s");
            if (!sw) fail("missing scales for " + n);
            const STTensor& tq = *q4w->t;
            const STTensor& ts = *sw->t;
            uint64_t bq = storedBytes(tq), bs = storedBytes(ts);
            while (gHost.size() % 256) gHost.push_back(0);
            uint64_t offq = gHost.size();
            gHost.resize(offq + bq);
            if (!src.shards[q4w->shard]->read(tq, &gHost[offq], bq)) fail("short read " + n + ".q4");
            while (gHost.size() % 256) gHost.push_back(0);
            uint64_t offs = gHost.size();
            gHost.resize(offs + bs);
            if (!src.shards[sw->shard]->read(ts, &gHost[offs], bs)) fail("short read " + n + ".s");
            // the matrix keeps its plain name in the slot, exactly as the resident path does, so
            // linearSlot() finds <name> (packed) and <name>.s (scales)
            ents.push_back({n, offq, bq, false});
            ents.push_back({n + ".s", offs, bs, true});
            uint32_t rows = tq.shape.size() >= 2 ? (uint32_t)tq.shape[0] : (uint32_t)numelOf(tq);
            uint32_t cols = tq.shape.size() >= 2 ? (uint32_t)tq.shape[1] : 1;
            s.dims[n] = {rows, cols};
            continue;
        }
        const WT* w = src.find(n);
        if (!w) fail("missing tensor " + n);
        const STTensor& t = *w->t;
        uint64_t nel = numelOf(t);
        // 1-D tensors are always widened: they are norm scales / biases, and the shaders want fp32
        bool f32 = t.dtype != "F8_E4M3" || t.shape.size() <= 1;
        uint64_t bytes = f32 ? nel * 4 : nel;
        while (gHost.size() % 256) gHost.push_back(0);
        ents.push_back({n, (uint64_t)gHost.size(), bytes, f32});
        size_t at = gHost.size();
        gHost.resize(at + bytes);
        if (f32) {
            std::vector<float> v = readF32(src, n);
            std::memcpy(&gHost[at], v.data(), v.size() * 4);
        } else if (!src.shards[w->shard]->read(t, &gHost[at], nel)) {
            fail("short read " + n);
        }
        uint32_t rows = t.shape.size() >= 2 ? (uint32_t)t.shape[0] : (uint32_t)nel;
        uint32_t cols = t.shape.size() >= 2 ? (uint32_t)t.shape[1] : 1;
        s.dims[n] = {rows, cols};
        if (!f32) {
            float sc = fp8WeightScale(src, n);
            if (sc != 1.0f) s.wscale[n] = sc;
        }
    }
    if (gHost.size() > s.cap) {
        char m[320];
        std::snprintf(m, sizeof m, "block of weights exceeds its slot (%llu MB > %llu MB, %zu tensors, first %s)",
                      (unsigned long long)(gHost.size() >> 20), (unsigned long long)(s.cap >> 20), names.size(),
                      names.empty() ? "-" : names.front().c_str());
        fail(m);
    }
    if (!gHost.empty()) G.eng.uploadNow(s.buf, gHost.data(), gHost.size());
    for (auto& e : ents) {
        BufRef r{s.buf.buf, s.buf.offset + e.off, e.bytes};
        if (e.f32) s.f[e.name] = r;
        else s.w[e.name] = r;
    }
}

const BufRef& slotW(const Slot& s, const std::string& n) {
    auto it = s.w.find(n);
    if (it == s.w.end()) fail("weight not in slot: " + n);
    return it->second;
}
bool slotHasF(const Slot& s, const std::string& n) { return s.f.count(n) != 0; }
bool slotHasW(const Slot& s, const std::string& n) { return s.w.count(n) != 0; }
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

// y = x * W^T + b using the block-local weight `<prefix>.weight`, optionally skipping the first
// `rowOff` output rows (the single-block qkv/mlp split reads the same matrix twice).
BufRef linearSlot(const Slot& s, const BufRef& x, const std::string& prefix, uint32_t rows, bool bias = true,
                  uint64_t rowOff = 0) {
    auto d = slotDims(s, prefix + ".weight");
    uint32_t nout = d.first - (uint32_t)rowOff, nin = d.second;
    BufRef y = allocF((uint64_t)rows * nout);
    const std::string wn = prefix + ".weight";
    if (slotHasF(s, wn)) {
        gemmNt(x, slotF(s, wn), y, rows, nout, nin, 1, 0, 0, 0);
    } else if (slotHasW(s, wn) && slotHasF(s, wn + ".s")) {
        BufRef w = viewBytes(slotW(s, wn), rowOff * (nin / 2));
        BufRef sc = viewBytes(slotF(s, wn + ".s"), rowOff * (nin / 32) * 2);
        gemmNtQ4(x, w, y, sc, rows, nout, nin, 1, 0, 0, 0);
    } else {
        BufRef w = viewBytes(slotW(s, wn), rowOff * nin);
        auto sc = s.wscale.find(wn);
        gemmNtFp8(x, w, y, rows, nout, nin, 1, 0, 0, 0, sc == s.wscale.end() ? 1.0f : sc->second);
    }
    // a row offset slices the weight rows *and* the matching bias slice; reading the bias from
    // the start of the tensor silently pairs the MLP half of single_blocks.linear1 with the qkv
    // half's bias
    if (bias && slotHasF(s, prefix + ".bias"))
        biasAdd(y, rowOff ? viewBytes(slotF(s, prefix + ".bias"), rowOff * 4) : slotF(s, prefix + ".bias"), rows,
                nout);
    return y;
}

// Same, for a source whose weights are fp32 (CLIP-L, loaded once into the param arena).
BufRef linearF32(const BufRef& x, const BufRef& w, const BufRef& b, uint32_t rows, uint32_t nout, uint32_t nin) {
    BufRef y = allocF((uint64_t)rows * nout);
    gemmNt(x, w, y, rows, nout, nin, 1, 0, 0, 0);
    if (b.buf != VK_NULL_HANDLE) biasAdd(y, b, rows, nout);
    return y;
}

// ---------------------------------------------------------------- attention

extern bool gDbgAttn;
constexpr uint32_t kAttnDumpMax = 1024;
BufRef gAttnDump{};
int gAttnDumpLeft = 0;
uint32_t gAttnDumpTk = 0;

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

// out = softmax(q k^T / sqrt(hd) + bias) v. Without an additive bias (the DiT joint-attention
// case) the fused kernel keeps the score tile in registers/shared memory and avoids the
// packHeads + GEMM + softmax + GEMM + unpackHeads chain. The materialised path stays for T5/CLIP
// relative-position bias and for the score-dump debug hook.
BufRef attention(const BufRef& q, const BufRef& k, const BufRef& v, uint32_t B, uint32_t Tq, uint32_t Tk, uint32_t C,
                 uint32_t heads, const BufRef* bias, uint32_t biasStride) {
    uint32_t hd = C / heads;
    BufRef out = allocF((uint64_t)B * Tq * C);
    if (!bias && gAttnDumpLeft <= 0 && fusedAttnSupported(C, heads)) {
        // q/k/v/out are [B][T][C]; the fused kernel takes one [T][C] plane at a time.
        for (uint32_t bb = 0; bb < B; bb++) {
            FusedAttnArgs a;
            a.q = viewBytes(q, (uint64_t)bb * Tq * C * 4);
            a.k = viewBytes(k, (uint64_t)bb * Tk * C * 4);
            a.v = viewBytes(v, (uint64_t)bb * Tk * C * 4);
            a.out = viewBytes(out, (uint64_t)bb * Tq * C * 4);
            a.Tq = Tq;
            a.Tk = Tk;
            a.C = C;
            a.heads = heads;
            fusedAttention(G.eng, a);
        }
        return out;
    }
    uint64_t per = (uint64_t)B * Tq * Tk;
    uint32_t chunk =
        (uint32_t)std::max<uint64_t>(1, std::min<uint64_t>(heads, (28ull << 20) / std::max<uint64_t>(1, per)));
    float scale = 1.0f / std::sqrt((float)hd);
    // The per-head-chunk buffers are hoisted out of the loop. The step arena is a bump allocator
    // with no free, so allocating them inside leaked heads/chunk copies per call: at 1024² that
    // was 24 x (Tq*Tk + 3*Tk*hd) floats = 2.2 GB, which no --step-mb could satisfy and is what
    // actually kept that canvas from running. A smaller final chunk simply uses less of them.
    uint32_t hcMax = std::min(chunk, heads);
    BufRef qp = allocF((uint64_t)B * hcMax * Tq * hd);
    BufRef kp = allocF((uint64_t)B * hcMax * Tk * hd);
    BufRef vp = allocF((uint64_t)B * hcMax * Tk * hd);
    BufRef S = allocF((uint64_t)B * hcMax * Tq * Tk);
    BufRef P = allocF((uint64_t)B * hcMax * Tq * Tk);
    BufRef O = allocF((uint64_t)B * hcMax * Tq * hd);
    for (uint32_t h0 = 0; h0 < heads; h0 += chunk) {
        uint32_t hc = std::min(chunk, heads - h0);
        packHeads(qp, q, B, Tq, C, heads, h0, hc, scale);
        packHeads(kp, k, B, Tk, C, heads, h0, hc, 1.0f);
        packHeads(vp, v, B, Tk, C, heads, h0, hc, 1.0f);
        gemmNt(qp, kp, S, Tq, Tk, hd, B * hc, Tq * hd, Tk * hd, Tq * Tk);
        if (bias) {
            struct {
                uint32_t heads, tq, tk, hstride;
            } ab{B * hc, Tq, Tk, biasStride};
            // per-head bias planes are addressed from the chunk start
            BufRef bb = biasStride ? viewBytes(*bias, (uint64_t)h0 * biasStride * 4) : *bias;
            disp("attn_bias", {S, bb}, &ab, ceilDiv((uint64_t)B * hc * Tq * Tk, 256));
        }
        if (gAttnDumpLeft > 0 && Tk <= kAttnDumpMax) {
            // stage four score rows so they can be read back after waitStep (a mid-step
            // downloadNow would read stale memory: the step's command buffer is not submitted yet)
            gAttnDumpLeft--;
            if (gAttnDump.buf == VK_NULL_HANDLE) gAttnDump = allocS((uint64_t)kAttnDumpMax * 4 * 4);
            gAttnDumpTk = Tk;
            for (uint32_t q = 0; q < 4; q++) {
                uint32_t r = (uint32_t)((uint64_t)q * (Tq - 1) / 3);
                copyNd(viewBytes(gAttnDump, (uint64_t)q * kAttnDumpMax * 4), viewBytes(S, (uint64_t)r * Tk * 4), Tk,
                       1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0);
            }
        }
        P2 ps{B * hc * Tq, Tk};
        disp("softmax_fwd", {S, P}, &ps, B * hc * Tq);
        gemmNn(P, vp, O, Tq, hd, Tk, B * hc, Tq * Tk, Tk * hd, Tq * hd);
        unpackHeads(out, O, B, Tq, C, heads, h0, hc);
    }
    return out;
}

// ---------------------------------------------------------------- host helpers

std::vector<float> timestepEmbed(float t, uint32_t dim) {
    // diffusers Timesteps: flip_sin_to_cos=True, downscale_freq_shift=0, max_period=10000
    uint32_t half = dim / 2;
    std::vector<float> out(dim);
    double logMax = std::log(10000.0);
    for (uint32_t i = 0; i < half; i++) {
        double e = std::exp(-logMax * (double)i / (double)half);
        double a = (double)t * e;
        out[i] = (float)std::cos(a);
        out[half + i] = (float)std::sin(a);
    }
    return out;
}

int relativeBucket(int rel, int buckets, int maxDist) {
    int nb = buckets / 2;
    int ret = rel > 0 ? nb : 0;
    int n = std::abs(rel);
    int maxExact = nb / 2;
    if (n < maxExact) {
        ret += n;
    } else {
        int large = maxExact + (int)(std::log((double)n / maxExact) / std::log((double)maxDist / maxExact) *
                                    (double)(nb - maxExact));
        ret += std::min(large, nb - 1);
    }
    return ret;
}

bool gDbg = std::getenv("INFERVK_DIT_DEBUG") != nullptr;
// per-block activation stats cost a 3 MB readback per block; keep them behind their own switch
bool gDbgBlocks = std::getenv("INFERVK_DIT_DEBUG_BLOCKS") != nullptr;
bool gDbgAttn = std::getenv("INFERVK_DIT_DEBUG_ATTN") != nullptr;

void statLine(const char* tag, const std::vector<float>& v) {
    if (!gDbg) return;
    double s1 = 0, s2 = 0;
    float lo = 1e30f, hi = -1e30f;
    int nan = 0;
    for (float x : v) {
        if (!std::isfinite(x)) nan++;
        s1 += x;
        s2 += (double)x * x;
        lo = std::min(lo, x);
        hi = std::max(hi, x);
    }
    double n = (double)std::max<size_t>(1, v.size());
    std::printf("[dbg] %-14s mean %8.4f std %8.4f min %9.3f max %9.3f nan %d\n", tag, s1 / n,
                std::sqrt(std::max(0.0, s2 / n - (s1 / n) * (s1 / n))), lo, hi, nan);
}

void statBuf(const char* tag, const BufRef& b, uint64_t floats) {
    if (!gDbg) return;
    std::vector<float> v((size_t)floats);
    G.eng.downloadNow(b, v.data(), v.size() * 4);
    statLine(tag, v);
}

// How distinguishable are the tokens from each other? For every channel we take the spread across
// tokens and average it. A residual stream whose tokens all look alike (spread << the per-token
// std) cannot carry an image: the per-token LayerNorm has nothing left to separate positions with,
// so the whole block stack collapses to a conditioning-driven constant field.
void statTokens(const char* tag, const BufRef& b, uint32_t rows, uint32_t d) {
    if (!gDbg) return;
    std::vector<float> v((size_t)rows * d);
    G.eng.downloadNow(b, v.data(), v.size() * 4);
    double g1 = 0, g2 = 0;
    for (float x : v) {
        g1 += x;
        g2 += (double)x * x;
    }
    double gn = (double)rows * d;
    double gmean = g1 / gn, gstd = std::sqrt(std::max(0.0, g2 / gn - gmean * gmean));
    double acc = 0;
    for (uint32_t j = 0; j < d; j++) {
        double s = 0, ss = 0;
        for (uint32_t r = 0; r < rows; r++) {
            double x = v[(size_t)r * d + j];
            s += x;
            ss += x * x;
        }
        double m = s / rows;
        acc += std::sqrt(std::max(0.0, ss / rows - m * m));
    }
    double spread = acc / d;
    std::printf("[dbg] %-14s std %8.4f | across-token %8.4f (%.3f of std)\n", tag, gstd, spread,
                gstd > 0 ? spread / gstd : 0.0);
}

void report(const ProgressFn& fn, Progress::Kind kind, int step, int steps, double p, double ms, const std::string& txt) {
    if (!fn) return;
    Progress pr;
    pr.kind = kind;
    pr.step = step;
    pr.steps = steps;
    pr.progress = p;
    pr.ms = ms;
    pr.text = txt;
    fn(pr);
}

// A parameter that lives in the persistent arena for the whole run (CLIP-L layers).
struct Params {
    std::unordered_map<std::string, BufRef> map;
    uint64_t used = 0;
    BufRef add(const std::string& name, const std::vector<float>& v) {
        BufRef b = G.paramArena.alloc(v.size() * 4);
        G.eng.stageUpload(b, v.data(), v.size() * 4);
        map[name] = b;
        used += v.size() * 4;
        return b;
    }
    const BufRef& operator[](const std::string& n) const {
        auto it = map.find(n);
        if (it == map.end()) fail("missing parameter " + n);
        return it->second;
    }
    bool has(const std::string& n) const { return map.count(n) != 0; }
};

}  // namespace

// ================================================================ probe

bool probeDit(const std::vector<std::string>& files, Probe& out, std::string& err) {
    Source s;
    if (files.size() == 1) {
        if (!openSource(s, files[0], err, "DiT")) return false;
    } else {
        s = Source();
        for (size_t i = 0; i < files.size(); i++) {
            auto st = std::make_unique<Safetensors>();
            if (!st->open(files[i])) {
                err = "cannot open DiT " + files[i] + ": " + st->error();
                return false;
            }
            for (auto& t : st->tensors()) {
                s.map[t.name] = WT{(int)i, &t};
                s.bytes += storedBytes(t);
            }
            s.shards.push_back(std::move(st));
        }
        s.paths = files;
    }
    out.files = s.paths;
    out.weightBytes = s.bytes;

    auto hasW = [&](const std::string& n) { return s.has(n) || s.has(n + ".q4"); };
    if (hasW("double_blocks.0.img_attn.qkv.weight")) {
        out.family = "flux";
    } else if (hasW("joint_blocks.0.x_block.attn.qkv.weight")) {
        out.family = "sd3";
    } else {
        err = "not a joint-attention DiT (no double_blocks.*.img_attn.qkv / joint_blocks.*.x_block.attn.qkv): " +
              files[0];
        return false;
    }

    auto dims2 = [&](const std::string& n) -> std::pair<int, int> {
        const WT* w = s.find(n);
        if (!w) w = s.find(n + ".q4");
        if (!w || w->t->shape.size() < 2) return {0, 0};
        return {(int)w->t->shape[0], (int)w->t->shape[1]};
    };

    const std::string db = out.family == "flux" ? "double_blocks." : "joint_blocks.";
    // SD3 uses a patch-2 conv (x_embedder.proj), Flux a flat img_in projection.
    const std::string inName = out.family == "flux" ? "img_in.weight" : "x_embedder.proj.weight";
    auto inDims = dims2(inName);
    out.hidden = inDims.first;
    if (out.hidden == 0) {
        err = "DiT has no input projection (img_in.weight / x_embedder.proj.weight)";
        return false;
    }
    auto qkv = dims2(db + "0." + (out.family == "flux" ? "img_attn.qkv.weight" : "x_block.attn.qkv.weight"));
    if (qkv.first == 0 || qkv.second != out.hidden) {
        err = "DiT block 0 qkv shape does not match the hidden width";
        return false;
    }
    // head dim from the qk-norm scale (Flux) or from the attention head count recorded in config
    std::string normName = db + "0." + (out.family == "flux" ? "img_attn.norm.query_norm.scale"
                                                            : "x_block.attn.ln_q.weight");
    const WT* nw = s.find(normName);
    out.headDim = nw && nw->t->shape.size() == 1 ? (int)nw->t->shape[0] : 0;
    if (out.headDim == 0) {
        err = "cannot infer the attention head width (missing qk-norm scale)";
        return false;
    }
    out.heads = out.hidden / out.headDim;
    if (out.heads * out.headDim != out.hidden) {
        err = "hidden width is not a multiple of the head width";
        return false;
    }
    // patch size / latent channels from the input projection width
    const WT* inW = s.find(inName);
    if (!inW) inW = s.find(inName + ".q4");
    int inWidth = out.family == "flux" ? inDims.second
                                       : (int)(numelOf(*inW->t) / (uint64_t)out.hidden);
    out.patch = 2;
    out.inChannels = inWidth / (out.patch * out.patch);
    if (out.inChannels <= 0 || out.inChannels > 64) {
        err = "unexpected DiT input width (not a patch-2 model)";
        return false;
    }
    // text-conditioning width
    auto txt = dims2(out.family == "flux" ? "txt_in.weight" : "context_embedder.weight");
    out.ctxDim = txt.second;
    // SD3 feeds only the T5 sequence to context_embedder; CLIP-L/G contribute the pooled vector.
    out.ctxTokens = 512;
    out.guidanceEmbed = hasW("guidance_in.in_layer.weight");

    int nd = 0;
    while (hasW(db + std::to_string(nd) + "." + (out.family == "flux" ? "img_attn.qkv.weight"
                                                                        : "x_block.attn.qkv.weight")))
        nd++;
    out.doubleBlocks = nd;
    int ns = 0;
    while (hasW("single_blocks." + std::to_string(ns) + ".linear1.weight")) ns++;
    out.singleBlocks = ns;
    out.ok = nd > 0;
    if (!out.ok) err = "DiT has no transformer blocks";
    return out.ok;
}

// ================================================================ T5-XXL text encoder
//
// Encoder-only T5 v1.1 (gated GELU, relative-position bias, RMSNorm). The 4.7 GB of fp8 weights
// are streamed one block at a time; only the 512x4096 activations stay resident.

struct T5Cfg {
    int layers = 24, d = 4096, heads = 64, dkv = 64, ffn = 10240, tokens = 512, buckets = 32, maxDist = 128;
};

std::vector<float> t5Encode(const T5Cfg& cfg, const std::string& tokPath, const std::string& text, Slot& slot,
                            std::vector<int>& idsOut) {
    ofc::audio::SpTokenizer tok;
    std::string err;
    if (!tok.load(tokPath, err)) fail("T5 tokenizer " + tokPath + ": " + err);
    std::vector<int> ids = tok.encodePadded(text, cfg.tokens);
    idsOut = ids;
    if (gDbg) {
        int nz = 0;
        for (int v : ids)
            if (v != 0) nz++;
        std::printf("[dbg] t5 ids(%d non-pad):", nz);
        for (int t = 0; t < 16 && t < (int)ids.size(); t++) std::printf(" %d", ids[(size_t)t]);
        std::printf("\n");
    }

    const uint64_t nTok = (uint64_t)cfg.tokens, d = (uint64_t)cfg.d;
    BufRef xd = allocS(nTok * d * 4);
    {
        std::vector<float> x((size_t)(nTok * d), 0.0f);
        for (int t = 0; t < cfg.tokens; t++) {
            static const std::string embName =
                gT5.has("shared.weight") ? "shared.weight" : "encoder.embed_tokens.weight";
            std::vector<float> row = readRows(gT5, embName, (uint64_t)ids[(size_t)t], 1);
            std::memcpy(&x[(size_t)t * cfg.d], row.data(), (size_t)cfg.d * 4);
        }
        G.eng.uploadNow(xd, x.data(), x.size() * 4);
    }
    // Relative-position bias: [heads][T][T], identical for every layer, so it is built once.
    BufRef bias{};
    {
        std::vector<float> relW =
            readF32(gT5, "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight");
        uint64_t plane = nTok * nTok;
        std::vector<float> all((size_t)(plane * cfg.heads));
        for (int i = 0; i < cfg.tokens; i++)
            for (int j = 0; j < cfg.tokens; j++) {
                int b = relativeBucket(j - i, cfg.buckets, cfg.maxDist);
                for (int h = 0; h < cfg.heads; h++)
                    all[(size_t)h * plane + (size_t)i * cfg.tokens + j] = relW[(size_t)b * cfg.heads + h];
            }
        bias = allocS(plane * cfg.heads * 4);
        G.eng.uploadNow(bias, all.data(), all.size() * 4);
    }

    BufRef dbgO{}, dbgF{};
    if (gDbg) {
        dbgO = allocS((uint64_t)cfg.d * 4);
        dbgF = allocS((uint64_t)cfg.d * 4);
    }
    for (int l = 0; l < cfg.layers; l++) {
        const std::string p = "encoder.block." + std::to_string(l) + ".layer.";
        slotLoad(slot, gT5, {p + "0.SelfAttention.q.weight", p + "0.SelfAttention.k.weight",
                             p + "0.SelfAttention.v.weight", p + "0.SelfAttention.o.weight", p + "0.layer_norm.weight",
                             p + "1.layer_norm.weight", p + "1.DenseReluDense.wi_0.weight",
                             p + "1.DenseReluDense.wi_1.weight", p + "1.DenseReluDense.wo.weight"});
        G.eng.beginStep();
        BufRef xn = rmsNorm(xd, slotF(slot, p + "0.layer_norm.weight"), cfg.tokens, cfg.d, 1e-6f);
        BufRef q = linearSlot(slot, xn, p + "0.SelfAttention.q", cfg.tokens, false);
        BufRef k = linearSlot(slot, xn, p + "0.SelfAttention.k", cfg.tokens, false);
        BufRef v = linearSlot(slot, xn, p + "0.SelfAttention.v", cfg.tokens, false);
        BufRef o = attention(q, k, v, 1, cfg.tokens, cfg.tokens, cfg.d, cfg.heads, &bias, (uint32_t)(nTok * nTok));
        BufRef oy = linearSlot(slot, o, p + "0.SelfAttention.o", cfg.tokens, false);
        BufRef x1 = add2(xd, oy, nTok * d);
        BufRef xn2 = rmsNorm(x1, slotF(slot, p + "1.layer_norm.weight"), cfg.tokens, cfg.d, 1e-6f);
        BufRef h0 = linearSlot(slot, xn2, p + "1.DenseReluDense.wi_0", cfg.tokens, false);
        BufRef h1 = linearSlot(slot, xn2, p + "1.DenseReluDense.wi_1", cfg.tokens, false);
        BufRef g = gelu(h0, nTok * (uint64_t)cfg.ffn);
        BufRef hm = mul2(g, h1, nTok * (uint64_t)cfg.ffn);
        BufRef ff = linearSlot(slot, hm, p + "1.DenseReluDense.wo", cfg.tokens, false);
        BufRef x2 = add2(x1, ff, nTok * d);
        // xd lives in the scratch arena, so the result can be copied back in-stream
        copyNd(xd, x2, (uint32_t)(nTok * d), 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0);
        if (gDbg && l >= 15) {
            copyNd(dbgO, oy, (uint32_t)d, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0);
            copyNd(dbgF, ff, (uint32_t)d, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0);
        }
        G.eng.endStep();
        G.eng.waitStep();
        if (gDbgBlocks) {
            std::vector<float> r((size_t)d), ro((size_t)d), rf((size_t)d);
            G.eng.downloadNow(xd, r.data(), r.size() * 4);
            if (l >= 15) {
                G.eng.downloadNow(dbgO, ro.data(), ro.size() * 4);
                G.eng.downloadNow(dbgF, rf.data(), rf.size() * 4);
            }
            double s = 0, m = 0;
            for (int j = 0; j < cfg.d; j++) {
                s += (double)r[(size_t)j] * r[(size_t)j];
                m += r[(size_t)j];
            }
            std::printf("[dbg] t5 layer %2d rms %.4f mean %.4f", l, std::sqrt(s / cfg.d), m / cfg.d);
            if (l >= 15) {
                double a = 0, b = 0;
                for (int j = 0; j < cfg.d; j++) {
                    a += (double)ro[(size_t)j] * ro[(size_t)j];
                    b += (double)rf[(size_t)j] * rf[(size_t)j];
                }
                std::printf("   attn %.4f ffn %.4f", std::sqrt(a / cfg.d), std::sqrt(b / cfg.d));
            }
            std::printf("\n");
        }
        if ((l + 1) % 4 == 0 || l + 1 == cfg.layers) std::printf("  t5 %d/%d\r", l + 1, cfg.layers);
    }
    std::printf("\n");
    std::vector<float> w = readF32(gT5, "encoder.final_layer_norm.weight");
    BufRef wb = allocS((uint64_t)cfg.d * 4);
    G.eng.uploadNow(wb, w.data(), w.size() * 4);
    std::vector<float> out((size_t)(nTok * d));
    G.eng.beginStep();
    BufRef y = rmsNorm(xd, wb, cfg.tokens, cfg.d, 1e-6f);
    G.eng.endStep();
    G.eng.waitStep();
    if (gDbg) {
        std::vector<float> pre((size_t)d);
        G.eng.downloadNow(xd, pre.data(), pre.size() * 4);
        double m = 0, s = 0, lo = 1e30, hi = -1e30;
        for (int j = 0; j < cfg.d; j++) {
            m += pre[(size_t)j];
            s += (double)pre[(size_t)j] * pre[(size_t)j];
            lo = std::min<double>(lo, pre[(size_t)j]);
            hi = std::max<double>(hi, pre[(size_t)j]);
        }
        std::printf("[dbg] t5 pre-norm r0: mean %.4f rms %.4f min %.3f max %.3f\n", m / cfg.d,
                    std::sqrt(s / cfg.d), lo, hi);
    }
    G.eng.downloadNow(y, out.data(), out.size() * 4);
    if (gDbg) {
        auto rowRms = [&](int r) {
            double s = 0;
            for (int j = 0; j < cfg.d; j++) {
                double v = out[(size_t)r * cfg.d + j];
                s += v * v;
            }
            return std::sqrt(s / cfg.d);
        };
        std::printf("[dbg] t5 rowrms  r0 %.4f  r5 %.4f  r20 %.4f  r100 %.4f  r500 %.4f\n", rowRms(0), rowRms(5),
                    rowRms(20), rowRms(100), rowRms(500));
    }
    return out;
}

// ================================================================ CLIP-L text encoder
//
// Only the pooled EOS vector is used by Flux (the token stream comes from T5), but SD3 wants the
// full 77x768 context, so both are produced.

struct ClipCfg {
    int layers = 12, d = 768, heads = 12, ffn = 3072, tokens = 77;
};

void clipLoad(const ClipCfg& cfg, Params& par, const Source* src = nullptr) {
    const Source& S = src ? *src : gClip;
    const std::string base = "text_model.";
    par.add("pos_emb", readF32(S, base + "embeddings.position_embedding.weight"));
    for (int l = 0; l < cfg.layers; l++) {
        std::string p = base + "encoder.layers." + std::to_string(l) + ".";
        par.add(p + "ln1.w", readF32(S, p + "layer_norm1.weight"));
        par.add(p + "ln1.b", readF32(S, p + "layer_norm1.bias"));
        par.add(p + "ln2.w", readF32(S, p + "layer_norm2.weight"));
        par.add(p + "ln2.b", readF32(S, p + "layer_norm2.bias"));
        for (const char* m : {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.out_proj",
                              "mlp.fc1", "mlp.fc2"}) {
            std::string q = p + m;
            par.add(q + ".w", readF32(S, q + ".weight"));
            par.add(q + ".b", readF32(S, q + ".bias"));
        }
    }
    par.add("final.w", readF32(S, base + "final_layer_norm.weight"));
    par.add("final.b", readF32(S, base + "final_layer_norm.bias"));
    G.eng.flushUploads();
}

// Returns the 77x768 context and the pooled EOS vector.
std::vector<float> clipEncode(const ClipCfg& cfg, const std::string& tokDir, const std::string& text, Params& par,
                              std::vector<float>& pooledOut, std::vector<int>& idsOut,
                              const Source* src = nullptr) {
    const Source& S = src ? *src : gClip;
    ofc::sdxl::TokSet ts;
    ofc::sdxl::buildByteMap(ts);
    ofc::sdxl::loadVocab(ts, tokDir + "/vocab.json");
    ofc::sdxl::loadMerges(ts, tokDir + "/merges.txt");
    std::vector<int> ids = ofc::sdxl::clipTokenize(ts, text);
    idsOut = ids;

    const uint32_t T = (uint32_t)cfg.tokens, D = (uint32_t)cfg.d;
    // token + position embedding, gathered on the host (the table is 152 MB)
    std::vector<float> x((size_t)T * D);
    {
        std::vector<float> pos = readF32(S, "text_model.embeddings.position_embedding.weight");
        std::map<int, std::vector<float>> rowCache;
        for (uint32_t t = 0; t < T; t++) {
            int id = ids[t];
            auto it = rowCache.find(id);
            if (it == rowCache.end())
                it = rowCache.emplace(id, readRows(S, "text_model.embeddings.token_embedding.weight", (uint64_t)id, 1))
                         .first;
            for (uint32_t j = 0; j < D; j++)
                x[(size_t)t * D + j] = it->second[j] + pos[(size_t)t * D + j];
        }
    }
    // causal mask (CLIP text attention is causal): 0 on and below the diagonal, -1e30 above
    std::vector<float> cmask((size_t)T * T, 0.0f);
    for (uint32_t i = 0; i < T; i++)
        for (uint32_t j = i + 1; j < T; j++) cmask[(size_t)i * T + j] = -1e30f;

    BufRef xd = allocS((uint64_t)T * D * 4);
    BufRef mb = allocS((uint64_t)T * T * 4);
    G.eng.uploadNow(xd, x.data(), x.size() * 4);
    G.eng.uploadNow(mb, cmask.data(), cmask.size() * 4);

    G.eng.beginStep();
    for (int l = 0; l < cfg.layers; l++) {
        std::string p = "text_model.encoder.layers." + std::to_string(l) + ".";
        BufRef n1 = layerNormAffine(xd, par[p + "ln1.w"], par[p + "ln1.b"], T, D, 1e-5f);
        BufRef q = linearF32(n1, par[p + "self_attn.q_proj.w"], par[p + "self_attn.q_proj.b"], T, D, D);
        BufRef k = linearF32(n1, par[p + "self_attn.k_proj.w"], par[p + "self_attn.k_proj.b"], T, D, D);
        BufRef v = linearF32(n1, par[p + "self_attn.v_proj.w"], par[p + "self_attn.v_proj.b"], T, D, D);
        BufRef a = attention(q, k, v, 1, T, T, D, cfg.heads, &mb, 0);
        BufRef o = linearF32(a, par[p + "self_attn.out_proj.w"], par[p + "self_attn.out_proj.b"], T, D, D);
        BufRef x1 = add2(xd, o, (uint64_t)T * D);
        BufRef n2 = layerNormAffine(x1, par[p + "ln2.w"], par[p + "ln2.b"], T, D, 1e-5f);
        BufRef h = linearF32(n2, par[p + "mlp.fc1.w"], par[p + "mlp.fc1.b"], T, (uint32_t)cfg.ffn, D);
        // CLIP's hidden activation is quick_gelu: x * sigmoid(1.702 x)  (unary mode 3)
        BufRef hg = allocF((uint64_t)T * cfg.ffn);
        {
            P2 pc{T * (uint32_t)cfg.ffn, 3};
            disp("unary_fwd", {h, hg}, &pc, ceilDiv((uint64_t)T * cfg.ffn, 256));
        }
        BufRef y = linearF32(hg, par[p + "mlp.fc2.w"], par[p + "mlp.fc2.b"], T, D, (uint32_t)cfg.ffn);
        BufRef x2 = add2(x1, y, (uint64_t)T * D);
        copyNd(xd, x2, T * D, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0);
        // the residual target is a scratch buffer; nothing else may read xd until the copy lands
        G.eng.barrier();
    }
    BufRef fin = layerNormAffine(xd, par["final.w"], par["final.b"], T, D, 1e-5f);
    G.eng.endStep();
    G.eng.waitStep();
    std::vector<float> out((size_t)T * D);
    G.eng.downloadNow(fin, out.data(), out.size() * 4);
    // pooled = final hidden state at the EOS position (the highest id in the sequence)
    uint32_t eos = 0;
    for (uint32_t t = 1; t < T; t++)
        if (ids[t] > ids[eos]) eos = t;
    pooledOut.assign(out.begin() + (size_t)eos * D, out.begin() + (size_t)(eos + 1) * D);
    return out;
}

// Streaming CLIP encoder for the 1280-wide CLIP-G: holding all 32 layers as fp32 in the parameter
// arena would need ~2.5 GB. One layer at a time fits in the ordinary block slot. Same math as
// clipEncode, submitted one step per layer so slotLoad's immediate upload never races a queued step.
std::vector<float> clipEncodeStream(const ClipCfg& cfg, const std::string& tokDir, const std::string& text,
                                    Slot& slot, const Source& src, std::vector<float>& pooledOut,
                                    std::vector<int>& idsOut) {
    ofc::sdxl::TokSet ts;
    ofc::sdxl::buildByteMap(ts);
    ofc::sdxl::loadVocab(ts, tokDir + "/vocab.json");
    ofc::sdxl::loadMerges(ts, tokDir + "/merges.txt");
    std::vector<int> ids = ofc::sdxl::clipTokenize(ts, text);
    idsOut = ids;

    const uint32_t T = (uint32_t)cfg.tokens, D = (uint32_t)cfg.d;
    std::vector<float> x((size_t)T * D);
    {
        std::vector<float> pos = readF32(src, "text_model.embeddings.position_embedding.weight");
        std::map<int, std::vector<float>> rowCache;
        for (uint32_t t = 0; t < T; t++) {
            auto it = rowCache.find(ids[t]);
            if (it == rowCache.end())
                it = rowCache.emplace(ids[t], readRows(src, "text_model.embeddings.token_embedding.weight",
                                                    (uint64_t)ids[t], 1)).first;
            for (uint32_t j = 0; j < D; j++) x[(size_t)t * D + j] = it->second[j] + pos[(size_t)t * D + j];
        }
    }
    std::vector<float> cmask((size_t)T * T, 0.0f);
    for (uint32_t i = 0; i < T; i++)
        for (uint32_t j = i + 1; j < T; j++) cmask[(size_t)i * T + j] = -1e30f;
    BufRef xd = allocS((uint64_t)T * D * 4), mb = allocS((uint64_t)T * T * 4);
    G.eng.uploadNow(xd, x.data(), x.size() * 4);
    G.eng.uploadNow(mb, cmask.data(), cmask.size() * 4);

    for (int l = 0; l < cfg.layers; l++) {
        const std::string p = "text_model.encoder.layers." + std::to_string(l) + ".";
        slotLoad(slot, src, {p + "layer_norm1.weight", p + "layer_norm1.bias", p + "layer_norm2.weight",
                             p + "layer_norm2.bias", p + "self_attn.q_proj.weight", p + "self_attn.q_proj.bias",
                             p + "self_attn.k_proj.weight", p + "self_attn.k_proj.bias", p + "self_attn.v_proj.weight",
                             p + "self_attn.v_proj.bias", p + "self_attn.out_proj.weight", p + "self_attn.out_proj.bias",
                             p + "mlp.fc1.weight", p + "mlp.fc1.bias", p + "mlp.fc2.weight", p + "mlp.fc2.bias"});
        G.eng.beginStep();
        BufRef n1 = layerNormAffine(xd, slotF(slot, p + "layer_norm1.weight"), slotF(slot, p + "layer_norm1.bias"),
                                    T, D, 1e-5f);
        BufRef q = linearSlot(slot, n1, p + "self_attn.q_proj", T);
        BufRef k = linearSlot(slot, n1, p + "self_attn.k_proj", T);
        BufRef v = linearSlot(slot, n1, p + "self_attn.v_proj", T);
        BufRef a = attention(q, k, v, 1, T, T, D, cfg.heads, &mb, 0);
        BufRef o = linearSlot(slot, a, p + "self_attn.out_proj", T);
        BufRef x1 = add2(xd, o, (uint64_t)T * D);
        BufRef n2 = layerNormAffine(x1, slotF(slot, p + "layer_norm2.weight"), slotF(slot, p + "layer_norm2.bias"),
                                    T, D, 1e-5f);
        BufRef h = linearSlot(slot, n2, p + "mlp.fc1", T);
        BufRef hg = allocF((uint64_t)T * cfg.ffn);
        P2 pc{T * (uint32_t)cfg.ffn, 3};
        disp("unary_fwd", {h, hg}, &pc, ceilDiv((uint64_t)T * cfg.ffn, 256));
        BufRef y = linearSlot(slot, hg, p + "mlp.fc2", T);
        BufRef x2 = add2(x1, y, (uint64_t)T * D);
        copyNd(xd, x2, T * D, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0);
        G.eng.endStep();
        G.eng.waitStep();
    }
    slotLoad(slot, src, {"text_model.final_layer_norm.weight", "text_model.final_layer_norm.bias"});
    G.eng.beginStep();
    BufRef fin = layerNormAffine(xd, slotF(slot, "text_model.final_layer_norm.weight"),
                                 slotF(slot, "text_model.final_layer_norm.bias"), T, D, 1e-5f);
    G.eng.endStep();
    G.eng.waitStep();
    std::vector<float> out((size_t)T * D);
    G.eng.downloadNow(fin, out.data(), out.size() * 4);
    uint32_t eos = 0;
    for (uint32_t t = 1; t < T; t++)
        if (ids[t] > ids[eos]) eos = t;
    pooledOut.assign(out.begin() + (size_t)eos * D, out.begin() + (size_t)(eos + 1) * D);
    return out;
}

// ================================================================ MMDiT forward

struct DitCfg {
    std::string family = "flux";
    int hidden = 3072, heads = 24, headDim = 128;
    int inCh = 16, patch = 2, ctxDim = 4096, ctxTokens = 512;
    int nDouble = 19, nSingle = 38;
    bool guidance = true;
    int ax0 = 16, ax1 = 56, ax2 = 56;
};

void patchify(const std::vector<float>& lat, int B, int Hl, int Wl, int ch, int patch, std::vector<float>& out) {
    int th = Hl / patch, tw = Wl / patch;
    uint64_t per = (uint64_t)ch * patch * patch;
    out.assign((size_t)(B * th * tw * per), 0.0f);
    for (int b = 0; b < B; b++)
        for (int y = 0; y < th; y++)
            for (int x = 0; x < tw; x++) {
                uint64_t tok = (uint64_t)(b * th * tw + y * tw + x);
                for (int c = 0; c < ch; c++)
                    for (int i = 0; i < patch; i++)
                        for (int j = 0; j < patch; j++)
                            out[(size_t)(tok * per + c * patch * patch + i * patch + j)] =
                                lat[(size_t)((b * ch + c) * Hl + y * patch + i) * Wl + x * patch + j];
            }
}

void unpatchify(const std::vector<float>& tok, int B, int Hl, int Wl, int ch, int patch, std::vector<float>& lat) {
    int th = Hl / patch, tw = Wl / patch;
    uint64_t per = (uint64_t)ch * patch * patch;
    lat.assign((size_t)(B * ch * Hl * Wl), 0.0f);
    for (int b = 0; b < B; b++)
        for (int y = 0; y < th; y++)
            for (int x = 0; x < tw; x++) {
                uint64_t t = (uint64_t)(b * th * tw + y * tw + x);
                for (int c = 0; c < ch; c++)
                    for (int i = 0; i < patch; i++)
                        for (int j = 0; j < patch; j++)
                            lat[(size_t)((b * ch + c) * Hl + y * patch + i) * Wl + x * patch + j] =
                                tok[(size_t)(t * per + c * patch * patch + i * patch + j)];
            }
}

// SD3 / SD3.5 joint-block transformer. The block algebra is the same AdaLayerNormZero +
// per-head qk RMSNorm + joint softmax attention used by Flux's double block, but SD3 drives every
// block from one conditioning vector c = t_embedder(sigma) + y_embedder(pooled CLIP-L/G), has no
// RoPE, and has no single-block tail.
BufRef ditForwardSd3(const DitCfg& c, Slot& slot, Slot& misc, const BufRef& imgIn, const BufRef& txtIn,
                     const BufRef& temb, uint32_t B, uint32_t T, uint32_t Tc, const BufRef& ones,
                     const BufRef& zeros, uint32_t gridW) {
    const uint32_t d = (uint32_t)c.hidden, heads = (uint32_t)c.heads, hd = (uint32_t)c.headDim;
    const uint64_t imgRows = (uint64_t)B * T, txtRows = (uint64_t)B * Tc;
    const uint32_t TT = T + Tc;

    BufRef img = reuseStepScratch(imgRows * d * 4), txt = reuseStepScratch(txtRows * d * 4),
           cS = reuseStepScratch((uint64_t)B * d * 4);
    copyNd(img, imgIn, d, T, B, 1, 1, d, T * d, 0, 1, d, T * d, 0);
    copyNd(txt, txtIn, d, Tc, B, 1, 1, d, Tc * d, 0, 1, d, Tc * d, 0);
    copyNd(cS, temb, d, B, 1, 1, 1, d, 0, 0, 1, d, 0, 0);

    for (uint32_t b = 0; b < (uint32_t)c.nDouble; b++) {
        const std::string p = "joint_blocks." + std::to_string(b) + ".";
        slotLoad(slot, gDit, {
            p + "x_block.adaLN_modulation.1.weight", p + "x_block.adaLN_modulation.1.bias",
            p + "x_block.attn.qkv.weight", p + "x_block.attn.qkv.bias", p + "x_block.attn.ln_q.weight",
            p + "x_block.attn.ln_k.weight", p + "x_block.attn.proj.weight", p + "x_block.attn.proj.bias",
            p + "x_block.mlp.fc1.weight", p + "x_block.mlp.fc1.bias", p + "x_block.mlp.fc2.weight",
            p + "x_block.mlp.fc2.bias", p + "context_block.adaLN_modulation.1.weight",
            p + "context_block.adaLN_modulation.1.bias", p + "context_block.attn.qkv.weight",
            p + "context_block.attn.qkv.bias", p + "context_block.attn.ln_q.weight",
            p + "context_block.attn.ln_k.weight", p + "context_block.attn.proj.weight",
            p + "context_block.attn.proj.bias", p + "context_block.mlp.fc1.weight",
            p + "context_block.mlp.fc1.bias", p + "context_block.mlp.fc2.weight",
            p + "context_block.mlp.fc2.bias"});
        G.eng.beginStep();
        // AdaLayerNormZero wraps its projection in SiLU.
        BufRef cs = silu(cS, (uint64_t)B * d);
        BufRef mx = linearSlot(slot, cs, p + "x_block.adaLN_modulation.1", B);
        BufRef mc = linearSlot(slot, cs, p + "context_block.adaLN_modulation.1", B);
        const uint32_t ms = 6 * d;
        BufRef xL = layerNormNoAffine(img, B * T, d, 1e-6f, ones, zeros);
        BufRef cL = layerNormNoAffine(txt, B * Tc, d, 1e-6f, ones, zeros);
        BufRef xn = modulate(xL, viewBytes(mx, (uint64_t)d * 4), mx, B * T, d, T, ms, 0);
        BufRef cn = modulate(cL, viewBytes(mc, (uint64_t)d * 4), mc, B * Tc, d, Tc, ms, 0);

        BufRef qkvI = linearSlot(slot, xn, p + "x_block.attn.qkv", B * T);
        BufRef qkvT = linearSlot(slot, cn, p + "context_block.attn.qkv", B * Tc);
        BufRef qI = allocF(imgRows * d), kI = allocF(imgRows * d), vI = allocF(imgRows * d);
        BufRef qT = allocF(txtRows * d), kT = allocF(txtRows * d), vT = allocF(txtRows * d);
        for (int s = 0; s < 3; s++) {
            BufRef di = s == 0 ? qI : (s == 1 ? kI : vI);
            BufRef dt = s == 0 ? qT : (s == 1 ? kT : vT);
            copyNd(di, viewBytes(qkvI, (uint64_t)s * d * 4), d, T, B, 1, 1, d, T * d, 0, 1, 3 * d, T * 3 * d, 0);
            copyNd(dt, viewBytes(qkvT, (uint64_t)s * d * 4), d, Tc, B, 1, 1, d, Tc * d, 0, 1, 3 * d, Tc * 3 * d, 0);
        }
        qI = rmsNorm(qI, slotF(slot, p + "x_block.attn.ln_q.weight"), B * T * heads, hd, 1e-6f);
        kI = rmsNorm(kI, slotF(slot, p + "x_block.attn.ln_k.weight"), B * T * heads, hd, 1e-6f);
        qT = rmsNorm(qT, slotF(slot, p + "context_block.attn.ln_q.weight"), B * Tc * heads, hd, 1e-6f);
        kT = rmsNorm(kT, slotF(slot, p + "context_block.attn.ln_k.weight"), B * Tc * heads, hd, 1e-6f);
        BufRef qall = allocF((uint64_t)B * TT * d), kall = allocF((uint64_t)B * TT * d),
               vall = allocF((uint64_t)B * TT * d);
        BufRef src[3] = {qI, kI, vI}, srx[3] = {qT, kT, vT}, dst[3] = {qall, kall, vall};
        for (int s = 0; s < 3; s++) {
            copyNd(dst[s], src[s], d, T, B, 1, 1, d, TT * d, 0, 1, d, T * d, 0);
            copyNd(viewBytes(dst[s], (uint64_t)T * d * 4), srx[s], d, Tc, B, 1, 1, d, TT * d, 0, 1, d, Tc * d, 0);
        }
        BufRef a = attention(qall, kall, vall, B, TT, TT, d, heads, nullptr, 0);
        BufRef ai = allocF(imgRows * d), at = allocF(txtRows * d);
        copyNd(ai, a, d, T, B, 1, 1, d, T * d, 0, 1, d, TT * d, 0);
        copyNd(at, viewBytes(a, (uint64_t)T * d * 4), d, Tc, B, 1, 1, d, Tc * d, 0, 1, d, TT * d, 0);
        BufRef po = linearSlot(slot, ai, p + "x_block.attn.proj", B * T);
        BufRef to = linearSlot(slot, at, p + "context_block.attn.proj", B * Tc);
        BufRef pg = modulate(po, viewBytes(mx, (uint64_t)2 * d * 4), mx, B * T, d, T, ms, 1);
        BufRef tg = modulate(to, viewBytes(mc, (uint64_t)2 * d * 4), mc, B * Tc, d, Tc, ms, 1);
        img = add2(img, pg, imgRows * d);
        txt = add2(txt, tg, txtRows * d);

        BufRef xL2 = layerNormNoAffine(img, B * T, d, 1e-6f, ones, zeros);
        BufRef cL2 = layerNormNoAffine(txt, B * Tc, d, 1e-6f, ones, zeros);
        BufRef xM = modulate(xL2, viewBytes(mx, (uint64_t)4 * d * 4), viewBytes(mx, (uint64_t)3 * d * 4), B * T, d, T,
                             ms, 0);
        BufRef cM = modulate(cL2, viewBytes(mc, (uint64_t)4 * d * 4), viewBytes(mc, (uint64_t)3 * d * 4), B * Tc, d,
                             Tc, ms, 0);
        BufRef h1 = linearSlot(slot, xM, p + "x_block.mlp.fc1", B * T);
        BufRef h2 = linearSlot(slot, cM, p + "context_block.mlp.fc1", B * Tc);
        BufRef oi = linearSlot(slot, gelu(h1, imgRows * (uint64_t)4 * d), p + "x_block.mlp.fc2", B * T);
        BufRef ot = linearSlot(slot, gelu(h2, txtRows * (uint64_t)4 * d), p + "context_block.mlp.fc2", B * Tc);
        BufRef og = modulate(oi, viewBytes(mx, (uint64_t)5 * d * 4), mx, B * T, d, T, ms, 1);
        BufRef ogt = modulate(ot, viewBytes(mc, (uint64_t)5 * d * 4), mc, B * Tc, d, Tc, ms, 1);
        img = add2(img, og, imgRows * d);
        txt = add2(txt, ogt, txtRows * d);

        BufRef imgDst = allocS(imgRows * d * 4), txtDst = allocS(txtRows * d * 4);
        copyNd(imgDst, img, d, T, B, 1, 1, d, T * d, 0, 1, d, T * d, 0);
        copyNd(txtDst, txt, d, Tc, B, 1, 1, d, Tc * d, 0, 1, d, Tc * d, 0);
        G.eng.endStep();
        G.eng.waitStep();
        img = imgDst;
        txt = txtDst;
        if ((b + 1) % 8 == 0 || b + 1 == (uint32_t)c.nDouble)
            std::printf("  dit joint %d/%d\r", b + 1, c.nDouble);
    }
    std::printf("\n");
    slotLoad(misc, gDit, {"final_layer.adaLN_modulation.1.weight", "final_layer.adaLN_modulation.1.bias",
                          "final_layer.linear.weight", "final_layer.linear.bias"});
    G.eng.beginStep();
    BufRef fin = layerNormNoAffine(img, B * T, d, 1e-6f, ones, zeros);
    BufRef mod = linearSlot(misc, silu(cS, (uint64_t)B * d), "final_layer.adaLN_modulation.1", B);
    BufRef normed = modulate(fin, viewBytes(mod, (uint64_t)d * 4), mod, B * T, d, T, 2 * d, 0);
    BufRef out = linearSlot(misc, normed, "final_layer.linear", B * T);
    G.eng.endStep();
    G.eng.waitStep();
    return out;
}

// One transformer pass. `img` is [B*T, hidden] and `txt` is [B*Tc, hidden]; both are copied into
// the persistent scratch arena first, because the step arena (where the block math runs) is reset
// at every beginStep and the activations have to survive across the 57 block submissions.
// `temb` is [B, hidden]. Returns the velocity field tokens [B*T, patch*patch*inCh].
BufRef ditForward(const DitCfg& c, Slot& slot, Slot& misc, const BufRef& imgIn, const BufRef& txtIn,
                  const BufRef& temb, uint32_t B, uint32_t T, uint32_t Tc, const BufRef& ones, const BufRef& zeros,
                  uint32_t gridW) {
    if (c.family == "sd3")
        return ditForwardSd3(c, slot, misc, imgIn, txtIn, temb, B, T, Tc, ones, zeros, gridW);
    const uint32_t d = (uint32_t)c.hidden, heads = (uint32_t)c.heads, hd = (uint32_t)c.headDim;
    const uint64_t imgRows = (uint64_t)B * T, txtRows = (uint64_t)B * Tc;
    const uint32_t TT = T + Tc;

    BufRef imgS = reuseStepScratch(imgRows * d * 4);
    BufRef txtS = reuseStepScratch(txtRows * d * 4);
    BufRef tembS = reuseStepScratch((uint64_t)B * d * 4);
    BufRef dbgTemb{}, dbgMod{}, dbgLn{}, dbgN{}, dbgP{}, dbgO{}, dbgAt{};
    BufRef dumpM2{}, dumpH1{}, dumpOi{}, dumpL1{}, dumpL2{}, dumpImg{}, dumpOgi{}, dumpIn{}, dumpQkv{}, dumpAi{}, dumpPo{}, dumpFin{};
    BufRef dumpSIn{}, dumpSOut{}, dumpSMod{}, dumpSXn{}, dumpSQkv{}, dumpSMlp{}, dumpSCat{}, dumpSY{}, dumpSAtt{};
    const bool dumpOn = std::getenv("INFERVK_DIT_DUMP") != nullptr;
    if (gDbg || dumpOn) {
        dbgTemb = allocS((uint64_t)B * d * 4);
        dbgMod = allocS((uint64_t)B * 6 * d * 4);
        dbgLn = allocS(imgRows * d * 4);
        dbgN = allocS(imgRows * d * 4);
        dbgP = allocS(imgRows * d * 4);
        dbgO = allocS(imgRows * d * 4);
        dbgAt = allocS(imgRows * d * 4);
    }
    if (dumpOn) {
        dumpM2 = allocS(imgRows * d * 4);
        dumpL1 = allocS(imgRows * d * 4);
        dumpL2 = allocS(imgRows * d * 4);
        dumpImg = allocS(imgRows * d * 4);
        dumpOgi = allocS(imgRows * d * 4);
        dumpIn = allocS(imgRows * d * 4);
        dumpFin = allocS(imgRows * d * 4);
        dumpQkv = allocS(imgRows * 3 * d * 4);
        dumpAi = allocS(imgRows * d * 4);
        dumpPo = allocS(imgRows * d * 4);
        dumpH1 = allocS(imgRows * (uint64_t)(4 * d) * 4);
        dumpOi = allocS(imgRows * d * 4);
        dumpSIn = allocS((uint64_t)B * TT * d * 4);
        dumpSOut = allocS((uint64_t)B * TT * d * 4);
        dumpSMod = allocS((uint64_t)B * 3 * d * 4);
        dumpSXn = allocS((uint64_t)B * TT * d * 4);
        dumpSQkv = allocS((uint64_t)B * TT * 3 * d * 4);
        dumpSMlp = allocS((uint64_t)B * TT * 4 * d * 4);
        dumpSCat = allocS((uint64_t)B * TT * 5 * d * 4);
        dumpSY = allocS((uint64_t)B * TT * d * 4);
        dumpSAtt = allocS((uint64_t)B * TT * d * 4);
    }
    G.eng.beginStep();
    copyNd(imgS, imgIn, d, T, B, 1, 1, d, T * d, 0, 1, d, T * d, 0);
    copyNd(txtS, txtIn, d, Tc, B, 1, 1, d, Tc * d, 0, 1, d, Tc * d, 0);
    siluInto(temb, (uint64_t)B * d, tembS);
    G.eng.endStep();
    G.eng.waitStep();
    BufRef img = imgS, txt = txtS;

    for (int b = 0; b < c.nDouble; b++) {
        const std::string p = "double_blocks." + std::to_string(b) + ".";
        slotLoad(slot, gDit, {p + "img_attn.qkv.weight", p + "img_attn.qkv.bias", p + "img_attn.proj.weight",
                              p + "img_attn.proj.bias", p + "img_attn.norm.query_norm.scale",
                              p + "img_attn.norm.key_norm.scale", p + "img_mlp.0.weight", p + "img_mlp.0.bias",
                              p + "img_mlp.2.weight", p + "img_mlp.2.bias", p + "img_mod.lin.weight",
                              p + "img_mod.lin.bias", p + "txt_attn.qkv.weight", p + "txt_attn.qkv.bias",
                              p + "txt_attn.proj.weight", p + "txt_attn.proj.bias",
                              p + "txt_attn.norm.query_norm.scale", p + "txt_attn.norm.key_norm.scale",
                              p + "txt_mlp.0.weight", p + "txt_mlp.0.bias", p + "txt_mlp.2.weight",
                              p + "txt_mlp.2.bias", p + "txt_mod.lin.weight", p + "txt_mod.lin.bias"});
        G.eng.beginStep();
        BufRef imgMod = linearSlot(slot, tembS, p + "img_mod.lin", B);
        BufRef txtMod = linearSlot(slot, tembS, p + "txt_mod.lin", B);
        const uint32_t ms = 6 * d;
        if (dumpOn && b == 0) copyNd(dumpIn, img, d, T, B, 1, 1, d, T * d, 0, 1, d, T * d, 0);
        // adaLN modulates a *normalised* stream: img_norm1/txt_norm1 are LayerNorms without affine
        BufRef imgL1 = layerNormNoAffine(img, B * T, d, 1e-6f, ones, zeros);
        BufRef txtL1 = layerNormNoAffine(txt, B * Tc, d, 1e-6f, ones, zeros);
        BufRef imgN = modulate(imgL1, viewBytes(imgMod, d * 4), imgMod, B * T, d, T, ms, 0);
        BufRef txtN = modulate(txtL1, viewBytes(txtMod, d * 4), txtMod, B * Tc, d, Tc, ms, 0);
        if ((gDbg || dumpOn) && b == 0) {
            copyNd(dbgTemb, tembS, (uint32_t)(B * d), 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0);
            copyNd(dbgMod, imgMod, B * ms, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0);
            copyNd(dbgLn, imgL1, d, T, B, 1, 1, d, T * d, 0, 1, d, T * d, 0);
            copyNd(dbgN, imgN, d, T, B, 1, 1, d, T * d, 0, 1, d, T * d, 0);
        }
        BufRef qkvI = linearSlot(slot, imgN, p + "img_attn.qkv", B * T);
        if (dumpOn && b == 0) copyNd(dumpQkv, qkvI, 3 * d, T, B, 1, 1, 3 * d, T * 3 * d, 0, 1, 3 * d, T * 3 * d, 0);
        BufRef qkvT = linearSlot(slot, txtN, p + "txt_attn.qkv", B * Tc);
        // qk-norm is per stream: img_attn and txt_attn carry their own RMSNorm scales, so each side
        // is normalised on its own rows before the two are interleaved into the joint sequence.
        BufRef qI = allocF(imgRows * d), kI = allocF(imgRows * d), vI = allocF(imgRows * d);
        BufRef qT = allocF(txtRows * d), kT = allocF(txtRows * d), vT = allocF(txtRows * d);
        for (int s = 0; s < 3; s++) {
            BufRef di = s == 0 ? qI : (s == 1 ? kI : vI);
            BufRef dt = s == 0 ? qT : (s == 1 ? kT : vT);
            copyNd(di, viewBytes(qkvI, (uint64_t)s * d * 4), d, T, B, 1, 1, d, T * d, 0, 1, 3 * d, T * 3 * d, 0);
            copyNd(dt, viewBytes(qkvT, (uint64_t)s * d * 4), d, Tc, B, 1, 1, d, Tc * d, 0, 1, 3 * d, Tc * 3 * d, 0);
        }
        qI = rmsNorm(qI, slotF(slot, p + "img_attn.norm.query_norm.scale"), B * T * heads, hd, 1e-6f);
        kI = rmsNorm(kI, slotF(slot, p + "img_attn.norm.key_norm.scale"), B * T * heads, hd, 1e-6f);
        qT = rmsNorm(qT, slotF(slot, p + "txt_attn.norm.query_norm.scale"), B * Tc * heads, hd, 1e-6f);
        kT = rmsNorm(kT, slotF(slot, p + "txt_attn.norm.key_norm.scale"), B * Tc * heads, hd, 1e-6f);
        for (uint32_t bb = 0; bb < B; bb++) {
            // three axes of widths ax0/ax1/ax2 in dims; axis 0 carries position 0 so it rotates by
            // zero, which is why the grid position source leaves axis 0 untouched
            const uint32_t h0 = (uint32_t)c.ax0 / 2u, h1 = (uint32_t)c.ax1 / 2u, h2 = (uint32_t)c.ax2 / 2u;
            struct {
                uint32_t n, heads, hd, nBuf, posMode, gridW, off1, off2, fd0, fd1, fd2;
                float base;
            } rp{T * heads * hd / 2, heads, hd, 1u, 1u, gridW, h0, h0 + h1, h0, h1, h2, 10000.0f};
            BufRef qv = viewBytes(qI, (uint64_t)bb * T * d * 4);
            BufRef kv = viewBytes(kI, (uint64_t)bb * T * d * 4);
            // rope_axis keeps a third binding for the Direct3D-V3 coordinate table; the grid
            // position mode never reads it, but the descriptor still has to point somewhere.
            BufRef aux = allocF(16);
            disp("rope_axis", {qv, kv, aux}, &rp, ceilDiv(rp.n, 256));
            disp("rope_axis", {kv, qv, aux}, &rp, ceilDiv(rp.n, 256));
        }
        // joint layout is [B][img T rows][txt Tc rows], so the batch stride is TT*d
        BufRef qall = allocF((uint64_t)B * TT * d);
        BufRef kall = allocF((uint64_t)B * TT * d);
        BufRef vall = allocF((uint64_t)B * TT * d);
        BufRef src3[3] = {qI, kI, vI}, dst3[3] = {qall, kall, vall};
        BufRef srx3[3] = {qT, kT, vT};
        for (int s = 0; s < 3; s++) {
            copyNd(dst3[s], src3[s], d, T, B, 1, 1, d, TT * d, 0, 1, d, T * d, 0);
            copyNd(viewBytes(dst3[s], (uint64_t)T * d * 4), srx3[s], d, Tc, B, 1, 1, d, TT * d, 0, 1, d, Tc * d, 0);
        }
        BufRef qn = qall, kn = kall;
        if (gDbg && b == 0) gAttnDumpLeft = 1;
        BufRef a = attention(qn, kn, vall, B, TT, TT, d, heads, nullptr, 0);
        BufRef ai = allocF(imgRows * d);
        BufRef at = allocF(txtRows * d);
        copyNd(ai, a, d, T, B, 1, 1, d, T * d, 0, 1, d, TT * d, 0);
        copyNd(at, viewBytes(a, (uint64_t)T * d * 4), d, Tc, B, 1, 1, d, Tc * d, 0, 1, d, TT * d, 0);
        BufRef po = linearSlot(slot, ai, p + "img_attn.proj", B * T);
        if (dumpOn && b == 0) {
            copyNd(dumpAi, ai, d, T, B, 1, 1, d, T * d, 0, 1, d, T * d, 0);
            copyNd(dumpPo, po, d, T, B, 1, 1, d, T * d, 0, 1, d, T * d, 0);
        }
        BufRef to = linearSlot(slot, at, p + "txt_attn.proj", B * Tc);
        BufRef pg = modulate(po, viewBytes(imgMod, 2 * d * 4), imgMod, B * T, d, T, ms, 1);
        BufRef tg = modulate(to, viewBytes(txtMod, 2 * d * 4), txtMod, B * Tc, d, Tc, ms, 1);
        img = add2(img, pg, imgRows * d);
        txt = add2(txt, tg, txtRows * d);
        BufRef imgL2 = layerNormNoAffine(img, B * T, d, 1e-6f, ones, zeros);
        BufRef txtL2 = layerNormNoAffine(txt, B * Tc, d, 1e-6f, ones, zeros);
        BufRef imgM2 = modulate(imgL2, viewBytes(imgMod, 4 * d * 4), viewBytes(imgMod, 3 * d * 4), B * T, d, T, ms, 0);
        BufRef txtM2 = modulate(txtL2, viewBytes(txtMod, 4 * d * 4), viewBytes(txtMod, 3 * d * 4), B * Tc, d, Tc, ms, 0);
        BufRef hi = linearSlot(slot, imgM2, p + "img_mlp.0", B * T);
        BufRef ht = linearSlot(slot, txtM2, p + "txt_mlp.0", B * Tc);
        BufRef gi = gelu(hi, imgRows * (uint64_t)(4 * d));
        BufRef gt = gelu(ht, txtRows * (uint64_t)(4 * d));
        BufRef oi = linearSlot(slot, gi, p + "img_mlp.2", B * T);
        if (dumpOn && b == 0) {
            copyNd(dumpM2, imgM2, d, T, B, 1, 1, d, T * d, 0, 1, d, T * d, 0);
            copyNd(dumpL2, imgL2, d, T, B, 1, 1, d, T * d, 0, 1, d, T * d, 0);
            copyNd(dumpImg, img, d, T, B, 1, 1, d, T * d, 0, 1, d, T * d, 0);
            copyNd(dumpL1, imgL1, d, T, B, 1, 1, d, T * d, 0, 1, d, T * d, 0);
            copyNd(dumpH1, hi, 4 * d, T, B, 1, 1, 4 * d, T * 4 * d, 0, 1, 4 * d, T * 4 * d, 0);
            copyNd(dumpOi, oi, d, T, B, 1, 1, d, T * d, 0, 1, d, T * d, 0);
        }
        BufRef ot = linearSlot(slot, gt, p + "txt_mlp.2", B * Tc);
        BufRef ogi = modulate(oi, viewBytes(imgMod, 5 * d * 4), imgMod, B * T, d, T, ms, 1);
        if (dumpOn && b == 0) copyNd(dumpOgi, ogi, d, T, B, 1, 1, d, T * d, 0, 1, d, T * d, 0);
        BufRef ogt = modulate(ot, viewBytes(txtMod, 5 * d * 4), txtMod, B * Tc, d, Tc, ms, 1);
        if (gDbg && b <= 1) {
            copyNd(dbgP, po, d, T, B, 1, 1, d, T * d, 0, 1, d, T * d, 0);
            copyNd(dbgO, oi, d, T, B, 1, 1, d, T * d, 0, 1, d, T * d, 0);
            copyNd(dbgAt, ai, d, T, B, 1, 1, d, T * d, 0, 1, d, T * d, 0);
        }
        img = add2(img, ogi, imgRows * d);
        txt = add2(txt, ogt, txtRows * d);
        // park the new activations in the scratch arena before the step arena is recycled
        copyNd(imgS, img, d, T, B, 1, 1, d, T * d, 0, 1, d, T * d, 0);
        copyNd(txtS, txt, d, Tc, B, 1, 1, d, Tc * d, 0, 1, d, Tc * d, 0);
        if (dumpOn && b == 0) copyNd(dumpFin, img, d, T, B, 1, 1, d, T * d, 0, 1, d, T * d, 0);
        G.eng.endStep();
        G.eng.waitStep();
        img = imgS;
        txt = txtS;
        if (gDbgBlocks) statTokens("double img", imgS, B * T, d);
        if (dumpOn && b == 0) {
            auto wr = [&](const char* nm, const BufRef& src, uint64_t floats) {
                std::vector<float> v((size_t)floats);
                G.eng.downloadNow(src, v.data(), v.size() * 4);
                FILE* f = std::fopen(nm, "wb");
                if (f) {
                    std::fwrite(v.data(), 4, v.size(), f);
                    std::fclose(f);
                }
                std::printf("[dump] %s  %llu floats\n", nm, (unsigned long long)floats);
            };
            wr("output/dump_l1.f32", dumpL1, imgRows * d);
            wr("output/dump_in.f32", dumpIn, imgRows * d);
            wr("output/dump_qkv.f32", dumpQkv, imgRows * 3 * d);
            wr("output/dump_ai.f32", dumpAi, imgRows * d);
            wr("output/dump_po.f32", dumpPo, imgRows * d);
            wr("output/dump_ogi.f32", dumpOgi, imgRows * d);
            wr("output/dump_fin.f32", dumpFin, imgRows * d);
            wr("output/dump_l2.f32", dumpL2, imgRows * d);
            wr("output/dump_img.f32", dumpImg, imgRows * d);
            wr("output/dump_m2.f32", dumpM2, imgRows * d);
            wr("output/dump_h1.f32", dumpH1, imgRows * (uint64_t)(4 * d));
            wr("output/dump_oi.f32", dumpOi, imgRows * d);
            wr("output/dump_mod.f32", dbgMod, (uint64_t)B * 6 * d);
            wr("output/dump_temb.f32", dbgTemb, (uint64_t)B * d);
        }
        if (gDbg && b == 0 && gAttnDumpTk) {
            // attention() stages four score rows at stride kAttnDumpMax into gAttnDump, so the
            // readback must span all four rows (not just Tk) or rows 2/3 read out of bounds and
            // print ~1e38 garbage.
            std::vector<float> row((size_t)kAttnDumpMax * 4);
            G.eng.downloadNow(gAttnDump, row.data(), row.size() * 4);
            for (int q = 0; q < 4; q++) {
                const float* s = &row[(size_t)q * kAttnDumpMax];
                float lo = 1e30f, hi = -1e30f;
                double mean = 0;
                for (uint32_t j = 0; j < gAttnDumpTk; j++) {
                    lo = std::min(lo, s[j]);
                    hi = std::max(hi, s[j]);
                    mean += s[j];
                }
                mean /= gAttnDumpTk;
                // host-side softmax of the dumped scores: if the shader's result disagrees with
                // this, the shader is at fault; if this is also degenerate, the scores are.
                double z = 0;
                std::vector<double> e((size_t)gAttnDumpTk);
                for (uint32_t j = 0; j < gAttnDumpTk; j++) {
                    e[j] = std::exp((double)s[j] - (double)hi);
                    z += e[j];
                }
                double ent = 0;
                float wmax = 0;
                for (uint32_t j = 0; j < gAttnDumpTk; j++) {
                    double w = e[j] / z;
                    if ((float)w > wmax) wmax = (float)w;
                    if (w > 1e-12) ent -= w * std::log(w);
                }
                std::printf("[dbg] b0 score q%d: min %8.3f max %8.3f mean %8.3f | host softmax max %.4f entropy "
                            "%.2f/%.2f\n",
                            q, lo, hi, mean, wmax, ent, std::log((double)gAttnDumpTk));
            }
        }
        if (gDbg && b <= 1) {
            char tg[64];
            std::snprintf(tg, sizeof tg, "  b%d attn_out", b);
            statTokens(tg, dbgAt, B * T, d);
            std::snprintf(tg, sizeof tg, "  b%d attn_proj", b);
            statTokens(tg, dbgP, B * T, d);
            std::snprintf(tg, sizeof tg, "  b%d mlp_out", b);
            statTokens(tg, dbgO, B * T, d);
        }
        if (gDbg && b == 0) {
            statBuf("  b0 temb", dbgTemb, (uint64_t)B * d);
            statBuf("  b0 imgMod", dbgMod, (uint64_t)B * 6 * d);
            statTokens("  b0 layernorm", dbgLn, B * T, d);
            statTokens("  b0 modulated", dbgN, B * T, d);
            // adaLN chunk census: the six [B, d] slices of img_mod.lin, so the shift/scale/gate
            // order and their magnitudes can be read off directly
            std::vector<float> mv((size_t)B * 6 * d);
            G.eng.downloadNow(dbgMod, mv.data(), mv.size() * 4);
            for (int k = 0; k < 6; k++) {
                double s1 = 0, s2 = 0;
                for (uint32_t r = 0; r < d; r++) {  // batch 0
                    float x = mv[(size_t)k * d + r];
                    s1 += x;
                    s2 += (double)x * x;
                }
                double n = (double)d;
                std::printf("[dbg]   img_mod chunk %d  mean %+7.4f std %7.4f\n", k, s1 / n,
                            std::sqrt(std::max(0.0, s2 / n - (s1 / n) * (s1 / n))));
            }
        }
        if ((b + 1) % 5 == 0 || b + 1 == c.nDouble) std::printf("  dit double %d/%d\r", b + 1, c.nDouble);
    }

    // single blocks: both streams concatenated into one sequence
    for (int b = 0; b < c.nSingle; b++) {
        const std::string p = "single_blocks." + std::to_string(b) + ".";
        slotLoad(slot, gDit, {p + "linear1.weight", p + "linear1.bias", p + "linear2.weight", p + "linear2.bias",
                              p + "modulation.lin.weight", p + "modulation.lin.bias", p + "norm.query_norm.scale",
                              p + "norm.key_norm.scale"});
        G.eng.beginStep();
        BufRef x = allocF((uint64_t)B * TT * d);
        copyNd(x, img, d, T, B, 1, 1, d, TT * d, 0, 1, d, T * d, 0);
        copyNd(viewBytes(x, (uint64_t)T * d * 4), txt, d, Tc, B, 1, 1, d, TT * d, 0, 1, d, Tc * d, 0);
        BufRef mod = linearSlot(slot, tembS, p + "modulation.lin", B);
        if (dumpOn && b == 0) {
            copyNd(dumpSIn, x, d, TT, B, 1, 1, d, TT * d, 0, 1, d, TT * d, 0);
            copyNd(dumpSMod, mod, (uint32_t)(B * 3 * d), 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0);
        }
        BufRef xL = layerNormNoAffine(x, B * TT, d, 1e-6f, ones, zeros);
        BufRef xn = modulate(xL, viewBytes(mod, d * 4), mod, B * TT, d, TT, 3 * d, 0);
        BufRef qkv = linearSlot(slot, xn, p + "linear1", B * TT, true, 0);
        BufRef mlp = linearSlot(slot, xn, p + "linear1", B * TT, true, 3 * d);
        if (dumpOn && b == 0) {
            copyNd(dumpSXn, xn, d, TT, B, 1, 1, d, TT * d, 0, 1, d, TT * d, 0);
            copyNd(dumpSQkv, qkv, 3 * d, TT, B, 1, 1, 3 * d, TT * 3 * d, 0, 1, 7 * d, TT * 7 * d, 0);
            copyNd(dumpSMlp, mlp, 4 * d, TT, B, 1, 1, 4 * d, TT * 4 * d, 0, 1, 4 * d, TT * 4 * d, 0);
        }
        BufRef q = allocF((uint64_t)B * TT * d);
        BufRef k = allocF((uint64_t)B * TT * d);
        BufRef v = allocF((uint64_t)B * TT * d);
        for (int s = 0; s < 3; s++) {
            BufRef dst = s == 0 ? q : (s == 1 ? k : v);
            // linear1 emits 7*d columns (3*d qkv + 4*d mlp) in one go, so the source row pitch
            // is 7*d. Striding it by 3*d gathered a contiguous run of the first three rows
            // instead of the q/k/v columns of every row.
            copyNd(dst, viewBytes(qkv, (uint64_t)s * d * 4), d, TT, B, 1, 1, d, TT * d, 0, 1, 7 * d, TT * 7 * d, 0);
        }
        BufRef qn = rmsNorm(q, slotF(slot, p + "norm.query_norm.scale"), B * TT * heads, hd, 1e-6f);
        BufRef kn = rmsNorm(k, slotF(slot, p + "norm.key_norm.scale"), B * TT * heads, hd, 1e-6f);
        for (uint32_t bb = 0; bb < B; bb++) {
            const uint32_t h0 = (uint32_t)c.ax0 / 2u, h1 = (uint32_t)c.ax1 / 2u, h2 = (uint32_t)c.ax2 / 2u;
            struct {
                uint32_t n, heads, hd, nBuf, posMode, gridW, off1, off2, fd0, fd1, fd2;
                float base;
            } rp{T * heads * hd / 2, heads, hd, 1u, 1u, gridW, h0, h0 + h1, h0, h1, h2, 10000.0f};
            BufRef qv = viewBytes(qn, (uint64_t)bb * TT * d * 4);
            BufRef kv = viewBytes(kn, (uint64_t)bb * TT * d * 4);
            BufRef aux = allocF(16);  // unused in grid mode, but rope_axis declares three bindings
            disp("rope_axis", {qv, kv, aux}, &rp, ceilDiv(rp.n, 256));
            disp("rope_axis", {kv, qv, aux}, &rp, ceilDiv(rp.n, 256));
        }
        BufRef a = attention(qn, kn, v, B, TT, TT, d, heads, nullptr, 0);
        BufRef gm = gelu(mlp, (uint64_t)B * TT * (uint64_t)(4 * d));
        BufRef cat = allocF((uint64_t)B * TT * (uint64_t)(5 * d));
        // cat is [TT][5*d]: attn in the first d columns, gelu(mlp) in the next 4*d. Both halves
        // are strided by 5*d on the destination -- writing them with a stride of d packed the
        // attention output over the MLP half and fed linear2 scrambled data in all 38 blocks.
        copyNd(cat, a, d, TT, B, 1, 1, 5 * d, TT * 5 * d, 0, 1, d, TT * d, 0);
        copyNd(viewBytes(cat, (uint64_t)d * 4), gm, 4 * d, TT, B, 1, 1, 5 * d, TT * 5 * d, 0, 1, 4 * d,
               TT * 4 * d, 0);
        if (dumpOn && b == 0) {
            copyNd(dumpSCat, cat, 5 * d, TT, B, 1, 1, 5 * d, TT * 5 * d, 0, 1, 5 * d, TT * 5 * d, 0);
            copyNd(dumpSAtt, a, d, TT, B, 1, 1, d, TT * d, 0, 1, d, TT * d, 0);
        }
        BufRef y = linearSlot(slot, cat, p + "linear2", B * TT);
        if (dumpOn && b == 0) copyNd(dumpSY, y, d, TT, B, 1, 1, d, TT * d, 0, 1, d, TT * d, 0);
        BufRef yg = modulate(y, viewBytes(mod, 2 * d * 4), mod, B * TT, d, TT, 3 * d, 1);
        BufRef xo = add2(x, yg, (uint64_t)B * TT * d);
        copyNd(imgS, xo, d, T, B, 1, 1, d, T * d, 0, 1, d, TT * d, 0);
        copyNd(txtS, viewBytes(xo, (uint64_t)T * d * 4), d, Tc, B, 1, 1, d, Tc * d, 0, 1, d, TT * d, 0);
        if (dumpOn && b == 0) copyNd(dumpSOut, xo, d, TT, B, 1, 1, d, TT * d, 0, 1, d, TT * d, 0);
        G.eng.endStep();
        G.eng.waitStep();
        img = imgS;
        txt = txtS;
        if (gDbgBlocks) statTokens("single img", imgS, B * T, d);
        if (dumpOn && b == 0) {
            auto wr2 = [&](const char* nm, const BufRef& src, uint64_t floats) {
                std::vector<float> v((size_t)floats);
                G.eng.downloadNow(src, v.data(), v.size() * 4);
                FILE* f = std::fopen(nm, "wb");
                if (f) { std::fwrite(v.data(), 4, v.size(), f); std::fclose(f); }
                std::printf("[dump] %s  %llu floats\n", nm, (unsigned long long)floats);
            };
            wr2("output/dump_sin.f32", dumpSIn, (uint64_t)B * TT * d);
            wr2("output/dump_sout.f32", dumpSOut, (uint64_t)B * TT * d);
            wr2("output/dump_smod.f32", dumpSMod, (uint64_t)B * 3 * d);
            wr2("output/dump_sxn.f32", dumpSXn, (uint64_t)B * TT * d);
            wr2("output/dump_sqkv.f32", dumpSQkv, (uint64_t)B * TT * 3 * d);
            wr2("output/dump_smlp.f32", dumpSMlp, (uint64_t)B * TT * 4 * d);
            wr2("output/dump_scat.f32", dumpSCat, (uint64_t)B * TT * 5 * d);
            wr2("output/dump_sy.f32", dumpSY, (uint64_t)B * TT * d);
            wr2("output/dump_satt.f32", dumpSAtt, (uint64_t)B * TT * d);
        }
        if ((b + 1) % 10 == 0 || b + 1 == c.nSingle) std::printf("  dit single %d/%d\r", b + 1, c.nSingle);
    }
    std::printf("\n");

    slotLoad(misc, gDit, {"final_layer.adaLN_modulation.1.weight", "final_layer.adaLN_modulation.1.bias",
                          "final_layer.linear.weight", "final_layer.linear.bias"});
    G.eng.beginStep();
    BufRef mod = linearSlot(misc, tembS, "final_layer.adaLN_modulation.1", B);
    BufRef outL = layerNormNoAffine(img, B * T, d, 1e-6f, ones, zeros);
    BufRef outN = modulate(outL, viewBytes(mod, d * 4), mod, B * T, d, T, 2 * d, 0);
    BufRef y = linearSlot(misc, outN, "final_layer.linear", B * T);
    G.eng.endStep();
    G.eng.waitStep();
    return y;
}

// ================================================================ run

RunResult run(const GenParams& p, const std::string& ditPath, const std::string& t5Path, const std::string& t5Tok,
              const std::string& clipPath, const std::string& clipTok, const std::string& aePath,
              const ProgressFn& onProgress) {
    RunResult res;
    auto tStart = Clock::now();
    gRes = ResidentWeights();
    try {
        uint32_t W = p.width, H = p.heightOrWidth();
        if (W % 16 || H % 16) fail("canvas must be a multiple of 16 for a patch-2 DiT");

        Probe pr;
        std::string err;
        if (!probeDit(shardSet(ditPath), pr, err)) fail(err);
        if (pr.family != "flux" && pr.family != "sd3")
            fail("unsupported DiT family: " + pr.family);
        if (!openSource(gDit, ditPath, err, "DiT")) fail(err);
        if (!openSource(gT5, t5Path, err, "T5")) fail(err);
        if (!openSource(gClip, clipPath, err, "CLIP-L")) fail(err);

        DitCfg cfg;
        cfg.family = pr.family;
        cfg.hidden = pr.hidden;
        cfg.heads = pr.heads;
        cfg.headDim = pr.headDim;
        cfg.inCh = pr.inChannels;
        cfg.patch = pr.patch;
        cfg.ctxDim = pr.ctxDim;
        cfg.ctxTokens = pr.ctxTokens;
        cfg.nDouble = pr.doubleBlocks;
        cfg.nSingle = pr.singleBlocks;
        cfg.guidance = pr.guidanceEmbed;
        std::printf("dit: %s, %d double + %d single blocks, hidden %d, %d heads x %d, %.1f GB weights\n",
                    cfg.family.c_str(), cfg.nDouble, cfg.nSingle, cfg.hidden, cfg.heads, cfg.headDim,
                    pr.weightBytes / 1073741824.0);

        if (!ofc::sdxl::ensureDevice(p.spvDir, err)) fail(err);

        // A quantised DiT is loaded into VRAM up front, as much of it as fits; the rest streams
        // per block. The original fp8 shards keep the plain streaming path.
        //
        // Activations stay device-local by default. Host-visible pools are not free here: this
        // driver counts them against the same budget, and 2.5 GB of them cost 1.7 GB of
        // device-local memory (6.06 -> 4.31 GB measured), which is exactly the trade the W4
        // weights cannot afford. INFERVK_FLUX_HOST_ACT=1 restores the old host-RAM behaviour.
        const bool forceStream = std::getenv("INFERVK_FLUX_STREAM") != nullptr;
        const bool quant = quantizedDit(gDit);
        bool resident = quant && !forceStream;
        bool hostAct = std::getenv("INFERVK_FLUX_HOST_ACT") != nullptr;
        uint64_t stepMB = p.stepMb ? p.stepMb : 1536;
        uint64_t scratchMB = p.scratchMb ? p.scratchMb : 1024;
        G.eng.initArenas(stepMB << 20, scratchMB << 20, hostAct);
        gStepScratch.clear();  // a new run gets a fresh scratch arena; old BufRefs are stale
        ofc::sdxl::resetParamArena(768ull << 20, hostAct);
        // How much of the checkpoint may go resident. The reported heap (7936 MB) is not what the
        // driver hands out: three separate probes put the ceiling at ~6.0-6.2 GB, because the
        // desktop, the staging rings and every host-visible pool are charged against the same
        // budget. Leave 1.5 GB of headroom on top of the arenas already allocated, so a later
        // download staging or slot growth cannot fail.
        uint64_t usable = G.eng.deviceLocalMb() > 1536 ? (G.eng.deviceLocalMb() - 1536) << 20 : 0;
        uint64_t arenaBytes = (stepMB + scratchMB + 768) << 20;
        uint64_t poolCap = usable > arenaBytes + (512ull << 20) ? usable - arenaBytes - (512ull << 20) : 0;
        if (resident && !loadResidentWeights(gDit, poolCap)) {
            std::printf("[resident] no usable device-local room for the W4A16 weights; "
                        "streaming every block\n");
            resident = false;
        }

        // The biggest block decides the weight-slot size. The slot is shared with the T5 stack
        // (its encoder block runs ~184 MB of fp8 weights, slightly more than a Flux double block),
        // so both sources are measured — sizing on the DiT alone left T5 one MB short.
        uint64_t blockBytes = resident ? (256ull << 20) : 0;
        if (!resident) blockBytes = std::max(biggestBlock(gDit), biggestBlock(gT5));
        Slot slot, miscIn, miscOut, miscFin;
        slotInit(slot, blockBytes);
        slotInit(miscIn, 96ull << 20);
        slotInit(miscOut, 64ull << 20);
        slotInit(miscFin, 48ull << 20);

        const uint32_t Hl = H / 8, Wl = W / 8;
        const uint32_t T = (Hl / cfg.patch) * (Wl / cfg.patch);
        const uint32_t Tc = (uint32_t)cfg.ctxTokens;
        const bool useCfg = p.cfg > 1.0f;
        const uint32_t B = useCfg ? 2u : 1u;

        // ---- CLIP pooled vectors. Flux uses CLIP-L alone; SD3 concatenates CLIP-L (768) and CLIP-G
        // (1280) into the 2048-wide y_embedder input.
        const bool sd3 = cfg.family == "sd3";
        report(onProgress, Progress::Kind::Encode, 0, 0, 0.02, 0.0, "encoding prompt (clip-l)");
        Params clipPar;
        ClipCfg clipCfg;
        clipLoad(clipCfg, clipPar);
        ClipCfg clipGCfg;
        clipGCfg.layers = 32;
        clipGCfg.d = 1280;
        clipGCfg.heads = 20;
        clipGCfg.ffn = 5120;
        std::vector<float> pooledC, pooledU, pooledGC, pooledGU;
        {
            std::vector<int> ids;
            std::vector<float> ctx = clipEncode(clipCfg, clipTok, p.prompt, clipPar, pooledC, ids);
            statLine("clip pooled", pooledC);
            (void)ctx;
            if (sd3) {
                std::vector<int> gids;
                std::vector<float> gctx = clipEncodeStream(clipGCfg, clipTok, p.prompt, slot, gClip, pooledGC, gids);
                statLine("clip-g pooled", pooledGC);
                (void)gctx;
            }
            if (useCfg) {
                std::vector<int> idu;
                std::vector<float> c2 = clipEncode(clipCfg, clipTok, p.negative, clipPar, pooledU, idu);
                (void)c2;
                if (sd3) {
                    std::vector<int> gidu;
                    std::vector<float> g2 = clipEncodeStream(clipGCfg, clipTok, p.negative, slot, gClip, pooledGU, gidu);
                    (void)g2;
                }
            }
        }
        if (sd3) {
            pooledC.insert(pooledC.end(), pooledGC.begin(), pooledGC.end());
            if (useCfg) pooledU.insert(pooledU.end(), pooledGU.begin(), pooledGU.end());
        }

        // ---- T5 token stream
        report(onProgress, Progress::Kind::Encode, 0, 0, 0.08, 0.0, "encoding prompt (t5-xxl)");
        T5Cfg t5cfg;
        t5cfg.tokens = (int)Tc;
        std::vector<int> t5ids;
        std::vector<float> txtC = t5Encode(t5cfg, t5Tok, p.prompt, slot, t5ids);
        std::vector<float> txtU;
        statLine("t5 out", txtC);
        if (useCfg) txtU = t5Encode(t5cfg, t5Tok, p.negative, slot, t5ids);

        // ---- conditioning in the scratch arena
        const uint32_t pooledDim = sd3 ? 2048 : 768;
        BufRef txtBuf = allocS((uint64_t)B * Tc * cfg.hidden * 4);
        BufRef pooledBuf = allocS((uint64_t)B * pooledDim * 4);
        BufRef tembBuf = allocS((uint64_t)B * cfg.hidden * 4);
        BufRef tvecBuf = allocS(256 * 4), gvecBuf = allocS(256 * 4);
        BufRef posBuf{};
        if (sd3) {
            // learned absolute positions, [1, 36864, hidden]; only the first T rows are used
            std::vector<float> pos = readF32(gDit, "pos_embed");
            if (pos.size() < (size_t)T * cfg.hidden) fail("SD3 pos_embed is shorter than the token grid");
            posBuf = allocS((uint64_t)T * cfg.hidden * 4);
            G.eng.uploadNow(posBuf, pos.data(), (uint64_t)T * cfg.hidden * 4);
        }
        {
            std::vector<float> t((size_t)B * Tc * cfg.hidden), pl((size_t)B * pooledDim);
            for (uint32_t b = 0; b < B; b++) {
                const std::vector<float>& src = (b == 0) ? txtC : txtU;
                std::memcpy(&t[(size_t)b * Tc * cfg.hidden], src.data(), (size_t)Tc * cfg.hidden * 4);
                const std::vector<float>& ps = (b == 0) ? pooledC : pooledU;
                std::memcpy(&pl[(size_t)b * 768], ps.data(), 768 * 4);
            }
            G.eng.uploadNow(txtBuf, t.data(), t.size() * 4);
            G.eng.uploadNow(pooledBuf, pl.data(), pl.size() * 4);
        }
        G.eng.flushUploads();

        // ---- non-block weights: input projections, conditioning embedders, final layer
        if (sd3) {
            slotLoad(miscIn, gDit, {"x_embedder.proj.weight", "x_embedder.proj.bias",
                                    "context_embedder.weight", "context_embedder.bias",
                                    "t_embedder.mlp.0.weight", "t_embedder.mlp.0.bias",
                                    "t_embedder.mlp.2.weight", "t_embedder.mlp.2.bias",
                                    "y_embedder.mlp.0.weight", "y_embedder.mlp.0.bias",
                                    "y_embedder.mlp.2.weight", "y_embedder.mlp.2.bias"});
        } else {
            slotLoad(miscIn, gDit, {"img_in.weight", "img_in.bias", "txt_in.weight", "txt_in.bias",
                                    "time_in.in_layer.weight", "time_in.in_layer.bias", "time_in.out_layer.weight",
                                    "time_in.out_layer.bias", "vector_in.in_layer.weight", "vector_in.in_layer.bias",
                                    "vector_in.out_layer.weight", "vector_in.out_layer.bias"});
            if (cfg.guidance)
                slotLoad(miscOut, gDit, {"guidance_in.in_layer.weight", "guidance_in.in_layer.bias",
                                         "guidance_in.out_layer.weight", "guidance_in.out_layer.bias"});
        }
        BufRef ones = allocS(4096 * 4), zeros = allocS(4096 * 4);
        {
            std::vector<float> o(4096, 1.0f), z(4096, 0.0f);
            G.eng.uploadNow(ones, o.data(), o.size() * 4);
            G.eng.uploadNow(zeros, z.data(), z.size() * 4);
        }

        // ---- rectified-flow schedule (shifted, terminal sigma 0)
        const int steps = std::max(1, p.steps);
        std::vector<float> sigmas(steps + 1);
        // Flux derives the shift from the token count and step count (sampling.py:compute_empirical_mu);
        // SD3 uses a fixed shift. --flow-shift overrides both.
        float shift = p.flowShift;
        if (shift <= 0.0f) {
            if (cfg.family == "flux") {
                double seq = (double)T, mu;
                const double a1 = 8.73809524e-05, b1 = 1.89833333, a2 = 0.00016927, b2 = 0.45666666;
                if (seq > 4300.0) {
                    mu = a2 * seq + b2;
                } else {
                    double m200 = a2 * seq + b2, m10 = a1 * seq + b1;
                    double a = (m200 - m10) / 190.0, b = m200 - 200.0 * a;
                    mu = a * steps + b;
                }
                shift = (float)std::exp(mu);
            } else {
                shift = 3.0f;
            }
        }
        for (int i = 0; i <= steps; i++) {
            float s = 1.0f - (float)i / (float)steps;
            sigmas[i] = shift * s / (1.0f + (shift - 1.0f) * s);
        }
        sigmas[steps] = 0.0f;
        std::printf("sigma schedule: shift %.2f over %d steps\n", shift, steps);

        std::mt19937 rng(p.seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> lat((size_t)cfg.inCh * Hl * Wl);
        for (auto& v : lat) v = nd(rng);
        std::vector<float> latB((size_t)B * lat.size());
        for (uint32_t b = 0; b < B; b++) std::memcpy(&latB[(size_t)b * lat.size()], lat.data(), lat.size() * 4);

        BufRef patchBuf = allocS((uint64_t)B * T * cfg.inCh * cfg.patch * cfg.patch * 4);
        BufRef imgTokS = allocS((uint64_t)B * T * cfg.hidden * 4);
        BufRef txtTokS = allocS((uint64_t)B * Tc * cfg.hidden * 4);

        auto modelEval = [&](float sigma) -> std::vector<float> {
            {
                std::vector<float> tok;
                patchify(latB, (int)B, (int)Hl, (int)Wl, cfg.inCh, cfg.patch, tok);
                G.eng.uploadNow(patchBuf, tok.data(), tok.size() * 4);
                // Flux feeds the sigma in units of 1000 to time_in (diffusers does
                // `timestep * 1000`, BFL does the same through timestep_embedding's time_factor);
                // guidance_in takes the guidance scale in the same units.
                std::vector<float> tvec = timestepEmbed(sigma * 1000.0f, 256);
                std::vector<float> gvec = timestepEmbed(p.guidance * 1000.0f, 256);
                G.eng.uploadNow(tvecBuf, tvec.data(), 256 * 4);
                G.eng.uploadNow(gvecBuf, gvec.data(), 256 * 4);
            }
            // conditioning embeddings + input projections
            G.eng.beginStep();
            BufRef t1{}, t2{}, v1{}, v2{}, g2{}, temb{}, imgTok{}, txtTok{};
            if (sd3) {
                BufRef te = linearSlot(miscIn, tvecBuf, "t_embedder.mlp.0", 1);
                BufRef te2 = linearSlot(miscIn, silu(te, cfg.hidden), "t_embedder.mlp.2", 1);
                BufRef ye = linearSlot(miscIn, pooledBuf, "y_embedder.mlp.0", B);
                BufRef ye2 = linearSlot(miscIn, silu(ye, (uint64_t)B * cfg.hidden), "y_embedder.mlp.2", B);
                BufRef tb2 = allocF((uint64_t)B * cfg.hidden);
                copyNd(tb2, te2, cfg.hidden, B, 1, 1, 1, cfg.hidden, 0, 0, 1, 0, 0, 0);
                temb = add2(tb2, ye2, (uint64_t)B * cfg.hidden);
                BufRef posB = allocF((uint64_t)B * T * cfg.hidden);
                copyNd(posB, posBuf, cfg.hidden, T, B, 1, 1, cfg.hidden, T * cfg.hidden, 0, 1, cfg.hidden, 0, 0, 0);
                imgTok = linearSlot(miscIn, patchBuf, "x_embedder.proj", B * T);
                imgTok = add2(imgTok, posB, (uint64_t)B * T * cfg.hidden);
                txtTok = linearSlot(miscIn, txtBuf, "context_embedder", B * Tc);
            } else {
                t1 = linearSlot(miscIn, tvecBuf, "time_in.in_layer", 1);
                t2 = linearSlot(miscIn, silu(t1, cfg.hidden), "time_in.out_layer", 1);
                BufRef sum = t2;
                if (cfg.guidance) {
                    BufRef g1 = linearSlot(miscOut, gvecBuf, "guidance_in.in_layer", 1);
                    g2 = linearSlot(miscOut, silu(g1, cfg.hidden), "guidance_in.out_layer", 1);
                    sum = add2(sum, g2, cfg.hidden);
                }
                v1 = linearSlot(miscIn, pooledBuf, "vector_in.in_layer", B);
                v2 = linearSlot(miscIn, silu(v1, (uint64_t)B * cfg.hidden), "vector_in.out_layer", B);
                // one timestep row broadcast to both CFG branches
                BufRef tb2 = allocF((uint64_t)B * cfg.hidden);
                copyNd(tb2, sum, cfg.hidden, B, 1, 1, 1, cfg.hidden, 0, 0, 1, 0, 0, 0);
                temb = add2(tb2, v2, (uint64_t)B * cfg.hidden);
                imgTok = linearSlot(miscIn, patchBuf, "img_in", B * T);
                txtTok = linearSlot(miscIn, txtBuf, "txt_in", B * Tc);
            }
            copyNd(tembBuf, temb, cfg.hidden, B, 1, 1, 1, cfg.hidden, 0, 0, 1, cfg.hidden, 0, 0);
            copyNd(imgTokS, imgTok, cfg.hidden, T, B, 1, 1, cfg.hidden, T * cfg.hidden, 0, 1, cfg.hidden,
                   T * cfg.hidden, 0);
            copyNd(txtTokS, txtTok, cfg.hidden, Tc, B, 1, 1, cfg.hidden, Tc * cfg.hidden, 0, 1, cfg.hidden,
                   Tc * cfg.hidden, 0);
            G.eng.endStep();
            G.eng.waitStep();

            if (std::getenv("INFERVK_DUMP_COND")) {
                auto dw = [&](const char* nm, const BufRef& src, uint64_t n) {
                    std::vector<float> v((size_t)n);
                    G.eng.downloadNow(src, v.data(), v.size() * 4);
                    FILE* f = std::fopen(nm, "wb");
                    if (f) {
                        std::fwrite(v.data(), 4, v.size(), f);
                        std::fclose(f);
                    }
                    double m = 0, s = 0;
                    for (float x : v) {
                        m += x;
                        s += (double)x * x;
                    }
                    m /= (double)n;
                    std::printf("[cond] %-12s n=%-6llu mean %+9.4f std %9.4f\n", nm, (unsigned long long)n, m,
                                std::sqrt(std::max(0.0, s / (double)n - m * m)));
                };
                if (!sd3) {
                    dw("output/cond_t1.f32", t1, cfg.hidden);
                    dw("output/cond_t2.f32", t2, cfg.hidden);
                    dw("output/cond_v1.f32", v1, (uint64_t)B * cfg.hidden);
                    dw("output/cond_v2.f32", v2, (uint64_t)B * cfg.hidden);
                    if (cfg.guidance) dw("output/cond_g2.f32", g2, cfg.hidden);
                }
                dw("output/cond_temb.f32", temb, (uint64_t)B * cfg.hidden);
                dw("output/cond_pooled.f32", pooledBuf, (uint64_t)B * pooledDim);
                dw("output/cond_tvec.f32", tvecBuf, 256);
                dw("output/cond_imgtok.f32", imgTokS, (uint64_t)B * T * cfg.hidden);
                dw("output/cond_txttok.f32", txtTokS, (uint64_t)B * Tc * cfg.hidden);
            }

            BufRef out = ditForward(cfg, slot, miscFin, imgTokS, txtTokS, tembBuf, B, T, Tc, ones, zeros,
                                    Wl / cfg.patch);
            std::vector<float> vel((size_t)B * T * cfg.inCh * cfg.patch * cfg.patch);
            G.eng.downloadNow(out, vel.data(), vel.size() * 4);
            std::vector<float> velLat;
            unpatchify(vel, (int)B, (int)Hl, (int)Wl, cfg.inCh, cfg.patch, velLat);
            if (gDbg) {
                // token-space smoothness of the raw [T, patch*patch*inCh] velocity: neighbouring
                // grid cells should predict similar velocities. If this is smooth but velLat is
                // white, the token->pixel mapping is what scrambles the field.
                const uint32_t per = (uint32_t)(cfg.inCh * cfg.patch * cfg.patch);
                double s1 = 0, s2 = 0, df = 0;
                for (size_t k = 0; k < vel.size(); k++) {
                    s1 += vel[k];
                    s2 += (double)vel[k] * vel[k];
                }
                size_t nd = 0;
                for (uint32_t t = 0; t + 1 < T; t++)
                    for (uint32_t k = 0; k < per; k++) {
                        df += std::fabs(vel[(size_t)(t + 1) * per + k] - vel[(size_t)t * per + k]);
                        nd++;
                    }
                double n = (double)vel.size();
                double sd = std::sqrt(std::max(0.0, s2 / n - (s1 / n) * (s1 / n)));
                std::printf("[dbg] vel tokens  std %.4f  |d(t+1)|/std %.4f\n", sd, (df / (double)nd) / sd);
            }
            if (gDbg) {
                double s1 = 0, s2 = 0, dxs = 0;
                float lo = 1e30f, hi = -1e30f;
                for (float v : velLat) {
                    s1 += v;
                    s2 += (double)v * v;
                    lo = std::min(lo, v);
                    hi = std::max(hi, v);
                }
                size_t ndx = 0;
                for (uint32_t c = 0; c < (uint32_t)cfg.inCh; c++)
                    for (uint32_t y = 0; y < Hl; y++)
                        for (uint32_t x = 0; x + 1 < Wl; x++) {
                            size_t k = ((size_t)c * Hl + y) * Wl + x;
                            dxs += std::fabs(velLat[k + 1] - velLat[k]);
                            ndx++;
                        }
                double n = (double)velLat.size();
                double sd = std::sqrt(s2 / n - (s1 / n) * (s1 / n));
                // flow matching: at sigma -> 0 the velocity must approach -x (predicting the clean
                // image), so corr(v, x) -> -1. A correlation near 0 means the model ignores the latent.
                double mx = 0, my = 0;
                for (size_t k = 0; k < velLat.size(); k++) mx += latB[k];
                mx /= (double)velLat.size();
                for (float v : velLat) my += v;
                my /= n;
                double cxy = 0, cxx = 0, cyy = 0;
                for (size_t k = 0; k < velLat.size(); k++) {
                    double dx = latB[k] - mx, dy = velLat[k] - my;
                    cxy += dx * dy;
                    cxx += dx * dx;
                    cyy += dy * dy;
                }
                double corr = (cxx > 0 && cyy > 0) ? cxy / std::sqrt(cxx * cyy) : 0.0;
                std::printf("[dbg] vel mean %.4f std %.4f min %.3f max %.3f  |dx|/std %.4f  corr(v,x) %+.3f\n",
                            s1 / n, sd, lo, hi, (dxs / (double)ndx) / sd, corr);
            }
            return velLat;
        };

        for (int i = 0; i < steps; i++) {
            if (p.shouldCancel && p.shouldCancel()) fail("cancelled");
            auto t0 = Clock::now();
            float s0 = sigmas[i], s1 = sigmas[i + 1];
            std::vector<float> vel = modelEval(s0);
            std::vector<float> v(lat.size());
            if (useCfg) {
                for (size_t k = 0; k < v.size(); k++) {
                    float u = vel[k], cnd = vel[k + v.size()];
                    v[k] = u + p.cfg * (cnd - u);
                }
            } else {
                std::memcpy(v.data(), vel.data(), v.size() * 4);
            }
            for (size_t k = 0; k < v.size(); k++) lat[k] += (s1 - s0) * v[k];
            for (uint32_t b = 0; b < B; b++) std::memcpy(&latB[(size_t)b * lat.size()], lat.data(), lat.size() * 4);
            double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            std::printf("step %d/%d  sigma %.3f  %.0f ms\n", i + 1, steps, s0, ms);
            report(onProgress, Progress::Kind::Step, i + 1, steps, 0.1 + 0.75 * (i + 1) / steps, ms, "sampling");
            res.secPerStep = ms / 1000.0;
        }
        res.steps = steps;

        if (gDbg) {
            if (const char* lp = std::getenv("INFERVK_LATENT_OUT")) {
                FILE* f = std::fopen(lp, "wb");
                if (f) {
                    std::fwrite(lat.data(), 4, lat.size(), f);
                    std::fclose(f);
                    std::printf("[dbg] latent -> %s  (%u x %u x %u)\n", lp, cfg.inCh, Hl, Wl);
                }
            }
            // latent sanity: a real image latent is unit-scale and spatially smooth (|dx| << std)
            double s1 = 0, s2 = 0, dx = 0;
            size_t nd = 0;
            for (uint32_t c = 0; c < (uint32_t)cfg.inCh; c++)
                for (uint32_t y = 0; y < Hl; y++)
                    for (uint32_t x = 0; x + 1 < Wl; x++) {
                        size_t k = ((size_t)c * Hl + y) * Wl + x;
                        s1 += lat[k];
                        s2 += (double)lat[k] * lat[k];
                        dx += std::fabs(lat[k + 1] - lat[k]);
                        nd++;
                    }
            double n = (double)((size_t)cfg.inCh * Hl * Wl);
            std::printf("[dbg] latent mean %.4f std %.4f  |dx| %.4f (ratio %.3f)\n", s1 / (double)nd,
                        std::sqrt(s2 / n - (s1 / n) * (s1 / n)), dx / (double)nd, (dx / (double)nd) / std::sqrt(s2 / n));
        }

        // OFCL container with the real latent width, so `--decode` can re-decode it without
        // re-running the sampler (and without the extra scratch a debug dump would need).
        if (const char* lp = std::getenv("INFERVK_LATENT_OFCL")) {
            if (FILE* f = std::fopen(lp, "wb")) {
                uint32_t dims[3] = {(uint32_t)cfg.inCh, Hl, Wl};
                std::fwrite("OFCL", 1, 4, f);
                std::fwrite(dims, 4, 3, f);
                std::fwrite(lat.data(), 4, lat.size(), f);
                std::fclose(f);
                std::printf("[dbg] OFCL latent -> %s (%u x %u x %u)\n", lp, cfg.inCh, Hl, Wl);
            }
        }
        if (p.shouldCancel && p.shouldCancel()) fail("cancelled");
        if (gRes.active) {
            // The sampler is done with the DiT. Hand VRAM back before the VAE asks for its
            // own ~3 GB step arena; the host-side latent vectors are unaffected.
            releaseResident();
        }
        report(onProgress, Progress::Kind::Decode, steps, steps, 0.88, 0.0, "vae decode");
        auto tD0 = Clock::now();
        GenParams pp = p;
        pp.models.vae = aePath;
        std::vector<float> img = ofc::sdxl::vaeDecodeLatent(pp, lat, Hl, Wl, (uint32_t)cfg.inCh,
                                                            p.vaeScale > 0 ? p.vaeScale : 0.3611f,
                                                            p.vaeShift > 0 ? p.vaeShift : 0.1159f);
        res.vaeMs = std::chrono::duration<double, std::milli>(Clock::now() - tD0).count();
        std::string info = p.infoOut ? ofc::sdxl::infoText(p, "flux", G.eng.deviceName()) : std::string();
        if (!ofc::sdxl::writeImageOut(p.outPath, img, W, H, p.pngCompress, info, "flux", p.watermark, p))
            fail("cannot write " + p.outPath);
        res.outPath = p.outPath;
        res.image.width = W;
        res.image.height = H;
        res.width = W;
        res.height = H;
        res.image.rgb.resize((size_t)3 * W * H);
        for (size_t k = 0; k < res.image.rgb.size(); k++) res.image.rgb[k] = img[k] * 0.5f + 0.5f;
        res.device = G.eng.deviceName();
        res.modelName = "flux";
        res.seed = p.seed;
        res.totalMs = std::chrono::duration<double, std::milli>(Clock::now() - tStart).count();
        res.ok = true;
        std::printf("wrote %s (%ux%u) in %.1f s\n", p.outPath.c_str(), W, H, res.totalMs / 1000.0);
        report(onProgress, Progress::Kind::Done, steps, steps, 1.0, res.totalMs, "done");
        return res;
    } catch (const std::exception& e) {
        res.ok = false;
        res.error = e.what();
        res.totalMs = std::chrono::duration<double, std::milli>(Clock::now() - tStart).count();
        std::printf("FAIL: %s\n", e.what());
        return res;
    }
}

}  // namespace mmdit
}  // namespace ofc

