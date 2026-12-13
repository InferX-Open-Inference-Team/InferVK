// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 InferX Open Inference Team
// InferVK - see LICENSE at the repository root. No warranty.
#include "LmModel.hpp"

#include "Modules/GPU/gpu_ops.hpp"
#include "Modules/GPU/vk_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace ofc {
namespace lm {

namespace {

constexpr uint64_t align256(uint64_t n) { return (n + 255) & ~255ull; }

using gpu::BufRef;
using gpu::G;

BufRef sub(const BufRef& b, uint64_t bytes) {
    return BufRef{b.buf, b.offset + bytes, b.size > bytes ? b.size - bytes : 0};
}

struct PushGemm {
    uint32_t M, N, K, mode, sA, sB, sC, batch, lda, ldb, ldc, pad;
};

float halfToFloat(uint16_t h) {
    uint32_t sign = (h >> 15) & 1, exp = (h >> 10) & 0x1F, man = h & 0x3FF;
    float v;
    if (exp == 0) v = std::ldexp((float)man, -24);
    else if (exp == 31) v = man ? NAN : INFINITY;
    else v = std::ldexp((float)(man | 0x400), (int)exp - 25);
    return sign ? -v : v;
}

uint64_t rowBytesOf(GgmlType t, uint64_t cols) {
    switch (t) {
        case GgmlType::F32: return cols * 4;
        case GgmlType::F16:
        case GgmlType::BF16: return cols * 2;
        case GgmlType::Q8_0: return (cols / 32) * 34;
        case GgmlType::Q4_K: return (cols / 256) * 144;
        case GgmlType::Q5_K: return (cols / 256) * 176;
        case GgmlType::Q6_K: return (cols / 256) * 210;
        default: return 0;
    }
}

void getScaleMinK4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

bool dequantRow(GgmlType type, const uint8_t* p, uint64_t k, float* out) {
    switch (type) {
        case GgmlType::F32:
            std::memcpy(out, p, (size_t)k * 4);
            return true;
        case GgmlType::F16:
            for (uint64_t i = 0; i < k; i++) out[i] = halfToFloat((uint16_t)(p[i * 2] | (p[i * 2 + 1] << 8)));
            return true;
        case GgmlType::BF16:
            for (uint64_t i = 0; i < k; i++) {
                uint32_t u = (uint32_t)(p[i * 2] | (p[i * 2 + 1] << 8)) << 16;
                std::memcpy(&out[i], &u, 4);
            }
            return true;
        case GgmlType::Q8_0:
            for (uint64_t b = 0; b < k / 32; b++) {
                const uint8_t* blk = p + b * 34;
                float d = halfToFloat((uint16_t)(blk[0] | (blk[1] << 8)));
                for (int i = 0; i < 32; i++) out[b * 32 + i] = d * (float)(int8_t)blk[2 + i];
            }
            return true;
        case GgmlType::Q4_K:
            for (uint64_t b = 0; b < k / 256; b++) {
                const uint8_t* blk = p + b * 144;
                float d = halfToFloat((uint16_t)(blk[0] | (blk[1] << 8)));
                float dmin = halfToFloat((uint16_t)(blk[2] | (blk[3] << 8)));
                const uint8_t* scales = blk + 4;
                const uint8_t* q = blk + 16;
                float* o = out + b * 256;
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc, mn;
                    getScaleMinK4(is + 0, scales, sc, mn);
                    float d1 = d * (float)sc, m1 = dmin * (float)mn;
                    getScaleMinK4(is + 1, scales, sc, mn);
                    float d2 = d * (float)sc, m2 = dmin * (float)mn;
                    for (int l = 0; l < 32; l++) o[j + l] = d1 * (float)(q[l] & 0xF) - m1;
                    for (int l = 0; l < 32; l++) o[j + 32 + l] = d2 * (float)(q[l] >> 4) - m2;
                    q += 32;
                    is += 2;
                }
            }
            return true;
        case GgmlType::Q5_K:
            for (uint64_t b = 0; b < k / 256; b++) {
                const uint8_t* blk = p + b * 176;
                float d = halfToFloat((uint16_t)(blk[0] | (blk[1] << 8)));
                float dmin = halfToFloat((uint16_t)(blk[2] | (blk[3] << 8)));
                const uint8_t* scales = blk + 4;
                const uint8_t* qh = blk + 16;
                const uint8_t* qs = blk + 48;
                float* o = out + b * 256;
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    const int group = j / 64;
                    for (int hf = 0; hf < 2; hf++) {
                        uint8_t sc, mn;
                        getScaleMinK4(is + hf, scales, sc, mn);
                        float dd = d * (float)sc, mm = dmin * (float)mn;
                        for (int l = 0; l < 32; l++) {
                            uint8_t byte = qs[group * 32 + l];
                            int q = hf == 0 ? (byte & 0xF) : (byte >> 4);
                            q |= ((qh[l] >> (2 * group + hf)) & 1) << 4;
                            o[j + hf * 32 + l] = dd * (float)q - mm;
                        }
                    }
                    is += 2;
                }
            }
            return true;
        case GgmlType::Q6_K:
            for (uint64_t b = 0; b < k / 256; b++) {
                const uint8_t* blk = p + b * 210;
                const uint8_t* ql = blk;
                const uint8_t* qh = blk + 128;
                const int8_t* scales = (const int8_t*)(blk + 192);
                float d = halfToFloat((uint16_t)(blk[208] | (blk[209] << 8)));
                float* o = out + b * 256;
                for (int n = 0; n < 256; n += 128) {
                    const uint8_t* ql2 = ql + n / 2;
                    const uint8_t* qh2 = qh + n / 4;
                    const int8_t* sc = scales + n / 16;
                    for (int l = 0; l < 32; l++) {
                        int is = l / 16;
                        int q1 = (int)((ql2[l] & 0xF) | (((qh2[l] >> 0) & 3) << 4)) - 32;
                        int q2 = (int)((ql2[l + 32] & 0xF) | (((qh2[l] >> 2) & 3) << 4)) - 32;
                        int q3 = (int)((ql2[l] >> 4) | (((qh2[l] >> 4) & 3) << 4)) - 32;
                        int q4 = (int)((ql2[l + 32] >> 4) | (((qh2[l] >> 6) & 3) << 4)) - 32;
                        o[n + l] = d * (float)sc[is + 0] * (float)q1;
                        o[n + l + 32] = d * (float)sc[is + 2] * (float)q2;
                        o[n + l + 64] = d * (float)sc[is + 4] * (float)q3;
                        o[n + l + 96] = d * (float)sc[is + 6] * (float)q4;
                    }
                }
            }
            return true;
        default:
            return false;
    }
}

}  // namespace

struct LmModel::Impl {
    GgufFile gguf;
    LmConfig cfg;
    LmTokenizer tok;
    Options opt;
    std::string spvDir;
    std::string lastErr;
    double lastMs = 0;

    enum Kind { KNone, KQuant, KQ8, KF32, KF16 };

    struct Mat {
        const GgufTensor* t = nullptr;
        std::string name;
        uint64_t rows = 0, cols = 0, rowBytes = 0;
        Kind kind = KNone;
        BufRef dev, aux;
        uint64_t devRowBytes = 0;
        bool vram = false;
        int nExpert = 0;
        uint64_t rowsPerExpert = 0;
    };

    struct Layer {
        Mat q, k, v, o, up, gate, down;
        Mat router, gateE, upE, downE, gateS, upS, downS;
        BufRef inNorm, postNorm, qNorm, kNorm, postAttnNorm, postFfwNorm, bq, bk, bv, bo;
        bool hasBias = false;
        bool hasQkNorm = false;
        bool hasShared = false;
    };

    std::vector<Layer> layers;
    Mat embed, lmHead, outNorm;
    BufRef outNormDev;
    bool tiedHead = false;

    BufRef x, xn, qb, attn, tmp, gateUp, swiglu, acc, rlogits, idsDev, wtsDev, logits, scores, probs, cosTab,
        sinTab, cosTabL, sinTabL, kv, slot, slotAux;

    uint64_t slotBytes = 0, slotAuxBytes = 0;
    int chunk = 16, ffnMax = 0;
    std::vector<uint64_t> moeUse;
    std::vector<uint8_t> hostRaw;
    std::vector<int8_t> hostQ;
    std::vector<float> hostS;
    std::vector<float> hostF;
    std::vector<uint32_t> hostIds;
    std::vector<float> hostWts;
    std::vector<float> logitsHost;
    std::vector<float> tapTmp;

    const GgufTensor* tAt(int i, const char* llama, const char* hf) const {
        if (const GgufTensor* t = gguf.find("blk." + std::to_string(i) + "." + llama + ".weight")) return t;
        if (hf) return gguf.find("model.layers." + std::to_string(i) + "." + hf + ".weight");
        return nullptr;
    }

    const GgufTensor* tGlobal(const char* a, const char* b) const {
        if (const GgufTensor* t = gguf.find(a)) return t;
        return b ? gguf.find(b) : nullptr;
    }

    bool initMat(Mat& m, const GgufTensor* t, int nExpert) {
        m = Mat{};
        if (!t || t->dims.size() < 2) return false;
        m.t = t;
        m.name = t->name;
        uint64_t rows = 1;
        for (size_t k = 1; k < t->dims.size(); k++) rows *= t->dims[k];
        m.cols = t->dims[0];
        m.rows = rows;
        m.rowBytes = t->nbytes / rows;
        m.nExpert = nExpert;
        m.rowsPerExpert = nExpert ? rows / nExpert : rows;
        switch (t->type) {
            case GgmlType::Q4_K:
            case GgmlType::Q5_K:
            case GgmlType::Q6_K: m.kind = KQuant; break;
            case GgmlType::Q8_0: m.kind = KQ8; break;
            case GgmlType::F32: m.kind = KF32; break;
            case GgmlType::F16:
            case GgmlType::BF16: m.kind = KF16; break;
            default: return false;
        }
        return m.rowBytes == rowBytesOf(t->type, m.cols);
    }

    uint64_t payloadBytes(const Mat& m, uint64_t n) const {
        switch (m.kind) {
            case KQ8: return n * m.cols;
            case KF16: return n * m.cols * 4;
            default: return n * m.rowBytes;
        }
    }

    bool uploadMat(Mat& m) {
        if (m.vram || !m.t) return true;
        const uint64_t bytes = payloadBytes(m, m.rows);
        // allocParam() spreads across the 2 GiB primary arena and the spill arenas; calling
        // G.paramArena.alloc() directly caps every resident model at 2 GiB no matter how much room
        // the pool has. Qwen3-4B (2.4 GB of tensors) hit that wall 14 MB in.
        m.dev = gpu::allocParam(align256(bytes));
        hostRaw.resize((size_t)m.t->nbytes);
        if (!gguf.readRaw(*m.t, hostRaw)) {
            lastErr = "read failed: " + m.name;
            return false;
        }
        if (m.kind == KQ8) {
            const uint64_t ne = m.rows * m.cols;
            hostQ.resize((size_t)ne);
            hostS.resize((size_t)(ne / 32));
            for (uint64_t b = 0; b < ne / 32; b++) {
                const uint8_t* blk = hostRaw.data() + b * 34;
                hostS[(size_t)b] = halfToFloat((uint16_t)(blk[0] | (blk[1] << 8)));
                std::memcpy(hostQ.data() + b * 32, blk + 2, 32);
            }
            m.aux = gpu::allocParam(align256(ne / 32 * 4));
            G.eng.uploadNow(m.dev, hostQ.data(), ne);
            G.eng.uploadNow(m.aux, hostS.data(), ne / 32 * 4);
        } else if (m.kind == KF16) {
            hostF.resize((size_t)(m.rows * m.cols));
            for (uint64_t r = 0; r < m.rows; r++)
                if (!dequantRow(m.t->type, hostRaw.data() + r * m.rowBytes, m.cols, hostF.data() + r * m.cols)) {
                    lastErr = "unsupported quant type in " + m.name;
                    return false;
                }
            G.eng.uploadNow(m.dev, hostF.data(), bytes);
        } else {
            G.eng.uploadNow(m.dev, hostRaw.data(), bytes);
        }
        m.devRowBytes = (m.kind == KF16) ? m.cols * 4 : (m.kind == KQ8 ? m.cols : m.rowBytes);
        m.vram = true;
        return true;
    }

    BufRef stagePayload(const Mat& m, uint64_t rowStart, uint32_t n, BufRef& auxOut) {
        auxOut = BufRef{};
        if (m.vram) {
            const uint64_t off = rowStart * m.devRowBytes;
            auxOut = m.aux;
            return BufRef{m.dev.buf, m.dev.offset + off, m.dev.size > off ? m.dev.size - off : 0};
        }
        const uint64_t bytes = (uint64_t)n * m.rowBytes;
        hostRaw.resize((size_t)bytes);
        if (!gguf.readRange(*m.t, rowStart * m.rowBytes, hostRaw.data(), bytes))
            throw std::runtime_error("read failed: " + m.name);
        if (m.kind == KQ8) {
            const uint64_t ne = (uint64_t)n * m.cols;
            hostQ.resize((size_t)ne);
            hostS.resize((size_t)(ne / 32));
            for (uint64_t b = 0; b < ne / 32; b++) {
                const uint8_t* blk = hostRaw.data() + b * 34;
                hostS[(size_t)b] = halfToFloat((uint16_t)(blk[0] | (blk[1] << 8)));
                std::memcpy(hostQ.data() + b * 32, blk + 2, 32);
            }
            G.eng.uploadNow(slot, hostQ.data(), ne);
            G.eng.uploadNow(slotAux, hostS.data(), ne / 32 * 4);
            auxOut = slotAux;
            return slot;
        }
        if (m.kind == KF16) {
            hostF.resize((size_t)((uint64_t)n * m.cols));
            for (uint32_t r = 0; r < n; r++)
                if (!dequantRow(m.t->type, hostRaw.data() + (uint64_t)r * m.rowBytes, m.cols,
                                hostF.data() + (uint64_t)r * m.cols))
                    throw std::runtime_error("unsupported quant type in " + m.name);
            G.eng.uploadNow(slot, hostF.data(), (uint64_t)n * m.cols * 4);
            return slot;
        }
        G.eng.uploadNow(slot, hostRaw.data(), bytes);
        return slot;
    }

    void gemm(const Mat& m, const BufRef& a, uint32_t rows, const BufRef& c, uint32_t ldc, uint64_t rowStart,
              uint32_t n, uint32_t lda = 0) {
        BufRef aux;
        BufRef b = stagePayload(m, rowStart, n, aux);
        PushGemm pc{rows, n, (uint32_t)m.cols, 0, 0, 0, 0, 1, lda, 0, ldc, 0};
        const uint32_t gx = (n + 63) / 64, gy = (rows + 63) / 64;
        if (m.kind == KQuant) {
            pc.pad = (uint32_t)m.t->type;
            G.eng.dispatch("gemm_nt_q4k", {a, b, c}, &pc, gx, gy, 1);
        } else if (m.kind == KQ8) {
            G.eng.dispatch("gemm_nt_q8", {a, b, c, aux}, &pc, gx, gy, 1);
        } else {
            G.eng.dispatch("gemm_nt", {a, b, c}, &pc, gx, gy, 1);
        }
    }

    void rmsnorm(const BufRef& src, const BufRef& w, const BufRef& dst, uint32_t rows, uint32_t d) {
        struct PC { uint32_t rows, d; float eps; } pc{rows, d, cfg.eps};
        G.eng.dispatch("rmsnorm_fwd", {src, w, dst}, &pc, rows, 1, 1);
    }

    void biasAdd(const BufRef& dst, const BufRef& b, uint32_t rows, uint32_t cols) {
        struct PC { uint32_t C, P; } pc{rows, cols};
        G.eng.dispatch("bias_add", {dst, b}, &pc, (uint32_t)(((uint64_t)rows * cols + 255) / 256), 1, 1);
    }

    void rope(const BufRef& buf, int m, int pos, int heads, int rowStride, bool local) {
        const int half = cfg.ropeDim / 2;
        struct PC { uint32_t seq, heads, hd, rot, rowStride, base; } pc{
            (uint32_t)m, (uint32_t)heads, (uint32_t)cfg.hd, (uint32_t)cfg.ropeDim, (uint32_t)rowStride, 0};
        const BufRef& ct = (local && cosTabL.size) ? cosTabL : cosTab;
        const BufRef& st = (local && sinTabL.size) ? sinTabL : sinTab;
        BufRef cs = sub(ct, (uint64_t)pos * half * 4);
        BufRef sn = sub(st, (uint64_t)pos * half * 4);
        const uint32_t n = (uint32_t)(m * heads * half);
        G.eng.dispatch("sa_rope", {buf, cs, sn}, &pc, (n + 255) / 256, 1, 1);
    }

    BufRef kvLayer(bool isV, int l) const {
        const uint64_t row = (uint64_t)(isV ? cfg.nLayer : 0) * cfg.ctxTrain * cfg.kvDim() +
                             (uint64_t)l * cfg.ctxTrain * cfg.kvDim();
        return sub(kv, row * 4);
    }

    bool loadTensors(std::string& e);
    bool plan(std::string& e);
    void allocBuffers();
    bool forward(const int* ids, int m, int pos, bool wantLogits, std::vector<float>* hiddenOut, size_t hiddenOff,
                 std::string& e, const std::vector<int>* taps = nullptr, size_t tapRowStride = 0);
    bool attention(int l, int m, int pos);
    bool denseFfn(int l, int m);
    bool moeRoute(int m);
    bool moeExperts(int l, int m);
    bool project(int row);
};

bool LmModel::Impl::loadTensors(std::string& e) {
    if (!lmConfigFromGguf(gguf, cfg, e)) return false;
    if (!tok.load(gguf, e)) return false;
    if (opt.ctx <= 0) opt.ctx = 2048;
    if (cfg.ctxTrain > 0) opt.ctx = std::min(opt.ctx, cfg.ctxTrain);
    if (opt.ctx < 16) {
        e = "context window is too small";
        return false;
    }
    cfg.ctxTrain = opt.ctx;
    chunk = std::max(1, std::min(opt.chunk, 64));

    if (!initMat(embed, tGlobal("token_embd.weight", "model.embed_tokens.weight"), 0)) {
        e = "GGUF is missing token_embd.weight";
        return false;
    }
    const GgufTensor* on = tGlobal("output_norm.weight", "model.norm.weight");
    if (!on) {
        e = "GGUF is missing output_norm.weight";
        return false;
    }
    outNorm.t = on;
    outNorm.name = on->name;
    const GgufTensor* head = tGlobal("output.weight", "lm_head.weight");
    tiedHead = head == nullptr;
    if (!initMat(lmHead, head ? head : embed.t, 0)) {
        e = "cannot read the output projection";
        return false;
    }
    cfg.vocab = (int)std::min<uint64_t>((uint64_t)cfg.vocab, embed.rows);
    if ((int)lmHead.rows != cfg.vocab) {
        e = "vocabulary size and output projection disagree";
        return false;
    }
    const bool moe = cfg.moe();
    layers.assign((size_t)cfg.nLayer, Layer{});
    for (int i = 0; i < cfg.nLayer; i++) {
        Layer& L = layers[(size_t)i];
        const std::string p = std::to_string(i);
        if (!initMat(L.q, tAt(i, "attn_q", "self_attn.q_proj"), 0) ||
            !initMat(L.k, tAt(i, "attn_k", "self_attn.k_proj"), 0) ||
            !initMat(L.v, tAt(i, "attn_v", "self_attn.v_proj"), 0) ||
            !initMat(L.o, tAt(i, "attn_output", "self_attn.o_proj"), 0)) {
            e = "attention tensors at layer " + p + " are missing or unsupported";
            return false;
        }
        if (!initMat(L.up, tAt(i, "ffn_up", "mlp.up_proj"), 0) ||
            !initMat(L.gate, tAt(i, "ffn_gate", "mlp.gate_proj"), 0) ||
            !initMat(L.down, tAt(i, "ffn_down", "mlp.down_proj"), 0)) {
            if (!moe) {
                e = "feed-forward tensors at layer " + p + " are missing or unsupported";
                return false;
            }
        }
        if (L.q.cols != (uint64_t)cfg.dim || L.k.cols != (uint64_t)cfg.dim || L.v.cols != (uint64_t)cfg.dim) {
            e = "attention projections at layer " + p + " do not have embedding_length columns";
            return false;
        }
        if (L.q.rows != (uint64_t)cfg.nHead * cfg.hd || L.k.rows != (uint64_t)cfg.kvDim() ||
            L.v.rows != (uint64_t)cfg.kvDim() || L.o.rows != (uint64_t)cfg.dim) {
            e = "attention projection rows at layer " + p + " disagree with head_count/key_length";
            return false;
        }
        if (L.down.t && (L.down.cols != (uint64_t)cfg.ffn || L.down.rows != (uint64_t)cfg.dim)) {
            e = "feed-forward shape at layer " + p + " disagrees with feed_forward_length";
            return false;
        }
        const GgufTensor* bq = gguf.find("blk." + p + ".attn_q.bias");
        if (!bq) bq = gguf.find("model.layers." + p + ".self_attn.q_proj.bias");
        if (bq) {
            const GgufTensor* bk = gguf.find("blk." + p + ".attn_k.bias");
            if (!bk) bk = gguf.find("model.layers." + p + ".self_attn.k_proj.bias");
            const GgufTensor* bv = gguf.find("blk." + p + ".attn_v.bias");
            if (!bv) bv = gguf.find("model.layers." + p + ".self_attn.v_proj.bias");
            if (!bk || !bv) {
                e = "layer " + p + " has a q bias but no k/v bias";
                return false;
            }
            L.hasBias = true;
        }
        if (moe) {
            if (!initMat(L.router, tAt(i, "ffn_gate_inp", "mlp.gate"), 0)) {
                e = "mixture-of-experts layer " + p + " has no ffn_gate_inp router";
                return false;
            }
            if (!initMat(L.gateE, tAt(i, "ffn_gate_exps", nullptr), cfg.nExpert) ||
                !initMat(L.upE, tAt(i, "ffn_up_exps", nullptr), cfg.nExpert) ||
                !initMat(L.downE, tAt(i, "ffn_down_exps", nullptr), cfg.nExpert)) {
                e = "expert tensors at layer " + p + " are missing or unsupported";
                return false;
            }
            if (L.gateE.cols != (uint64_t)cfg.dim || L.gateE.rowsPerExpert != (uint64_t)cfg.ffnExp ||
                L.downE.rowsPerExpert != (uint64_t)cfg.dim || L.downE.cols != (uint64_t)cfg.ffnExp) {
                e = "expert shape at layer " + p + " disagrees with expert_feed_forward_length";
                return false;
            }
            if (L.router.rows != (uint64_t)cfg.nExpert) {
                e = "router at layer " + p + " has the wrong number of experts";
                return false;
            }
            if (cfg.nShared > 0) {
                L.hasShared = initMat(L.gateS, tAt(i, "ffn_gate_shexp", nullptr), 0) &&
                              initMat(L.upS, tAt(i, "ffn_up_shexp", nullptr), 0) &&
                              initMat(L.downS, tAt(i, "ffn_down_shexp", nullptr), 0);
                if (!L.hasShared) cfg.nShared = 0;
            }
        }
    }
    ffnMax = cfg.ffn;
    if (moe) ffnMax = std::max(ffnMax, cfg.ffnExp);
    if (moe && cfg.nShared > 0) ffnMax = std::max(ffnMax, cfg.ffnShared);
    if (cfg.nExpert > 512) {
        e = "more than 512 experts is not supported";
        return false;
    }
    if (cfg.nExpertUsed > 16) {
        e = "more than 16 experts per token is not supported";
        return false;
    }
    return true;
}

bool LmModel::Impl::plan(std::string& e) {
    uint64_t total = 0;
    // A resident Q8_0 mat costs payload + its per-32-block fp32 scales, and uploadMat() allocates
    // both from G.paramArena. Summing only the payload under-counted the pool by 1/8 of the Q8
    // footprint, so a model that fit on paper still died with "arena out of memory" a few MB short.
    auto add = [&](const Mat& m) {
        if (!m.t) return;
        total += payloadBytes(m, m.rows);
        if (m.kind == KQ8) total += align256((uint64_t)m.rows * m.cols / 32 * 4);
    };
    add(embed);
    if (!tiedHead) add(lmHead);
    for (const Layer& L : layers) {
        add(L.q);
        add(L.k);
        add(L.v);
        add(L.o);
        add(L.up);
        add(L.gate);
        add(L.down);
        add(L.router);
        add(L.gateS);
        add(L.upS);
        add(L.downS);
        add(L.gateE);
        add(L.upE);
        add(L.downE);
    }
    const uint64_t kvBytes = 2ull * (uint64_t)cfg.nLayer * cfg.ctxTrain * cfg.kvDim() * 4;
    const uint64_t qdW = (uint64_t)cfg.nHead * (uint64_t)cfg.hd;
    const uint64_t wideExtra = qdW > (uint64_t)cfg.dim ? (uint64_t)chunk * (qdW - (uint64_t)cfg.dim) * 4 * 2 : 0;
    const uint64_t actBytes = (uint64_t)chunk * cfg.dim * 4 * 8 + wideExtra + (uint64_t)chunk * 2 * ffnMax * 4 +
                              (uint64_t)chunk * ffnMax * 4 + (uint64_t)cfg.vocab * 4 +
                              2ull * (uint64_t)cfg.nHead * chunk * cfg.ctxTrain * 4 +
                              2ull * (uint64_t)cfg.ctxTrain * (cfg.ropeDim / 2) * 4 +
                              (uint64_t)chunk * std::max(1, cfg.nExpert) * 4 +
                              (uint64_t)chunk * std::max(1, cfg.nExpertUsed) * 8 + (8ull << 20);

    uint64_t maxPayload = 0, maxAux = 0;
    auto consider = [&](const Mat& m, uint64_t n) {
        if (!m.t) return;
        maxPayload = std::max<uint64_t>(maxPayload, payloadBytes(m, n));
        if (m.kind == KQ8) maxAux = std::max<uint64_t>(maxAux, n * m.cols / 32 * 4);
    };
    for (const Layer& L : layers) {
        consider(L.q, L.q.rows);
        consider(L.k, L.k.rows);
        consider(L.v, L.v.rows);
        consider(L.o, L.o.rows);
        consider(L.up, L.up.rows);
        consider(L.gate, L.gate.rows);
        consider(L.down, L.down.rows);
        consider(L.router, L.router.rows);
        consider(L.gateE, L.gateE.rowsPerExpert);
        consider(L.upE, L.upE.rowsPerExpert);
        consider(L.downE, L.downE.rowsPerExpert);
    }
    const uint64_t lmChunkRows = std::max<uint64_t>(1, (48ull << 20) / std::max<uint64_t>(1, lmHead.rowBytes));
    const uint64_t lmRows = std::min<uint64_t>(lmChunkRows, lmHead.rows);
    maxPayload = std::max<uint64_t>(maxPayload, payloadBytes(lmHead, lmRows));
    if (lmHead.kind == KQ8) maxAux = std::max<uint64_t>(maxAux, lmRows * lmHead.cols / 32 * 4);
    slotBytes = align256(std::max<uint64_t>(maxPayload, 4096));
    slotAuxBytes = align256(std::max<uint64_t>(maxAux, 256));

    uint64_t devMb = 0;
    for (const std::string& d : gpu::vkListDevices()) {
        const size_t p1 = d.find('|');
        const size_t p2 = d.find('|', p1 + 1);
        if (p1 == std::string::npos || p2 == std::string::npos) continue;
        const uint64_t mb = (uint64_t)std::atoll(d.c_str() + p2 + 1);
        devMb = std::max(devMb, mb);
    }
    int vramMb = opt.vramMb;
    if (vramMb <= 0) vramMb = devMb ? (int)(devMb * 3 / 4) : 4096;
    if (devMb && (uint64_t)vramMb > devMb * 9 / 10) vramMb = (int)(devMb * 9 / 10);
    const uint64_t budget = (uint64_t)vramMb << 20;
    const bool resident = !opt.forceStream && total + actBytes + kvBytes + slotBytes + slotAuxBytes + (96ull << 20) <= budget;

    G.allocGradArena = false;
    G.stepBytes = 64ull << 20;
    G.scratchBytes = actBytes + kvBytes + slotBytes + slotAuxBytes;
    G.paramBytes = resident ? total + (16ull << 20) : (16ull << 20);
    try {
        ofc::gpu::gInit(spvDir);
    } catch (const std::exception& ex) {
        e = std::string("Vulkan init failed: ") + ex.what();
        return false;
    }
    G.eng.stagingArena().destroy();
    G.eng.stagingArena().init(G.eng.device(), G.eng.physDevice(), std::max<uint64_t>(256ull << 20, slotBytes + (64ull << 20)),
                              false, true);
    if (resident) {
        for (Layer& L : layers) {
            Mat* mats[] = {&L.q, &L.k, &L.v, &L.o, &L.up, &L.gate, &L.down, &L.router, &L.gateS, &L.upS, &L.downS,
                           &L.gateE, &L.upE, &L.downE};
            for (Mat* m : mats)
                if (!uploadMat(*m)) {
                    e = lastErr;
                    return false;
                }
        }
        if (!uploadMat(embed)) {
            e = lastErr;
            return false;
        }
        if (tiedHead) {
            lmHead.dev = embed.dev;
            lmHead.aux = embed.aux;
            lmHead.vram = embed.vram;
        } else if (!uploadMat(lmHead)) {
            e = lastErr;
            return false;
        }
    }
    return true;
}

void LmModel::Impl::allocBuffers() {
    gpu::Arena& a = G.scratchArena;
    auto al = [&](uint64_t floats) { return a.alloc(align256(floats * 4)); };
    const int D = cfg.dim;
    // qb/attn hold one row per token of nHead*head_dim values (q width), which for Qwen3 is
    // larger than dim (4096 vs 2560). Sizing them by dim made row r's heads 20..31 land inside
    // row r+1, corrupting the projection input.
    const int QD = cfg.nHead * cfg.hd;
    x = al((uint64_t)chunk * D);
    xn = al((uint64_t)chunk * D);
    qb = al((uint64_t)chunk * std::max(D, QD));
    attn = al((uint64_t)chunk * std::max(D, QD));
    tmp = al((uint64_t)chunk * D);
    acc = al((uint64_t)chunk * D);
    gateUp = al((uint64_t)chunk * 2 * ffnMax);
    swiglu = al((uint64_t)chunk * ffnMax);
    logits = al((uint64_t)cfg.vocab);
    scores = al((uint64_t)cfg.nHead * chunk * cfg.ctxTrain);
    probs = al((uint64_t)cfg.nHead * chunk * cfg.ctxTrain);
    cosTab = al((uint64_t)cfg.ctxTrain * (cfg.ropeDim / 2));
    sinTab = al((uint64_t)cfg.ctxTrain * (cfg.ropeDim / 2));
    if (cfg.gemma) {
        cosTabL = al((uint64_t)cfg.ctxTrain * (cfg.ropeDim / 2));
        sinTabL = al((uint64_t)cfg.ctxTrain * (cfg.ropeDim / 2));
    }
    rlogits = al((uint64_t)chunk * std::max(1, cfg.nExpert));
    idsDev = al((uint64_t)chunk * std::max(1, cfg.nExpertUsed));
    wtsDev = al((uint64_t)chunk * std::max(1, cfg.nExpertUsed));
    kv = al(2ull * cfg.nLayer * cfg.ctxTrain * cfg.kvDim());
    slot = BufRef{a.buffer(), a.alloc(slotBytes).offset, slotBytes};
    slotAux = BufRef{a.buffer(), a.alloc(slotAuxBytes).offset, slotAuxBytes};
}

bool LmModel::Impl::attention(int l, int m, int pos) {
    Layer& L = layers[(size_t)l];
    const int D = cfg.dim, KV = cfg.kvDim(), H = cfg.nHead, KHV = cfg.nKvHead, HD = cfg.hd;
    const int QD = H * HD;  // q width; rows of qb/attn are laid out with this stride
    rmsnorm(x, L.inNorm, xn, (uint32_t)m, (uint32_t)D);
    gemm(L.q, xn, (uint32_t)m, qb, (uint32_t)QD, 0, (uint32_t)QD);
    BufRef kRow = sub(kvLayer(false, l), (uint64_t)pos * KV * 4);
    BufRef vRow = sub(kvLayer(true, l), (uint64_t)pos * KV * 4);
    gemm(L.k, xn, (uint32_t)m, kRow, (uint32_t)KV, 0, (uint32_t)KV);
    gemm(L.v, xn, (uint32_t)m, vRow, (uint32_t)KV, 0, (uint32_t)KV);
    if (L.hasBias) {
        biasAdd(qb, L.bq, (uint32_t)m, (uint32_t)(H * HD));
        biasAdd(kRow, L.bk, (uint32_t)m, (uint32_t)KV);
        biasAdd(vRow, L.bv, (uint32_t)m, (uint32_t)KV);
    }
    if (L.hasQkNorm) {
        rmsnorm(qb, L.qNorm, qb, (uint32_t)(m * H), (uint32_t)HD);
        rmsnorm(kRow, L.kNorm, kRow, (uint32_t)(m * KHV), (uint32_t)HD);
    }
    const bool local = !cfg.globalLayer(l);
    rope(qb, m, pos, H, QD, local);
    rope(kRow, m, pos, KHV, KV, local);
    {
        struct PC { uint32_t n; float s; } pc{(uint32_t)(m * QD), 1.0f / std::sqrt((float)HD)};
        G.eng.dispatch("sa_scale", {qb, qb}, &pc, (uint32_t)(((uint64_t)m * QD + 255) / 256), 1, 1);
    }
    const int LEN = pos + m;
    int kStart = 0;
    if (local && cfg.slidingWindow > 0 && LEN > cfg.slidingWindow) kStart = LEN - cfg.slidingWindow;
    const int NK = LEN - kStart;
    BufRef kBase = sub(kvLayer(false, l), (uint64_t)kStart * KV * 4);
    BufRef vBase = sub(kvLayer(true, l), (uint64_t)kStart * KV * 4);
    for (int h = 0; h < H; h++) {
        const int kvh = h / (H / KHV);
        BufRef qs = sub(qb, (uint64_t)h * HD * 4);
        BufRef ks = sub(kBase, (uint64_t)kvh * HD * 4);
        BufRef sc = sub(scores, (uint64_t)h * m * NK * 4);
        PushGemm pc{(uint32_t)m, (uint32_t)NK, (uint32_t)HD, 0, 0, 0, 0, 1, (uint32_t)QD, (uint32_t)KV, (uint32_t)NK, 0};
        G.eng.dispatch("gemm_nt", {qs, ks, sc}, &pc, ((uint32_t)NK + 63) / 64, ((uint32_t)m + 63) / 64, 1);
    }
    if (m > 1) {
        struct PC { uint32_t rows, cols, qrows, off; } pc{(uint32_t)(H * m), (uint32_t)NK, (uint32_t)m,
                                                          (uint32_t)(pos - kStart)};
        G.eng.dispatch("lm_mask", {scores}, &pc, (uint32_t)(((uint64_t)H * m * NK + 255) / 256), 1, 1);
    }
    {
        struct PC { uint32_t rows, cols; } pc{(uint32_t)(H * m), (uint32_t)NK};
        G.eng.dispatch("softmax_fwd", {scores, probs}, &pc, (uint32_t)(H * m), 1, 1);
    }

    for (int h = 0; h < H; h++) {
        const int kvh = h / (H / KHV);
        BufRef ps = sub(probs, (uint64_t)h * m * NK * 4);
        BufRef vs = sub(vBase, (uint64_t)kvh * HD * 4);
        BufRef as = sub(attn, (uint64_t)h * HD * 4);
        PushGemm pc{(uint32_t)m, (uint32_t)HD, (uint32_t)NK, 0, 0, 0, 0, 1, (uint32_t)NK, (uint32_t)KV, (uint32_t)QD, 0};
        G.eng.dispatch("gemm_nn", {ps, vs, as}, &pc, ((uint32_t)HD + 63) / 64, ((uint32_t)m + 63) / 64, 1);
    }
    gemm(L.o, attn, (uint32_t)m, tmp, (uint32_t)D, 0, (uint32_t)D, (uint32_t)QD);
    if (cfg.sandwich && L.postAttnNorm.size) rmsnorm(tmp, L.postAttnNorm, tmp, (uint32_t)m, (uint32_t)D);
    struct PC { uint32_t n; } pc{(uint32_t)(m * D)};
    G.eng.dispatch("add2", {x, x, tmp}, &pc, (uint32_t)(((uint64_t)m * D + 255) / 256), 1, 1);
    return true;
}

bool LmModel::Impl::denseFfn(int l, int m) {
    Layer& L = layers[(size_t)l];
    const int D = cfg.dim, F = cfg.ffn;
    rmsnorm(x, L.postNorm, xn, (uint32_t)m, (uint32_t)D);
    gemm(L.up, xn, (uint32_t)m, gateUp, (uint32_t)(2 * F), 0, (uint32_t)F);
    gemm(L.gate, xn, (uint32_t)m, sub(gateUp, (uint64_t)F * 4), (uint32_t)(2 * F), 0, (uint32_t)F);
    struct PS { uint32_t rows, half_, mode; } ps{(uint32_t)m, (uint32_t)F, cfg.gelu ? 0u : 1u};
    G.eng.dispatch("glu", {gateUp, swiglu}, &ps, (uint32_t)(((uint64_t)m * F + 255) / 256), 1, 1);
    gemm(L.down, swiglu, (uint32_t)m, tmp, (uint32_t)D, 0, (uint32_t)D);
    if (cfg.sandwich && L.postFfwNorm.size) rmsnorm(tmp, L.postFfwNorm, tmp, (uint32_t)m, (uint32_t)D);
    struct PC { uint32_t n; } pc{(uint32_t)(m * D)};
    G.eng.dispatch("add2", {x, x, tmp}, &pc, (uint32_t)(((uint64_t)m * D + 255) / 256), 1, 1);
    return true;
}

bool LmModel::Impl::moeRoute(int m) {
    const int K = cfg.nExpertUsed;
    if (G.eng.hasKernel("moe_route")) {
        hostIds.resize((size_t)m * K);
        hostWts.resize((size_t)m * K);
        G.eng.downloadNow(idsDev, hostIds.data(), (uint64_t)m * K * 4);
        G.eng.downloadNow(wtsDev, hostWts.data(), (uint64_t)m * K * 4);
    } else {
        logitsHost.resize((size_t)m * cfg.nExpert);
        G.eng.downloadNow(rlogits, logitsHost.data(), (uint64_t)m * cfg.nExpert * 4);
        hostIds.resize((size_t)m * K);
        hostWts.resize((size_t)m * K);
        for (int r = 0; r < m; r++) {
            const float* lg = logitsHost.data() + (size_t)r * cfg.nExpert;
            float mx = -1e30f;
            for (int x2 = 0; x2 < cfg.nExpert; x2++) mx = std::max(mx, lg[x2]);
            double sum = 0;
            for (int x2 = 0; x2 < cfg.nExpert; x2++) sum += std::exp((double)(lg[x2] - mx));
            std::vector<char> used((size_t)cfg.nExpert, 0);
            float accw = 0;
            for (int j = 0; j < K; j++) {
                int best = 0;
                float bv = -1;
                for (int x2 = 0; x2 < cfg.nExpert; x2++) {
                    if (used[(size_t)x2]) continue;
                    float p = (float)(std::exp((double)(lg[x2] - mx)) / sum);
                    if (p > bv) { bv = p; best = x2; }
                }
                used[(size_t)best] = 1;
                hostIds[(size_t)r * K + j] = (uint32_t)best;
                hostWts[(size_t)r * K + j] = bv;
                accw += bv;
            }
            if (cfg.normTopk && accw > 0)
                for (int j = 0; j < K; j++) hostWts[(size_t)r * K + j] /= accw;
        }
    }
    if (!moeUse.empty())
        for (int r = 0; r < m; r++)
            for (int j = 0; j < K; j++) moeUse[hostIds[(size_t)r * K + j]]++;
    return true;
}

bool LmModel::Impl::moeExperts(int l, int m) {
    Layer& L = layers[(size_t)l];
    const int D = cfg.dim, K = cfg.nExpertUsed, E = cfg.ffnExp;
    G.eng.fill(BufRef{acc.buf, acc.offset, (uint64_t)m * D * 4}, 0);
    for (int r = 0; r < m; r++) {
        BufRef xr = sub(xn, (uint64_t)r * D * 4);
        BufRef accr = sub(acc, (uint64_t)r * D * 4);
        for (int j = 0; j < K; j++) {
            const uint32_t eid = hostIds[(size_t)r * K + j];
            const float w = hostWts[(size_t)r * K + j];
            const uint64_t gRow = (uint64_t)eid * L.gateE.rowsPerExpert;
            const uint64_t dRow = (uint64_t)eid * L.downE.rowsPerExpert;
            gemm(L.upE, xr, 1, gateUp, (uint32_t)(2 * E), gRow, (uint32_t)E);
            gemm(L.gateE, xr, 1, sub(gateUp, (uint64_t)E * 4), (uint32_t)(2 * E), gRow, (uint32_t)E);
            struct PS { uint32_t rows, half_, mode; } ps{1u, (uint32_t)E, cfg.gelu ? 0u : 1u};
            G.eng.dispatch("glu", {gateUp, swiglu}, &ps, (uint32_t)((E + 255) / 256), 1, 1);
            gemm(L.downE, swiglu, 1, tmp, (uint32_t)D, dRow, (uint32_t)D);
            struct PA { uint32_t n; float s; } pa{(uint32_t)D, w};
            G.eng.dispatch("add_scaled", {accr, accr, tmp}, &pa, (uint32_t)((D + 255) / 256), 1, 1);
        }
        if (L.hasShared) {
            const int FS = cfg.ffnShared;
            gemm(L.upS, xr, 1, gateUp, (uint32_t)(2 * FS), 0, (uint32_t)FS);
            gemm(L.gateS, xr, 1, sub(gateUp, (uint64_t)FS * 4), (uint32_t)(2 * FS), 0, (uint32_t)FS);
            struct PS { uint32_t rows, half_, mode; } ps{1u, (uint32_t)FS, cfg.gelu ? 0u : 1u};
            G.eng.dispatch("glu", {gateUp, swiglu}, &ps, (uint32_t)((FS + 255) / 256), 1, 1);
            gemm(L.downS, swiglu, 1, tmp, (uint32_t)D, 0, (uint32_t)D);
            struct PA { uint32_t n; float s; } pa{(uint32_t)D, 1.0f};
            G.eng.dispatch("add_scaled", {accr, accr, tmp}, &pa, (uint32_t)((D + 255) / 256), 1, 1);
        }
    }
    if (cfg.sandwich && L.postFfwNorm.size) rmsnorm(acc, L.postFfwNorm, acc, (uint32_t)m, (uint32_t)D);
    struct PC { uint32_t n; } pc{(uint32_t)(m * D)};
    G.eng.dispatch("add2", {x, x, acc}, &pc, (uint32_t)(((uint64_t)m * D + 255) / 256), 1, 1);
    return true;
}

bool LmModel::Impl::project(int row) {
    const int D = cfg.dim;
    BufRef xr = sub(xn, (uint64_t)row * D * 4);
    const uint64_t rowsPer = std::max<uint64_t>(1, (48ull << 20) / std::max<uint64_t>(1, lmHead.rowBytes));
    for (int v0 = 0; v0 < cfg.vocab; v0 = (int)(v0 + rowsPer)) {
        const uint32_t n = (uint32_t)std::min<uint64_t>(rowsPer, (uint64_t)(cfg.vocab - v0));
        gemm(lmHead, xr, 1, sub(logits, (uint64_t)v0 * 4), (uint32_t)cfg.vocab, (uint64_t)v0, n);
    }
    return true;
}

bool LmModel::Impl::forward(const int* ids, int m, int pos, bool wantLogits, std::vector<float>* hiddenOut,
                            size_t hiddenOff, std::string& e, const std::vector<int>* taps,
                            size_t tapRowStride) {
    const int D = cfg.dim;
    hostF.resize((size_t)((uint64_t)m * D));
    const uint64_t rowBytes = embed.rowBytes;
    hostRaw.resize((size_t)rowBytes);
    for (int r = 0; r < m; r++) {
        const int id = ids[r];
        if (id < 0 || (uint64_t)id >= embed.rows) {
            e = "token id out of range: " + std::to_string(id);
            return false;
        }
        if (!gguf.readRange(*embed.t, (uint64_t)id * rowBytes, hostRaw.data(), rowBytes)) {
            e = "embedding read failed";
            return false;
        }
        if (!dequantRow(embed.t->type, hostRaw.data(), (uint64_t)D, hostF.data() + (size_t)r * D)) {
            e = "unsupported embedding quant type";
            return false;
        }
        if (cfg.embedScale != 1.0f)
            for (int i = 0; i < D; i++) hostF[(size_t)r * D + i] *= cfg.embedScale;
    }
    G.eng.uploadNow(x, hostF.data(), (uint64_t)m * D * 4);

    for (int l = 0; l < cfg.nLayer; l++) {
        Layer& L = layers[(size_t)l];
        try {
            // Tap capture happens *before* the layer runs: hidden_states[l] in the Transformers
            // tuple is the input to layer l (= output of layer l-1), which is also what ComfyUI
            // appends for an explicit `layer=[...]` list.
            if (taps && hiddenOut) {
                for (size_t k = 0; k < taps->size(); k++) {
                    if ((*taps)[k] != l) continue;
                    G.eng.downloadNow(x, tapTmp.data(), (uint64_t)m * D * 4);
                    const size_t T = taps->size();
                    for (int r = 0; r < m; r++)
                        std::memcpy(hiddenOut->data() + hiddenOff + ((size_t)r * T + k) * (size_t)D,
                                    tapTmp.data() + (size_t)r * D, (size_t)D * 4);
                }
            }
            G.eng.beginStep();
            attention(l, m, pos);
            if (cfg.moe()) {
                rmsnorm(x, L.postNorm, xn, (uint32_t)m, (uint32_t)D);
                gemm(L.router, xn, (uint32_t)m, rlogits, (uint32_t)cfg.nExpert, 0, (uint32_t)cfg.nExpert);
                if (G.eng.hasKernel("moe_route")) {
                    struct PC { uint32_t rows, nExp, k, norm; } pc{(uint32_t)m, (uint32_t)cfg.nExpert,
                                                                   (uint32_t)cfg.nExpertUsed,
                                                                   cfg.normTopk ? 1u : 0u};
                    G.eng.dispatch("moe_route", {rlogits, idsDev, wtsDev}, &pc, (uint32_t)m, 1, 1);
                }
            } else {
                denseFfn(l, m);
            }
            G.eng.endStep();
            G.eng.waitStep();
            if (std::getenv("INFERVK_LM_DEBUG")) {
                std::vector<float> dbg((size_t)m * D);
                G.eng.downloadNow(x, dbg.data(), (uint64_t)m * D * 4);
                double s2 = 0;
                for (float v : dbg) s2 += (double)v * v;
                std::fprintf(stderr, "  L%d x rms %.6f\n", l, std::sqrt(s2 / (double)dbg.size()));
                if (l == 0) {
                    if (const char* ad = std::getenv("INFERVK_LM_ADUMP")) {
                        const int QDw = cfg.nHead * cfg.hd;
                        std::vector<float> av((size_t)m * QDw);
                        G.eng.downloadNow(attn, av.data(), (uint64_t)m * QDw * 4);
                        if (FILE* f = std::fopen(ad, "wb")) {
                            std::fwrite(av.data(), 4, av.size(), f);
                            std::fclose(f);
                        }
                    }
                }
                if (const char* xd = std::getenv("INFERVK_LM_XDUMP")) {
                    if (FILE* f = std::fopen(xd, l == 0 ? "wb" : "ab")) {
                        std::fwrite(dbg.data(), 4, dbg.size(), f);
                        std::fclose(f);
                    }
                }
            }
            if (cfg.moe()) {
                moeRoute(m);
                G.eng.beginStep();
                moeExperts(l, m);
                G.eng.endStep();
                G.eng.waitStep();
            }
            // Transformers records hidden_states from every decoder layer but not from the final
            // norm, so hidden_states[-2] is the state after layer nLayer-2 (before the last layer).
            if (!taps && hiddenOut && l + 2 == cfg.nLayer)
                G.eng.downloadNow(x, hiddenOut->data() + hiddenOff, (uint64_t)m * D * 4);
        } catch (const std::exception& ex) {
            e = std::string("layer ") + std::to_string(l) + ": " + ex.what();
            return false;
        }
    }
    if (wantLogits) {
        logitsHost.resize((size_t)cfg.vocab);
        try {
            G.eng.beginStep();
            rmsnorm(sub(x, (uint64_t)(m - 1) * D * 4), outNormDev, xn, 1, (uint32_t)D);
            project(0);
            G.eng.endStep();
            G.eng.waitStep();
            G.eng.downloadNow(logits, logitsHost.data(), (uint64_t)cfg.vocab * 4);
            if (cfg.logitSoftcap > 0.0f) {
                const float c = cfg.logitSoftcap;
                for (float& v : logitsHost) v = c * std::tanh(v / c);
            }
        } catch (const std::exception& ex) {
            e = std::string("output projection: ") + ex.what();
            return false;
        }
    }
    return true;
}

// ------------------------------------------------------------------ public

LmModel::~LmModel() { delete impl_; }

bool LmModel::load(const std::string& ggufPath, const std::string& spvDir, const Options& o, std::string& err) {
    auto* m = new Impl();
    impl_ = m;
    m->opt = o;
    m->spvDir = spvDir;
    if (!m->gguf.open(ggufPath, &err)) {
        err = "cannot open " + ggufPath + ": " + err;
        return false;
    }
    if (!m->loadTensors(err)) return false;
    if (m->opt.dryRun) return true;
    if (!m->plan(err)) return false;
    try {
        m->allocBuffers();
    } catch (const std::exception& ex) {
        err = std::string("cannot allocate activations (lower --ctx or --vram-mb): ") + ex.what();
        return false;
    }
    m->outNormDev = gpu::allocParam(align256((uint64_t)m->cfg.dim * 4));
    std::vector<float> on = m->gguf.readFloat(m->outNorm.name);
    const bool gemmaOffset = m->cfg.gemma && !std::getenv("INFERVK_GEMMA_RAW");
    if (gemmaOffset)
        for (float& v : on) v += 1.0f;
    if ((int)on.size() != m->cfg.dim) {
        err = "output_norm has the wrong length";
        return false;
    }
    G.eng.uploadNow(m->outNormDev, on.data(), on.size() * 4);
    for (auto& L : m->layers) {
        const int idx = (int)(&L - m->layers.data());
        auto upLayer = [&](const char* llama, const char* hf, BufRef& dst) {
            const GgufTensor* t = m->tAt(idx, llama, hf);
            if (!t) return false;
            std::vector<float> w = m->gguf.readFloat(t->name);
            if (gemmaOffset)
                for (float& v : w) v += 1.0f;
            dst = gpu::allocParam(align256(w.size() * 4));
            G.eng.uploadNow(dst, w.data(), w.size() * 4);
            return true;
        };
        if (!upLayer("attn_norm", "input_layernorm", L.inNorm) ||
            !upLayer("ffn_norm", "post_attention_layernorm", L.postNorm)) {
            err = "layer " + std::to_string(idx) + " is missing its norm weights";
            return false;
        }
        L.hasQkNorm = upLayer("attn_q_norm", "self_attn.q_norm", L.qNorm) &&
                      upLayer("attn_k_norm", "self_attn.k_norm", L.kNorm);
        if (m->cfg.sandwich) {
            if (!upLayer("post_attention_norm", "post_attention_layernorm", L.postAttnNorm) ||
                !upLayer("post_ffw_norm", "post_feedforward_layernorm", L.postFfwNorm)) {
                err = "layer " + std::to_string(idx) + " is missing its sandwich norms";
                return false;
            }
        }
        if (L.hasBias) {
            auto upBias = [&](const char* llama, const char* hf, BufRef& dst, int expect) {
                const GgufTensor* t = m->tAt(idx, llama, hf);
                if (!t) return false;
                std::vector<float> b = m->gguf.readFloat(t->name);
                if ((int)b.size() != expect) return false;
                dst = gpu::allocParam(align256(b.size() * 4));
                G.eng.uploadNow(dst, b.data(), b.size() * 4);
                return true;
            };
            if (!upBias("attn_q.bias", "self_attn.q_proj.bias", L.bq, m->cfg.nHead * m->cfg.hd) ||
                !upBias("attn_k.bias", "self_attn.k_proj.bias", L.bk, m->cfg.kvDim()) ||
                !upBias("attn_v.bias", "self_attn.v_proj.bias", L.bv, m->cfg.kvDim())) {
                err = "layer " + std::to_string(idx) + " has unreadable attention biases";
                return false;
            }
        }
    }
    m->moeUse.assign((size_t)std::max(1, m->cfg.nExpert), 0);
    {
        auto fillTable = [&](BufRef& ct, BufRef& st, float theta, float posScale) {
            const int half = m->cfg.ropeDim / 2;
            std::vector<float> cs((size_t)m->cfg.ctxTrain * half);
            std::vector<float> sn(cs.size());
            for (int p = 0; p < m->cfg.ctxTrain; p++)
                for (int i = 0; i < half; i++) {
                    const float inv = 1.0f / std::pow(theta, (float)(2 * i) / (float)m->cfg.ropeDim);
                    const float a = ((float)p / posScale) * inv;
                    cs[(size_t)p * half + i] = std::cos(a);
                    sn[(size_t)p * half + i] = std::sin(a);
                }
            G.eng.uploadNow(ct, cs.data(), cs.size() * 4);
            G.eng.uploadNow(st, sn.data(), sn.size() * 4);
        };
        fillTable(m->cosTab, m->sinTab, m->cfg.theta, m->cfg.gemma ? m->cfg.ropeScale : 1.0f);
        if (m->cfg.gemma)
            fillTable(m->cosTabL, m->sinTabL, m->cfg.thetaLocal > 0 ? m->cfg.thetaLocal : m->cfg.theta, 1.0f);
    }
    return true;
}

bool LmModel::eval(const std::vector<int>& ids, int& pos, std::vector<float>& logits, std::string& err) {
    auto* m = impl_;
    if (!m) {
        err = "model not loaded";
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    size_t done = 0;
    while (done < ids.size()) {
        const int mRows = (int)std::min<size_t>((size_t)m->chunk, ids.size() - done);
        if (pos + mRows > m->cfg.ctxTrain) {
            err = "context window exhausted";
            return false;
        }
        if (!m->forward(ids.data() + done, mRows, pos, true, nullptr, 0, err)) return false;
        pos += mRows;
        done += (size_t)mRows;
    }
    if (ids.empty()) {
        err = "empty token list";
        return false;
    }
    logits = m->logitsHost;
    const auto t1 = std::chrono::steady_clock::now();
    m->lastMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return true;
}

bool LmModel::evalHidden(const std::vector<int>& ids, int& pos, std::vector<float>& hidden, std::string& err) {
    auto* m = impl_;
    if (!m) {
        err = "model not loaded";
        return false;
    }
    if (ids.empty()) {
        err = "empty token list";
        return false;
    }
    const int D = m->cfg.dim;
    hidden.assign((size_t)ids.size() * (size_t)D, 0.0f);
    const auto t0 = std::chrono::steady_clock::now();
    size_t done = 0;
    while (done < ids.size()) {
        const int mRows = (int)std::min<size_t>((size_t)m->chunk, ids.size() - done);
        if (pos + mRows > m->cfg.ctxTrain) {
            err = "context window exhausted";
            return false;
        }
        // Capture the penultimate decoder-layer state: that is what Transformers exposes as
        // hidden_states[-2] for Qwen3 (the final norm is not part of the recorded tuple).
        if (!m->forward(ids.data() + done, mRows, pos, false, &hidden, done * (size_t)D, err)) return false;
        pos += mRows;
        done += (size_t)mRows;
    }
    implPos_ = pos;
    const auto t1 = std::chrono::steady_clock::now();
    m->lastMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return true;
}

bool LmModel::evalTaps(const std::vector<int>& ids, int& pos, const std::vector<int>& taps,
                       std::vector<float>& out, std::string& err) {
    auto* m = impl_;
    if (!m) {
        err = "model not loaded";
        return false;
    }
    if (ids.empty()) {
        err = "empty token list";
        return false;
    }
    if (taps.empty()) {
        err = "empty tap list";
        return false;
    }
    const int D = m->cfg.dim;
    const size_t T = taps.size();
    for (int t : taps)
        if (t < 0 || t >= m->cfg.nLayer) {
            err = "tap layer " + std::to_string(t) + " is outside 0.." + std::to_string(m->cfg.nLayer - 1);
            return false;
        }
    out.assign((size_t)ids.size() * T * (size_t)D, 0.0f);
    m->tapTmp.resize((size_t)m->chunk * (size_t)D);
    const auto t0 = std::chrono::steady_clock::now();
    size_t done = 0;
    while (done < ids.size()) {
        const int mRows = (int)std::min<size_t>((size_t)m->chunk, ids.size() - done);
        if (pos + mRows > m->cfg.ctxTrain) {
            err = "context window exhausted";
            return false;
        }
        if (!m->forward(ids.data() + done, mRows, pos, false, &out, done * T * (size_t)D, err, &taps, T))
            return false;
        pos += mRows;
        done += (size_t)mRows;
    }
    implPos_ = pos;
    const auto t1 = std::chrono::steady_clock::now();
    m->lastMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return true;
}

const LmConfig& LmModel::config() const {
    static const LmConfig empty;
    return impl_ ? impl_->cfg : empty;
}

const LmTokenizer& LmModel::tokenizer() const {
    static const LmTokenizer empty;
    return impl_ ? impl_->tok : empty;
}

const std::vector<uint64_t>& LmModel::moeStats() const {
    static const std::vector<uint64_t> empty;
    return impl_ ? impl_->moeUse : empty;
}

double LmModel::lastMs() const { return impl_ ? impl_->lastMs : 0; }

std::string LmModel::describe() const {
    if (!impl_) return "not loaded";
    const LmConfig& c = impl_->cfg;
    char buf[512];
    std::snprintf(buf, sizeof buf,
                  "%s: %d layers, dim %d, %d/%d heads, head_dim %d, ffn %d, vocab %d, ctx %d, rope theta %.0f",
                  c.arch.c_str(), c.nLayer, c.dim, c.nHead, c.nKvHead, c.hd, c.ffn, c.vocab, c.ctxTrain, c.theta);
    std::string s = buf;
    if (c.moe()) {
        std::snprintf(buf, sizeof buf, "\nMoE: %d experts, top-%d, expert ffn %d%s", c.nExpert, c.nExpertUsed, c.ffnExp,
                      c.nShared > 0 ? ", shared expert" : "");
        s += buf;
    }
    return s;
}

}  // namespace lm
}  // namespace ofc
