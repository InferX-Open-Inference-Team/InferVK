// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 InferX Open Inference Team
// InferVK - see LICENSE at the repository root. No warranty.
#include "LmConfig.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace ofc {
namespace lm {

namespace {
bool knownArch(const std::string& a) {
    static const char* kOk[] = {"llama", "qwen2", "qwen3", "qwen2moe", "qwen3moe", "mixtral", "mistral",
                                "deepseek", "deepseek2", "glm4", "granite", "olmo2", "phi3", "gemma3"};
    for (const char* s : kOk)
        if (a == s) return true;
    return false;
}
}  // namespace

bool lmConfigFromGguf(const GgufFile& g, LmConfig& c, std::string& err) {
    c = LmConfig{};
    c.arch = g.getStr("general.architecture");
    if (c.arch.empty()) {
        err = "GGUF has no general.architecture";
        return false;
    }
    if (g.archU64(c.arch, "ssm.inner_size", 0)) {
        err = "architecture '" + c.arch + "' is a hybrid SSM/attention model; the recurrent half is not implemented";
        return false;
    }
    if (knownArch(c.arch)) {
        auto u = [&](const char* k, uint64_t d) { return (int)g.archU64(c.arch, k, d); };
        c.nLayer = u("block_count", 0);
        c.dim = u("embedding_length", 0);
        c.ffn = u("feed_forward_length", 0);
        c.nHead = u("attention.head_count", 0);
        c.nKvHead = u("attention.head_count_kv", (uint64_t)c.nHead);
        c.hd = u("attention.key_length", c.nHead ? c.dim / c.nHead : 0);
        c.eps = g.archF32(c.arch, "attention.layer_norm_rms_epsilon", 1e-6f);
        c.theta = g.archF32(c.arch, "rope.freq_base", 10000.0f);
        c.ropeDim = u("rope.dimension_count", c.hd);
        c.ctxTrain = u("context_length", 4096);
        c.nExpert = u("expert_count", 0);
        c.nExpertUsed = u("expert_used_count", 0);
        c.ffnExp = u("expert_feed_forward_length", c.ffn);
        c.nShared = u("expert_shared_count", 0);
        c.ffnShared = u("expert_shared_feed_forward_length", c.ffnExp);
        c.vocab = u("vocab_size", 0);
        if (c.arch == "gemma3") {
            c.gemma = true;
            c.gelu = true;
            c.sandwich = true;
            c.embedScale = std::sqrt((float)c.dim);
            c.logitSoftcap = 30.0f;
            c.slidingWindow = u("attention.sliding_window", 0);
            c.globalEvery = 6;
            c.thetaLocal = g.archF32(c.arch, "rope.freq_base_swa", 10000.0f);
            const std::string rs = g.getStr(c.arch + ".rope.scaling.type");
            if (rs == "linear") c.ropeScale = g.archF32(c.arch, "rope.scaling.factor", 1.0f);
            if (c.ropeScale <= 0.0f) c.ropeScale = 1.0f;
        }
    } else {
        const GgufMeta* cfgJson = g.meta(c.arch + ".config_json");
        if (!cfgJson) {
            for (const auto& kv : g.allMeta())
                if (kv.first.size() > 12 && kv.first.compare(kv.first.size() - 12, 12, ".config_json") == 0) {
                    cfgJson = &kv.second;
                    break;
                }
        }
        const std::string js = (cfgJson && cfgJson->isStr()) ? cfgJson->s : std::string();
        if (js.find("Qwen3ForCausalLM") == std::string::npos && js.find("Qwen2ForCausalLM") == std::string::npos) {
            err = "architecture '" + c.arch + "' is not a supported decoder (llama, qwen2, qwen3, qwen2moe, "
                  "qwen3moe, mixtral, phi3, glm4, olmo2)";
            return false;
        }
        auto num = [&](const char* key, int def) {
            const size_t p = js.find(std::string("\"") + key + "\"");
            if (p == std::string::npos) return def;
            const size_t q = js.find(':', p);
            return q == std::string::npos ? def : std::atoi(js.c_str() + q + 1);
        };
        auto fnum = [&](const char* key, float def) {
            const size_t p = js.find(std::string("\"") + key + "\"");
            if (p == std::string::npos) return def;
            const size_t q = js.find(':', p);
            return q == std::string::npos ? def : (float)std::atof(js.c_str() + q + 1);
        };
        c.nLayer = num("num_hidden_layers", 0);
        c.dim = num("hidden_size", 0);
        c.ffn = num("intermediate_size", 0);
        c.nHead = num("num_attention_heads", 0);
        c.nKvHead = num("num_key_value_heads", c.nHead);
        c.hd = num("head_dim", c.nHead ? c.dim / c.nHead : 0);
        c.eps = fnum("rms_norm_eps", 1e-6f);
        c.theta = fnum("rope_theta", 10000.0f);
        c.ropeDim = c.hd;
        c.ctxTrain = num("max_position_embeddings", 4096);
        c.vocab = num("vocab_size", 0);
        c.arch = "qwen3";
    }
    if (!c.vocab) {
        const GgufMeta* toks = g.meta("tokenizer.ggml.tokens");
        if (toks && toks->isArray()) c.vocab = (int)toks->strs.size();
    }
    if (!c.nLayer || !c.dim || !c.nHead || !c.hd || !c.vocab) {
        err = "GGUF metadata is incomplete (block_count / embedding_length / head_count / vocab_size)";
        return false;
    }
    if (!c.ffn) c.ffn = c.dim * 4;
    if (c.nKvHead <= 0) c.nKvHead = c.nHead;
    if (c.nHead % c.nKvHead) {
        err = "attention.head_count is not a multiple of head_count_kv";
        return false;
    }
    if (c.moe() && c.nExpertUsed <= 0) c.nExpertUsed = 2;
    if (c.moe() && c.nExpertUsed > c.nExpert) c.nExpertUsed = c.nExpert;
    if (c.ropeDim <= 0 || c.ropeDim > c.hd) c.ropeDim = c.hd;
    return true;
}

}  // namespace lm
}  // namespace ofc
