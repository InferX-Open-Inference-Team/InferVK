// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 InferX Open Inference Team
// InferVK - see LICENSE at the repository root. No warranty.
// infervk-lm: language-model inference on the InferVK Vulkan engine (causal decoders today).
#include "LmModel.hpp"
#include "LmSampler.hpp"

#include "Modules/Core/Console.hpp"
#include "Modules/Model/Gguf.hpp"

#include <chrono>
#include <fstream>
#include <sstream>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace ofc;
using namespace ofc::lm;

namespace {

void usage() {
    std::printf(
        "infervk-lm - text generation on the InferVK Vulkan engine\n"
        "usage: infervk-lm -m <model.gguf> -p \"<prompt>\" [options]\n\n"
        "  -m <file>          GGUF model (llama / qwen2 / qwen3 / mixtral / qwen2moe / qwen3moe)\n"
        "  -p <text>          prompt (see --chat for the ChatML template)\n"
        "  -n <tokens>        tokens to generate (default 128)\n"
        "  --temp <f>         sampling temperature, 0 = greedy (default 0.8)\n"
        "  --top-k <n>        top-k cut, 0 disables (default 40)\n"
        "  --top-p <f>        nucleus cut, 1 disables (default 0.95)\n"
        "  --repeat-penalty <f>  repetition penalty (default 1.0)\n"
        "  --seed <n>         RNG seed (default 42)\n"
        "  --ctx <n>          context window (default 2048, capped by the model)\n"
        "  --chunk <n>        prompt tokens per forward pass (default 16, max 64)\n"
        "  --vram-mb <n>      weight budget on the device (default: 75%% of device memory)\n"
        "  --stream           stream weights per layer instead of holding them resident\n"
        "  --chat             wrap the prompt in ChatML (<|im_start|> roles)\n"
        "  --system <text>    system message for --chat\n"
        "  --raw              print only generated text, no timings or banners\n"
        "  --info             print the model layout and exit (no GPU work)\n"
        "  --check            resolve every tensor and exit (no GPU work)\n"
        "  --tokenize <text>  print token ids for <text> and exit (no GPU work)\n"
        "  --moe-stats        print the expert histogram after generation\n"
        "  --logits <file>    write the prompt-end logits as f32 and exit (numeric check)\n"
        "  --prompt-file <f>  read the prompt from a file (exact bytes, no shell quoting)\n"
        "  --taps <l0,l1,..>  capture the state entering each listed layer (encoder use)\n"
        "  --taps-out <file>  with --taps: write (tokens x taps x dim) f32 and exit\n"
        "  --ids <file>       feed raw token ids (comma/space separated) instead of tokenizing\n"
        "  --spv <dir>        shader directory (auto-discovered, compiled to AppData on first use)\n");
}

bool fileExists(const std::string& p) {
    if (FILE* f = std::fopen(p.c_str(), "rb")) {
        std::fclose(f);
        return true;
    }
    return false;
}

std::string defaultSpv(const std::string& given) {
    if (!given.empty()) return given;
    for (const char* c : {"shaders", "build/shaders", "../build/shaders"})
        if (fileExists(std::string(c) + "/gemm_nt_q4k.spv")) return c;
    return "shaders";
}

}  // namespace

int main(int argc, char** argv) {
    ofc::enableUtf8Console();
    std::string model, prompt, spv, system;
    int nGen = 128, ctx = 2048, chunk = 16, vramMb = -1;
    float temp = 0.8f, topP = 0.95f, repeatPenalty = 1.0f;
    int topK = 40, seed = 42;
    bool chat = false, raw = false, info = false, stats = false, stream = false, noBos = false, check = false;
    std::string tokenize, logitsOut, promptFile, tapsSpec, tapsOut, idsFile;

    auto need = [&](int& i, const char* flag) -> std::string {
        if (i + 1 >= argc) {
            std::fprintf(stderr, "infervk-lm: %s needs a value\n", flag);
            std::exit(2);
        }
        return argv[++i];
    };
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            usage();
            return 0;
        } else if (a == "-m" || a == "--model") {
            model = need(i, "-m");
        } else if (a == "-p" || a == "--prompt") {
            prompt = need(i, "-p");
        } else if (a == "-n" || a == "--tokens") {
            nGen = std::atoi(need(i, "-n").c_str());
        } else if (a == "--temp") {
            temp = (float)std::atof(need(i, "--temp").c_str());
        } else if (a == "--top-k") {
            topK = std::atoi(need(i, "--top-k").c_str());
        } else if (a == "--top-p") {
            topP = (float)std::atof(need(i, "--top-p").c_str());
        } else if (a == "--repeat-penalty") {
            repeatPenalty = (float)std::atof(need(i, "--repeat-penalty").c_str());
        } else if (a == "--seed") {
            seed = std::atoi(need(i, "--seed").c_str());
        } else if (a == "--ctx") {
            ctx = std::atoi(need(i, "--ctx").c_str());
        } else if (a == "--chunk") {
            chunk = std::atoi(need(i, "--chunk").c_str());
        } else if (a == "--vram-mb") {
            vramMb = std::atoi(need(i, "--vram-mb").c_str());
        } else if (a == "--check") {
            check = true;
        } else if (a == "--no-bos") {
            noBos = true;
        } else if (a == "--stream") {
            stream = true;
        } else if (a == "--chat") {
            chat = true;
        } else if (a == "--system") {
            system = need(i, "--system");
        } else if (a == "--raw") {
            raw = true;
        } else if (a == "--info") {
            info = true;
        } else if (a == "--tokenize") {
            tokenize = need(i, "--tokenize");
        } else if (a == "--moe-stats") {
            stats = true;
        } else if (a == "--logits") {
            logitsOut = need(i, "--logits");
        } else if (a == "--prompt-file") {
            promptFile = need(i, "--prompt-file");
        } else if (a == "--taps") {
            tapsSpec = need(i, "--taps");
        } else if (a == "--taps-out") {
            tapsOut = need(i, "--taps-out");
        } else if (a == "--ids") {
            idsFile = need(i, "--ids");
        } else if (a == "--spv") {
            spv = need(i, "--spv");
        } else if (!a.empty() && a[0] != '-') {
            if (prompt.empty()) prompt = a;
            else prompt += " " + a;
        } else {
            std::fprintf(stderr, "infervk-lm: unknown option %s\n", a.c_str());
            return 2;
        }
    }
    if (model.empty()) {
        usage();
        return 2;
    }
    if (!promptFile.empty()) {
        std::ifstream pf(promptFile, std::ios::binary);
        if (!pf) {
            std::fprintf(stderr, "infervk-lm: cannot read %s\n", promptFile.c_str());
            return 2;
        }
        std::stringstream ss;
        ss << pf.rdbuf();
        prompt = ss.str();
    }

    std::string err;
    if (info || !tokenize.empty()) {
        GgufFile g;
        if (!g.open(model, &err)) {
            std::fprintf(stderr, "infervk-lm: %s\n", err.c_str());
            return 1;
        }
        LmConfig c;
        if (!lmConfigFromGguf(g, c, err)) {
            std::fprintf(stderr, "infervk-lm: %s\n", err.c_str());
            return 1;
        }
        LmTokenizer tok;
        if (!tok.load(g, err)) {
            std::fprintf(stderr, "infervk-lm: %s\n", err.c_str());
            return 1;
        }
        if (!tokenize.empty()) {
            const std::vector<int> ids = tok.encodeSpecial(tokenize);
            std::printf("%zu tokens:", ids.size());
            for (int id : ids) std::printf(" %d", id);
            std::printf("\n");
            for (int id : ids) std::printf("  %d -> \"%s\"\n", id, tok.decodeOne(id).c_str());
            return 0;
        }
        std::printf("model:  %s\n", model.c_str());
        std::printf("arch:   %s\n", c.arch.c_str());
        std::printf("layers: %d, dim %d, heads %d/%d, head_dim %d, ffn %d\n", c.nLayer, c.dim, c.nHead, c.nKvHead,
                    c.hd, c.ffn);
        std::printf("vocab:  %d, context %d, rope theta %.0f, eps %.1e\n", c.vocab, c.ctxTrain, c.theta, c.eps);
        if (c.moe())
            std::printf("moe:    %d experts, top-%d, expert ffn %d%s\n", c.nExpert, c.nExpertUsed, c.ffnExp,
                        c.nShared > 0 ? ", shared expert" : "");
        else
            std::printf("moe:    none\n");
        uint64_t bytes[16] = {0};
        uint64_t count[16] = {0};
        for (const GgufTensor& t : g.tensors()) {
            const uint32_t k = (uint32_t)t.type;
            if (k < 16) {
                bytes[k] += t.nbytes;
                count[k]++;
            }
        }
        std::printf("tensors: %zu\n", g.tensorCount());
        for (uint32_t k = 0; k < 16; k++)
            if (count[k]) std::printf("  %-6s %4llu tensors %8.1f MB\n", ggmlTypeName((GgmlType)k),
                                      (unsigned long long)count[k], bytes[k] / 1048576.0);
        return 0;
    }
    if (check) {
        LmModel::Options o;
        o.ctx = ctx;
        o.dryRun = true;
        LmModel probe;
        if (!probe.load(model, defaultSpv(spv), o, err)) {
            std::fprintf(stderr, "infervk-lm: %s\n", err.c_str());
            return 1;
        }
        std::printf("%s\n", probe.describe().c_str());
        std::printf("all tensors resolved\n");
        return 0;
    }
    if (prompt.empty() && idsFile.empty()) {
        std::fprintf(stderr, "infervk-lm: -p <prompt> is required\n");
        return 2;
    }

    LmModel::Options o;
    o.ctx = ctx;
    o.vramMb = vramMb;
    o.chunk = chunk;
    o.forceStream = stream;
    LmModel model_;
    if (!model_.load(model, defaultSpv(spv), o, err)) {
        std::fprintf(stderr, "infervk-lm: %s\n", err.c_str());
        return 1;
    }
    const LmTokenizer& tok = model_.tokenizer();
    const LmConfig& cfg = model_.config();

    std::vector<int> ids;
    if (!idsFile.empty()) {
        std::ifstream idf(idsFile);
        if (!idf) {
            std::fprintf(stderr, "infervk-lm: cannot read %s\n", idsFile.c_str());
            return 2;
        }
        long v = 0;
        while (idf >> v) {
            ids.push_back((int)v);
            idf.ignore(1, ',');
        }
        std::fprintf(stderr, "ids: %zu from %s\n", ids.size(), idsFile.c_str());
    } else if (chat) {
        auto add = [&](const char* piece) {
            const int id = tok.idOf(piece);
            if (id >= 0) ids.push_back(id);
        };
        if (tok.idOf("<|im_start|>") < 0) {
            std::fprintf(stderr, "infervk-lm: this vocabulary has no ChatML tokens; use --raw\n");
            return 1;
        }
        add("<|im_start|>");
        for (int id : tok.encode("system")) ids.push_back(id);
        for (int id : tok.encode(std::string("\n") + (system.empty() ? "You are a helpful assistant." : system)))
            ids.push_back(id);
        add("<|im_end|>");
        for (int id : tok.encode("\n")) ids.push_back(id);
        add("<|im_start|>");
        for (int id : tok.encode("user")) ids.push_back(id);
        for (int id : tok.encode(std::string("\n") + prompt)) ids.push_back(id);
        add("<|im_end|>");
        for (int id : tok.encode("\n")) ids.push_back(id);
        add("<|im_start|>");
        for (int id : tok.encode("assistant")) ids.push_back(id);
        for (int id : tok.encode("\n")) ids.push_back(id);
    } else {
        ids = tok.encodeSpecial(prompt);
        if (!noBos && (cfg.arch == "llama" || cfg.arch == "mistral" || cfg.arch == "mixtral" || cfg.arch == "gemma3")) {
            if (tok.bosId > 0) ids.insert(ids.begin(), tok.bosId);
        }
    }
    if (ids.empty()) {
        std::fprintf(stderr, "infervk-lm: the prompt tokenized to nothing\n");
        return 1;
    }
    if (!raw) {
        std::fprintf(stderr, "model: %s\n", model_.describe().c_str());
        std::fprintf(stderr, "prompt: %zu tokens, ctx %d\n", ids.size(), cfg.ctxTrain);
    }

    if (!tapsSpec.empty()) {
        std::vector<int> taps;
        for (size_t i = 0; i < tapsSpec.size();) {
            size_t j = tapsSpec.find(',', i);
            if (j == std::string::npos) j = tapsSpec.size();
            taps.push_back(std::atoi(tapsSpec.substr(i, j - i).c_str()));
            i = j + 1;
        }
        std::vector<float> hs;
        int tpos = 0;
        if (!model_.evalTaps(ids, tpos, taps, hs, err)) {
            std::fprintf(stderr, "infervk-lm: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "taps: %zu tokens x %zu taps x %d dim, %.1f ms\n", ids.size(), taps.size(), cfg.dim,
                     model_.lastMs());
        if (!tapsOut.empty()) {
            if (FILE* f = std::fopen(tapsOut.c_str(), "wb")) {
                std::fwrite(hs.data(), 4, hs.size(), f);
                std::fclose(f);
                std::fprintf(stderr, "wrote %zu floats to %s\n", hs.size(), tapsOut.c_str());
            } else {
                std::fprintf(stderr, "infervk-lm: cannot write %s\n", tapsOut.c_str());
                return 1;
            }
        }
        return 0;
    }

    std::vector<float> logits;
    int pos = 0;
    if (!model_.eval(ids, pos, logits, err)) {
        std::fprintf(stderr, "infervk-lm: %s\n", err.c_str());
        return 1;
    }
    const double prefillMs = model_.lastMs();
    if (!logitsOut.empty()) {
        if (FILE* f = std::fopen(logitsOut.c_str(), "wb")) {
            std::fwrite(logits.data(), 4, (size_t)cfg.vocab, f);
            std::fclose(f);
            std::fprintf(stderr, "wrote %d logits to %s\n", cfg.vocab, logitsOut.c_str());
        } else {
            std::fprintf(stderr, "infervk-lm: cannot write %s\n", logitsOut.c_str());
            return 1;
        }
        return 0;
    }
    const size_t promptTokens = ids.size();

    LmSampler sampler;
    sampler.temp = temp;
    sampler.topK = topK;
    sampler.topP = topP;
    sampler.repeatPenalty = repeatPenalty;
    sampler.greedy = temp <= 0.0f;
    std::mt19937 rng((uint32_t)seed);

    std::vector<int> generated;
    generated.reserve((size_t)nGen);
    const int eos = tok.eosId;
    const int imEnd = tok.imEndId;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < nGen; i++) {
        if (pos >= cfg.ctxTrain) break;
        const int id = sampler.pick(logits.data(), cfg.vocab, generated, rng);
        if (id == eos || (imEnd >= 0 && id == imEnd)) break;
        generated.push_back(id);
        const std::string piece = tok.decodeOne(id);
        if (!piece.empty()) {
            std::fputs(piece.c_str(), stdout);
            std::fflush(stdout);
        }
        std::vector<int> one{(size_t)1, id};
        if (!model_.eval(one, pos, logits, err)) {
            std::fprintf(stderr, "\ninfervk-lm: %s\n", err.c_str());
            return 1;
        }
    }
    const double genMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("\n");
    if (!raw) {
        const double pt = promptTokens * 1000.0 / (prefillMs > 0 ? prefillMs : 1);
        const double gt = generated.empty() ? 0.0 : generated.size() * 1000.0 / (genMs > 0 ? genMs : 1);
        std::fprintf(stderr, "prompt %zu tok in %.0f ms (%.1f tok/s)\n", promptTokens, prefillMs, pt);
        std::fprintf(stderr, "gen    %zu tok in %.0f ms (%.2f tok/s)\n", generated.size(), genMs, gt);
    }
    if (stats && cfg.moe()) {
        const std::vector<uint64_t>& use = model_.moeStats();
        std::fprintf(stderr, "expert histogram:");
        for (size_t i = 0; i < use.size(); i++) std::fprintf(stderr, " %llu", (unsigned long long)use[i]);
        std::fprintf(stderr, "\n");
    }
    return 0;
}
