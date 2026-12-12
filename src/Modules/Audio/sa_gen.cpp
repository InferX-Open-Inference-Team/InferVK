// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 InferX Open Inference Team
// InferVK - see LICENSE at the repository root. No warranty.
// Stable Audio / MiniMax Music 3 generation driver: given a condition track, run the flow-matching
// sampler on the DiT and decode the latent with the vocoder. The autoregressive stage that produces
// the condition track is a separate component.
#include "SaGen.hpp"

#include "SaBpe.hpp"
#include "Modules/Model/Gguf.hpp"
#include "SaDepth.hpp"
#include "SaLm.hpp"
#include "SaDit.hpp"
#include "SaVae.hpp"
#include "Wav.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace ofc {
namespace audio {

bool saGenerate(const SaParams& p, std::string& err) {
    int latentLen = 0;
    if (p.ditPath.empty() || p.vaePath.empty()) {
        err = "generation needs --dit <gguf> and --vae <dav.safetensors>";
        return false;
    }
    SaDit dit;
    if (!dit.load(p.ditPath, p.spvDir, p.ditLayers, err)) return false;

    // condition track [frames, 2048]: either built from the stage A codes or read raw
    std::vector<float> cond;
    int condFrames = 0;
    if (!p.codesPath.empty()) {
        std::vector<float> states;
        int frames = 0;
        if (!saReadCodes(p.codesPath, frames, states, err)) return false;
        int latentLen = 0;
        if (!dit.encodeCond(states, frames, cond, latentLen, err)) return false;
        if (const char* cd = std::getenv("OFC_DUMP_COND")) {
            FILE* df = std::fopen(cd, "wb");
            if (df) {
                std::fwrite(cond.data(), 4, cond.size(), df);
                std::fclose(df);
            }
            double acc = 0;
            for (float v : cond) acc += (double)v * v;
            std::fprintf(stderr, "[cond] %zu floats (%.0f latent rows) rms %.4f\n", cond.size(),
                         (double)cond.size() / kCondWidth, std::sqrt(acc / std::max<size_t>(1, cond.size())));
        }
        condFrames = frames;
        std::printf("codes: %d frames -> cond %d latents (%.2f s)\n", frames, latentLen,
                    (double)frames / 25.0);
    } else if (!p.condPath.empty()) {
        FILE* f = std::fopen(p.condPath.c_str(), "rb");
        if (!f) {
            err = "cannot open condition track " + p.condPath;
            return false;
        }
        std::fseek(f, 0, SEEK_END);
        long bytes = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        cond.resize((size_t)bytes / 4);
        if (std::fread(cond.data(), 4, cond.size(), f) != cond.size()) {
            std::fclose(f);
            err = "short condition track";
            return false;
        }
        std::fclose(f);
        condFrames = (int)(cond.size() / kCondWidth);
        std::printf("cond: %d frames\n", condFrames);
    } else {
        err = "no --codes or --cond input";
        return false;
    }
    // trust the condition track length: encodeCond reports latentLen but the track is what it is
    const int L = condFrames > 0 ? (int)(cond.size() / kCondWidth) : 0;
    if (L < 2) {
        err = "condition track too short";
        return false;
    }

    std::mt19937 rng((uint32_t)p.seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t)kLatentChannels * L);
    for (auto& v : x) v = nd(rng);

    // Sigmas from the reference scheduler: 1 - linspace(1, 1/N, N), ascending, then 1.0.
    // sigma is the flow time (0 = noise), so Euler is x += (sigma_next - sigma) * v.
    std::vector<float> sig((size_t)p.steps + 1);
    for (int i = 0; i < p.steps; i++)
        sig[(size_t)i] = 1.0f - (1.0f - (float)i / (float)p.steps) ;
    for (int i = 0; i < p.steps; i++) sig[(size_t)i] = (float)i / (float)p.steps;
    sig[(size_t)p.steps] = 1.0f;

    std::vector<float> vc, vu, xc, xcu;
    std::vector<float> zeroCond((size_t)L * kCondWidth, 0.0f);
    for (int s = 0; s < p.steps; s++) {
        float t = sig[(size_t)s];
        float tn = sig[(size_t)s + 1];
        if (!dit.forward(x, L, t, cond, vc, err)) return false;
        if (p.cfg != 1.0f) {
            if (!dit.forward(x, L, t, zeroCond, vu, err)) return false;
            for (size_t i = 0; i < vc.size(); i++) vc[i] = vu[i] + (vc[i] - vu[i]) * p.cfg;
        }
        for (size_t i = 0; i < x.size(); i++) x[i] += (tn - t) * vc[i];
        if (p.verbose) {
            double rms = 0;
            for (float f : x) rms += (double)f * f;
            std::printf("step %d/%d  t %.4f -> %.4f  |x| rms %.4f\n", s + 1, p.steps, t, tn,
                        std::sqrt(rms / (double)x.size()));
        }
    }

    SaVae vae;
    if (!vae.load(p.vaePath, p.spvDir, err)) return false;
    std::vector<float> stereo;
    if (!vae.decode(x, L, stereo, err)) return false;
    {
        // the raw decoder output reaches full scale, so normalise instead of clipping
        float peak = 0.0f;
        for (float v : stereo) peak = std::max(peak, std::fabs(v));
        if (peak > 0.9f) {
            const float g = 0.9f / peak;
            for (auto& v : stereo) v *= g;
            std::printf("normalised by %.3f (peak was %.3f)\n", g, peak);
        }
    }
    Audio au;
    au.sampleRate = SaVae::kSampleRate;
    au.channels = 2;
    au.samples = std::move(stereo);
    if (!writeWav(p.outWav, au, 16, err)) return false;
    std::printf("wrote %s (%.2f s stereo %d Hz)\n", p.outWav.c_str(), au.seconds(), au.sampleRate);
    return true;
}

// ---- stage A: autoregressive codes -------------------------------------------------------------
struct CodesHeader {
    uint32_t magic = 0x4D4D3343;  // "MM3C"
    uint32_t version = 1;
    int32_t frames = 0;
    int32_t codebooks = kDepthCodebooks;
    int32_t semanticVocab = 1 << 14;
    int32_t reserved = 0;
};

bool saLmStage(const SaParams& p, std::string& err) {
    if (p.lmPath.empty() || p.depthPath.empty() || p.codesPath.empty() || p.frames <= 0) {
        err = "stage A needs --lm <gguf> --depth <gguf> --codes-out <file> --frames <n>";
        return false;
    }
    SaLm lm;
    if (!lm.load(p.lmPath, p.spvDir, err, p.frames + 64)) return false;
    SaDepth depth;
    if (!depth.load(p.depthPath, p.spvDir, err)) return false;

    // Text is tokenised with the Qwen2 BPE the LM GGUF embeds.
    std::vector<int> caps, lyr;
    {
        GgufFile tokFile;
        std::string e2;
        if (!tokFile.open(p.lmPath, &e2)) {
            err = e2;
            return false;
        }
        SaBpe bpe;
        if (!bpe.load(tokFile, e2)) {
            err = e2;
            return false;
        }
        caps = bpe.encode(p.caption.empty() ? std::string("instrumental, no vocals") : p.caption);
        if (!p.lyrics.empty()) lyr = bpe.encode(p.lyrics);
        if (!p.promptIds.empty()) caps = p.promptIds;
        std::fprintf(stderr, "caption: %zu ids, lyrics: %zu ids\n", caps.size(), lyr.size());
    }
    std::vector<int> prompt = {kTokImStart, kTokCaptionStart};
    for (int id : caps) prompt.push_back(id);
    prompt.push_back(kTokCaptionEnd);
    prompt.push_back(kTokLyricsStart);
    for (int id : lyr) prompt.push_back(id);
    prompt.push_back(kTokLyricsEnd);
    prompt.push_back(kTokImEnd);
    prompt.push_back(kTokAudioStart);

    std::vector<int> semantic, codes;
    std::vector<float> states;
    if (!lm.generate(prompt, p.frames, p.seed, p.lmCfg, p.lmTopK, &depth, semantic, codes, states, err))
        return false;

    FILE* f = std::fopen(p.codesPath.c_str(), "wb");
    if (!f) {
        err = "cannot write " + p.codesPath;
        return false;
    }
    CodesHeader h;
    h.frames = (int32_t)semantic.size();
    std::fwrite(&h, sizeof(h), 1, f);
    const int32_t cb = kDepthCodebooks;
    for (size_t i = 0; i < semantic.size(); i++) {
        int32_t sem = semantic[i];
        std::fwrite(&sem, 4, 1, f);
        std::fwrite(&codes[i * (size_t)cb], 4, (size_t)cb, f);
        std::fwrite(&states[i * (size_t)kDepthStates * kDepthHidden], 4,
                    (size_t)kDepthStates * kDepthHidden, f);
    }
    std::fclose(f);
    std::printf("stage A: %zu frames -> %s\n", semantic.size(), p.codesPath.c_str());
    return true;
}

// Reads a stage A file into the 8 fused hidden states the condition encoder wants.
bool saReadCodes(const std::string& path, int& frames, std::vector<float>& states, std::string& err) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = "cannot open " + path;
        return false;
    }
    CodesHeader h;
    if (std::fread(&h, sizeof(h), 1, f) != 1 || h.magic != 0x4D4D3343) {
        std::fclose(f);
        err = "not an MM3C codes file";
        return false;
    }
    const size_t hidden = (size_t)kDepthStates * kDepthHidden;
    const size_t perFrame = 4 + 4 * (size_t)h.codebooks + 4 * hidden;
    states.assign((size_t)h.frames * hidden, 0.0f);
    std::vector<uint8_t> buf(perFrame);
    for (int i = 0; i < h.frames; i++) {
        if (std::fread(buf.data(), 1, perFrame, f) != perFrame) {
            std::fclose(f);
            err = "short codes file";
            return false;
        }
        std::memcpy(&states[(size_t)i * hidden], buf.data() + 4 + 4 * (size_t)h.codebooks, hidden * 4);
    }
    std::fclose(f);
    frames = h.frames;
    return true;
}
}  // namespace audio
}  // namespace ofc
