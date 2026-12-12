// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 InferX Open Inference Team
// InferVK - see LICENSE at the repository root. No warranty.
// Stable Audio Open Small: text conditioning (T5) + DiT + Oobleck decoder.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace ofc {
namespace audio {

constexpr int kCondWidth = 2048;       // condition track width (DiT channel 256..2303)
constexpr int kLatentChannels = 128;   // Flow-VAE latent channels

struct SaParams {
    std::string modelDir;   // .../stable-audio-small (holds model.safetensors, t5-base/, vae/)
    std::string prompt;
    std::string seconds = "6";  // duration as text so the CLI can keep it exact
    float secondsTotal = 6.0f;
    int steps = 8;
    int seed = 0;
    std::string outWav = "infervk_audio.wav";
    std::string spvDir = "build/shaders";
    std::string ditPath;    // MiniMax Music 3 DiT GGUF
    std::string vaePath;    // MiniMax vocoder safetensors
    std::string condPath;   // condition track [frames, 2048] f32 from the AR stage
    std::string lmPath;     // global LM GGUF (stage A)
    std::string depthPath;  // RVQ depth decoder GGUF (stage A)
    std::string codesPath;  // stage A output / stage B input
    int frames = 0;         // 25 Hz frames to generate (stage A); 0 = derive from the codes file
    std::vector<int> promptIds;  // caption token ids (stage A); empty = no caption
    std::string caption;         // free text caption, tokenised with the GGUF BPE
    std::string lyrics;          // free text lyrics
    float lmCfg = 1.5f;     // LM classifier-free guidance
    int lmTopK = 50;        // LM top-k before sampling
    int ditLayers = 0;      // 0 = all
    float cfg = 1.7f;       // DiT classifier-free guidance
    int threads = 0;         // 0 = hardware_concurrency
    bool verbose = true;
    // streaming: emit the decoded audio as chunks instead of one buffer
    bool stream = false;
    int chunkFrames = 8;     // latent frames per streamed chunk (8 = 16384 samples)
    int overlapFrames = 4;   // decode context on each side, dropped after crossfade
};

// Tokenizes `prompt`, runs the T5 encoder and returns [64][768] last_hidden_state (row major).
// Implemented on the CPU: the encoder is one-shot and tiny compared to the VAE.
bool saTextEncode(const SaParams& p, std::vector<float>& hidden, std::vector<int>& ids, std::string& err);

// Diagnostics: `--t5check <dumpDir>` writes our ids/hidden next to the torch reference dumps.
void saDumpT5(const SaParams& p, const std::string& outDir);

// Full generation. Writes `p.outWav`; returns false and fills `err` on failure.
bool saGenerate(const SaParams& p, std::string& err);

// Stage A: run the AR stack (global LM + RVQ depth decoder) and write the codes file.
bool saLmStage(const SaParams& p, std::string& err);

// Loads a stage A codes file: [frames], states [frames][8*4096].
bool saReadCodes(const std::string& path, int& frames, std::vector<float>& states, std::string& err);

}  // namespace audio
}  // namespace ofc
