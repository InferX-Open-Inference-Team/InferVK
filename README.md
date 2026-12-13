# InferVK

**Diffusion, audio and language-model inference on a self-built Vulkan compute engine.** No deep-learning
framework, no external runtime dependencies: a few CLI binaries + an optional HTTP server + 74 GLSL compute
shaders + [volk](src/Modules/GPU/volk) (single-file Vulkan loader) run SDXL text-to-image, a MiniMax-Music3
audio pipeline and GGUF language models — dense or mixture-of-experts — directly on the GPU.

The language-model side is meant to be general, not a single architecture: the runner already covers
causal decoders (chat, reasoning, long context), and the roadmap below extends the same executor to
encoder-only embedding models, encoder-decoder translation/summarisation models, hybrid linear-attention
architectures (Qwen3.5 / Qwen3-Next) and vision towers (mmproj) for image understanding.

> Provenance: the inference engine is built from scratch in this project. Model weights come from third parties (see [Weights](#weights));
> this project does not include, train, or redistribute any weights.

See [CHANGELOG.md](CHANGELOG.md) for the user-visible changes in each round (samplers, web UI, LAN access,
full-checkpoint GGUF/VAE, LoRA naming) and the current known issues.

## License

InferVK is free software, released under the **GNU Affero General Public License v3.0** (see [LICENSE](LICENSE)).

That means: use it for anything, study and modify it, redistribute it — but if you ship a modified
version, you must ship the source under the same license. There is no warranty.
`src/Modules/GPU/volk` is [volk](https://github.com/zeux/volk) by Arseny Kapoulkine and stays under its own
MIT license; that notice is kept in `volk.h`.

## Features

- **Pure Vulkan compute**: no matrix libraries, no model framework; push descriptors, dependency-tracked minimal barriers, cached command-graph replay
- **Bring your own weights**: a model *folder* is scanned and classified by header keys, so a diffusers tree, a single-file checkpoint, a full-checkpoint GGUF (UNet + embedded VAE) and a flat export all work
- **Free VAE**: any SDXL VAE (fp16 / bf16 / fp32 safetensors) can be dropped in independently of the UNet
- **One command end to end**: prompt in, PNG out (encoding → sampling → decoding → file), no intermediate tooling
- **Zero-dependency PNG**: hand-written deflate (fixed-Huffman LZ77), CRC32 and a `tEXt` block that embeds the generation parameters
- **Sampling recipes**: v-prediction and eps prediction, CFG, leading/trailing spacing, CFG rescale (mimic scale), dynamic thresholding, and nine samplers: Euler, Euler Ancestral, Heun, LMS, DPM2, DPM2 Ancestral, DPM++ 2M, DPM++ 2S Ancestral and DDIM
- **Fused attention**: one dispatch for reshape → QKᵀ → mask → online softmax → PV → writeback; a 64×64 register-tiled flash kernel for long self-attention
- **q8 GEMM vectorised loads**: packed-word / float4 staging, adaptive 64/128-row tiles; ~2.2–3.1 TFLOP/s on RX 580
- **LoRA merge**: Kohya/PEFT safetensors, diffusers + LDM naming, UNet and text-encoder deltas, conv/resnet targets, Q8 and fp32 weights (image quality is still under investigation — see [Known issues](#known-issues))
- **img2img and inpaint on a real VAE encoder**: the encoder half of the VAE is loaded and run
  (`conv_in → down blocks → mid → conv_out → quant_conv`), so a seed image becomes a latent the
  sampler understands; `--mask` blends the untouched region back every step
- **IP-Adapter (SDXL image prompt)**: CLIP ViT-H/14 vision tower + `image_proj` → 4 tokens, projected
  per cross-attention layer once per run and injected as a second attention branch (`--ip-adapter`,
  `--ip-image`, `--ip-scale`); diffusers semantics, ~0.03 s/step overhead at 512×640
- **Audio workflow (host CPU)**: WAV read/write at 16/24/32-bit, peak/RMS normalise, fades, silence
  trim, Kaiser-windowed-sinc resample, FFT convolution reverb, STFT spectrogram → PNG. This is audio
  *processing*; the engine has no mel-VAE/DiT, so there is nothing to generate from a prompt
- **HTTP API + web UI**: `infervk-server` exposes the same core, `webui/` is a dependency-free browser front end
- **Per-kernel GPU profiler**: `OFC_KERNEL_PROFILE=1` prints a GPU-millisecond table for every compute kernel
- **LLM inference (`infervk-lm`)**: GGUF language models with GQA, q/k RMSNorm, RoPE, SwiGLU / GeGLU,
  byte-level BPE or SentencePiece, KV cache, chunked prefill and temperature / top-k / top-p sampling.
  Causal decoders today — Llama / Qwen2 / Qwen3 / Mixtral / Qwen2-MoE / Qwen3-MoE, Gemma 3 (experimental)
- **Mixture-of-experts**: top-k router (`ffn_gate_inp` + `ffn_*_exps`), optional shared expert, weights
  sliced per expert and dequantised in-shader, so only the selected experts are ever read from disk or VRAM
- **Weights that fit the card**: every matrix is either resident (raw Q4_K/Q5_K/Q6_K/Q8_0 bytes) or streamed
  per layer through the in-step upload ring; an 8 GB card runs models larger than its VRAM
- **Z-Image-Turbo pipeline**: `--arch zimage` pairs a Qwen3-4B hidden-state encoder with a GGUF K-quant
  Z-Image transformer and the shared 16-channel Flux AE; Qwen and transformer never share VRAM, and the
  step arena is rewound per head/block so 512² fits an 8 GB card. Verified end to end and checked against
  a NumPy reference (see [Z-Image-Turbo](#z-image-turbo))

## Measured performance (RX 580 8 GB)

| Item | Value |
|---|---|
| SDXL 768×768, 20 steps, CFG 3.0 | ~4.2 s/step (sampling), ~112 s total |
| SDXL 512×512, 2 steps | ~1.95 s/step |
| q8 GEMM microbench 9216×1280×1280 | 9.65 ms (3.1 TFLOP/s) |
| VRAM usage | ~5.0 GiB in the UNet phase @768; device-local ceiling 6.0–6.1 GiB |

## Build

Requirements: CMake ≥ 3.20, a C++20 compiler, and the [Vulkan SDK](https://vulkan.lunarg.com/) (provides `glslc`).
Building needs `glslc`; a released binary does not — on first run it compiles the bundled GLSL sources itself.

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

Targets:

| Target | What it is |
|---|---|
| `infervkcore` | static library: the SDXL pipeline with no CLI and no sockets |
| `infervk` | image command line tool |
| `infervk` | unified entry: `infervk lm/image/audio/server <args...>` forwards to the backend executables; bare args mean `image` |
| `infervk-lm` | text generation backend (GGUF LLM, dense or MoE); also reachable via `infervk lm` |
| `infervk-audio` | MiniMax-Music3 text-to-audio |
| `infervk-server` | HTTP API + static file host for `webui/` |

Turn the front ends off with `-DINFERVK_BUILD_CLI=OFF` / `-DINFERVK_BUILD_SERVER=OFF`.

Ready-to-run launchers are not kept in this repository. Official builds are attached to
[GitHub Releases](https://github.com/InferX-Open-Inference-Team/InferVK/releases); build them locally with two CPack
generators:

- **Binary** — `cmake --build build --target package` (or `cpack -G ZIP` inside `build/`) produces
  `InferVK-<version>-win64.zip` / `-linux.tar.gz` with the executables, launchers, web UI, shaders and
  `README.txt`.
- **Source** — `cpack --config build/CPackSourceConfig.cmake` produces `InferVK-<version>-src.zip/.tar.gz`
  with the full sources, GLSL shaders, web UI and `packaging/` templates, minus build products and
  local launchers. `packaging/SOURCE.txt` covers the build steps.

Every launcher resolves paths relative to the package root, so it works from any cwd without a source tree.

### Shaders at runtime

`--spv` is now optional. All executables resolve their kernels the same way, through
`src/Modules/GPU/ShaderCache.cpp`:

1. `--spv <dir>`, then `INFERVK_SHADERS`;
2. `shaders/` beside the executable, one or two directories above it, and `share/infervk/shaders/` for installed layouts;
3. `shaders/` in the current directory (the old behaviour);
4. previously compiled shaders in the per-user cache.

The first directory containing every required `.spv` wins. If none does, the tool locates the GLSL sources
(`INFERVK_SHADER_SRC`, the source tree next to the binary, `share/infervk/shaders`, or `shaders/src` in the cwd) and
compiles only the missing kernels into `%APPDATA%\InferVK\shaders\<hash>` on Windows,
`$XDG_CACHE_HOME/infervk/shaders/<hash>` on Linux (fallback `~/.cache/infervk`), or
`~/Library/Caches/InferVK/shaders/<hash>` on macOS. `INFERVK_CACHE` overrides the cache root, and `INFERVK_GLSLC`
points at a specific `glslc`/`glslangValidator` (otherwise `VULKAN_SDK/Bin` and `PATH` are searched). Compilation is
verified by reading back the SPIR-V magic, so a partial or corrupt cache is rebuilt automatically.

`src/Modules/GPU/shaders/manifest.txt` is the single source of truth: CMake generates the build-tree SPIR-V from it,
the runtime cache uses the same recipes (including the `gemm_nt_q8_v` tile/bias variants) to compile on demand, and
`install()` ships the GLSL sources under `share/infervk/shaders/`. Adding a shader no longer means editing CMake.

## Usage

Point it at a model folder and nothing else:

```bash
build/infervk.exe -m /path/to/model "a lighthouse at dusk, oil painting"
```

A usable folder holds, in any combination:

```
model/
  noobaiXLNAIXL_vPred10Version-Q8_0.gguf    UNet (GGUF Q8_0)            <- preferred
  unet_fp16.safetensors                     UNet (diffusers or flat)   <- fallback
  text_encoder/model.safetensors            CLIP-L
  text_encoder_2/model.safetensors          OpenCLIP bigG
  vae.safetensors                           VAE (fp16 works)
  tokenizer/{vocab.json,merges.txt}         tokenizer 1
  tokenizer_2/{...}                         tokenizer 2
```

`--models <dir>` prints exactly how a folder was classified before anything loads:

```
$ build/infervk.exe --models -m model
  unet:    model/noobaiXLNAIXL_vPred10Version-Q8_0.gguf
  clip-l:  model/text_encoder/model.safetensors
  clip-g:  model/text_encoder_2/model.safetensors
  vae:     model/vae.safetensors
```

Override any single component when the layout is unusual: `--unet`, `--te1`, `--te2`, `--vae`, `--tok`, `--tok2`.
A full single-file checkpoint (`.safetensors` holding `model.diffusion_model.*`, `conditioner.embedders.*`,
`first_stage_model.*`) can supply the UNet, both text encoders and the VAE at once. The original
OpenCLIP bigG tower (`transformer.resblocks.*` with fused `in_proj`) is converted to the diffusers
layout on load. Add `--unet-q8` to encode the UNet to Q8_0 (a 6.9 GB fp16 SDXL checkpoint fits an
8 GB card); tokenizer files are still needed via `--tok/--tok2` or a model folder. A full-checkpoint
**GGUF** works too: the loader keeps only the `model.diffusion_model.*` tensors for the UNet (CLIP/VAE
still come from `--te1/--te2/--vae`), sizes the arena from the UNet subset instead of the whole file,
and dequantizes 1-D Q8 biases/norms to fp32. Q8_0, F16, BF16 and Q4_0 are read directly; **K-quants
(Q2_K–Q6_K) are dequantized and re-encoded to Q8_0 at load**, so a Q4_K_M/Q5_K_M/Q6_K UNet runs
through the same Q8 GEMM path (about 20 s extra load for a 2.6 GB UNet on the RX 580).

### Common flags

| Flag | Meaning |
|---|---|
| `--neg <text>` | negative prompt |
| `--steps <n>` / `--cfg <f>` | sampler length and guidance |
| `--size <n>` / `--width` `--height` | square edge or explicit canvas, multiples of 8 |
| `--sampler <name>` | `euler`, `euler_a`, `heun`, `lms`, `dpm2`, `dpm2_a`, `dpmpp_2m`, `dpmpp_2s_a`, `ddim` (`heun`/`dpm2`/`dpm2_a` use 2 model evals per step and run ~2x slower) |
| `--vpred` / `--zsnr` / `--dynthresh` / `--rescale <f>` | schedule and guidance options |
| `--seed <n>` | noise seed |
| `--lora <file>` / `--lora-scale <f>` | merge a LoRA safetensors at load time (default scale 1.0; repeatable, `file:strength` syntax) |
| `--ip-adapter <file> --ip-image <img>` | IP-Adapter (SDXL image prompt): reference image -> CLIP ViT-H/14 -> 4 tokens injected into every cross-attention layer |
| `--ip-scale <f>` | IP-Adapter weight (default 0.6; 0 disables the branch; diffusers semantics, so it reads stronger than ComfyUI at the same value) |
| `--ip-encoder <file>` | CLIP ViT-H/14 image tower; auto-detected next to the adapter (`image_encoder*/model.safetensors`) |
| `--ip-check` | load the image tower + adapter only, print embedding statistics, exit |
| `--unet-q8` | encode UNet weights to Q8_0 at load (safetensors, or GGUF F16/F32 tensors; fits fp32 SD1.5 / large SDXL checkpoints on 8 GB) |
| `--init <img.png> --denoise <f>` | img2img (the source is VAE-encoded, not pixel-seeded) |
| `--mask <mask.png> --mask-feather <n>` | inpaint; white = repaint, needs `--init` |
| `--mask-invert` | black = repaint |
| `--roundtrip` | encode then decode the seed image, no sampling; prints PSNR |
| `--out <file>` | `.png` (default) or `.ppm`; both are watermarked unless `--no-watermark` is given |
| `--no-watermark` | export without the burned-in engine mark (`tEXt` parameters are still written) |
| `--wm-style <name>` | `shadow` (default), `invert` or `frame` |
| `--no-vae` | stop after sampling, keep the latent only |
| `--decode <latent.bin> --vae <file>` | VAE-only: decode a saved `.ofcl` latent; no UNet/CLIP/tokenizer (`-m` can find `vae/`) |
| `--meta <image.png>` | print the parameters embedded in a generated PNG (no GPU) |
| `--line <image.png> [-m <dir>]` | print a runnable `InferVK ...` command reconstructed from the PNG metadata; `-m` resolves the recorded model name |
| `-v` | per-step timing |

```bash
# inspect a generated PNG (model, prompt, seed, sampler, ...)
InferVK --meta output/infervk_xxx.png

# print a rerunnable command from an image (resolves the model under the library root)
InferVK --line output/infervk_xxx.png -m E:/sdvkmodel

# latent -> PNG: only a VAE is needed
InferVK --decode output/infervk_latent.bin --vae E:/sdvkmodel/vae/noobai_vae_diffusers.safetensors --out out.png
```

IP-Adapter needs the SDXL adapter (`ip-adapter_sdxl*.safetensors`) plus its CLIP ViT-H/14 image tower;
both are loaded into a temporary arena before the UNet, so sampling only keeps the 5 MB of image K/V:

```bash
InferVK -m E:/sdvkmodel --ip-adapter E:/sdvkmodel/ipadapter/ip-adapter_sdxl_vit-h.safetensors \
     --ip-image ref.png --ip-scale 0.5 --steps 30 --cfg 3 --vpred --width 512 --height 640 "your prompt"
```

`--ip-scale` follows diffusers (`hidden += scale * attention(q, image_tokens)` in both CFG branches, the
negative branch running the zero-image projection), which reads stronger than the ComfyUI default at the
same value; 0.3-0.6 is the useful range on the checkpoints tested here.

`--line` reproduces the recorded model/prompt/negative/size/steps/cfg/seed/sampler/spacing and
`vpred`/`zsnr`. LoRA strength, `--weights-host` and hires settings are not stored in the metadata.
The model name is resolved recursively under `-m` (`.gguf` preferred); pass `--unet` to override.

Recommended recipe for a v-pred checkpoint at 768 on an 8 GB card:

```bash
build/infervk.exe -m model "your prompt, masterpiece" \
    --vpred --spacing leading --steps 20 --cfg 3.0 --size 768 \
    --neg "nsfw, worst quality, old, early, low quality, lowres"
```

`OFC_KERNEL_PROFILE=1` prints a per-kernel GPU-time table.

### Z-Image-Turbo

`--arch zimage` selects a separate pipeline: Qwen3-4B encodes the prompt, a GGUF K-quant Z-Image
transformer samples the 16-channel latent, and the shared Flux AutoencoderKL decodes it. Supply all
three components explicitly; the tokenizer is embedded in the Qwen GGUF:

```bash
build/infervk.exe image --arch zimage \
  --unet E:/ofc-data/z-image/z-image-turbo-Q4_K_M.gguf \
  --qwen E:/ofc-data/z-image/Qwen3-4B-Q4_K_M.gguf \
  --vae  E:/ofc-data/flux1/ae-bf16.safetensors \
  --prompt "a red sports car on a mountain road, sunlight, high detail" \
  --size 512 --steps 9 --cfg 1 --seed 7 \
  --step-mb 384 --scratch-mb 128 --spv build/shaders \
  --out output/zimage.png
```

`--arch zimage` defaults to 9 steps and CFG 1 (one transformer pass); `--steps` / `--cfg` still override.
Canvas edges must be multiples of 16. CFG > 1 runs a second Qwen encoding and a second transformer pass
(196 s instead of 97 s at 512²/9 steps) and stays well behaved — the sampler trace sweeps
`corr(lat, pred)` -0.385 → +0.728 instead of -0.774 → +0.546, and the composition is noticeably cleaner.
The 3.9 GB weight pool is split into a 2 GiB primary arena plus spill chunks, which is what lets it load
under WDDM at all; keep `--step-mb` at 384 or above for 512² and free system RAM before loading, since
256 MB is not enough for the joint-attention blocks.
On a low-RAM machine, cache the conditioning once and reuse it:

```bash
# first run: writes prompt conditioning (21 x 2560 floats)
ZIMAGE_CAP_OUT=output/zimage_cap.f32 build/infervk.exe image --arch zimage \
  --unet <transformer.gguf> --qwen <qwen3.gguf> --vae <ae.safetensors> --prompt "..." --steps 2 ...

# later runs: no Qwen load, --qwen can be omitted
ZIMAGE_CAP_IN=output/zimage_cap.f32 build/infervk.exe image --arch zimage \
  --unet <transformer.gguf> --vae <ae.safetensors> --prompt "..." --steps 9 --cfg 1 ...
```

`ZIMAGE_CAP_IN` requires CFG 1. Note that it also pins the prompt: the cached file holds one specific
Qwen encoding, so a new `--prompt` is silently ignored. Drop `ZIMAGE_CAP_IN` when you want the prompt to
actually steer the image.

Diagnostics:

| Variable | Effect |
| --- | --- |
| `ZIMAGE_DEBUG=1` | per-block arena usage, per-stage probe RMS, and per-step `sigma` / `dt` / `lat_rms` / `pred_rms` / `corr(lat, pred)` |
| `ZIMAGE_DUMP=<dir>` | writes full activations (`adaln`, `x_embed`, `x_refiner`, `ce`, `uni0`, `uni29`, `fn`, `fscale`, `final_out`, `lat_out`, ...) as raw `.f32` after `waitStep()`, for comparison against a reference implementation |
| `ZIMAGE_CAP_OUT=<file>` | writes the prompt conditioning so `ZIMAGE_CAP_IN` can reuse it |

`corr(lat, pred)` is the sanity check worth watching. The network emits `v = x0 - ε`, so on a healthy run
it starts negative and sweeps positive as the latent converges: a 9-step 512² run goes -0.774 → +0.546
with `pred_rms` flat around 1.4 → 1.1. A run that stays strongly positive from step 0, or whose
`pred_rms` grows, is diverging rather than denoising.

Note that the 3.9 GB transformer cannot share the device with the 2.4 GB Qwen encoder, so the two load in
sequence; the peak is the larger of the two, not the sum.

### FLUX.1 / FLUX.1-Krea

`--arch flux` (arch 3) runs FLUX.1-dev and its finetunes (e.g. FLUX.1-Krea) as a joint-attention DiT:
19 double blocks + 38 single blocks, T5-XXL + CLIP-L conditioning, and the shared 16-channel Flux AE.
Supply the five components explicitly (the DiT flag alone also selects this arch):

```bash
build/infervk.exe image --arch flux \
  --dit   E:/ofc-data/flux1/dit-fp8-00001-of-00004.safetensors \
  --t5    E:/ofc-data/flux1/t5-fp8-00001-of-00002.safetensors \
  --t5-tok E:/sdvkmodel/tokenizers/t5xxl/spiece.model \
  --te1   E:/ofc-data/flux1/clip-bf16.safetensors \
  --clip-tok E:/sdvkmodel/tokenizers/tokenizer \
  --vae   E:/ofc-data/flux1/ae-bf16.safetensors \
  --prompt "a red sports car on a mountain road, sunlight, high detail" \
  --size 512 --steps 8 --cfg 1 --guidance 3.5 --seed 7 \
  --spv build/shaders --out output/flux.png
```

- `--guidance` is the distilled guidance embedding (default 3.5); leave `--cfg 1` so no second
  transformer pass is run. Sharded `-of-0000N` DiT/T5 files are collected automatically.
- Both the plain diffusers `F8_E4M3` export and the Comfy-Org `fp8_scaled` export work. For the latter
  the engine applies each tensor's `<prefix>.scale_weight` multiplier during the GEMM, so Krea weights
  land at the same magnitude as ordinary FLUX weights.
- **Use verified, complete checkpoints.** A downloader that pre-allocates the file and marks it
  complete while leaving unwritten ranges as zeros produces silent garbage (a regular lattice before
  scale correction, noise after). Verify the SHA256 of any `fp8_scaled` download before trusting its
  output; a single all-zero `txt_in` / `time_in` weight is enough to ruin every image.
- At 512² / 8 steps this takes ~290 s on an RX 580 (about 34 s/step): 11.9 GB of fp8 weights cannot
  fit in 8 GB of VRAM, so the DiT streams them from disk each step. Expect similar steps for Krea.

## Text generation (`infervk lm`)

`infervk lm` (the `infervk-lm` backend) runs GGUF language models through the same engine. Weights stay in their file quantisation
(Q4_K / Q5_K / Q6_K / Q8_0 / F16 / F32) and are dequantised inside the GEMM kernels, so nothing is
re-encoded at load.

**Scope.** The executor is written for general inference, not one architecture family. What runs today is
the standard causal decoder: chat, reasoning models (the think block is just generated text), long context,
dense and mixture-of-experts. Encoder-only (embeddings), encoder-decoder with cross-attention, hybrid
linear-attention (Gated DeltaNet) and vision towers are the next milestones; each needs its own kernels
before it can be claimed, so they are listed as pending rather than advertised.

```bash
build/infervk-lm.exe -m model.gguf -p "Explain Vulkan push descriptors" -n 128 --temp 0.7
build/infervk-lm.exe -m model.gguf --chat --system "You are terse." -p "hi" --ctx 4096
build/infervk-lm.exe -m model.gguf --info            # architecture, quant mix, tensor count (no GPU)
build/infervk-lm.exe -m model.gguf --check           # resolve every tensor, no GPU
build/infervk-lm.exe -m model.gguf --tokenize "hi"   # ids + pieces
```

| Flag | Meaning |
|---|---|
| `-n <tokens>` | tokens to generate (default 128) |
| `--temp` / `--top-k` / `--top-p` / `--repeat-penalty` | sampling (`--temp 0` = greedy) |
| `--seed <n>` | RNG seed |
| `--ctx <n>` | context window (default 2048, capped by the model) |
| `--chunk <n>` | prompt tokens per forward pass (default 16, max 64); prefill is batched, not token-by-token |
| `--vram-mb <n>` | weight budget on the device (default 75% of device memory) |
| `--stream` | force per-layer streaming even when the weights would fit |
| `--chat` / `--system` | wrap the prompt in ChatML (`<|im_start|>` roles) |
| `--raw` | only generated text, no banners or timings |
| `--moe-stats` | expert histogram after generation |
| `--logits <file>` | dump the prompt-end logits as f32 (numeric checks) |

Supported layouts: llama.cpp tensor names (`blk.N.attn_q.weight`, `blk.N.ffn_gate_exps.weight`, …) and the
HF/diffusers names used by single-file conversions (`model.layers.N.self_attn.q_proj.weight`, …). Models
whose GGUF carries a HuggingFace `config_json` instead of the usual `*.block_count` keys are read from that
JSON (this is how the MiniMax-Music3 Qwen3-8B file runs).

Mixture-of-experts is routed on the GPU: a `moe_route` kernel softmaxes the router logits, picks the top-k
experts and renormalises their weights. Only the chosen experts' row ranges are staged, so a 4-bit 30B-A3B
model touches ~2 GB per token instead of 18 GB.

Not implemented: SentencePiece (Llama-2/Mistral) tokenizers, MLA (DeepSeek-V2/V3 attention), hybrid
SSM/attention architectures (Qwen3.5, Mamba), per-frequency RoPE scaling (Llama-3 long context) and
multi-token speculative decoding. The tokenizer is byte-level BPE with a GPT-2 style pre-tokeniser, so
digit grouping can differ from a Llama-3 tokenizer.

## HTTP API

```bash
build/infervk-server.exe -m model --port 7500
```

Then open `http://127.0.0.1:7500/`. The server binds loopback by default and serves one request at a time —
a single GPU can only run one job anyway. To use the UI from a phone/tablet on the same Wi-Fi:

```bash
build/infervk-server.exe --lan --port 7500 --web webui --out-dir output
```

It prints the LAN URLs it detects; allow TCP 7500 through the firewall if Windows asks. The HTTP API has no
authentication, so only do this on a trusted network.

In the release package, `start-server.cmd` (Windows) or `start-server.sh` (Linux/macOS) starts a single detached
instance (hidden console, log in `%TEMP%\infervk-server.log` on Windows, `~/.cache/infervk/server.log` elsewhere)
and opens the UI; `stop-server.cmd` / `stop-server.sh` unloads and stops it. Only one instance can bind port 7500 —
a second copy exits immediately, which is the usual reason a freshly opened server window "closes by itself". A
resident model is unloaded after 10 idle minutes (`--idle-unload <minutes>`, `0` disables) so closing the browser
does not leave several GB of VRAM pinned.

| Endpoint | Purpose |
|---|---|
| `GET /` | the web UI from `webui/` |
| `GET /api/info` | version, device, loaded model |
| `GET /api/models?dir=<folder>` | classification of a model folder |
| `GET /api/scan?dir=<folder>` | per-component lists (UNet/checkpoint, VAE, CLIP-L/G, LoRA) plus defaults for the web UI |
| `POST /api/generate` | one image per call (blocking) |
| `POST /api/generate?async=1` | returns a job id immediately; poll `/api/job` |
| `POST /api/cancel?id=<id>` | stop an async job at the next sampler step |
| `GET /api/job?id=<id>` | progress, step, elapsed, output path |
| `GET /api/image?path=<file.png>` | fetch a generated or uploaded image |
| `POST /api/audio/process` | run the audio node chain over a WAV in `input/` or `output/` |
| `GET /api/audio?path=<file.wav>` | fetch a rendered WAV |
| `GET /api/devices` | Vulkan devices plus the host-RAM entry |
| `POST /api/upload` | store a PNG/WAV the UI picked, returns its path |
| `POST /api/decode` | VAE-only latent → PNG: `{"latent":"input/x.bin","vae":"...","model":"..."}` |
| `POST /api/unload` | drop the resident UNet/VAE and free device memory |

`/api/generate` also accepts `"lora": "<path>", "loraScale": 0.8` to merge a LoRA before sampling.
Kohya/PEFT keys are supported in both diffusers and LDM naming; text-encoder deltas are merged while the
CLIP weights are loaded. `dora_scale` is currently ignored (standard LoRA is used). LoRA output quality is
still being validated — see [Known issues](#known-issues).

```bash
curl -s -X POST http://127.0.0.1:7500/api/generate \
  -H 'Content-Type: application/json' \
  -d '{"model":"model","prompt":"a lighthouse at dusk","width":768,"height":768,
       "steps":20,"cfg":3,"vpred":true,"spacing":"trailing"}'

# img2img: init is the path /api/upload returned
curl -s -X POST http://127.0.0.1:7500/api/generate \
  -d '{"model":"model","prompt":"same scene, winter","init":"input/xyz_ref.png",
       "denoise":0.55,"width":832,"height":1216,"steps":20,"cfg":4}'

# inpaint: mask is a second upload, white = repaint
curl -s -X POST http://127.0.0.1:7500/api/generate \
  -d '{"model":"model","prompt":"red umbrella","init":"input/xyz_ref.png",
       "mask":"input/xyz_mask.png","maskFeather":8,"denoise":0.85,
       "width":832,"height":1216,"steps":20,"cfg":4}'

# audio chain: ops are applied left to right, "op:key=value,key=value" joined by ';'
curl -s -X POST http://127.0.0.1:7500/api/audio/process \
  -d '{"input":"input/voice.wav","bits":24,"spectrogram":true,
       "ops":"trim:thresholdDb=-45,padSec=0.05;normalize-peak:targetDb=-1;resample:rate=48000"}'
```

Response: `{"ok":true,"outPath":"output/infervk_xxx.png","seed":1234,"totalMs":...,"width":768,"height":768}`.

The model stays resident between calls, so only the first request pays the load cost. Every field accepted by the
JSON body maps to a `GenParams` member; unknown keys are ignored, which keeps the API forward compatible.

## Web UI

`webui/` holds three static files (`index.html`, `style.css`, `app.js`) with no build step and no framework.
`infervk-server` serves them from the working directory, or from `--web <dir>`:

```bash
build/infervk-server.exe --port 7500 --spv build/shaders --web webui --out-dir output
```

Open `http://127.0.0.1:7500/` and set the model directory at the top. **扫描** walks that folder and fills the
component pickers — UNet/checkpoint, CLIP-L, CLIP-G, VAE and LoRA — while `（自动）` keeps the server-side
heuristics. Pick any file explicitly to override them, set a LoRA strength, then generate; settings and the last
prompt are kept in `localStorage`. The v-pred toggle is off by default and follows the selected UNet filename
(`vpred`/`v-pred` turns it on), so epsilon models such as WAI-Illustrious are not sampled with the wrong
prediction; check it manually only for a v-pred checkpoint whose filename has no marker. Scan counts just
`.gguf`/`.safetensors` files toward its 4000-file cap. The layout is a three-column direct-prompt studio:

- left rail: model components, LoRA (merged into Q8 at load), sampler/size, and the **Latent → PNG** card;
- centre: prompts, canvas with per-step progress, generate/cancel and download;
- right rail: output path and metrics, the **水印** (watermark) card, run log, and VRAM tips.

The interface is monochrome (ink on paper) with a single cool accent, `#5586a4`, taken from the wordmark;
type is **Ubuntu Mono** (the latin subset is bundled in `webui/fonts/`, see `fonts/NOTICE.txt`), with the
system CJK face as fallback. `webui/logo.svg` is the white wordmark used inside images, `webui/logo-ink.svg`
the ink variant used by the UI.

**清理显存** posts `/api/unload`: the UNet, CLIP and VAE weights are released and the Vulkan device is torn down, so
the next request pays the load cost again. **Latent → PNG** uploads an `.bin` latent and decodes it with the selected
VAE only — it unloads the resident UNet first so a 768×1024 decode fits in 8 GB of VRAM. `DoRA` files are currently
loaded as standard LoRA (`dora_scale` is ignored).

## Watermark, copyright and AI image safety

### Watermark

Anything exported from InferVK — the studio canvas preview, the **下载 PNG** button and CLI `--out`
images — carries a watermark burned into the pixels, bottom-left, at the image's native resolution:

```
INFERVK (engine wordmark)
30_768x1024_noobaiXL_vpred_v1.0      <- steps_width x height_checkpoint-name
seed 1234567890                      <- seed
```

The two lines are set in Ubuntu Mono (`webui/fonts/UbuntuMono-{Regular,Bold}.woff`); the mark scales with
`min(width, height)` and shrinks the type if a long model name would overflow. Every glyph samples the
pixels under its own cell, so a line crossing a light/dark boundary stays readable instead of inheriting
one wrong polarity from the whole block. The wordmark is filled from the SVG outline paths — `INFER` in the
ink of the style, `VK` in brand red `#ac162c` — so it is drawn at whatever size the image needs instead of
being scaled from a bitmap, and its red never inverts.

Three selectable styles share that layout:

| Style | CLI | Web UI | Look |
|---|---|---|---|
| Shadow (default) | `--wm-style shadow` | 阴影 | Contrast-aware ink with a clearly visible dark soft halo |
| Invert | `--wm-style invert` | 反色 | Clean per-glyph contrast with no outline |
| Frame | `--wm-style frame` | 相机条 | Camera-style light bottom strip: the `INFERVK` wordmark left, parameters right-aligned |

It is **on by default** and can be turned off in the **水印** card — that toggle only changes what the
browser exports: with it off the download is the original PNG, `tEXt` parameter block included; with it on
the canvas is re-encoded, so the marks are really in the pixels. The style selector is persisted in the
browser. The CLI burns the same mark into every written PNG/PPM by default; pass `--no-watermark` to write
the untouched file. The model token is the actual checkpoint name, never the literal word `model`.
The C++ renderer uses pre-rasterised Ubuntu Mono masks from `src/Modules/Diffusion/WatermarkAssets.hpp`
(generated from `webui/_assets.html`) and fills the wordmark from the path data in
`src/Modules/Diffusion/WatermarkVector.hpp` with a non-zero-winding scanline rasteriser, so no font file,
logo bitmap or browser is needed at inference time and the mark stays crisp at any canvas size. The HTTP bridge opts out (`p.watermark = false`) because the browser already
composites the mark — a server-side burn would double it.

The watermark identifies the engine and the parameters that produced a picture. It is not a copyright
claim, and it grants no rights over model weights or over the generated image.

### Copyright

- **Engine.** InferVK is AGPL-3.0-only. The web UI, the wordmark and the bundled font subsets ship under the
  same terms (the font keeps its own Ubuntu Font Licence 1.0, see `webui/fonts/NOTICE.txt`). The wordmark's
  VK is VK red (`#ac162c`); the UI accent stays the earlier `#5586a4`.
- **Weights.** Third-party, under their own licences (NoobAI-XL is Fair AI Public License, SDXL VAE / CLIP
  come from Stability AI). The engine licence says nothing about the weights — read the model card before
  commercial use or redistribution (see [Weight licensing](#weight-licensing)).
- **Output.** Who owns a generated image is decided by your local law plus the licence of the weights you
  loaded; some checkpoints restrict commercial use. Prompts, reference images and masks are yours to
  provide and yours to clear.
- When publishing, state: **engine = InferVK (self-built Vulkan compute); weights = third-party pretrained
  models**, and keep the watermark and parameters with the file.

### AI image safety

InferVK does not moderate prompts or outputs. That is a deliberate engineering choice for a local tool, and
it puts the responsibility on whoever runs it:

- Do not generate or distribute illegal content: sexualised minors, non-consensual intimate imagery of real
  people, violence or terrorism propaganda, hate and discrimination, fraud and disinformation.
- Do not use output to impersonate someone, forge documents, fabricate news, or otherwise cause harm to a
  person's body, property or reputation.
- Identifiable real people need their consent; label public posts as AI-generated and keep the watermark.
- Deployers of a shared instance are responsible for what their users generate with it.

The same text is available in the UI: the **条款** button in the top bar opens **使用条款** (watermark,
copyright, AI image safety, disclaimer).

## Model library manifest

A model folder can describe itself with a `manifest.json` (`schema: "sdvk.model-library/1"`): for each model it
declares the UNet, CLIP-L/G, VAE, tokenizers, recommended steps/CFG/sampler, source URL and SHA256; shared
components and LoRAs get their own sections. The file is plain JSON and is meant to be edited by hand or by a
download script. `E:/sdvkmodel/` is this workstation's library, with `fetch_loras.ps1` filling the Civitai LoRAs
once `$env:CIVITAI_TOKEN` is set; InferVK itself never stores credentials.

## Weights

When publishing generated images, state: **engine = InferVK (self-built Vulkan compute); weights = third-party pretrained models**.

The weight set used by this project (not bundled; obtain them yourself):

- **NoobAI-XL vpred-v1.0** (SDXL architecture, v-prediction) — official Q8_0 GGUF conversion from [civitai](https://civitai.com/models/833294)
- **SDXL VAE** (madebyollin/sdxl-vae-fp16-fix or equivalent) and the **CLIP-L / OpenCLIP bigG** text encoders — Stability AI open components

## Layout

```
src/Modules/
  Diffusion/  infervk.cpp (pipeline), Eval.hpp (library API), GenParams, ModelSet (folder classification),
              main.cpp (CLI), Safetensors reader
  Server/     infervk-server: HTTP + JSON, no dependencies
  GPU/        Vulkan engine (arenas, barrier tracking, kernel table, profiler) + shader manifest/cache + volk
  Lm/         infervk-lm: GGUF decoder config, byte-level BPE, KV cache, MoE routing, sampler
  Model/      GGUF reader (Q8_0, F16/BF16/Q4_0, K-quant dequant)
  Core/       tensor buffer helpers
webui/        static web front end
```

## Known issues

- **Z-Image-Turbo produces coherent images and follows the prompt.** Verified end to end at 512² / 9
  steps / CFG 1 through the real Qwen3-4B path, and the forward pass matches an independent NumPy
  reference stage by stage: `t_embedder` 6e-07, `x_embedder` 1.9e-06, `noise_refiner.0` 3.4e-05,
  `noise_refiner.1` 1.3e-05, `FinalLayer` 1.2e-05, all at correlation 1.000000. Two bugs had been
  cancelling the conditioning: Linear biases were added with the NCHW `bias_add` helper (bias broadcast
  along rows instead of features) and the `FinalLayer` SiLU had reversed `unary()` arguments. Rare
  attributes are still hit or miss — `bull-headed` in an otherwise exact statue prompt came out
  human-headed, which is the Q4_K_M quantisation plus the 9-step distilled schedule, not the pipeline.
  At 512² expect ~97 s wall clock on an RX 580, most of it in the 453-tensor transformer load.
- **Hassaku XL Lightning Q8 GGUF** (in the local model library) is marked `experimental` but no
  longer looks corrupted: 512² is outside its 1024² training distribution and produces kaleidoscope
  noise, while **768² with 4 steps / cfg 1.5 / eps is coherent** (with or without `--unet-q8`).
  Its recommended 1024² plan needs about 2950 MB weights + 1.5 GB step arena; on a 16 GB box with
  ~1.5 GB free system RAM the final scratch allocation fails, so close background apps (or add RAM)
  before testing 1024².
- **LoRA merging is numerically verified, but full strength is not universal.** Merges (linear and
  conv/LoCon) match a Python reference within 1.5e-8, and scale 0 is bit-identical to the base model.
  On WAI v170, RICH_BG at 0.3–0.5 is clean; at 1.0 with cfg 5 it can produce texture, while a NoobAI
  LoRA (x3d) behaves the same way on a mismatched base. Prefer 0.3–0.6 and test per base model.
- **SD1.5 sampling is not verified**: the fp32 checkpoint now loads (with `--unet-q8`) and reaches
  the sampler, but the first UNet step crashes inside `amdvlk64.dll` (hd=40/80 generic attention
  path). Loading/arena sizing is fixed; kernel-level debugging is still required.
- 8 GB cards are tight at 768² with full-checkpoint UNets; use 512–640² or lower `--step-mb`/`--scratch-mb`.
- The mobile web layout is functional but not fully redesigned; LAN access is intended for trusted networks
  (the HTTP API has no authentication).

## Roadmap

- [x] Direct PNG output (built-in, zero-dependency)
- [x] `--decode` mode: load the VAE only and decode a latent
- [x] Free model / VAE selection
- [x] HTTP API and web UI; direct-prompt studio with scan/progress/unload and LAN access
- [x] Nine samplers including DPM++ 2M/2S and DPM2
- [x] Full-checkpoint GGUF (UNet subset + embedded VAE, LDM→diffusers VAE keys)
- [ ] In-engine VAE decode at 768 (step-arena budget / chunked decode)
- [x] `--unet-q8`: single-file fp checkpoint UNet with on-the-fly Q8_0 encoding
- [x] K-quant GGUF (Q2_K–Q6_K) load-time conversion to Q8_0
- [x] Hotspot optimization: fused tiled attention, vectorised q8 GEMM loads, bias epilogue
- [x] LoRA key mapping and merge (Kohya / PEFT / LDM, UNet + text encoder); numerically verified
- [x] IP-Adapter SDXL (CLIP ViT-H/14 + image_proj, 70 cross-attention layers); numerically verified
- [x] Z-Image-Turbo end to end: Qwen3-4B conditioning, 6B S³-DiT sampling, Flux AE decode; verified
      against a NumPy reference and prompt-responsive
- [ ] IP-Adapter in the web UI / server API, multiple adapters, `ip_adapter_masks`, Plus variants
- [ ] DoRA magnitude application
- [x] Causal-decoder LLM inference (`infervk-lm`) with batched prefill
- [x] Mixture-of-experts: device-side top-k routing, per-expert weight slicing, shared expert
- [x] SentencePiece vocabularies (Gemma 3); byte-level BPE for the Qwen / Llama-3 families
- [ ] Encoder-only models and an embedding output mode (`--embed`, mean / CLS pooling)
- [ ] Encoder-decoder models with cross-attention (BART / mBART / Whisper), then T5 relative position bias
- [ ] Hybrid linear attention (Qwen3.5 / Qwen3-Next: Gated DeltaNet, gated attention, mrope)
- [ ] Vision towers from `mmproj` (ViT + 2D merger) for image understanding
- [ ] MLA attention (DeepSeek-V2/V3), per-frequency RoPE scaling
- [ ] Speculative decoding and a paged KV cache
- [ ] int4 weight variant / Winograd 3×3

## Weight licensing

InferVK's own code is AGPL-3.0-only, but that says nothing about the weights you generate with. The
checkpoints the project targets carry their own terms — **NoobAI-XL is under the Fair AI Public
License (faipl-1.0-sd)**, the SDXL VAE and the CLIP text encoders come from Stability AI's
open weights, and any LoRA you load may differ again.

Practical consequences:

- The engine's GPL license does **not** grant rights to the weights or to images you produce with them.
- Read the model card before commercial use; the Fair AI licenses restrict redistribution and require
  you to pass the license on with the model.
- The `tEXt` block frozen into every PNG names the checkpoint, so anyone can check which weights a
  picture came from.
