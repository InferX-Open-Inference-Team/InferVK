# Changelog

All notable changes to InferVK. The project is pre-1.0; the format follows
[Keep a Changelog](https://keepachangelog.com/) and versions are approximate.

## 0.5.2 "Etna" — F1 · 2026-12-12

> Version-string normalisation: `0.4.6` shipped with `PATCH=6`, which the quaternary dial
> (VERSIONING.md §3) cannot express. `0.5.2` is the **same release** (`rev = 22` both ways:
> `0*32+4*4+6 = 0*32+5*4+2`), written in legal dial form. No behaviour change is implied by
> the rename itself; the shipped tag `v0.4.6` still points at `a25c64d`.
> 版本串规范化：`0.4.6` 的 PATCH=6 超出四进制刻度盘；`0.5.2` 是同一版本（`rev` 均为 22）的合法写法。

### Fixed

- **VAE/UNet 2× upsampling used bilinear instead of nearest.** diffusers' `Upsample2D` is
  `nearest` followed by a 3×3 conv; using bilinear smeared every generated image. Stage-by-stage
  diff against a torch reference showed error jump from 3e-5 to 2.2e-1 exactly at the first
  upsampler. `upsample2x.comp` now takes `inx[(oh>>1, ow>>1)]`. Decoder output matches torch to
  3.9e-6 relative; a 28-step SDXL generation is clean instead of ghostly.

### Added

- **Text→3D pipeline** (`tools/text2d3d.sh`): prompt → SDXL image → TripoSR coarse shape →
  DINOv3 condition → sparse DiT refine → GLB + 4-view preview, ~6.5 min end-to-end on an RX 580.
  `tools/triposr_ref.py` is a torch CPU reference for the TripoSR shape prior (ViT-B/16 →
  triplane transformer → NeRF density), run in two passes to fit the box's RAM.
  `tools/render_mesh.py` renders GLBs with auto up-axis (the DiT output's long axis is x) and
  vertex-clustering decimation for the 4 M-face result. `--max-tokens 6000` caps the DiT token
  budget so busy subjects fit the step arena alongside the resident weights.
- **main branch completeness.** `main` had drifted into a non-buildable state (CMake referenced
  uncommitted `DinoV3.cpp`/`ThreeD.cpp`/`spdit_fwd_ref.cpp`, and SparseDit/Mmdit called APIs
  absent from its headers). Took the complete `src/` tree from `inferroc-clean`, which was a
  strict superset of main's `src/`; main's own 53 tests/tools were preserved.

### Changed

- `main.cpp` / `server.cpp` / audio+lm front ends no longer hardcode `"0.4.0"` — the version,
  codename, stage, flare and ash now come from the generated `infervk_product.h` (rendered by
  `cmake/Product.cmake` from `VERSIONING.md`). `/api/info` reports the full product identity.
- `HANDOVER.md` §23.7–§23.10 document the TripoSR alignment, the upsampler root cause, the
  branch situation and the cat text→3D run.

## 2026-12-12 — Z-Image-Turbo runs

### Fixed

- **Z-Image-Turbo produced pure noise because the conditioning never reached the transformer.**
  Two defects, both in the forward pass:
  1. Linear biases were added with `bias_add.comp`, the NCHW conv helper that computes
     `x[i] += b[i / P]` — channel as row. A Linear needs `out[r][c] += bias[c]`, so every
     projection added `bias[row]` to all features of that row and read past the end of the bias
     vector once `rows` exceeded its length (`final_layer.linear.bias` is 64 wide and was applied
     to 1056 rows). Caught by noticing the `x_embedder` residual was constant along the feature
     axis (`resid rowmean rms == resid rms`).
  2. The `FinalLayer` SiLU had its `unary()` arguments reversed. `unary(x, y, ...)` reads `x` and
     writes `y`, so the modulation activation came from uninitialised arena memory and was written
     back over the timestep embedding while `tAct` kept stale data. The block FFN SiLU is in-place,
     which is why only the final layer showed it. Recovering the `tAct` the GPU actually consumed
     from a dumped `fscale` buffer exposed the bug — it contained -1.0, below SiLU's -0.2785 floor.
- **1-based position ids.** The reference starts the caption at `(1,0,0)` and the image at
  `(cap_len_padded + 1, 0, 0)`; 0-based ids shifted every 3-axis RoPE angle by one step.
- **Attention pad mask is only applied when `validLen < T`.** The reference never masks at batch 1.
- **`--steps 1` produced NaN in `adaln`**: `(1 - 1/steps) / (steps - 1)` is `0/0`.

### Fixed (GPU / LM)

- **The chunked weight pool was unreachable.** `gInit` builds a 2 GiB primary arena plus 1.5 GiB
  spill chunks so the RX 580's WDDM single-allocation ceiling is never hit, but only Z-Image called
  `allocParam()`; every other uploader used `G.paramArena.alloc()` directly, capping a resident
  model at 2 GiB regardless of pool size. `LmModel::uploadMat` was one of them, so Qwen3-4B
  (2.4 GB of tensors) died 14 MB into the primary arena with the spill arenas sitting empty.
- **`LmModel::plan` under-counted the resident budget** by ignoring the per-32-block fp32 scale
  buffer that `uploadMat` allocates for every Q8_0 mat — 1/8 of the Q8 footprint, ~20 MB for
  Qwen3-4B, enough for a model that fits on paper to fail at load.

### Added

- **Verified against an independent NumPy reference.** `t_embedder` 6e-07, `x_embedder` 1.9e-06,
  `noise_refiner.0` 3.4e-05, `noise_refiner.1` 1.3e-05, `FinalLayer` 1.2e-05, all correlation
  1.000000. The checks live in `zref.py` / `zchk1..4.py` (GGUF reader with F32/BF16/Q8_0/Q4_K/Q5_K
  dequantisers plus a full transformer-block re-implementation).
- `ZIMAGE_DUMP=<dir>` writes full activations after `waitStep()`; `ZIMAGE_DEBUG=1` adds per-stage
  probe RMS and per-step `corr(lat, pred)`. A healthy 9-step run sweeps -0.774 → +0.546 with
  `pred_rms` flat at 1.45 → 1.12 (`v = x0 - ε`); the broken one ran +0.594 → +0.959 with
  `pred_rms` exploding to 21.3.

### Changed

- README: Z-Image-Turbo is no longer `experimental`; documents the diagnostics table, the
  `ZIMAGE_CAP_IN` prompt-pinning gotcha and the `corr(lat, pred)` sanity check.

## 2026-12-13 (4) — Krea2 flow-matching sampler

### Added

- `krea2::sample()` and `infervk krea2-sample`: prompt -> Qwen3-VL 12-layer taps -> 8-step flow
  euler -> latent. Sigmas are shifted by 1.15 (`shift*s/(1+(shift-1)*s)`), the timestep handed to
  the DiT is `sigma*1000`, and there is **no classifier-free guidance** — Krea2-Turbo is
  step-distilled, so the negative branch is never evaluated rather than merely weighted to 1.
  The encoder runs first and is torn down before the DiT loads, because 4.08 GiB + 3.92 GiB does
  not fit an 8 GB card.

### Known issue

- The two-phase handoff fails on a 16 GB host: the encoder's 4.08 GiB device-local mirror is not
  released before the DiT asks for its 4.2 GiB pool (`OUT_OF_HOST_MEMORY`). Z-Image survives the
  same pattern only because its Qwen3-4B is 2.4 GB. Candidates: fix the release path in
  `gpu::gShutdown()`, quantise the encoder to Q6_K/Q4_K_M, or cache the 12 taps to disk so the
  sampling phase never loads the encoder. See `HANDOVER.md` §24.22.

## 2026-12-13 (3) — Krea2 SingleStreamDiT, and three dequant/layout bugs

### Fixed

- **Q4_0 dequantisation read an interleaved layout.** llama.cpp's `block_q4_0` stores the 16 low
  nibbles first and the 16 high nibbles after them (value j and j+16 share byte j);
  `Gguf::readFloat` interleaved them instead, which transposes every 32-value group. Krea2's
  patch-embedding weight is Q4_0, so its image branch started out wrong.
- **SwiGLU hidden width in Krea2's text-fusion block** came from the model width (2560) instead of
  the gate projection's row count (6912), so `silu` only touched the first 37% of the activation.
- **Layerwise transpose strides** (12-layer axis to feature axis) had source and destination
  swapped.
- **`krea2_turbo-q2k-pig.gguf` had an unaligned data section.** Rewriting `general.architecture`
  from "llama" to "pig" shortened the header by two bytes without moving the tensors, so the data
  starts at 27838 while `align32(end of tensor table)` is 27840. Every spec-following reader then
  reads every tensor two bytes off — silently, because the tensor table itself is fine.
  `tools/gguf_repair_align.py` inserts the missing padding; the repaired file is
  `krea2_turbo-q2k-pig-fixed.gguf`.

### Added

- **Krea2 SingleStreamDiT** (`src/Modules/Diffusion/Krea2.*`): 28 single-stream blocks with
  AdaLN-single modulation, GQA 48/12 + per-head QK-norm + sigmoid-gated attention, SwiGLU, 3-axis
  RoPE (axes [32,48,48], theta 1000), the 2+2 text-fusion blocks and the 12->1 layer projector.
  Weights stay in GGUF Q2_K and are dequantised inside `gemm_nt_q4k`.
- `infervk krea2-dit` — one forward pass from a conditioning + latent file, with `KREA2_DUMP`
  writing every stage for diffing against `tools/krea2_ref.py` (an independent NumPy
  implementation over the same GGUF).
- `tools/krea2_ref.py`, `tools/gguf_repair_align.py`.

### Notes

- 4x4 latent (21 tokens) matches the reference over all 28 blocks to `max 2e-5`, `mean 3e-6`.
  At 273 tokens the divergence is ~1.4% relative: Qwen3-VL's massive activations make the
  attention logits large, so the softmax is near one-hot and f32 noise can change the dominant key.
- Still missing before an image: the 8-step euler sampler (flow shift 1.15, cfg 1) and the
  Qwen-Image 3D VAE decoder.

## 2026-12-13 (2) — Krea2 text encoder, and the qwen3 attention row-width bug

### Fixed

- **qwen3 attention wrote past the end of every row.** `qb`/`attn` were allocated and strided by
  `dim`, but qwen3's q width is `n_head * head_dim` — 4096 for Qwen3-4B against `dim` 2560. The
  q projection, RoPE and the attention output all ran with a 2560-float row stride, so 1536 values
  per row spilled into the next row and `o_proj` read a mixture of two tokens. Qwen2/LLaMA have
  `n_head * head_dim == dim`, which is why this stayed hidden; **Z-Image's text conditioning has
  been numerically wrong since it landed — fatally so**. The attention scratch is now sized by the
  q width and every stride follows it (`QD == dim` reproduces the old behaviour exactly for other
  arches). Against a torch reference the layer-2..5 hidden states went from `max 1.6..6.4` to
  `max 1.3e-4`, `mean 7.5e-7`. A/B on Z-Image-Turbo (same prompt/seed/steps): the old row stride
  renders abstract colour bands, the fixed one renders the requested red sports car on a mountain
  road. The earlier "Z-Image converges" conclusion came from a stored output that was noise.
- **Norm/bias uploads bypassed the spill arenas.** `out_norm`, per-head qk-norms and attention
  biases called `G.paramArena.alloc()` directly, which caps at the 2 GiB primary arena; a 4.08 GiB
  text encoder filled it and the 10 KB norm upload died with `arena out of memory`. They now go
  through `gpu::allocParam()` like every other tensor.
- **`<|im_start|>` was spelled out by the BPE.** ChatML prompts tokenized to 78 pieces instead of
  51. `LmTokenizer::encodeSpecial()` splits literal control tokens (`token_type == 3`) out before
  the BPE and matches HuggingFace token-for-token.

### Added

- **Krea2 text conditioning** (`src/Modules/Diffusion/Krea2Te.*`): Qwen3-VL-4B with the 12-layer
  hidden tap ComfyUI uses (`hidden_states[2,5,...,35]` = the state *entering* each layer), Krea2's
  system template, and the system+user prefix strip. 17 tokens x 12 taps x 2560 in 593 ms.
- `LmModel::evalTaps()` — multi-layer hidden capture (`evalHidden` is unchanged).
- `tools/krea2_te_convert.py` converts ComfyUI's fp8-scaled Qwen3-VL-4B safetensors into a qwen3
  GGUF (Q8_0, visual tower dropped): 5.24 GB fp8 -> 4.08 GiB, 398 tensors. The fp8 decode matches
  `torch.float8_e4m3fn` for all 256 byte values. Note the `weight_scale` there is **per-tensor**,
  not block-scaled as previously assumed.
- `tools/krea2_te_ref.py` — torch CPU reference that reads the *same* GGUF, so the comparison
  isolates the forward implementation from quantization.
- `infervk krea2-te --qwen <te.gguf> --prompt "..."` plus `--prompt-file`, `--ids`, `--taps`,
  `--taps-out` on `infervk-lm`.

### Notes

- Text-only Qwen3-VL needs no M-RoPE: with identical positions on all three axes, `mrope_interleaved`
  reproduces plain 1-D RoPE bit-for-bit (verified over every hidden state).
- Chunked prefill is bit-exact against a single pass (chunk 5 vs 64, all states `max diff 0`).
- Validation covers layers 0-5 against torch; layers 6-35 are the same loop body and are covered by
  the converter's per-layer shape assertions plus a full 398-tensor upload. See `HANDOVER.md` §24.20.

## 2026-12-13 — FLUX fp8_scaled, SD1.5 single-file, checksum trap

### Fixed

- **FLUX/Krea `fp8_scaled` checkpoints applied no per-tensor weight scale.** Comfy-Org exports store
  `<prefix>.weight` as `F8_E4M3` plus `<prefix>.scale_weight` as a scalar F32 multiplier; decoding
  only the fp8 bytes inflated weights ~1000x and produced a regular lattice. The scale now flows
  through `Slot.wscale` into `gemm_nt_fp8` (carried in the unused `pad` push-constant).
- **Single-file SD1.5 checkpoints passed via `--unet` could not resolve.** They were not recognised
  as full checkpoints and both CLIP-G and `tokenizer_2` were demanded unconditionally. The missing
  CLIP-G check moved to the arch that actually needs it (SDXL/FLUX) and the tokenizer falls back to
  the checkpoint's own directory.
- **`Engine::flushRecorded()`** added as a debug primitive: submit + wait mid-step, then reopen a
  command buffer on the same arenas, so a GPU fault is attributed to the dispatching kernel.

### Added

- README FLUX.1 / Krea section with a verified command; CLI help now lists `--arch flux`, `--dit`,
  `--t5`, `--t5-tok`, `--clip-tok`, `--guidance`, `--flow-shift`.

### Notes

- Krea's remaining weak prompt adherence was traced to a **corrupt sparse download**, not code:
  the downloader marked the file complete while leaving 22% of its bytes as zero holes. After an
  HTTP-Range repair the checkpoint produces coherent images. HuggingFace now serves a xet-repacked
  copy whose bytes differ from the recorded LFS SHA256, so verify against the CDN, not a stale hash.
  See `HANDOVER.md` §24.12–24.14.

## 2026-12-07

### Changed

- **Vector wordmark, no baked logo.** The `INFERVK` mark is now filled from the supplied SVG's outline paths
  (`src/Modules/Diffusion/WatermarkVector.hpp`, mirrored by `Path2D` in `webui/app.js`) with a non-zero-winding
  scanline rasteriser, instead of being sampled from embedded RGBA sheets. `INFER` takes the style's ink, `VK`
  keeps brand red `#ac162c`. The mark is sharp at every canvas size, the two `kLogo*` blobs and
  `webui/strip-logo.svg` are gone, and the camera strip shows the wordmark itself rather than the old
  arrows-plus-`SEGMENTATION FISH` badge at a fixed resolution.
- **Camera strip.** Left padding and mark height are rebalanced (`band * 0.32` / `band * 0.54`) so the wordmark
  reads as maker's chrome instead of filling the bar.
- **Lower peak VRAM.** The SDXL GEGLU feed-forward is two half-width Q8 GEMMs instead of one full-width GEMM
  plus two crops (3x F x rows live instead of 4x), the CLIP-G to UNet param-arena handover now waits for
  `vkDeviceWaitIdle` plus a 2 s drain so WDDM actually returns the freed pages, and the automatic step-arena
  estimate no longer double-counts the driver's allocation padding (102 % + 16 MB rather than 105 % + 48 MB).
  Around 1 GB less live memory on the 768-2048 canvases.

## 2026-12-06

### Added

- **Crisp camera-strip badge.** The embedded badge is a transparent, ink-on-light adaptation of the supplied SVG —
  double arrows, SEGMENTATION FISH microtype and `INFER` in ink, `VK` in brand red — so it sits on the light strip
  without a black block. Its four bilinear samples are accumulated before one blend; sequential blends had left
  opaque pixels partly transparent and showed a checkerboard.

- **Three watermark styles.** `--wm-style shadow|invert|frame` (CLI) and the 阴影 / 反色 / 相机条 selector in the
  watermark card (persisted) share one renderer. Shadow is the default and adds a clearly visible dark soft halo;
  invert is clean per-glyph contrast with no outline; frame draws a camera-style light bottom strip with the
  supplied `INFER VK` badge (double arrows, SEGMENTATION FISH microtype, VK red) on the left and
  right-aligned parameters. Each glyph samples the pixels under its own cell, so lines crossing
  a light/dark boundary stay readable, and the VK red in the wordmark is a colour mask that is never inverted.
- **Two release flavours.** CPack builds a binary package (`InferVK-<version>-win64.zip` / `-linux.tar.gz`:
  launchers, executables, web UI, precompiled SPIR-V, GLSL sources and `README.txt`) and a source package
  (`InferVK-<version>-src.zip/.tar.gz`: the full tree minus build products and local launchers). Launcher paths
  are all relative to the package root; `packaging/SOURCE.txt` documents the build steps. Both packages are
  attached to the matching GitHub Release, which is the canonical download location.
- **Portable shader discovery and first-run compilation.** `ShaderCache.cpp` resolves `.spv` files from `--spv`,
  `INFERVK_SHADERS`, executable-relative folders, `share/infervk/shaders`, the cwd and the per-user cache. When no
  complete set exists it compiles the missing kernels from the bundled GLSL sources with `glslc` (or
  `glslangValidator`) into `%APPDATA%/InferVK/shaders/<hash>` / `$XDG_CACHE_HOME/infervk/...`, verifies the SPIR-V
  magic and reuses the cache on later runs. `INFERVK_SHADER_SRC`, `INFERVK_CACHE` and `INFERVK_GLSLC` can override
  each location. `infervk` no longer fails with `cannot open shader shaders/gemm_nn.spv` when launched from another cwd.
- **Watermarked exports (on by default), in the browser and in the CLI.** The studio canvas composites the
  engine wordmark plus `steps_WxH_<checkpoint-name>` and `seed <n>` (`Ubuntu Mono`) into the bottom-left
  corner at native resolution, so the preview is exactly what **下载 PNG** writes. The CLI burns the same
  block into every `--out` PNG/PPM with `Watermark.hpp` + generated `WatermarkAssets.hpp` (8-bit Ubuntu Mono
  masks and logo RGBA bitmaps — no runtime font dependency); `--no-watermark` opts out. The HTTP bridge sets
  `p.watermark = false` to avoid a second mark under the browser composite. Block size follows `min(w, h)`,
  the type shrinks for long names, and the pixels under the block are sampled to pick white-on-dark or
  ink-on-light. The **水印** card toggles the browser side and persists the choice; with it off the download
  is the untouched PNG (`tEXt` intact). The token after the size is the real checkpoint name, never a
  literal `model`.
- **使用条款 dialog** (`条款` in the top bar): watermark/identity, copyright, AI image safety, disclaimer.
  The README gained the same content as “Watermark, copyright and AI image safety”.
- `webui/fonts/UbuntuMono-{Regular,Bold}.woff` (latin subsets, Ubuntu Font Licence 1.0) with
  `fonts/NOTICE.txt`; the UI, the watermark and the wordmark all use that face.

### Changed

- **Smaller watermark, honest model name.** The burned-in block scales at `min(w,h)/58` with an 8 px floor
  instead of `/38` with a 10 px floor, cutting its height from roughly 12% to 8% of the canvas. A `--save-latent`
  file now carries an optional trailing `OFCM` chunk with the source checkpoint, so `--decode` marks the model
  that made the pixels instead of the VAE used to decode them; legacy latents fall back to an explicit `--unet`
  or omit the model segment entirely. Both the CLI and the web UI use the new proportions.
- **VAE decode memory regression.** `initArenas()` now reuses pools that already fit and shrinks when a much
  smaller budget is requested, so the tiled retry no longer reallocates a multi-GB arena for every tile after a
  failed full decode. `--vstep-mb` is now a hard budget instead of being overridden by the automatic estimate.
- **No launchers tracked in the source tree.** `bin/*.cmd` and the root `start-infervk-server.cmd` /
  `stop-infervk-server.cmd` were removed from the index and added to `.gitignore`, so they stay usable locally
  without being published. The package ships `infervk.cmd`, `start-server.cmd`, `start-server.ps1` and
  `stop-server.cmd` (or their Unix equivalents); the server logs to `%TEMP%` and tracks its PID so stopping it
  cannot kill an unrelated CLI process.
- **One shader manifest.** `src/Modules/GPU/shaders/manifest.txt` replaces the hard-coded CMake shader list and the
  five separate variant commands; CMake and the runtime cache both read it. `install()` now ships the binaries and
  the GLSL sources, and `--spv` help text documents auto-discovery.
- **New visual identity.** Monochrome ink-on-paper palette with one accent, `#5586a4`, sampled from the
  wordmark — replaces the indigo instrument panel. Ubuntu Mono is the UI face (CJK falls back to the system
  font); numerals, paths and logs stay tabular.
- **New wordmark.** `webui/logo.svg` (white letters, VK red `#ac162c`) and `webui/logo-ink.svg` (ink letters,
  same red VK); the empty-canvas placeholder, the favicon and both watermarks follow it. The UI accent
  remains `#5586a4` as previously specified.
- Mobile top bar collapses `条款` / `清理显存` to icon buttons so the logo, status pill and actions fit; the
  stage image rules are scoped to direct children so the placeholder logo is no longer stretched.

### Verified

- `shader_cache_test` (no Vulkan device): accepts an existing `.spv` directory, compiles a cold cache with `glslc`,
  and — from an isolated cwd with no prebuilt shaders — discovers the GLSL sources and compiles into the user cache.
  `cmake --build` recreated all 91 manifest recipes and linked `infervk-server`; the CLI object and help text were
  checked via a temporary link (the on-disk `infervk.exe` was still held by a running process).
- Headless Chrome at 1440 and 500 (both sides of the 900 px breakpoint): no horizontal overflow, header
  complete, output sheet shows the watermark card, terms dialog scrolls at 820×900.
- Watermark read back from the exported canvas at 768×1024, 1024×1024 and 512×768 over light and dark
  artwork: logo drawn from the SVG (not the text fallback), two mono lines legible, nothing clipped.
- The C++ renderer was built and run without a GPU at 768×1024 on both light and dark fields: `INFERVK`
  with the red VK, `30_768x1024_noobaiXL_vpred_v1.0` and `seed 1234567890` all legible, inside the margins.

## 2026-12-04

### Changed

- **The project is now InferVK.** `project(InferVK)`, `infervkcore`, and the binaries `infervk`
  (image), `infervk-lm` (new), `infervk-audio`, `infervk-server`; CMake options are
  `INFERVK_BUILD_CLI` / `INFERVK_BUILD_SERVER`; `bin/` and the start/stop scripts follow. The
  `ofc` C++ namespace, `OFC_*` environment variables, the `.ofcl` latent container and the
  `sdvk.model-library/1` manifest schema are unchanged on purpose: they are wire formats and
  would break existing models, scripts and manifests. `bin/sdvkgen.cmd` and `bin/sdvk-server.cmd`
  remain as one-line forwarders.

### Added

- **`infervk-lm`: GGUF language-model inference (causal decoders first).** Llama / Qwen2 / Qwen3 / Mixtral / Qwen2-MoE /
  Qwen3-MoE layouts, GQA, q/k RMSNorm, partial RoPE, SwiGLU, byte-level BPE read from the GGUF,
  KV cache, chunked prefill (up to 64 tokens per pass with a causal mask), and
  temperature / top-k / top-p / repetition-penalty sampling with streamed output.
  Weights keep their file quantisation (Q4_K / Q5_K / Q6_K / Q8_0 / F16 / F32) and are
  dequantised in the GEMM; F16/BF16 and Q8_0 matrices get a repacked staging path instead of a
  re-encode of the whole file.
- **Mixture-of-experts.** `ffn_gate_inp` router + `ffn_{gate,up,down}_exps` expert tensors, optional
  shared expert, and a new `moe_route` compute shader that softmaxes the router logits, picks the
  top-k experts and renormalises. Expert weights are sliced per expert (`rowsPerExpert`) so only the
  selected experts are staged per token.
- **Residency policy.** If the weights + KV cache + scratch fit the `--vram-mb` budget they are
  uploaded once and every layer runs without a transfer; otherwise each layer is streamed through
  the in-step upload ring, and MoE layers upload only the routed experts.
- `--info` / `--check` / `--tokenize` / `--logits` diagnostics. `--info` and `--check` need no GPU.
- `lm_mask` compute shader: causal mask with an absolute-position offset for batched prefill.
- `tools/make_tiny_gguf.py` (synthetic dense / MoE / Q8 models) and `tools/lm_ref.py` (numpy
  reference forward) for numeric regression without a real checkpoint.

### Verified

- Synthetic 2-layer dense, MoE (4 experts, top-2, shared expert) and Q8_0 models on the RX 580:
  engine logits vs the numpy reference, `max|diff| 1.19e-7` / `8.9e-8`, correlation 1.00000000, for
  single-token decode, an 11-token prompt and a 16-token batched prefill.
- The same numbers hold with `--stream`, i.e. the per-layer upload path and the resident path agree
  bit-for-bit.
- Expert routing is exercised: a 12-token generation over 4 experts gives histogram `18 28 42 28`.

### Notes

- Attention scores are scaled by `1/sqrt(head_dim)` on the query (one `sa_scale` dispatch) rather
  than a separate pass over the score matrix; the first implementation missed the factor entirely
  and matched the reference only after it was added.
- Not implemented yet: SentencePiece tokenizers, MLA (DeepSeek-V2/V3), hybrid SSM/attention models
  (Qwen3.5 rejects with a clear message), Llama-3 per-frequency RoPE scaling, speculative decoding.
- No real dense/MoE checkpoint was available on this machine; the Qwen3-8B file that exists locally
  is the MiniMax-Music3 language model (5.85 GB Q5_K_M), which `--check` resolves completely but
  was not run end to end (it exceeds the approved smoke-test scope).

## 2026-11-28

### Added

- **MiniMax Music 3 is complete end to end.** `infervk-audio --lm-stage --lm <lm.gguf> --depth <depth.gguf>
  --codes-out song.codes --frames N --caption "..."` runs the autoregressive half and writes an
  MM3C codes file; `infervk-audio --codes song.codes --dit <dit.gguf> --vae <dav> --steps 20 --out
  song.wav` renders it. The two stages never coexist: the 5.85 GB LM is gone before the 1.6 GB DiT
  loads, which is what makes the whole model fit an 8 GB card.
- `SaLm`: Qwen3-8B (36 layers, 32/8 GQA, q/k RMSNorm, RoPE theta 1e6) with the weights streamed from
  the GGUF per token. `SaBpe` reads the Qwen2 byte-level BPE out of the same GGUF, so captions and
  lyrics are real text. `SaDepth` runs the RVQ depth decoder (4 layers, 7 codebooks) and feeds
  `(embed(semantic) + sum of the seven acoustic embeddings) * 8^-0.5` back into the LM.
- Partial residency: the first layers that fit are copied into host RAM once and the hottest of
  those pinned in VRAM (`OFC_LM_RESIDENT_MB`, `OFC_LM_VRAM_MB`), and the lm_head only projects the
  16384-row semantic range. Together these take a frame from 11.3 s to about 8 s.
- `--bpe-test`, `--lm-embed-test`, `--kq-check`, `--gemm-check` diagnostics.

### Fixed

- **Wrong quant type per matrix**: Q5_K_M mixes Q5_K and Q6_K inside a layer and the forward used
  `L.q`'s type for all seven matrices, so v_proj/down_proj were dequantised with the wrong
  super-block layout and the v projection was garbage (attention looked like it never wrote to its
  destination buffer).
- **SwiGLU row layout**: value and gate must be interleaved per row (`[v|g]`, `ldc = 2*F`) rather
  than two contiguous blocks.
- **Step discipline**: each LM layer opens and closes its own step; the engine's in-step upload ring
  (256 MB) had to grow because one layer of streamed matrices is 133 MB.
- **BPE byte table**: the GPT-2 table maps bytes, not code points, so every space became `?` and
  words split into `Ġ` + word; `hello world hip hop` is now 4 tokens as in Qwen2.
- **KV arena sizing**: the scratch arena must hold both caches for the requested frame count.
- CLI: `--frames` consumed two arguments and the `--dit`/`--cfg` branches had been lost.

### Measured

- 4 frames -> 0.15 s of audio in 146 s; 60 frames -> 2.39 s in 14 min; a 2.4 s clip takes 47 s to
  render once the codes exist.
- Per-token cost on this box is bandwidth-bound: 5.85 GB of weights per token, ~8 s with 20 layers
  in RAM and 11 in VRAM. Pinning all 36 layers needs ~4.8 GB of VRAM, which is only free when the
  browser is closed.

## 2026-11-27

### Added

- **MiniMax Music 3 synthesis stage 2: condition encoder + flow-matching DiT (2.4B).**
  `infervk-audio --dit <MiniMax-Music3-Q4_K_M.gguf> --dit-check <dir>` runs the condition encoder and
  one DiT forward. The GGUF carries both components (`diffusion_transformer.*`,
  `latent_conditioners.0.*`, `cond_layer_{logits,scale}`); 2-D weights go through the existing
  Q8_0 re-encode path so the 2.4B model fits the card. Everything runs in a `[seq, channels]`
  layout so a Linear is one GEMM; the 32-head attention is a batched `gemm_nt` + softmax +
  `gemm_nn` over strided head slices, and partial NeoX-style RoPE (32 of 64 dims) plus the
  timestep prefix token are handled by three new shaders (`sa_rope`, `sa_swiglu`, `sa_scale`,
  `sa_bias_col`).
  Verified against the official diffusers classes (`MiniMaxMusic3ConditionEncoder`,
  `MiniMaxMusic3Transformer1DModel`, PR 14456) loaded from the published fp16 repack: condition
  encoder corr 0.999997, block 0 and 1 hidden states rel 1.35e-2 / 1.09e-2, i.e. Q4_K quantisation
  level. `--gemm-check` shows the fp32 and Q8 GEMMs at rel 7.5e-7 / 2.7e-4.
- `--gguf-dump <gguf> <tensor> <out.f32>` dequantises one GGUF tensor for comparison against the
  reference safetensors.

### Fixed

- **`gemm_nt` ignored `ldb`**: the B tile loaded `b[bo + gr*pc.K + gc]`, so a matrix whose row stride
  differs from `K` (any batched per-head slice of a fused qkv buffer) was read with the wrong
  stride. It now uses `ldb` like `gemm_nn` already did. Symptom: the DiT attention produced
  correctly sized but decorrelated output (scores corr 0.46 against the reference, PV 0.67) while
  the Q/K/V projections themselves matched.

### Notes

- **Q4_K is not free on the projections.** `project_out` is a small-magnitude matrix (rms 0.008)
  whose product with 33-rms hidden states cancels ~30:1, so the 10% weight error Q4_K leaves on it
  becomes a 17% error on the predicted velocity, even though every block matches at 1e-2. The
  engine's own GEMM is exact (7e-7) and a python fp32 replay from the reference's own block output
  matches the reference to corr 1.000000, so this is quantisation, not a port bug. Use the Q8_0
  DiT GGUF (2.5 GB) when memory allows.
- **This box cannot currently run the full 36-block model**: the 2.9 GB Q8 parameter arena fails to
  allocate because the AMD driver mirrors device-local memory in system RAM and only ~3.1 GB of
  commit is free (browser + desktop hold the rest). Closing background apps or a bigger machine is
  required; the 2-block reference run works.


### Added

- **`infervk-audio` (new target) + MiniMax Music 3 pipeline, stage 1: the flow-VAE decoder.**
  `infervk-audio --vae <minimax dav.safetensors> --vae-decode <latent.f32> --frames <n> --out song.wav`
  decodes a raw `[frames, 128]` f32 latent to 44.1 kHz stereo. The DAC-style stack
  (`dec_in_proj 64->1024` -> `conv_in k7` -> 4x (snake + transposed conv + 3 residual units) ->
  `snake_out` -> `conv_out k7` -> tanh, two 64-channel tracks) runs on the Vulkan engine through
  three new kernels: `sa_im2col1d`, `sa_col2im1d` (gather form, no atomics) and `sa_snake`
  (MiniMax's alpha-only Snake). Convolutions are banded so the im2col block stays ~32 MB, which
  matters at 44.1 kHz where `C*K*O` for a whole window would be ~1 GB.
  Verified against a torch reference (`tools/mm3_vae_ref.py`) on a fixed latent: **corr 1.0000000,
  max abs diff 2e-5** (16-bit WAV quantisation), and a 689-frame (8 s) window decodes in 0.8 s
  including the 207 MB weight load.
- **Stable Audio Open Small text stage** (groundwork for the earlier audio port): SentencePiece
  Unigram tokenizer (`SaTokenizer`, `spiece.model` protobuf + Windows NFKC for T5's `nmt_nfkc`) and
  the T5-base encoder on the CPU (`sa_t5.cpp`). Token ids match the HF tokenizer exactly.
- `tools/sa_ref.py` (Stable Audio torch reference: T5/DiT/VAE/8-step pingpong dumps) and
  `tools/mm3_vae_ref.py` (MiniMax VAE reference).
- `infervk-audio --t5check <dir>` dumps the tokenizer ids and T5 hidden state for comparison.

### Fixed

- **Weight-norm folding for transposed convolutions used the wrong axis.** A `ConvTranspose1d`
  stores `weight_v` as `[cin, cout, k]` and its `weight_g` has one entry per *input* channel, while
  a plain `Conv1d` stores `[cout, cin, k]` with `g` per output channel. Folding both with the
  output-channel rule made every upsampling block ~4.6x too strong (VAE output rms 0.010 vs 0.075,
  corr 0.38); with the per-layout rule the decoder matches torch to 1e-6 at every block.
- Banded `gemm_nn` for the `im2col` path needs an explicit `ldc`: rows of a band are `O_total`
  apart, not `band` apart, otherwise only the first band's columns land correctly.

### Notes

- **transformers 5.14.1's `T5EncoderModel` is missing the `1/sqrt(d_kv)` attention scaling**, so
  its output disagrees with a canonical numpy T5 by corr 0.40. Our engine matches the canonical
  version to 1.3e-6. Any golden produced with that version (including `stable_audio_tools`' T5
  conditioner in `E:/sdvkmodel/audio/venv`) is unusable; pin `transformers<5` or use `tools/`.
- The CMake cache in `build/` pointed at a dead CLion ninja path (`D:/JETBRA~2/...`); it was
  rewritten to the long path, otherwise `cmake --build` cannot re-configure after a CMakeLists edit.


### Added

- **`gemm_nt_q4k`**: GEMM whose B operand is raw GGML Q4_K, dequantised inside the tile load
  (super-block layout, `get_scale_min_k4` bit packing). Weights keep their on-disk size instead of
  the 2x that the Q8_0 re-encode costs, which is what makes the 2.4B DiT fit this machine: the
  36-block arena drops from 2894 MB to **1596 MB** and one 86-frame forward takes 4.45 s including
  the load. `OFC_AUDIO_HOSTWEIGHTS=1` additionally keeps the arena host-visible.
- **Generation driver**: `infervk-audio --dit <gguf> --vae <dav> --cond <track.f32> --steps N --cfg F
  --out song.wav` runs the reference Euler schedule (sigma = i/N .. 1.0), CFG on the velocity and
  the vocoder decode. End to end on this box: 86 frames / 4 steps / cfg 1.7 (8 DiT forwards) plus
  the VAE decode = 1.00 s of 44.1 kHz stereo in 7.5 s.

### Notes

- Remaining for the full model: the autoregressive stage (Qwen3-8B LM + RVQ depth decoder). At Q4
  the 8B weights are ~4.3 GB and this machine has ~3.5 GB of free RAM, so it needs disk streaming
  (a Q4_K GGUF of the LM) or a machine with more memory. The synthesis half (condition encoder,
  DiT, vocoder) is complete and verified.
## 2026-11-21

### Added

- **IP-Adapter (image prompt)**: `--ip-adapter <file> --ip-image <png|ppm> [--ip-scale 0.6]
  [--ip-encoder <file>]`. The reference image is encoded by the CLIP ViT-H/14 vision tower (Q8_0 at
  load, fp32 with `OFC_IP_FP32=1`), resized/centre-cropped/normalized like `CLIPImageProcessor`,
  projected by `image_proj` (Linear 1024 -> 4*2048 + LayerNorm) into 4 tokens, and those are
  projected per cross-attention layer by `to_k_ip`/`to_v_ip` once per run (5 MB of K/V tables,
  reused by every step and both CFG branches). Sampling pays a second 4-token attention per layer
  and adds it to the text attention output before `to_out` (new `add_scaled` kernel): 512x640 cost
  went 2.35 -> 2.38 s/step. `--ip-check` runs the tower and adapter alone and prints the embedding
  statistics. Matches diffusers semantics exactly (`IPAdapterAttnProcessor2_0`, including the
  zero-image negative branch, so it is stronger than ComfyUI at the same scale), and the layer
  mapping follows the checkpoint's down/up/mid processor order rather than our down/mid/up walk.
  Validated against torch on CPU: patch-embed/block31/CLS embedding cos 0.9997/0.99972/0.99997,
  image tokens cos 0.99996, per-layer K/V cos 0.999994. Visually: same seed/prompt, scale 0.3 keeps
  the render and adds the reference palette, 0.6 shifts the character design toward the reference
  without losing the composition.
- `OFC_IP_KV_DUMP=<prefix>` writes the 4-token K/V tables (`<prefix>_k/_v.f32` + `_layers.txt`) for
  `tools/ip_kv_cmp.py`; `OFC_IP_SKIP_ATTN=1` loads the adapter but skips the branch (A/B);
  `OFC_IP_SLOWATTN=1` computes the IP attention with the unfused kernel.
- `tools/ip_ref.py` (torch CLIP tower + image projection reference for `--ip-check` dumps) and
  `tools/ip_kv_cmp.py` (per-layer K/V comparison).

### Fixed

- **VAE encode wrote past the 48 MB im2col buffer**: `im2col_s2` generated the whole stride-2 column
  block in one dispatch, so a 128-channel downsample at 640x512 needed 360 MB and the overflow landed in
  the scratch arena (visible as the arena growing 220 -> 700 MB). Everything computed afterwards read
  corrupted memory, which is why the encoded latent was nowhere near the reference. The shader and
  `conv3s2` now walk the output in row bands whose col block always fits, exactly like `conv3Raw`.
- **Encoder parked the input without copying it**: after `conv_in` the full-resolution tensor was
  "moved" to the top of the step arena by changing `BufRef.offset` only, so the first resnet read
  uninitialised arena memory. It is now a real `copyInto` + barrier.
- **img2img strength started at a far too noisy sigma**: `buildPartial` scaled `sigma_max` by the
  denoise strength (`sigma_max * 0.6` ~ 8.8 while the seed latent has rms ~1.1), burying the source
  image under noise; only the coarsest layout survived, no matter how many steps ran. It now follows
  diffusers and keeps the *tail* of the full schedule (`start = steps - round(steps * strength)`).
  Same seed/prompt/init at 20 steps went from "a red disc on black" to the original composition with
  the subject intact.
- `sampler euler:` now reports the actual first sigma (`sigma0`) instead of the schedule's global
  `sigma_max`, which was misleading for partial runs.

### Changed

- Removed the temporary encoder bisection probes (`OFC_ENC_PROBE`, `OFC_ENC_COLDUMP`, `OFC_ENC_WDUMP`,
  `OFC_ENC_RAWCOPY`, `OFC_ENC_IMPULSE`, `OFC_ENC_SCRATCH_FILL`). The diagnostics that stayed useful are
  kept: `OFC_LATENT_DUMP`, `OFC_VAE_ENC_DUMP` / `OFC_ENC_DUMP_TAG` / `OFC_ENC_DUMP_SMALL`,
  `OFC_ENC_SCRATCH_MB`, `OFC_ENC_NOREUSE`.
- `tools/stress.sh` roundtrip threshold 30 -> 28 dB. Encode->decode is lossy by itself (29-33 dB on
  natural artwork, 36 dB on a second-generation image), while a broken encoder reads 12-18 dB, so the
  threshold only has to separate those regimes.

### Verified

- `--roundtrip` 512x640 = 29.90 / 29.96 dB on two different sources, 768x1024 = 36.74 dB.
- Latent vs `tools/refencode.py` (torch, CPU) at 512x640: rel L2 0.0075, corr 0.99998.
- img2img 512x640, denoise 0.6, 20 steps: composition and subject preserved.
- inpaint 512x640, mask 4.1% repainted, feather 8: mean |diff| 15.0 inside the mask vs 3.2 outside
  (outside equals the VAE roundtrip loss, i.e. 30.5 dB against the resampled source).
- text2img 30 steps at 512x640 (29.9 -> clean) and 768x1024 (clean), so the earlier "mushy 30-step
  render" no longer reproduces.
- IP-Adapter 512x640/30 steps: 0.3 and 0.6 both keep the composition (0.6 pulls the character design
  toward the reference); 768x768 WAI at 0.5 renders cleanly.
- One-step latent deviation is linear in `--ip-scale` (rel 0.038 / 0.178 / 0.540 / 1.29 at
  0.02 / 0.1 / 0.3 / 0.6) and bit-identical to a plain run with the branch skipped.

### Notes

- Building `add_scaled` cost a debugging session: it was dispatched as `{a, b, a}` while the shader
  binds `C, A, B`, so it computed `ip + scale * text` and silently discarded the text attention. The
  symptom was an image prompt taking over at *any* scale; the giveaway was that one-step latents at
  scale 0.02 and 0.6 were 96% correlated while both were orthogonal to a skip-the-branch run. Print
  the buffer order next to the shader's binding order when a kernel "works" but the result is wrong.

## 2026-11-20

### Added

- **`bin/` launchers**: `InferVK`, `infervk` and `infervk-server` wrappers pin the absolute shader directory (the
  server also pins `webui/` and `output/`), so a PATH entry to `bin/` works from any cwd. The local user PATH
  now contains it.
- **`--meta <image.png>`**: prints the text metadata embedded in a generated PNG. Reads standard `tEXt`
  (keyword `InferVK`), `zTXt`, uncompressed/compressed `iTXt`, and the older keyword-less chunks written by
  earlier InferVK builds. No GPU or model is touched, so it also works while another job holds the card.
- **VAE-only `--decode`**: `--decode <latent.ofcl> --vae <file>` no longer requires a full model directory.
  `-m <dir>` auto-selects `vae/model.safetensors`, `vae/diffusion_pytorch_model.safetensors`,
  `vae.safetensors`, or the first `.safetensors` under `<dir>/vae/`. Decoded PNGs embed source, device,
  size and VAE name. Verified on the 832x1216 latent: explicit and auto-discovered VAE produced identical
  IDAT bytes (13.3 s tiled decode).
- New PNGs write metadata as a proper `tEXt` chunk (`InferVK\0` + block); old images without the keyword
  remain readable.
- **`--line <image.png> [-m <dir>]`** (alias `--cmd`): reconstructs a runnable `InferVK ...` command from the
  PNG metadata (model, prompt, negative, size, steps, cfg, seed, sampler, spacing, vpred/zsnr). The recorded
  model name is resolved recursively under `-m`, preferring `.gguf`; `--unet` overrides the lookup. The
  command goes to stdout, so it can be redirected or piped. LoRA, `--weights-host` and hires flags are not
  recorded. When vpred is present on a model without a vpred marker, stderr prints a note. Verified by
  executing the reconstructed 832x1216 command with small size/step overrides (exit 0).

### Fixed

- **v-prediction left on for epsilon models (ghost images)**: the web UI defaulted the v-pred
  checkbox to on. WAI-Illustrious and SDXL base are epsilon models; sampling them with v-pred
  collapses the latent to a flat wash (same-seed 8-step A/B: on = blank lavender, off = coherent
  portrait). The UI now defaults to eps and follows the selected UNet filename (`vpred`/`v-pred`
  turns it on automatically), so NoobAI vPred still checks itself. The corrected WAI
  832x1216/28-step run (`D:/tmp/wai_fixed_832x1216.png`, same seed/prompt/sampler, vpred off)
  renders normally.
- **Web UI scan cap**: the 4000-file guard counted every file, so a 15k-file library
  (`E:/sdvkmodel` with audio models) stopped before `models/` and hid the image UNets and text
  encoders. The cap now counts only `.gguf`/`.safetensors` candidates.

### Notes

- 832x1216 with resident Q8 weights needs a ~900 MB sampler arena that can fail on this 8 GB card
  when the desktop/browser already holds ~1 GB of VRAM. `--weights-host` streams the UNet from
  system RAM and completed the same seed (13.77 s/step, 424 s for 28 steps, tiled VAE 12.7 s);
  it needs several GB of free system RAM.

## 2026-11-14

### Added

- **K-quant GGUF support** (`Gguf.cpp`): Q2_K/Q3_K/Q4_K/Q5_K/Q6_K are dequantized with
  llama.cpp's 256-value super-block layouts and re-encoded to Q8_0 while the UNet loads, so
  the existing Q8 GEMM path runs them on an 8 GB card. Dequantization matches `gguf-py`
  bit-for-bit for all five types. `ggufinfo` and the arena planner size K-quant tensors as
  Q8 payload + scales instead of fp32.
- **`--unet-q8`**: UNet weights are encoded to Q8_0 at load (2D/4D tensors, 32-aligned),
  for safetensors checkpoints and for GGUF F16/BF16/F32 tensors. An fp32 SD1.5 UNet drops
  from 3.28 GB to 923 MB; the Hassaku Q8 GGUF drops from 3738 MB to 2759 MB (F16 tensors
  converted), which makes its 1024² plan fit the device (host RAM permitting).
- **Device queries / portable fast paths**: the engine now reads subgroup size and compute
  limits; fused attention falls back when subgroup <32, shared memory <16 KB or workgroups
  <256. `fused_attn_tiled` loads opportunistically and is skipped if pipeline creation fails
  (some drivers report a conservative 32 KB shared-memory limit but accept the 49,920-byte
  kernel). `INFERVK_ATTN_TILED=0/1` overrides the choice.
- **Debug env hooks**: `OFC_PROBE_DUMP`, `OFC_PROBE_HASH_INPUTS`, `OFC_WEIGHT_HASH`,
  `OFC_DEV_WEIGHT_HASH`, `OFC_DEV_WEIGHT_DUMP`, `OFC_LORA_DUMP`, `OFC_CLEAR_STEP`.
- **VAE auto decode**: full-image decode for canvases up to 896² (768² VAE: **3.9 s vs 9.3 s**
  tiled), tiled above; `--vae-tile N` still overrides, `0` keeps the automatic choice.
- **Cross-attention K/V cache**: the 77-token context projections are computed once per run and
  reused for every sampler step and both CFG branches. Latent output is bit-identical; 768²
  cfg5 drops from 3.89 to 3.78 s/step. `OFC_NO_XKV=1` disables it for A/B tests.

### Fixed

- **SDXL real-text conditioning regression (critical).** An uncommitted text-encoder-GGUF
  change set CLIP-G's activation mode to 3, the CLIP-L GELU variant; CLIP-G needs mode 4.
  Every SDXL real-prompt run collapsed to texture while precomputed embeddings still worked.
  The tell was `ctx cond rms 0.958` instead of the validated `0.696`. Restored
  `actMode = wide ? 4 : 3`; WAI v170 768²/20-step/cfg5 now renders a normal illustration again,
  and the Q4_K_M build produces the same composition. The concurrent change that replaced the
  context with the final-layer-norm tensor was also reverted to the validated embOut.
- **Full-checkpoint text encoders and VAE.** Three separate bugs made a single-file SDXL
  checkpoint unusable even though the UNet loaded: CLIP-L was filtered by `Part::ClipL` on
  the original `text_encoder.` name (0 tensors uploaded), phase 1 re-loaded CLIP-L into the
  CLIP-G arena (OOM), and safetensors VAE keys kept the LDM `mid.block_1`/`decoder.up.N`
  layout (only the GGUF path mapped them). Fixed; original OpenCLIP bigG towers
  (`transformer.resblocks.*` with fused `in_proj`) are now converted to the diffusers
  `encoder.layers.*` layout on load, splitting q/k/v.
- **Weight upload corruption on the non-LoRA Q8 path.** `beginUpload` was called twice per
  tensor and the second reservation could flush the first, still-unwritten staging slot when
  the ring was near capacity. A boundary tensor
  (`input_blocks.7.1.transformer_blocks.0.attn2.to_out.0.weight`) was uploaded from stale
  bytes; LoRA loads were accidentally correct because they used `stageUpload`. The loader
  now always reads Q8 blocks into host memory and uses `stageUpload`. LoRA scale 0 is now
  bit-identical to a no-LoRA probe, and device-side weight hashes match for all 1680 tensors.
- **Arena sizing for single-file checkpoints**: UNet and text-encoder arenas sum the tensors
  actually loaded instead of doubling the whole 4.26 GB file. SD1.5 CLIP-L arena: 2048 → 725 MB.
- **K-quant arena sizing**: a Q4_K_M file no longer under-allocates by ~750 MB.

### Verified

- WAI v170 Q4_K_M (578 Q4_K + 210 Q6_K + 892 F16) vs Q8_0: probe eps cos **0.99888**,
  rel 4.8%; 2-step 512² image mean |diff| **0.76/255**, corr **0.9984**.
- **JANKU v7.777** (6.94 GB SDXL full checkpoint, F16/BF16, 2515 tensors) loads directly with
  `--unet-q8`, using its embedded CLIP-L, converted bigG CLIP-G and embedded LDM VAE. 8-step
  512² eps/cfg5 output is a coherent lighthouse scene; `ctx cond rms 0.69523` differs from the
  shared CLIP run (0.68522), confirming the checkpoint's own text encoders are in use.
- **WAI v170 real-text production run**: 768², 20 steps, cfg 5, eps, euler/leading, Q8_0 +
  shared CLIP-L/G: **90.6 s total, 3.82 s/step, VAE 3.9 s**, normal purple-haired street
  illustration. The Q4_K_M build produces the same scene with a different pose/clothing.
- **Hassaku XL Lightning v0.6 Q8 GGUF** is usable after the upload fix: 512² is out of its
  1024² training distribution and still looks like kaleidoscope noise, but 768² with its
  recommended 4 steps / cfg 1.5 / eps produces a coherent image. Its 1024² run now allocates
  the 2950 MB Q8 arena and 1463 MB step arena but fails at the final 128 MB scratch
  allocation on this 16 GB workstation (only ~1.5 GB free system RAM, WDDM mirrors device
  memory); it should run once background RAM is freed. The earlier "UNet weights corrupted"
  diagnosis is obsolete.
- LoRA merge math (linear and conv/LoCon) matches a Python reference within **1.5e-8**.
  Probe eps at scale 0 is bit-identical to the base model after the upload fix. RICH_BG at
  0.3/0.5 is visually clean; full strength 1.0 at cfg 5 still produces texture, which tracks
  the base model (x3d works on NoobAI, not on WAI) rather than the merge.

### Known issues

- **SD1.5 sampling crashes inside `amdvlk64.dll`** after model load and sampler setup (first
  UNet step, hd=40/80 generic attention path). The SD1.5 adapter remains unverified.
- LoRA files still have no base-model metadata warning; DoRA is treated as plain LoRA.

## 2026-11-07

### Added

- **Full-checkpoint converter** (`tools/sdxl_q8_convert.py`): turns an SDXL full-checkpoint
  safetensors into the Q8_0 GGUF the engine loads (CPU-only, streams one tensor at a time,
  ~2.6 GB out). Mirrors the ComfyUI-GGUF conventions the loader expects: interleaved
  `[fp16 scale][32 x int8]` blocks over the flat tensor, `comfy.gguf.orig_shape.*` u64 arrays
  for every tensor, small biases/norms kept in F32. Round-trip error ~0.4%.
- **Multi-LoRA**: `--lora` is now repeatable and each spec accepts an inline strength
  (`--lora a.safetensors:0.8 --lora b.safetensors:0.5`). Deltas from all files merge
  cumulatively (`W += sum_i scale_i * (alpha_i/rank_i) * B_i @ A_i`); Q8 tensors are
  dequantized once, all deltas applied, then requantized once per row. The server API
  takes the same syntax as a comma-separated `"lora"` string, and `"loraScale"` still
  scales a single-path request. Fixed the resident-server behavior where a LoRA change
  between jobs was silently ignored: the LoRA set now participates in the reload decision
  alongside `modelDir`/`device`. `--lora-scale` keeps its old meaning (strength of the
  most recent `--lora`).

## 2026-11-06

### Added

- **Direct-prompt web studio** (`webui/`): model-directory scan, UNet/CLIP-L/CLIP-G/VAE/LoRA
  pickers, LoRA strength, per-step progress, cancel, explicit VRAM cleanup, and a
  latent → PNG card that runs the VAE alone. Settings persist in `localStorage`.
- **Server endpoints**: `GET /api/scan?dir=` returns per-component file lists and resolved
  defaults; `POST /api/decode` decodes a latent with the VAE only (unloading the UNet first);
  async job responses now include `"ok": true`.
- **LAN access**: `--lan` binds all interfaces and `--host <ipv4>` binds one address; startup
  prints the detected LAN URLs. `--web` defaults now resolve `webui/` relative to the
  executable as well as the working directory, so `GET /` no longer 404s when launched from
  `build/`.
- **Nine samplers**: `euler`, `euler_a`, `heun`, `lms`, `dpm2`, `dpm2_a`, `dpmpp_2m`,
  `dpmpp_2s_a`, `ddim`. Heun/DPM2/DPM2-ancestral use two model evaluations per step.
- **Full-checkpoint GGUF loading**: only `model.diffusion_model.*` tensors are used for the
  UNet, including native 4-D convolution dims and 1-D Q8 biases; the arena is sized from the
  UNet subset instead of the whole file. The embedded `first_stage_model.*` VAE can be read
  from the same GGUF, with LDM VAE names mapped to the diffusers layout (mid blocks,
  attention, `nin_shortcut`, `norm_out`, reversed decoder `up` blocks).
- **LoRA naming coverage**: LDM-style Kohya keys (`lora_unet_input_blocks_*`) and text-encoder
  deltas (`lora_te1_*`/`lora_te2_*`) are mapped and merged; diffusers-style keys were already
  supported.
- **Model library manifest** (`schema: sdvk.model-library/1`): declarative JSON for models,
  shared CLIP/VAE/tokenizer components, LoRAs, recommended sampler settings, sources and
  SHA256 hashes; `E:/sdvkmodel/` is the reference library and includes `fetch_loras.ps1`.

### Fixed

- `/api/unload` no longer segfaults: external arenas are destroyed before `VkDevice`, and a
  VAE-only decode no longer leaves the engine resident without releasing it.
- Euler Ancestral used a wrong coefficient and produced noise; it now follows the
  diffusers `sigma_down`/`sigma_up` formulation.
- `im2col_s2` push-constant size (20 → 24 bytes) after an `int off` was added; this was the
  cause of the earlier global "mushy image" regression.
- Web UI: job polling actually starts, 202 async responses are not treated as failures, CSS
  no longer overrides `hidden`, the device name falls back to `/api/devices`, and cancelled
  jobs are reported as cancelled rather than failed. Mobile layout no longer overflows.
- Shared libraries stored under `tokenizers/tokenizer*` are found by `resolveModels`
  (previously the UI failed with "missing tokenizer").

### Known issues

- The `Hassaku XL Lightning` Q8 GGUF currently in the local library loads but produces noise.
  Its UNet `input_blocks` weights do not match the repository's fp16 safetensors
  (correlation ≈ 0); the embedded VAE is now used, so the model file itself needs a verified
  re-export. Marked `experimental` in the manifest.
- LoRA merging reaches 722 UNet and 264 text-encoder modules without crashing, but generated
  images are still corrupted even at low strength. The merge path needs a layer-by-layer
  comparison against a reference implementation before LoRAs are used for production images.
- Performance numbers are for the RX 580 8 GB; 768² leaves little VRAM headroom and full
  checkpoint UNets may require 512–640² or smaller step/scratch arenas.

## 2026-11-05

- Fused attention (dense tiled flash kernel), vectorised q8 GEMM loads, bias epilogue fusion,
  and LoRA merge for Kohya/PEFT files. 768² sampling dropped from ~5.04 s to ~4.05–4.3 s/step.
- Direct-prompt server fixes: `/api/decode`, `/api/scan`, unloading and progress polling.

## Earlier

- SDXL pipeline (dual CLIP, UNet, VAE), GGUF Q8 support, img2img/inpaint with a real VAE
  encoder, CPU audio processing, PNG writer, Vulkan engine with arenas and command-graph
  replay. See the git history for details.
