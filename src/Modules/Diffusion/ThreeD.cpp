// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 InferX Open Inference Team
// InferVK - see LICENSE at the repository root. No warranty.
#include "ThreeD.hpp"

#include "Modules/Diffusion/Safetensors.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <set>
#include <system_error>

namespace fs = std::filesystem;

namespace ofc {
namespace threed {

const char* familyName(Family f) {
    switch (f) {
        case Family::Step1XGeometry:
            return "Step1X-3D (geometry, VAE-DiT)";
        case Family::Step1XTexture:
            return "Step1X-3D (texture, SD-XL + adapter)";
        case Family::Hunyuan3D21Shape:
            return "Hunyuan3D 2.1 (shape)";
        case Family::Hunyuan3D21Paint:
            return "Hunyuan3D 2.1 (PBR paint)";
        case Family::Hunyuan3DOmni:
            return "Hunyuan3D-Omni (shape + unified control)";
        case Family::Direct3DV3:
            return "Direct3D-V3 (latent-free voxel DiT)";
        case Family::Hoodie:
            return "Hoodie (unidentified)";
        default:
            return "not a 3D model package";
    }
}

bool runnable(const Probe&) {
    // No 3D family has a complete executor yet. Keep the decision here so the CLI report and
    // any future scheduler share one source of truth.
    return false;
}

static std::string lower(std::string s) {
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

static bool endsWith(const std::string& s, const std::string& suf) {
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

static uint64_t fileBytes(const std::string& p) {
    std::error_code ec;
    return fs::file_size(p, ec);
}

static std::string readSmall(const std::string& path, size_t limit = 512 * 1024) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return "";
    std::string s;
    s.resize(limit);
    f.read(s.data(), (std::streamsize)limit);
    s.resize((size_t)f.gcount());
    return s;
}

// Small config files are either JSON or the Hydra YAML shipped by Hunyuan3D. Both use
// "key: value", so a quoted/plain key lookup followed by the first number after ':' covers
// both without pulling a JSON dependency into the engine.
static long long numberAfterKey(const std::string& text, const char* key) {
    std::string plain = key;
    std::string quoted = "\"" + plain + "\"";
    size_t at = text.find(quoted);
    size_t after = at;
    if (at != std::string::npos) {
        after = at + quoted.size();
    } else {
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
    if (i >= text.size()) return 0;
    return std::strtoll(text.c_str() + i, nullptr, 10);
}

static int indexedCount(const std::vector<STTensor>& ts, const std::string& prefix) {
    std::set<int> ids;
    for (const auto& t : ts) {
        if (t.name.rfind(prefix, 0) != 0) continue;
        const char* p = t.name.c_str() + prefix.size();
        if (!std::isdigit((unsigned char)*p)) continue;
        char* end = nullptr;
        ids.insert((int)std::strtol(p, &end, 10));
    }
    return (int)ids.size();
}

static void shapeOf(const Safetensors& st, const char* name, int& a, int& b) {
    const STTensor* t = st.find(name);
    if (!t || t->shape.size() < 2) return;
    a = (int)t->shape[0];
    b = (int)t->shape[1];
}

static int dim(const Safetensors& st, const char* name, size_t index) {
    const STTensor* t = st.find(name);
    return (t && t->shape.size() > index) ? (int)t->shape[index] : 0;
}

static void addComponent(Probe& p, const std::string& path, const char* role) {
    Component c;
    c.path = path;
    c.role = role;
    c.bytes = fileBytes(path);
    p.components.push_back(c);
    p.weightBytes += c.bytes;
}

static void finalize(Probe& p) {
    if (!p.ok) return;
    if (p.headDim == 0 && p.hidden > 0 && p.heads > 0) p.headDim = p.hidden / p.heads;
    switch (p.family) {
        case Family::Step1XGeometry:
            p.addNote("geometry DiT uses Flux-style single blocks + joint blocks; Mmdit executor shapes apply");
            p.addNote("texture stage is a separate SD-XL UNet + T2I-adapter checkpoint");
            p.addMissing("DINOv2-style visual encoder (ViT-L/14, 1024-d, 1370 positions)");
            p.addMissing("3D VAE (perceiver encoder/decoder, 2048 latents) + marching-cubes TSDF extraction");
            p.addMissing("image-conditioned multi-view texture pipeline and UV unwrap");
            break;
        case Family::Step1XTexture:
            p.addNote("the UNet half is SDXL-shaped, which the existing UNet executor already understands");
            p.addMissing("T2I adapter control branch (adapter.body.* -> 64-channel condition)");
            p.addMissing("geometry conditioning and multi-view/stereo stitching");
            break;
        case Family::Hunyuan3D21Shape:
            p.addNote("vecset DiT: 4096 x 64 latent, 2048 hidden, qk RMSNorm; adjacent to SD3's executor");
            if (p.numExperts > 0) {
                p.addNote("MoE layers: 6 of 21 blocks, 8 experts, top-2 routing");
                p.addMissing("MoE dispatch inside the DiT block (LLM MoE router exists, DiT does not)");
            }
            p.addMissing("DINOv2 ViT-L/14 image encoder (518 px, layer-scale FFN)");
            p.addMissing("ShapeVAE transformer decoder (16 layers) + 81920-point marching cubes");
            break;
        case Family::Hunyuan3D21Paint:
            p.addNote("PBR paint stage is a SDXL-class UNet with a CLIP text tower");
            p.addMissing("render-conditioned multi-view UNet inputs (normal / albedo / position maps)");
            break;
        case Family::Hunyuan3DOmni:
            p.addNote("same 4096 x 64 shape DiT as Hunyuan3D 2.1 plus a unified control encoder");
            p.addNote("control signals: point cloud, voxels, bounding box and skeleton");
            p.addMissing("PyTorch .bin loader (official weights are not safetensors)");
            p.addMissing("unified control encoder and its conditioning path");
            p.addMissing("ShapeVAE decoder + marching cubes + image encoder");
            break;
        case Family::Direct3DV3:
            p.addNote("latent-free: DiT samples a raw 512^3 SDF grid directly, no 3D VAE");
            p.addNote("denoiser blocks closely follow SD3 AdaLN: 1536 hidden, 96 head dim, 5120 context");
            p.addMissing("shifted-window (32/16) voxel attention kernel");
            p.addMissing("2-block SDF decoder and marching-cubes mesh extraction");
            p.addMissing("5120-d image encoder (DINOv2-giant class)");
            break;
        case Family::Hoodie:
            p.addMissing("no public Hoodie 3D checkpoint/repository could be identified; a repo link or config is needed");
            break;
        default:
            break;
    }
}

// Classify from tensor names. Every signature here was checked against the actual published
// safetensors header (or the ComfyUI re-pack for Hunyuan3D 2.1), not guessed from the README.
static bool classifySafetensors(const std::string& path, Probe& p, std::string& err) {
    Safetensors st;
    if (!st.open(path)) {
        err = st.error();
        return false;
    }
    const auto& ts = st.tensors();
    bool s1Single = false, s1Double = false, s1Up = false, s1Adapter = false;
    bool hyBlocks = false, hyVae = false, d3dAttn = false, d3dAda = false;
    for (const auto& t : ts) {
        const std::string& n = t.name;
        if (n.rfind("dit_model.single_transformer_blocks.", 0) == 0) s1Single = true;
        if (n.rfind("dit_model.transformer_blocks.", 0) == 0) s1Double = true;
        if (n.rfind("up_blocks.0.", 0) == 0) s1Up = true;
        if (n.rfind("adapter.body.", 0) == 0) s1Adapter = true;
        if (n.rfind("model.blocks.", 0) == 0) hyBlocks = true;
        if (n.rfind("vae.transformer.resblocks.", 0) == 0) hyVae = true;
        if (n.rfind("blocks.0.attn1.", 0) == 0) d3dAttn = true;
        if (n.rfind("blocks.0.adaLN_modulation.", 0) == 0) d3dAda = true;
    }
    const bool step1xDiT = s1Single && s1Double;
    const bool step1xTex = s1Up && s1Adapter;
    const bool hyShape = hyBlocks && hyVae;
    const bool d3d = d3dAttn && d3dAda;
    // one signature per file; a signature is strong enough that no filename hint is needed
    if (step1xDiT && !step1xTex && !hyShape && !d3d) {
        p.family = Family::Step1XGeometry;
        p.role = "geometry DiT";
        p.depth = indexedCount(ts, "dit_model.transformer_blocks.");
        p.singleDepth = indexedCount(ts, "dit_model.single_transformer_blocks.");
        shapeOf(st, "dit_model.proj_in.weight", p.hidden, p.latentChannels);
        p.contextDim = dim(st, "dit_model.proj_cross_attention.weight", 1);
        p.headDim = dim(st, "dit_model.single_transformer_blocks.0.attn.norm_q.weight", 0);
        if (p.hidden > 0 && p.headDim > 0) p.heads = p.hidden / p.headDim;
    } else if (step1xTex && !hyShape && !d3d) {
        p.family = Family::Step1XTexture;
        p.role = "texture UNet + T2I adapter";
    } else if (hyShape && !d3d) {
        p.family = Family::Hunyuan3D21Shape;
        p.role = "shape DiT + ShapeVAE + DINOv2";
        p.depth = indexedCount(ts, "model.blocks.");
        shapeOf(st, "model.x_embedder.weight", p.hidden, p.latentChannels);
        p.headDim = dim(st, "model.blocks.0.attn.q_norm.weight", 0);
        if (p.hidden > 0 && p.headDim > 0) p.heads = p.hidden / p.headDim;
        p.contextDim = dim(st, "conditioner.main_image_encoder.model.embeddings.patch_embeddings.projection.weight", 0);
    } else if (d3d) {
        p.family = Family::Direct3DV3;
        p.role = "voxel DiT + SDF decoder";
        p.depth = indexedCount(ts, "blocks.");
        // adaLN weight is [6*hidden, hidden]: the second dimension is the model width.
        p.hidden = dim(st, "blocks.0.adaLN_modulation.1.weight", 1);
        p.headDim = dim(st, "blocks.0.attn1.q_norm.weight", 0);
        p.contextDim = dim(st, "blocks.0.attn2.to_k.weight", 1);
        p.patch = dim(st, "x_embedder.weight", 1);  // flattened 8^3 voxel patch
        if (p.hidden > 0 && p.headDim > 0) p.heads = p.hidden / p.headDim;
    } else {
        return false;
    }
    p.ok = true;
    p.familyName = familyName(p.family);
    addComponent(p, path, p.role.c_str());
    return true;
}

static void applyConfig(Probe& p, const std::string& path, const std::string& text) {
    const std::string lpath = lower(path);
    long long v;
    if (text.find("Hunyuan3DOmniSiTFlowMatchingPipeline") != std::string::npos ||
        (text.find("HunYuanDiTPlain") != std::string::npos &&
         (lpath.find("cond_encoder") != std::string::npos || lpath.find("omni") != std::string::npos))) {
        if (!p.ok || p.family == Family::Hunyuan3D21Shape) {
            p.ok = true;
            p.family = Family::Hunyuan3DOmni;
            p.familyName = familyName(p.family);
            if (p.role.empty()) p.role = "shape DiT + unified control encoder";
        }
        p.configPath = path;
    } else if (text.find("HunYuanDiTPlain") != std::string::npos &&
               text.find("num_moe_layers") != std::string::npos) {
        if (!p.ok) {
            p.ok = true;
            p.family = Family::Hunyuan3D21Shape;
            p.familyName = familyName(p.family);
            p.role = "shape DiT (original ckpt layout)";
        }
        if (p.configPath.empty()) p.configPath = path;
    } else if ((v = numberAfterKey(text, "num_single_layers")) > 0 &&
               numberAfterKey(text, "input_channels") > 0) {
        if (!p.ok) {
            p.ok = true;
            p.family = Family::Step1XGeometry;
            p.familyName = familyName(p.family);
            p.role = "geometry DiT";
        }
        if (p.configPath.empty()) p.configPath = path;
    } else if (text.find("mc_threshold") != std::string::npos &&
               text.find("denoiser") != std::string::npos) {
        if (!p.ok) {
            p.ok = true;
            p.family = Family::Direct3DV3;
            p.familyName = familyName(p.family);
            p.role = "voxel DiT + SDF decoder";
        }
        if (p.configPath.empty()) p.configPath = path;
    } else if (lpath.find("paintpbr") != std::string::npos && text.find("\"unet\"") != std::string::npos) {
        if (!p.ok) {
            p.ok = true;
            p.family = Family::Hunyuan3D21Paint;
            p.familyName = familyName(p.family);
            p.role = "PBR paint UNet";
        }
        if (p.configPath.empty()) p.configPath = path;
    }

    if (!p.ok) return;
    Family f = p.family;
    if (f == Family::Step1XGeometry) {
        if ((v = numberAfterKey(text, "input_channels")) > 0) p.latentChannels = (int)v;
        if ((v = numberAfterKey(text, "width")) > 0) p.hidden = (int)v;
        if ((v = numberAfterKey(text, "layers")) > 0) p.depth = (int)v;
        if ((v = numberAfterKey(text, "num_single_layers")) > 0) p.singleDepth = (int)v;
        if ((v = numberAfterKey(text, "num_heads")) > 0) p.heads = (int)v;
        if ((v = numberAfterKey(text, "condition_dim")) > 0) p.contextDim = (int)v;
        if ((v = numberAfterKey(text, "num_latents")) > 0) p.latentTokens = (int)v;
    } else if (f == Family::Hunyuan3D21Shape || f == Family::Hunyuan3DOmni) {
        if ((v = numberAfterKey(text, "input_size")) > 0) p.latentTokens = (int)v;
        if ((v = numberAfterKey(text, "in_channels")) > 0) p.latentChannels = (int)v;
        if ((v = numberAfterKey(text, "hidden_size")) > 0) p.hidden = (int)v;
        if ((v = numberAfterKey(text, "depth")) > 0) p.depth = (int)v;
        if ((v = numberAfterKey(text, "num_heads")) > 0) p.heads = (int)v;
        if ((v = numberAfterKey(text, "context_dim")) > 0) p.contextDim = (int)v;
        if ((v = numberAfterKey(text, "num_moe_layers")) > 0) p.numMoeLayers = (int)v;
        if ((v = numberAfterKey(text, "num_experts")) > 0) p.numExperts = (int)v;
        if ((v = numberAfterKey(text, "moe_top_k")) > 0) p.moeTopK = (int)v;
    } else if (f == Family::Direct3DV3) {
        if ((v = numberAfterKey(text, "resolution")) > 0) p.resolution = (int)v;
        if ((v = numberAfterKey(text, "in_channels")) > 0) p.latentChannels = (int)v;
        if ((v = numberAfterKey(text, "hidden_size")) > 0) p.hidden = (int)v;
        if ((v = numberAfterKey(text, "depth")) > 0) p.depth = (int)v;
        if ((v = numberAfterKey(text, "context_dim")) > 0) p.contextDim = (int)v;
        if ((v = numberAfterKey(text, "num_heads")) > 0) p.heads = (int)v;
        if ((v = numberAfterKey(text, "patch_size")) > 0) p.patch = (int)v;
        if (p.headDim == 0 && p.hidden > 0 && p.heads > 0) p.headDim = p.hidden / p.heads;
    }
}

bool probeDir(const std::string& dir, Probe& out, std::string& err) {
    out = Probe();
    err.clear();
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) {
        err = "not a directory: " + dir;
        return false;
    }
    std::vector<fs::path> files;
    for (fs::recursive_directory_iterator it(dir, fs::directory_options::skip_permission_denied, ec), end;
         it != end && !ec; it.increment(ec)) {
        if (it->is_regular_file()) files.push_back(it->path());
    }
    std::sort(files.begin(), files.end());

    Probe best;
    std::vector<std::pair<std::string, std::string>> configs;  // path, text
    for (const auto& f : files) {
        std::string path = f.string();
        std::string l = lower(f.filename().string());
        if (endsWith(l, ".json") || endsWith(l, ".yaml") || endsWith(l, ".yml")) {
            if (f.filename().string().find("model_index") != std::string::npos) continue;
            std::string text = readSmall(path);
            if (!text.empty()) configs.push_back({path, text});
            continue;
        }
        bool weights = endsWith(l, ".safetensors") || endsWith(l, ".bin") || endsWith(l, ".ckpt");
        if (!weights) continue;
        Probe one;
        std::string e;
        if (endsWith(l, ".safetensors") && classifySafetensors(path, one, e)) {
            if (one.weightBytes > best.weightBytes) best = one;
        }
    }
    // Configs refine the check-point-derived numbers and also identify packages whose weights
    // are PyTorch .bin/.ckpt (Hunyuan3D official exports) and therefore have no safetensors header.
    for (auto& c : configs) applyConfig(best, c.first, c.second);
    if (!best.ok) {
        // A folder called "hoodie" is recognized as a placeholder so the user can tell the
        // request was seen; without a repo/config there is nothing more to infer.
        for (const auto& f : files) {
            if (lower(f.filename().string()).find("hoodie") != std::string::npos) {
                best.ok = true;
                best.family = Family::Hoodie;
                best.familyName = familyName(best.family);
                best.role = "unidentified (needs a repository or config)";
                break;
            }
        }
    }
    if (!best.ok) {
        err = "no recognized 3D model package in " + dir;
        return false;
    }
    // Re-attach every weight file that belongs to the winning family so the report shows the
    // whole package (DiT, VAE, image encoder, control encoder, texture stage).
    for (const auto& f : files) {
        std::string l = lower(f.filename().string());
        if (!(endsWith(l, ".safetensors") || endsWith(l, ".bin") || endsWith(l, ".ckpt"))) continue;
        std::string path = f.string();
        bool seen = false;
        for (const auto& c : best.components) seen = seen || c.path == path;
        if (seen) continue;
        const char* role = "auxiliary weights";
        if (l.find("vae") != std::string::npos) role = "3D VAE";
        else if (l.find("visual") != std::string::npos || l.find("encoder") != std::string::npos) role = "image encoder";
        else if (l.find("cond") != std::string::npos) role = "condition encoder";
        else if (l.find("texture") != std::string::npos || l.find("paint") != std::string::npos) role = "texture stage";
        addComponent(best, path, role);
    }
    finalize(best);
    out = best;
    return true;
}

bool probeFile(const std::string& path, Probe& out, std::string& err) {
    out = Probe();
    err.clear();
    std::error_code ec;
    if (!fs::is_regular_file(path, ec)) {
        err = "not a file: " + path;
        return false;
    }
    if (!endsWith(lower(path), ".safetensors")) {
        err = "config-less PyTorch weights cannot be classified from a single file; point --probe-3d at the folder";
        return false;
    }
    if (!classifySafetensors(path, out, err)) {
        if (err.empty()) err = "not a recognized 3D checkpoint: " + path;
        return false;
    }
    finalize(out);
    return true;
}

}  // namespace threed
}  // namespace ofc
