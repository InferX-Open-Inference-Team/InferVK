// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 InferX Open Inference Team
// InferVK - see LICENSE at the repository root. No warranty.
// infervk-3d: local 3D mesh stage. Extracts an iso-surface from an SDF voxel grid and
// writes glTF/PLY. Feeds the output stage of Direct3D-V3 / Hunyuan3D / Step1X-3D.
// Accepts either a dense grid or the sparse per-patch SDF that the Direct3D-V3 decoder emits.
// Pure host-side: no CUDA, no external runtime API.
#include "DinoV3.hpp"
#include "Modules/Core/Console.hpp"
#include "Mesh.hpp"
#include "SparseDit.hpp"
#include "ThreeD.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

static void usage() {
    std::printf(
        "infervk-3d - local SDF -> mesh stage (no CUDA / no API)\n"
        "\n"
        "usage:\n"
        "  infervk 3d --sdf <grid.f32> --res <n> [--iso <t>] [--spacing <s>] --out <mesh.glb>\n"
        "  infervk 3d --sparse <token_sdf.f32> --coords <coords.txt> --patch <n> --res <n> --out <mesh.glb>\n"
        "  infervk 3d --synth sphere|torus --res <n> --out <mesh.glb> [--ply <mesh.ply>]\n"
        "  infervk 3d --synth-sparse sphere|torus --patch 8 --res <n> --out <mesh.glb>\n"
        "  infervk 3d --spdit --weights <sf> --config <json> --coords <txt> --cond <f32> --steps <n> ...\n"
        "  infervk 3d --spdit ... --coarse-mesh <obj|ply|glb>   coords from the mesh, no --coords\n"
        "  infervk 3d --coarse-mesh <obj|ply|glb> --res <n> --coords-out <txt>\n"
        "  infervk 3d --dino-weights <sf> --image <png> --cond-out <f32>\n"
        "  infervk 3d --probe <model-dir>          identify a 3D model package\n"
        "\n"
        "options:\n"
        "  --sdf <file>      raw little-endian f32 SDF grid, x + y*res + z*res*res\n"
        "  --sparse <file>   per-token patch SDF from the denoiser, tokens * patch^3 f32\n"
        "  --coords <file>   token coordinates: \"n window shift\" then n lines of \"batch x y z\"\n"
        "  --patch <n>       voxel patch side carried by one token (default 8)\n"
        "  --res <n>         grid edge length (cubic, must be a multiple of --patch)\n"
        "  --iso <t>         iso level (default 0.0; Direct3D-V3 uses 0.1)\n"
        "  --spacing <s>     world units per voxel (default 1.0)\n"
        "  --out <file>      output .glb (binary glTF 2.0)\n"
        "  --ply <file>      also write ascii PLY\n"
        "  --sdf-out <file>  also write the (reconstructed) dense grid as raw f32\n"
        "  --coords-out <f>  write the token coordinates next to --sdf-out\n"
        "  --coarse-mesh <f> mesh to voxelise into token coordinates (OBJ/PLY/GLB)\n"
        "  --max-tokens <n>  token budget for --coarse-mesh (default 150000)\n"
        "  --synth <shape>   sphere (radius res/3) or torus (R=res/3, r=res/10)\n"
        "  --synth-sparse <shape>  same shapes, emitted as sparse tokens instead of a full grid\n"
        "  --spdit           run the Direct3D-V3 sparse DiT denoiser, then mesh its SDF\n"
        "  --weights <file>  denoiser safetensors (the shape_transformers_<res> shard)\n"
        "  --config <file>   the matching config.json (resolution, patch, block layout)\n"
        "  --cond <file>     DINOv3 features, [tokens, context_dim] raw f32\n"
        "  --steps <n>       flow steps; 0 runs one forward at --t\n"
        "  --guidance <g>    CFG scale (1.0 = single forward), --cfg-lo/--cfg-hi set its interval\n"
        "  --latents <file>  start from these latents instead of seeded noise\n"
        "  --seed <n>        noise seed (default 2026)\n"
        "  --check            resolve every weight of the package on the host, no GPU\n"
        "  --dry-run          parse the package and print the plan without touching the GPU\n"
        "  --no-weld         keep one vertex per triangle corner instead of sharing them\n"
        "  --mc              extract with marching cubes (fewer, larger triangles) instead of\n"
        "                    marching tetrahedra\n"
        "  --probe <dir>     print 3D model package layout (header only, no weights loaded)\n"
        "  -h, --help        this text\n"
        "\n"
        "example:\n"
        "  infervk 3d --synth torus --res 48 --out torus.glb --ply torus.ply\n"
        "  infervk 3d --synth-sparse sphere --patch 8 --res 64 --iso 0.1 --out dense_sphere.glb\n");
}

static bool readF32File(const std::string& path, std::vector<float>& out, std::string& err) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { err = "cannot open " + path; return false; }
    std::streamoff n = f.tellg();
    if (n <= 0 || (n % 4) != 0) { err = "not a valid f32 file: " + path; return false; }
    f.seekg(0);
    out.resize((size_t)(n / 4));
    f.read((char*)out.data(), n);
    if (!f) { err = "short read: " + path; return false; }
    return true;
}

static bool writeF32File(const std::string& path, const std::vector<float>& v, std::string& err) {
    std::ofstream f(path, std::ios::binary);
    if (!f) { err = "cannot open " + path; return false; }
    f.write((const char*)v.data(), (std::streamsize)(v.size() * sizeof(float)));
    if (!f) { err = "write failed: " + path; return false; }
    return true;
}

// Token coordinate file: one header line "n window shift", then n lines of "batch x y z".
static bool readCoords(const std::string& path, std::vector<int32_t>& coords, std::string& err) {
    std::ifstream f(path);
    if (!f) { err = "cannot open " + path; return false; }
    size_t n = 0;
    int window = 0, shift = 0;
    if (!(f >> n >> window >> shift)) { err = "coords need a \"n window shift\" header: " + path; return false; }
    coords.assign(n * 4, 0);
    for (size_t i = 0; i < n; i++)
        if (!(f >> coords[i * 4] >> coords[i * 4 + 1] >> coords[i * 4 + 2] >> coords[i * 4 + 3])) {
            err = "coords file ends after " + std::to_string(i) + " of " + std::to_string(n) + " tokens";
            return false;
        }
    return true;
}

static std::string lower(std::string s) {
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

// ---------------------------------------------------------------- Direct3D-V3 sparse DiT -> mesh

struct SpditOpts {
    std::string weights, config, condPath, latentsPath, coarseMesh;
    std::string dinoWeights, imagePath, dinoInput, chwOut;
    std::string condOut;
    int steps = 0;
    int maxTokens = 150000;
    int imageSize = 512;
    float guidance = 1.0f, cfgLo = 0.0f, cfgHi = 1.0f, t = 0.0f;
    float mcThreshold = 0.1f;
    unsigned seed = 2026;
    bool dryRun = false;
    bool check = false;
};

// Runs the Direct3D-V3 denoiser and returns the per-token patch SDF. Returns 0 on success,
// 1 on error (already printed), 2 when a --dry-run finished the feasibility report.
static int runSpdit(SpditOpts& o, const std::string& coordsPath, int& res, int& patch,
                    std::vector<float>& sparse, std::vector<int32_t>& coords, int& tokens) {
    ofc::spdit::Config cfg;
    std::string err;
    if (!ofc::spdit::loadConfig(o.config, cfg, err)) {
        std::printf("error: %s\n", err.c_str());
        return 1;
    }
    if (!o.coarseMesh.empty()) {
        std::vector<float> meshPos;
        std::vector<uint32_t> meshIdx;
        if (!ofc::mesh::loadMeshFile(o.coarseMesh, meshPos, meshIdx, err)) {
            std::printf("error: %s\n", err.c_str());
            return 1;
        }
        ofc::mesh::PatchStats ps;
        if (!ofc::mesh::meshPatches(meshPos, meshIdx, cfg.resolution, cfg.patch, o.maxTokens, coords, ps, err)) {
            std::printf("error: %s\n", err.c_str());
            return 1;
        }
        std::printf("coarse mesh:  %zu vertices, %zu triangles -> %d voxels, %d tokens (scale %.3f)\n",
                    meshPos.size() / 3, meshIdx.size() / 3, ps.voxels, ps.tokens, (double)ps.scale);
    } else if (!readCoords(coordsPath, coords, err)) {
        std::printf("error: %s\n", err.c_str());
        return 1;
    }
    tokens = (int)(coords.size() / 4);
    if (!tokens) { std::printf("error: no sparse tokens in %s\n", coordsPath.c_str()); return 1; }

    if (patch != cfg.patch) {
        std::printf("note: patch side %d taken from the config (was %d)\n", cfg.patch, patch);
        patch = cfg.patch;
    }
    // Direct3D-V3 extracts at mc_threshold; report it so the caller can use it when --iso is absent.
    o.mcThreshold = cfg.mcThreshold;
    if (res <= 0) res = cfg.resolution;
    if (res <= 0) { std::printf("error: no resolution in the config, pass --res\n"); return 1; }
    if (res % patch) { std::printf("error: res must be a multiple of patch\n"); return 1; }
    const int grid = res / patch;
    std::vector<ofc::spdit::Coord> cv((size_t)tokens);
    for (int i = 0; i < tokens; i++) {
        const int32_t b = coords[i * 4], x = coords[i * 4 + 1], y = coords[i * 4 + 2], z = coords[i * 4 + 3];
        if (b != 0 || x < 0 || y < 0 || z < 0 || x >= grid || y >= grid || z >= grid) {
            std::printf("error: token %d [%d %d %d %d] is outside the %d^3 patch grid\n", i, b, x, y, z, grid);
            return 1;
        }
        cv[(size_t)i] = {b, x, y, z};
    }

    std::vector<float> cond;
    if (o.condPath.empty()) {
        // Generate the DINOv3 conditioning features directly from the image.
        ofc::dino::Stats ds;
        if (!o.dinoInput.empty()) {
            std::vector<float> chw;
            if (!readF32File(o.dinoInput, chw, err)) { std::printf("error: %s\n", err.c_str()); return 1; }
            int side = (int)std::lround(std::sqrt((double)chw.size() / 3.0));
            if ((size_t)side * side * 3 != chw.size() ||
                !ofc::dino::extract(o.dinoWeights, chw, side, cond, ds, err)) {
                std::printf("error: %s\n", err.empty() ? "bad --dino-input CHW file" : err.c_str());
                return 1;
            }
        } else if (!ofc::dino::imageToFeatures(o.dinoWeights, o.imagePath, o.imageSize, cond, ds,
                                              o.chwOut, err)) {
            std::printf("error: %s\n", err.c_str());
            return 1;
        }
        std::printf("DINOv3:       %d tokens x %d dims from %s in %.1f s\n", ds.tokens, ds.dim,
                    o.imagePath.c_str(), ds.seconds);
    } else if (!readF32File(o.condPath, cond, err)) {
        std::printf("error: %s\n", err.c_str());
        return 1;
    }
    if (cfg.contextDim <= 0 || cond.size() % (size_t)cfg.contextDim) {
        std::printf("error: --cond has %zu floats, not a multiple of context_dim %d\n", cond.size(),
                    cfg.contextDim);
        return 1;
    }
    const size_t ctxTokens = cond.size() / (size_t)cfg.contextDim;
    const size_t perToken = (size_t)patch * patch * patch;
    const size_t latents = (size_t)tokens * perToken;
    const size_t bytes = latents * sizeof(float) * (o.steps > 0 ? 2 : 1);

    std::printf("sparse DiT:   %d tokens at %d^3, patch %d, %d blocks, hidden %d, %d heads x %d\n", tokens, res,
                patch, cfg.depth, cfg.hidden, cfg.heads, cfg.hidden / cfg.heads);
    std::printf("condition:    %zu DINOv3 tokens x %d dims\n", ctxTokens, cfg.contextDim);
    std::printf("latents:      %zu floats (%.1f MB) per forward, threshold %.2f\n", latents,
                (double)latents * 4 / 1e6, (double)cfg.mcThreshold);
    if (o.steps > 0)
        std::printf("sampling:     %d steps, guidance %.2f (%.2f..%.2f), flowing ~%.1f MB through the host\n",
                    o.steps, (double)o.guidance, (double)o.cfgLo, (double)o.cfgHi, (double)bytes / 1e6);
    else
        std::printf("sampling:     single forward at t = %.3f\n", (double)o.t);

    if (o.dryRun) {
        std::ifstream w(o.weights, std::ios::binary | std::ios::ate);
        if (!w) { std::printf("error: cannot open weights %s\n", o.weights.c_str()); return 1; }
        std::printf("weights:      %s (%.2f GB)\n", o.weights.c_str(), (double)w.tellg() / 1e9);
        std::printf("dry run:      plumbing ok, no GPU touched\n");
        return 2;
    }

    std::vector<float> lat;
    if (!o.latentsPath.empty()) {
        if (!readF32File(o.latentsPath, lat, err)) { std::printf("error: %s\n", err.c_str()); return 1; }
        if (lat.size() != latents) {
            std::printf("error: --latents has %zu floats, %d tokens x %d^3 needs %zu\n", lat.size(), tokens,
                        patch, latents);
            return 1;
        }
    } else {
        lat.resize(latents);
        std::mt19937 gen(o.seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (float& v : lat) v = nd(gen);
    }

    const auto t0 = std::chrono::steady_clock::now();
    auto onStep = [&](int step, int total) {
        double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("  step %d/%d  %.1fs\n", step, total, s);
        std::fflush(stdout);
    };
    if (o.steps > 0) {
        ofc::spdit::sampleX0(cfg, o.weights, cv, cond, o.steps, o.guidance, o.cfgLo, o.cfgHi,
                            o.seed, lat, sparse, onStep);
    } else {
        auto r = ofc::spdit::forward(cfg, o.weights, lat, cv, o.t, cond, sparse);
        if (!r.ok) {
            std::printf("error: forward failed: %s\n", r.error.c_str());
            std::printf("hint: the denoiser wants to stay resident; SCRATCH_MB must cover its fp32 weights\n"
                        "      (~3.7 GB at the 512 stage, ~14 GB for 1024/1536) and WDDM charges that VRAM\n"
                        "      against system commit, so free commit first (close apps or reboot).\n");
            return 1;
        }
    }
    if (!ofc::spdit::gLastSampleError.empty()) {
        std::printf("error: %s\n", ofc::spdit::gLastSampleError.c_str());
        return 1;
    }
    if (sparse.size() != latents) {
        std::printf("error: denoiser returned %zu floats, expected %zu\n", sparse.size(), latents);
        return 1;
    }
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("denoised in %.1fs\n", s);
    return 0;
}

int main(int argc, char** argv) {
    ofc::enableUtf8Console();
    if (argc < 2) { usage(); return 0; }
    std::string sdfPath, sparsePath, coordsPath, sdfOutPath, coordsOutPath, outPath, plyPath, probeDir, synth,
        synthSparse, coarseMesh;
    int maxTokens = 150000;
    SpditOpts so;
    bool spdit = false, weld = true, useMc = false;
    int res = 0, patch = 8;
    float iso = 0.0f, spacing = 1.0f;
    bool isoSet = false;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto val = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : std::string(); };
        if (a == "-h" || a == "--help") { usage(); return 0; }
        else if (a == "--sdf") sdfPath = val();
        else if (a == "--sparse") sparsePath = val();
        else if (a == "--coords") coordsPath = val();
        else if (a == "--patch") patch = std::atoi(val().c_str());
        else if (a == "--res") res = std::atoi(val().c_str());
        else if (a == "--iso") { iso = std::strtof(val().c_str(), nullptr); isoSet = true; }
        else if (a == "--spacing") spacing = std::strtof(val().c_str(), nullptr);
        else if (a == "--out") outPath = val();
        else if (a == "--ply") plyPath = val();
        else if (a == "--sdf-out") sdfOutPath = val();
        else if (a == "--coords-out") coordsOutPath = val();
        else if (a == "--coarse-mesh") coarseMesh = val();
        else if (a == "--max-tokens") maxTokens = std::atoi(val().c_str());
        else if (a == "--synth") synth = lower(val());
        else if (a == "--synth-sparse") synthSparse = lower(val());
        else if (a == "--probe") probeDir = val();
        else if (a == "--spdit") spdit = true;
        else if (a == "--weights") so.weights = val();
        else if (a == "--config") so.config = val();
        else if (a == "--cond") so.condPath = val();
        else if (a == "--dino-weights") so.dinoWeights = val();
        else if (a == "--image") so.imagePath = val();
        else if (a == "--dino-input") so.dinoInput = val();
        else if (a == "--cond-out") so.condOut = val();
        else if (a == "--chw-out") so.chwOut = val();
        else if (a == "--image-size") so.imageSize = std::atoi(val().c_str());
        else if (a == "--latents") so.latentsPath = val();
        else if (a == "--steps") so.steps = std::atoi(val().c_str());
        else if (a == "--guidance") so.guidance = std::strtof(val().c_str(), nullptr);
        else if (a == "--cfg-lo") so.cfgLo = std::strtof(val().c_str(), nullptr);
        else if (a == "--cfg-hi") so.cfgHi = std::strtof(val().c_str(), nullptr);
        else if (a == "--t") so.t = std::strtof(val().c_str(), nullptr);
        else if (a == "--seed") so.seed = (unsigned)std::strtoul(val().c_str(), nullptr, 10);
        else if (a == "--dry-run") so.dryRun = true;
        else if (a == "--no-weld") weld = false;
        else if (a == "--mc") useMc = true;
        else if (a == "--check") so.check = true;
        else { std::printf("error: unknown option %s\n", a.c_str()); return 1; }
    }

    if (!probeDir.empty()) {
        ofc::threed::Probe tp;
        std::string err;
        if (!ofc::threed::probeDir(probeDir, tp, err)) {
            std::printf("error: %s\n", err.c_str());
            return 1;
        }
        std::printf("family: %s\nrole:   %s\nweights: %llu bytes\n", tp.familyName.c_str(),
                    tp.role.c_str(), (unsigned long long)tp.weightBytes);
        for (const auto& w : tp.warn) std::printf("warn: %s\n", w.c_str());
        return 0;
    }

    if (!synth.empty() && synth != "sphere" && synth != "torus") {
        std::printf("error: --synth expects sphere or torus\n"); return 1;
    }
    if (!synthSparse.empty() && synthSparse != "sphere" && synthSparse != "torus") {
        std::printf("error: --synth-sparse expects sphere or torus\n"); return 1;
    }
    if (!so.dinoWeights.empty() && !spdit) {
        // Standalone conditioning mode: image -> raw f32 [tokens, 5120] for --cond.
        if (so.condOut.empty()) { std::printf("error: --dino-weights needs --cond-out\n"); return 1; }
        if (so.imagePath.empty() == so.dinoInput.empty()) {
            std::printf("error: pass exactly one of --image or --dino-input\n");
            return 1;
        }
        if (so.imageSize < 16 || so.imageSize % 16) {
            std::printf("error: --image-size must be a positive multiple of 16\n");
            return 1;
        }
        std::vector<float> feats;
        ofc::dino::Stats ds;
        std::string derr;
        if (!so.dinoInput.empty()) {
            std::vector<float> chw;
            if (!readF32File(so.dinoInput, chw, derr)) { std::printf("error: %s\n", derr.c_str()); return 1; }
            int side = (int)std::lround(std::sqrt((double)chw.size() / 3.0));
            if ((size_t)side * side * 3 != chw.size() ||
                !ofc::dino::extract(so.dinoWeights, chw, side, feats, ds, derr)) {
                std::printf("error: %s\n", derr.empty() ? "bad --dino-input CHW file" : derr.c_str());
                return 1;
            }
        } else if (!ofc::dino::imageToFeatures(so.dinoWeights, so.imagePath, so.imageSize, feats, ds,
                                               so.chwOut, derr)) {
            std::printf("error: %s\n", derr.c_str());
            return 1;
        }
        if (!ofc::dino::writeFeatures(so.condOut, feats, derr)) {
            std::printf("error: %s\n", derr.c_str());
            return 1;
        }
        std::printf("DINOv3: %d tokens x %d dims in %.1f s\n", ds.tokens, ds.dim, ds.seconds);
        std::printf("wrote %s\n", so.condOut.c_str());
        return 0;
    }
    if (spdit && so.check) {
        if (so.weights.empty() || so.config.empty()) {
            std::printf("error: --check needs --weights and --config\n");
            return 1;
        }
        ofc::spdit::Config cfg;
        std::string cerr;
        if (!ofc::spdit::loadConfig(so.config, cfg, cerr)) { std::printf("error: %s\n", cerr.c_str()); return 1; }
        ofc::spdit::Inspect ip = ofc::spdit::inspect(cfg, so.weights);
        std::printf("package:   %s\n", so.weights.c_str());
        std::printf("config:    %d^3, patch %d, %d blocks, decoder %d, hidden %d, ctx %d\n", cfg.resolution, cfg.patch,
                    cfg.depth, cfg.decoderBlocks, cfg.hidden, cfg.contextDim);
        std::printf("tensors:   %d resolved (%d int8 w8g32 / %d direct), %d optional biases absent\n", ip.resolved,
                    ip.quantised, ip.resolved - ip.quantised, ip.optionalAbsent);
        std::printf("missing:   %s\n",
                    ip.missing.empty() ? "none" : (std::to_string(ip.missing.size()) + " required tensor(s)").c_str());
        for (size_t i = 0; i < ip.missing.size() && i < 8; i++) std::printf("  miss     %s\n", ip.missing[i].c_str());
        if (!ip.sample.empty())
            std::printf("sample:    %s [%u x %u] max|w| %.5f mean|w| %.5f\n", ip.sample.c_str(), ip.sampleRows,
                        ip.sampleCols, (double)ip.sampleMaxAbs, (double)ip.sampleMeanAbs);
        if (!ip.error.empty()) { std::printf("error: %s\n", ip.error.c_str()); return 1; }
        return 0;
    }
    so.coarseMesh = coarseMesh;
    so.maxTokens = maxTokens;
    if (maxTokens < 1) { std::printf("error: --max-tokens must be positive\n"); return 1; }
    if (spdit) {
        if (so.weights.empty()) { std::printf("error: --spdit needs --weights\n"); return 1; }
        if (so.config.empty()) { std::printf("error: --spdit needs --config\n"); return 1; }
        if (coordsPath.empty() && coarseMesh.empty()) {
            std::printf("error: --spdit needs --coords or --coarse-mesh\n");
            return 1;
        }
        if (so.condPath.empty() && so.dinoWeights.empty()) {
            std::printf("error: --spdit needs --cond or --dino-weights with --image\n");
            return 1;
        }
        if (so.condPath.empty() && so.imagePath.empty() && so.dinoInput.empty()) {
            std::printf("error: --dino-weights needs --image or --dino-input\n");
            return 1;
        }
        if (!so.dryRun && outPath.empty()) { std::printf("error: need --out\n"); return 1; }
    } else {
        if (!coarseMesh.empty()) {
            // Coordinate-only mode: mesh -> token coords, no sampling and no output mesh.
            if (coordsOutPath.empty()) { std::printf("error: --coarse-mesh needs --coords-out\n"); return 1; }
            if (res < 4) { std::printf("error: --coarse-mesh needs --res\n"); return 1; }
            std::vector<float> meshPos;
            std::vector<uint32_t> meshIdx;
            std::vector<int32_t> genCoords;
            ofc::mesh::PatchStats ps;
            std::string merr;
            if (!ofc::mesh::loadMeshFile(coarseMesh, meshPos, meshIdx, merr)) {
                std::printf("error: %s\n", merr.c_str()); return 1;
            }
            if (!ofc::mesh::meshPatches(meshPos, meshIdx, res, patch, maxTokens, genCoords, ps, merr)) {
                std::printf("error: %s\n", merr.c_str()); return 1;
            }
            if (!ofc::mesh::writeCoords(coordsOutPath, genCoords, merr)) {
                std::printf("error: %s\n", merr.c_str()); return 1;
            }
            std::printf("coarse mesh: %zu vertices, %zu triangles -> %d voxels, %d tokens (patch %d, res %d, "
                        "scale %.3f)\n", meshPos.size() / 3, meshIdx.size() / 3, ps.voxels, ps.tokens, patch, res,
                        (double)ps.scale);
            std::printf("wrote %s\n", coordsOutPath.c_str());
            return 0;
        }
        if (synth.empty() && synthSparse.empty() && sdfPath.empty() && sparsePath.empty()) {
            std::printf("error: need --sdf, --sparse, --synth, --synth-sparse, --coarse-mesh or --spdit\n");
            return 1;
        }
        if (!sparsePath.empty() && coordsPath.empty()) { std::printf("error: --sparse needs --coords\n"); return 1; }
        if (sdfPath.empty() && res < 4) { std::printf("error: --res must be >= 4\n"); return 1; }
        if (outPath.empty()) { std::printf("error: need --out\n"); return 1; }
    }

    std::vector<float> sdf;
    std::vector<float> sparse;
    std::vector<int32_t> coords;
    int tokens = 0;
    std::string err;
    if (spdit) {
        const int rc = runSpdit(so, coordsPath, res, patch, sparse, coords, tokens);
        if (rc != 0) return rc == 2 ? 0 : 1;
        if (!isoSet) {
            iso = so.mcThreshold;
            std::printf("note: iso level taken from the config (%.3f); pass --iso to override\n", (double)iso);
        }
    }
    if (!synth.empty()) {
        std::printf("synthesizing %s SDF at %d^3 ...\n", synth.c_str(), res);
        if (synth == "sphere") sdf = ofc::mesh::synthSphere(res, (float)res / 3.0f);
        else sdf = ofc::mesh::synthTorus(res, (float)res / 3.0f, (float)res / 10.0f);
    } else if (!synthSparse.empty() || !sparsePath.empty() || spdit) {
        if (!synthSparse.empty()) {
            if (!ofc::mesh::synthSparse(res, patch, synthSparse, iso, sparse, coords, tokens, err)) {
                std::printf("error: %s\n", err.c_str()); return 1;
            }
            std::printf("synthesizing sparse %s: %d tokens x %d^3 at res %d\n", synthSparse.c_str(), tokens,
                        patch, res);
        } else if (!sparsePath.empty()) {
            if (!readF32File(sparsePath, sparse, err)) { std::printf("error: %s\n", err.c_str()); return 1; }
            if (!readCoords(coordsPath, coords, err)) { std::printf("error: %s\n", err.c_str()); return 1; }
            tokens = (int)(coords.size() / 4);
            const size_t want = (size_t)tokens * patch * patch * patch;
            if (sparse.size() != want) {
                std::printf("error: --sparse has %zu values, %d tokens x %d^3 needs %zu\n", sparse.size(), tokens,
                            patch, want);
                return 1;
            }
            std::printf("sparse input: %d tokens x %d^3 at res %d\n", tokens, patch, res);
        }
        ofc::mesh::ScatterStats st;
        if (!ofc::mesh::sparseToDense(sparse, coords, tokens, res, patch, 1.0f, sdf, st, err)) {
            std::printf("error: %s\n", err.c_str()); return 1;
        }
        std::printf("scattered: %d placed, %d skipped, %d duplicate, %d enclosed -> %d^3 grid\n", st.placed,
                    st.skipped, st.duplicate, st.enclosed, res);
        if (!coordsOutPath.empty()) {
            if (!ofc::mesh::writeCoords(coordsOutPath, coords, err)) {
                std::printf("error: %s\n", err.c_str()); return 1;
            }
            std::printf("wrote %s\n", coordsOutPath.c_str());
        }
    } else {
        if (!readF32File(sdfPath, sdf, err)) { std::printf("error: %s\n", err.c_str()); return 1; }
        size_t want = (size_t)res * res * res;
        if (sdf.size() != want) {
            std::printf("error: SDF has %zu values but --res %d needs %zu\n", sdf.size(), res, want);
            return 1;
        }
    }

    if (!sdfOutPath.empty()) {
        if (!writeF32File(sdfOutPath, sdf, err)) { std::printf("error: %s\n", err.c_str()); return 1; }
        std::printf("wrote %s (%zu floats)\n", sdfOutPath.c_str(), sdf.size());
    }

    ofc::mesh::Mesh m;
    std::printf("extracting iso-surface (%s, iso=%.3f, spacing=%.3f) ...\n", useMc ? "marching cubes" : "marching tetrahedra",
                iso, spacing);
    const bool extracted = useMc ? ofc::mesh::marchingCubes(sdf, res, res, res, iso, spacing, m, err)
                                 : ofc::mesh::marchingTetrahedra(sdf, res, res, res, iso, spacing, m, err);
    if (!extracted) {
        std::printf("error: %s\n", err.c_str()); return 1;
    }
    std::printf("mesh: %u vertices, %u triangles\n", m.vertexCount(), m.triangleCount());
    if (weld) {
        ofc::mesh::WeldStats ws;
        if (!ofc::mesh::weldVertices(m, 1e-4f, 1.0f / 256.0f, ws, err)) {
            std::printf("error: %s\n", err.c_str()); return 1;
        }
        std::printf("welded: %u -> %u vertices (%.1f%% kept)\n", ws.before, ws.after,
                    100.0 * ws.after / (double)ws.before);
    }

    if (!ofc::mesh::writeGlb(outPath, m, err)) { std::printf("error: %s\n", err.c_str()); return 1; }
    std::printf("wrote %s\n", outPath.c_str());
    if (!plyPath.empty()) {
        if (!ofc::mesh::writePly(plyPath, m, err)) { std::printf("error: %s\n", err.c_str()); return 1; }
        std::printf("wrote %s\n", plyPath.c_str());
    }
    return 0;
}
