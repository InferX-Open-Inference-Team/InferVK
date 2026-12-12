// Numerical harness: run one SparseDiT forward on a synthetic checkpoint.
// Usage: spdit_fwd_ref weights config coords.txt latents.f32 cond.f32 t out.f32
#include "Modules/Diffusion/SparseDit.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static bool readRawF(const std::string& p, std::vector<float>& out) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) return false;
    std::streamoff bytes = f.tellg();
    f.seekg(0);
    if (bytes < 0 || bytes % 4) return false;
    std::vector<char> raw((size_t)bytes);
    f.read(raw.data(), bytes);
    out.resize((size_t)bytes / 4);
    std::memcpy(out.data(), raw.data(), (size_t)bytes);
    return true;
}

int main(int argc, char** argv) {
    if (argc < 8) {
        std::fprintf(stderr, "usage: %s weights config coords latents cond t out\n", argv[0]);
        return 2;
    }
    ofc::spdit::Config cfg;
    std::string err;
    if (!ofc::spdit::loadConfig(argv[2], cfg, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 3;
    }
    std::ifstream ci(argv[3]);
    size_t n = 0;
    int window = 0, shift = 0;
    if (!(ci >> n >> window >> shift)) return 4;
    std::vector<ofc::spdit::Coord> coords(n);
    for (size_t i = 0; i < n; i++) ci >> coords[i].batch >> coords[i].x >> coords[i].y >> coords[i].z;
    std::vector<float> lat, cond;
    if (!readRawF(argv[4], lat) || !readRawF(argv[5], cond)) return 5;
    float t = std::strtof(argv[6], nullptr);
    std::vector<float> out;
    auto r = ofc::spdit::forward(cfg, argv[1], lat, coords, t, cond, out);
    if (!r.ok) {
        std::fprintf(stderr, "forward failed: %s\n", r.error.c_str());
        return 6;
    }
    std::ofstream fo(argv[7], std::ios::binary);
    fo.write((const char*)out.data(), (std::streamsize)(out.size() * sizeof(float)));
    return 0;
}
