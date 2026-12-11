// Numeric check for marchingCubes against marchingTetrahedra and against analytic surfaces.
// Build: cmake --build build --target marching_cubes_test
// Run:   ./marching_cubes_test
//
// Checks, per shape:
//   1. watertight  - every undirected mesh edge is shared by exactly two triangles
//   2. iso-accurate - every vertex sits within a fraction of a voxel of the iso level
//   3. enclosed volume matches the analytic value
//   4. MC and MT agree - each MC vertex is within one voxel of the MT surface, and vice versa
//   5. MC uses fewer triangles than MT for the same grid

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

#include "Modules/Diffusion/Mesh.hpp"

namespace {

using ofc::mesh::Mesh;

struct Tri {
    float v[3][3];
};

std::vector<Tri> tris(const Mesh& m) {
    std::vector<Tri> t(m.triangleCount());
    for (size_t i = 0; i < t.size(); ++i)
        for (int k = 0; k < 3; ++k)
            for (int d = 0; d < 3; ++d)
                t[i].v[k][d] = m.positions[(i * 3 + (size_t)k) * 3 + (size_t)d];
    return t;
}

// Quantised vertex key so per-triangle vertices can be matched into shared edges.
struct Key {
    int64_t x, y, z;
    bool operator<(const Key& o) const {
        if (x != o.x) return x < o.x;
        if (y != o.y) return y < o.y;
        return z < o.z;
    }
    bool operator==(const Key& o) const { return x == o.x && y == o.y && z == o.z; }
};

Key keyOf(const float* p, float q) {
    return Key{(int64_t)std::llround(p[0] / q), (int64_t)std::llround(p[1] / q), (int64_t)std::llround(p[2] / q)};
}

// Returns the number of undirected edges not shared by exactly two triangles.
int openEdges(const Mesh& m, float quantum) {
    std::map<std::pair<Key, Key>, int> count;
    for (const Tri& t : tris(m)) {
        Key k[3] = {keyOf(t.v[0], quantum), keyOf(t.v[1], quantum), keyOf(t.v[2], quantum)};
        for (int e = 0; e < 3; ++e) {
            Key a = k[e], b = k[(e + 1) % 3];
            if (b < a) std::swap(a, b);
            count[{a, b}]++;
        }
    }
    int bad = 0;
    for (const auto& kv : count)
        if (kv.second != 2) bad++;
    return bad;
}

double signedVolume(const Mesh& m) {
    double v = 0.0;
    for (const Tri& t : tris(m)) {
        const float* a = t.v[0];
        const float* b = t.v[1];
        const float* c = t.v[2];
        v += (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) +
              a[2] * (b[0] * c[1] - b[1] * c[0])) /
             6.0;
    }
    return v;
}

// Worst distance from a vertex of `a` to the nearest triangle centroid of `b`, in voxels.
// Centroids are a coarse stand-in for the surface; one-voxel tolerance absorbs that.
double maxVertexToSurface(const Mesh& a, const Mesh& b, float voxel) {
    std::vector<std::array<double, 3>> cent;
    for (const Tri& t : tris(b)) {
        std::array<double, 3> c{};
        for (int k = 0; k < 3; ++k)
            for (int d = 0; d < 3; ++d) c[(size_t)d] += t.v[k][d] / 3.0;
        cent.push_back(c);
    }
    double worst = 0.0;
    for (size_t i = 0; i < a.vertexCount(); ++i) {
        const double px = a.positions[i * 3], py = a.positions[i * 3 + 1], pz = a.positions[i * 3 + 2];
        double best = 1e30;
        for (const auto& c : cent) {
            const double dx = c[0] - px, dy = c[1] - py, dz = c[2] - pz;
            best = std::min(best, dx * dx + dy * dy + dz * dz);
        }
        worst = std::max(worst, std::sqrt(best) / voxel);
    }
    return worst;
}

// Signed distance to the true surface, sampled at every mesh vertex.
double maxIsoError(const Mesh& m, const std::vector<float>& sdf, int n, float iso, float spacing) {
    auto sample = [&](double x, double y, double z) {
        // trilinear lookup of the voxel field at a world position
        const double gx = x / spacing, gy = y / spacing, gz = z / spacing;
        const int x0 = std::min(std::max((int)std::floor(gx), 0), n - 2);
        const int y0 = std::min(std::max((int)std::floor(gy), 0), n - 2);
        const int z0 = std::min(std::max((int)std::floor(gz), 0), n - 2);
        const double fx = gx - x0, fy = gy - y0, fz = gz - z0;
        double acc = 0.0;
        for (int dz = 0; dz < 2; ++dz)
            for (int dy = 0; dy < 2; ++dy)
                for (int dx = 0; dx < 2; ++dx) {
                    const double w = (dx ? fx : 1 - fx) * (dy ? fy : 1 - fy) * (dz ? fz : 1 - fz);
                    const size_t o = (size_t)(x0 + dx) + (size_t)(y0 + dy) * n + (size_t)(z0 + dz) * n * n;
                    acc += w * sdf[o];
                }
        return acc;
    };
    double worst = 0.0;
    for (size_t i = 0; i < m.vertexCount(); ++i)
        worst = std::max(worst, std::fabs(sample(m.positions[i * 3], m.positions[i * 3 + 1],
                                                 m.positions[i * 3 + 2]) -
                                          iso));
    return worst;
}

int failures = 0;
void report(bool ok, const char* what, double value, double limit) {
    std::printf("  %s %-34s %10.4g  (limit %.4g)\n", ok ? "ok  " : "FAIL", what, value, limit);
    if (!ok) ++failures;
}

void run(const char* name, const std::vector<float>& sdf, int n, float iso, float spacing, double analyticVolume) {
    Mesh mt, mc;
    std::string err;
    std::printf("%s (%d^3)\n", name, n);

    if (!ofc::mesh::marchingTetrahedra(sdf, n, n, n, iso, spacing, mt, err)) {
        std::printf("  FAIL marching tetrahedra: %s\n", err.c_str());
        ++failures;
        return;
    }
    if (!ofc::mesh::marchingCubes(sdf, n, n, n, iso, spacing, mc, err)) {
        std::printf("  FAIL marching cubes: %s\n", err.c_str());
        ++failures;
        return;
    }

    const float quantum = spacing * 1e-3f;
    std::printf("  mt: %u tris   mc: %u tris\n", mt.triangleCount(), mc.triangleCount());

    report(openEdges(mc, quantum) == 0, "mc open edges", (double)openEdges(mc, quantum), 0);
    report(openEdges(mt, quantum) == 0, "mt open edges", (double)openEdges(mt, quantum), 0);

    report(maxIsoError(mc, sdf, n, iso, spacing) < spacing * 0.5, "mc max |sdf(vertex)-iso|",
           maxIsoError(mc, sdf, n, iso, spacing), spacing * 0.5);

    const double vm = std::fabs(signedVolume(mc));
    const double relVol = std::fabs(vm - analyticVolume) / analyticVolume;
    report(relVol < 0.03, "mc volume rel error", relVol, 0.03);

    const double d1 = maxVertexToSurface(mc, mt, spacing);
    const double d2 = maxVertexToSurface(mt, mc, spacing);
    report(d1 < 1.5, "mc verts -> mt surface (voxels)", d1, 1.5);
    report(d2 < 1.5, "mt verts -> mc surface (voxels)", d2, 1.5);

    report(mc.triangleCount() < mt.triangleCount(), "mc triangles < mt triangles",
           (double)mc.triangleCount(), (double)mt.triangleCount());
    std::printf("\n");
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    const int n = 64;
    const float spacing = 1.0f;

    // sphere: radius in voxels, iso at 0
    {
        const float r = 22.0f;
        std::vector<float> sdf((size_t)n * n * n);
        for (int z = 0; z < n; ++z)
            for (int y = 0; y < n; ++y)
                for (int x = 0; x < n; ++x) {
                    const float dx = (float)x - (float)n / 2 + 0.5f;
                    const float dy = (float)y - (float)n / 2 + 0.5f;
                    const float dz = (float)z - (float)n / 2 + 0.5f;
                    sdf[(size_t)x + (size_t)y * n + (size_t)z * n * n] =
                        std::sqrt(dx * dx + dy * dy + dz * dz) - r;
                }
        run("sphere r=22", sdf, n, 0.0f, spacing, 4.0 / 3.0 * M_PI * r * r * r);
    }

    // torus: R=20, r=7
    {
        const float R = 20.0f, rr = 7.0f;
        std::vector<float> sdf((size_t)n * n * n);
        for (int z = 0; z < n; ++z)
            for (int y = 0; y < n; ++y)
                for (int x = 0; x < n; ++x) {
                    const float dx = (float)x - (float)n / 2 + 0.5f;
                    const float dy = (float)y - (float)n / 2 + 0.5f;
                    const float dz = (float)z - (float)n / 2 + 0.5f;
                    const float q = std::sqrt(dx * dx + dz * dz) - R;
                    sdf[(size_t)x + (size_t)y * n + (size_t)z * n * n] = std::sqrt(q * q + dy * dy) - rr;
                }
        run("torus R=20 r=7", sdf, n, 0.0f, spacing, 2.0 * M_PI * M_PI * R * rr * rr);
    }

    // shifted iso level, to exercise the interpolation off the zero crossing
    {
        const float r = 20.0f;
        std::vector<float> sdf((size_t)n * n * n);
        for (int z = 0; z < n; ++z)
            for (int y = 0; y < n; ++y)
                for (int x = 0; x < n; ++x) {
                    const float dx = (float)x - (float)n / 2 + 0.5f;
                    const float dy = (float)y - (float)n / 2 + 0.5f;
                    const float dz = (float)z - (float)n / 2 + 0.5f;
                    sdf[(size_t)x + (size_t)y * n + (size_t)z * n * n] =
                        std::sqrt(dx * dx + dy * dy + dz * dz) - r;
                }
        run("sphere r=20 iso=+2", sdf, n, 2.0f, spacing, 4.0 / 3.0 * M_PI * (r + 2) * (r + 2) * (r + 2));
    }

    std::printf("%s\n", failures ? "FAILURES" : "all marching cubes checks passed");
    return failures ? 1 : 0;
}
