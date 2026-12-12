// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 InferX Open Inference Team
// InferVK - see LICENSE at the repository root. No warranty.
#include "Mesh.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <unordered_map>
#include <unordered_set>

namespace ofc {
namespace mesh {
namespace {

struct Vec3 { float x, y, z; };

// Crossing point on a grid edge, made stable across the two cells that share it.
//
// Two problems have to be solved here, and both show up as cracks in the finished surface:
//
//  1. Cells enumerate a shared edge in opposite directions, and `a + (b-a)*t` is not
//     bit-identical under that reversal. Callers therefore order the endpoints by global grid
//     index before calling, so both cells compute the same float.
//  2. When the SDF at a corner is within float noise of `iso`, the crossing lands a thousandth of
//     a voxel from that corner. Two *different* cube edges meeting at that corner then emit two
//     distinct-but-coincident vertices, and the sliver between them turns a pinched cell into an
//     edge used by four triangles instead of two. Snapping such a crossing onto the corner
//     collapses the sliver; the move is bounded by kSnapT voxels, far below the grid resolution.
constexpr float kSnapT = 1e-3f;

Vec3 crossing(Vec3 pa, Vec3 pb, float va, float vb, float iso) {
    const float d = vb - va;
    if (std::fabs(d) < 1e-12f) return pa;
    const float t = (iso - va) / d;
    if (t <= kSnapT) return pa;
    if (t >= 1.0f - kSnapT) return pb;
    return Vec3{pa.x + (pb.x - pa.x) * t, pa.y + (pb.y - pa.y) * t, pa.z + (pb.z - pa.z) * t};
}

// The 6 tetrahedra that partition a cube (using diagonal 0->6). Corner numbering:
// 0:(0,0,0) 1:(1,0,0) 2:(1,1,0) 3:(0,1,0) 4:(0,0,1) 5:(1,0,1) 6:(1,1,1) 7:(0,1,1)
static const int kTets[6][4] = {
    {0, 5, 1, 6}, {0, 1, 2, 6}, {0, 2, 3, 6},
    {0, 3, 7, 6}, {0, 7, 4, 6}, {0, 4, 5, 6},
};
static const int kCorner[8][3] = {
    {0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0},
    {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1},
};

// Marching tetrahedra table. For each of the 16 sign configurations (bit i set when
// corner i is inside, i.e. value < iso), list the triangles as triples of the tetra's
// local edge indices. Edges: e0=0-1 e1=0-2 e2=0-3 e3=1-2 e4=1-3 e5=2-3.
// Each entry is a flat list of edge triples, -1 terminated. Winding is fixed after by
// checking the interpolated SDF gradient, so ordering here only needs to be consistent.
//
// Every edge listed must actually cross the iso level (exactly one endpoint inside), otherwise
// the `have[]` guard silently drops the triangle and leaves a hole in the surface. Derivation
// per mask: the crossings are the edges with one inside endpoint; one inside corner gives a
// triangle, two inside corners give a quad walked in cyclic order around the tetrahedron.
static const int kTetTri[16][16] = {
    {-1},                       // 0000
    {0, 1, 2, -1},              // 0001 : {0}          crossings e0 e1 e2
    {0, 3, 4, -1},              // 0010 : {1}          crossings e0 e3 e4
    {1, 3, 4, 1, 4, 2, -1},     // 0011 : {0,1}        quad e1 e3 e4 e2
    {1, 3, 5, -1},              // 0100 : {2}          crossings e1 e3 e5
    {0, 3, 5, 0, 5, 2, -1},     // 0101 : {0,2}        quad e0 e3 e5 e2
    {0, 4, 5, 0, 5, 1, -1},     // 0110 : {1,2}        quad e0 e4 e5 e1
    {2, 4, 5, -1},              // 0111 : {0,1,2}      crossings e2 e4 e5
    {2, 4, 5, -1},              // 1000 : {3}          crossings e2 e4 e5
    {0, 4, 5, 0, 5, 1, -1},     // 1001 : {0,3}        quad e0 e4 e5 e1
    {0, 3, 5, 0, 5, 2, -1},     // 1010 : {1,3}        quad e0 e3 e5 e2
    {1, 3, 5, -1},              // 1011 : {0,1,3}      crossings e1 e3 e5
    {1, 3, 4, 1, 4, 2, -1},     // 1100 : {2,3}        quad e1 e3 e4 e2
    {0, 3, 4, -1},              // 1101 : {0,2,3}      crossings e0 e3 e4
    {0, 1, 2, -1},              // 1110 : {1,2,3}      crossings e0 e1 e2
    {-1},                       // 1111
};
static const int kEdge[6][2] = {{0,1},{0,2},{0,3},{1,2},{1,3},{2,3}};

int gDegTri = 0;
void emitTriangle(Mesh& m, Vec3 a, Vec3 b, Vec3 c, Vec3 na, Vec3 nb, Vec3 nc) {
    Vec3 e1{b.x - a.x, b.y - a.y, b.z - a.z};
    Vec3 e2{c.x - a.x, c.y - a.y, c.z - a.z};
    Vec3 n{e1.y * e2.z - e1.z * e2.y, e1.z * e2.x - e1.x * e2.z, e1.x * e2.y - e1.y * e2.x};
    // Orient normals to point from inside (negative SDF) to outside (positive SDF).
    Vec3 avg{(na.x + nb.x + nc.x) / 3, (na.y + nb.y + nc.y) / 3, (na.z + nb.z + nc.z) / 3};
    float len = std::sqrt(n.x * n.x + n.y * n.y + n.z * n.z);
    bool flip = (n.x * avg.x + n.y * avg.y + n.z * avg.z) < 0.0f;
    if (len < 1e-12f) { gDegTri++; return; }  // degenerate
    // Vertex normals already follow the SDF gradient (outward). Only the triangle winding
    // needs to be swapped when the geometric normal disagrees — never negate both.
    const uint32_t base = m.vertexCount();
    auto push = [&](Vec3 p, Vec3 vn) {
        m.positions.push_back(p.x); m.positions.push_back(p.y); m.positions.push_back(p.z);
        m.normals.push_back(vn.x); m.normals.push_back(vn.y); m.normals.push_back(vn.z);
    };
    if (flip) { push(a, na); push(c, nc); push(b, nb); }
    else      { push(a, na); push(b, nb); push(c, nc); }
    m.indices.push_back(base + 0);
    m.indices.push_back(base + 1);
    m.indices.push_back(base + 2);
}

void put32(std::vector<unsigned char>& b, uint32_t v) {
    b.push_back((unsigned char)(v & 0xff));
    b.push_back((unsigned char)((v >> 8) & 0xff));
    b.push_back((unsigned char)((v >> 16) & 0xff));
    b.push_back((unsigned char)((v >> 24) & 0xff));
}

}  // namespace

// ---------------------------------------------------------------- marching cubes
//
// Table-free construction. Instead of the usual 256-entry triTable, the surface inside a cell is
// found geometrically: each of the 6 faces contributes a segment (or two, when ambiguous), the
// segments are linked into closed loops, and each loop is fan-triangulated. This keeps the code
// auditable and avoids 4 KB of magic numbers that cannot be reviewed.
//
// Ambiguous faces are resolved by the asymptotic decider: the choice depends only on which pair of
// opposite corners is inside and on the face-centre average, both of which are invariant under the
// reversed traversal the neighbouring cell uses. That invariance is what keeps the surface
// watertight across shared faces.
namespace {

// Corner numbering matches kCorner: 0:(0,0,0) 1:(1,0,0) 2:(1,1,0) 3:(0,1,0)
//                                4:(0,0,1) 5:(1,0,1) 6:(1,1,1) 7:(0,1,1)
// Cube edges, in the order the 12 crossing points are stored per cell.
constexpr int kCubeEdge[12][2] = {
    {0, 1}, {1, 2}, {2, 3}, {3, 0},   // z = 0 ring
    {4, 5}, {5, 6}, {6, 7}, {7, 4},   // z = 1 ring
    {0, 4}, {1, 5}, {2, 6}, {3, 7},   // vertical
};
// Faces: 4 corners in cyclic order, and the 4 cube-edge ids of that cycle.
constexpr int kFaceCorner[6][4] = {
    {0, 3, 2, 1}, {4, 5, 6, 7}, {0, 1, 5, 4}, {3, 7, 6, 2}, {0, 4, 7, 3}, {1, 2, 6, 5},
};
constexpr int kFaceEdge[6][4] = {
    {3, 2, 1, 0}, {4, 5, 6, 7}, {0, 9, 4, 8}, {11, 6, 10, 2}, {8, 7, 11, 3}, {1, 10, 5, 9},
};

}  // namespace

static int gCells = 0, gEdges = 0, gSeg = 0, gSkipEdge = 0, gSkipSeg = 0, gLoops = 0, gLoopN = 0;
static int gNb[12];
static int gBadNb = 0;

bool marchingCubes(const std::vector<float>& sdf, int nx, int ny, int nz, float iso, float spacing, Mesh& out,
                   std::string& err) {
    gCells = gEdges = gSeg = gSkipEdge = gSkipSeg = gLoops = gLoopN = 0;
    gBadNb = 0; gDegTri = 0;
    for (int i = 0; i < 12; i++) gNb[i] = 0;
    out.clear();
    if (nx < 2 || ny < 2 || nz < 2) { err = "SDF grid too small"; return false; }
    if ((size_t)nx * ny * nz != sdf.size()) { err = "SDF size does not match nx*ny*nz"; return false; }
    auto at = [&](int x, int y, int z) { return sdf[(size_t)x + (size_t)y * nx + (size_t)z * nx * ny]; };

    // Per-cell scratch, reused across cells to avoid per-cell allocation.
    Vec3 ep[12];
    Vec3 en[12];
    int ev[12];
    // Adjacency for loop walking: at most 4 segments (8 directed entries) per cell.
    // Six faces each contribute up to two segments (an ambiguous face splits into two), so the
    // arrays must hold twelve, not six - capping at six silently stopped processing the last
    // faces and left their crossing points without a partner.
    int segA[12], segB[12];

    for (int z = 0; z < nz - 1; z++) {
        for (int y = 0; y < ny - 1; y++) {
            for (int x = 0; x < nx - 1; x++) {
                Vec3 corner[8];
                float val[8];
                bool in[8];
                int gidx[8];
                int insideCount = 0;
                for (int c = 0; c < 8; c++) {
                    const int cx = x + kCorner[c][0], cy = y + kCorner[c][1], cz = z + kCorner[c][2];
                    corner[c] = Vec3{(float)cx * spacing, (float)cy * spacing, (float)cz * spacing};
                    gidx[c] = cx + cy * nx + cz * nx * ny;
                    val[c] = at(cx, cy, cz);
                    in[c] = val[c] < iso;
                    if (in[c]) insideCount++;
                }
                if (insideCount == 0 || insideCount == 8) continue;
                gCells++;

                int nEdges = 0;
                for (int e = 0; e < 12; e++) {
                    const int a = kCubeEdge[e][0], b = kCubeEdge[e][1];
                    ev[e] = -1;
                    if (in[a] == in[b]) continue;
                    // Order the endpoints by global grid index so the neighbouring cell, which
                    // sees this edge under a different local id, produces the identical float.
                    int lo = a, hi = b;
                    if (gidx[lo] > gidx[hi]) std::swap(lo, hi);
                    ep[e] = crossing(corner[lo], corner[hi], val[lo], val[hi], iso);
                    Vec3 dir{corner[hi].x - corner[lo].x, corner[hi].y - corner[lo].y,
                             corner[hi].z - corner[lo].z};
                    const float gl = std::sqrt(dir.x * dir.x + dir.y * dir.y + dir.z * dir.z);
                    if (gl > 1e-12f) { dir.x /= gl; dir.y /= gl; dir.z /= gl; }
                    if (val[hi] < val[lo]) { dir.x = -dir.x; dir.y = -dir.y; dir.z = -dir.z; }
                    en[e] = dir;
                    ev[e] = nEdges++;
                }
                gEdges += nEdges;
                if (nEdges < 3) { gSkipEdge++; continue; }  // degenerate (touching only at a corner)

                int nSeg = 0;
                for (int f = 0; f < 6; f++) {
                    const int* fe = kFaceEdge[f];
                    int hit[4], nh = 0;
                    for (int k = 0; k < 4; k++)
                        if (ev[fe[k]] >= 0) hit[nh++] = fe[k];
                    if (nh == 2) {
                        segA[nSeg] = hit[0];
                        segB[nSeg] = hit[1];
                        nSeg++;
                    } else if (nh == 4) {
                        // Ambiguous: decide which pair of opposite corners the surface isolates.
                        const int* fc = kFaceCorner[f];
                        const bool diag02 = in[fc[0]] && in[fc[2]];
                        const float centre = (val[fc[0]] + val[fc[1]] + val[fc[2]] + val[fc[3]]) * 0.25f;
                        const bool isolate02 = ((centre < iso) != diag02);
                        // Cyclic edge k connects corner k and k+1, so the two pairings are
                        // {e0,e1}+{e2,e3} (isolating corners 1 and 3) or {e0,e3}+{e1,e2} (0 and 2).
                        if (isolate02) {
                            segA[nSeg] = hit[0]; segB[nSeg] = hit[3]; nSeg++;
                            segA[nSeg] = hit[1]; segB[nSeg] = hit[2]; nSeg++;
                        } else {
                            segA[nSeg] = hit[0]; segB[nSeg] = hit[1]; nSeg++;
                            segA[nSeg] = hit[2]; segB[nSeg] = hit[3]; nSeg++;
                        }
                    }
                }
                if (nSeg < 3) { gSkipSeg++; continue; }
                gSeg += nSeg;

                // Link segments into closed loops. Every crossing point touches exactly two
                // segments, so each vertex gets two neighbours and the walk just avoids stepping
                // back where it came from.
                int nb[12][2];
                int nbCount[12] = {};
                for (int s = 0; s < nSeg; s++) {
                    const int a = segA[s], b = segB[s];
                    if (nbCount[a] > 1 || nbCount[b] > 1) { gBadNb++; continue; }
                    nb[a][nbCount[a]++] = b;
                    nb[b][nbCount[b]++] = a;
                    gNb[a] = nbCount[a];
                    gNb[b] = nbCount[b];
                }

                bool visited[12] = {};
                for (int e = 0; e < 12; e++) {
                    if (ev[e] < 0 || visited[e] || nbCount[e] != 2) continue;
                    int loop[12], n = 0;
                    int cur = e, prev = -1;
                    while (n < 12) {
                        visited[cur] = true;
                        loop[n++] = cur;
                        const int nxt = (nb[cur][0] != prev) ? nb[cur][0] : nb[cur][1];
                        if (nxt < 0 || nxt == e) break;       // closed the loop
                        if (visited[nxt]) break;              // malformed ring; keep what we have
                        prev = cur;
                        cur = nxt;
                    }
                    gLoopN += n; gLoops++;
                    if (n < 3) continue;
                    // Fan-triangulate the closed loop. The first vertex is the pivot, so an
                    // n-gon becomes n-2 triangles and the surface stays a single sheet.
                    for (int k = 1; k + 1 < n; k++) {
                        const int a = loop[0], b = loop[k], c = loop[k + 1];
                        emitTriangle(out, ep[a], ep[b], ep[c], en[a], en[b], en[c]);
                    }
                }
            }
        }
    }
    if (std::getenv("MC_DEBUG"))
        std::fprintf(stderr, "[mc] cells=%d edges=%d segs=%d skipE=%d skipS=%d loops=%d loopN=%d tris=%u nbmax=%d badNb=%d degTri=%d\n",
                     gCells, gEdges, gSeg, gSkipEdge, gSkipSeg, gLoops, gLoopN, out.triangleCount(),
                     *std::max_element(gNb, gNb + 12), gBadNb, gDegTri);
    if (out.triangleCount() == 0) { err = "no surface found at this iso level"; return false; }
    return true;
}

bool marchingTetrahedra(const std::vector<float>& sdf, int nx, int ny, int nz,
                        float iso, float spacing, Mesh& out, std::string& err) {
    out.clear();
    if (nx < 2 || ny < 2 || nz < 2) { err = "SDF grid too small"; return false; }
    if ((size_t)nx * ny * nz != sdf.size()) { err = "SDF size does not match nx*ny*nz"; return false; }
    auto at = [&](int x, int y, int z) { return sdf[(size_t)x + (size_t)y * nx + (size_t)z * nx * ny]; };

    for (int z = 0; z < nz - 1; z++) {
        for (int y = 0; y < ny - 1; y++) {
            for (int x = 0; x < nx - 1; x++) {
                Vec3 corner[8];
                float val[8];
                int gidx[8];
                for (int c = 0; c < 8; c++) {
                    int cx = x + kCorner[c][0], cy = y + kCorner[c][1], cz = z + kCorner[c][2];
                    corner[c] = Vec3{(float)cx * spacing, (float)cy * spacing, (float)cz * spacing};
                    gidx[c] = cx + cy * nx + cz * nx * ny;
                    val[c] = at(cx, cy, cz);
                }
                for (int t = 0; t < 6; t++) {
                    const int* tv = kTets[t];
                    int mask = 0;
                    for (int i = 0; i < 4; i++) if (val[tv[i]] < iso) mask |= (1 << i);
                    if (mask == 0 || mask == 15) continue;
                    Vec3 p[6]; Vec3 n[6];
                    bool have[6] = {};
                    for (int e = 0; e < 6; e++) {
                        int a = kEdge[e][0], b = kEdge[e][1];
                        int ia = tv[a], ib = tv[b];
                        if ((val[ia] < iso) == (val[ib] < iso)) continue;
                        // Same canonical endpoint order as marching cubes: a cube edge is shared
                        // by up to six tetrahedra that each index it differently, and only a
                        // global ordering makes them emit the identical crossing point.
                        int lo = ia, hi = ib;
                        if (gidx[lo] > gidx[hi]) std::swap(lo, hi);
                        p[e] = crossing(corner[lo], corner[hi], val[lo], val[hi], iso);
                        // central-difference gradient from the two corners (good enough for shading)
                        Vec3 dir{corner[hi].x - corner[lo].x, corner[hi].y - corner[lo].y, corner[hi].z - corner[lo].z};
                        float gl = std::sqrt(dir.x*dir.x + dir.y*dir.y + dir.z*dir.z);
                        if (gl > 1e-12f) { dir.x/=gl; dir.y/=gl; dir.z/=gl; }
                        if (val[hi] < val[lo]) { dir.x=-dir.x; dir.y=-dir.y; dir.z=-dir.z; }
                        n[e] = dir; have[e] = true;
                    }
                    const int* tri = kTetTri[mask];
                    for (int k = 0; tri[k] >= 0; k += 3) {
                        int e0 = tri[k], e1 = tri[k+1], e2 = tri[k+2];
                        if (!have[e0] || !have[e1] || !have[e2]) continue;
                        emitTriangle(out, p[e0], p[e1], p[e2], n[e0], n[e1], n[e2]);
                    }
                }
            }
        }
    }
    // emitTriangle appends indices alongside positions, so the triangle list is already complete.
    if (out.triangleCount() == 0) { err = "no surface found at this iso level"; return false; }
    return true;
}

bool writeGlb(const std::string& path, const Mesh& m, std::string& err) {
    uint32_t nv = m.vertexCount(), nt = m.triangleCount();
    if (nv == 0 || nt == 0) { err = "empty mesh"; return false; }
    std::vector<unsigned char> bin;
    bin.reserve((size_t)nv * 24 + (size_t)nt * 12);
    auto putf = [&](float v) { uint32_t u; std::memcpy(&u, &v, 4); put32(bin, u); };
    float mn[3] = {std::numeric_limits<float>::max(), std::numeric_limits<float>::max(), std::numeric_limits<float>::max()};
    float mx[3] = {-std::numeric_limits<float>::max(), -std::numeric_limits<float>::max(), -std::numeric_limits<float>::max()};
    for (uint32_t i = 0; i < nv; i++) {
        for (int c = 0; c < 3; c++) {
            float v = m.positions[i*3+c];
            mn[c] = std::min(mn[c], v); mx[c] = std::max(mx[c], v);
        }
    }
    for (uint32_t i = 0; i < nv; i++) for (int c = 0; c < 3; c++) putf(m.positions[i*3+c]);
    uint32_t posBytes = (uint32_t)bin.size();
    for (uint32_t i = 0; i < nv; i++) for (int c = 0; c < 3; c++) putf(m.normals[i*3+c]);
    uint32_t norBytes = (uint32_t)bin.size() - posBytes;
    for (uint32_t i = 0; i < m.indices.size(); i++) put32(bin, m.indices[i]);
    uint32_t idxBytes = (uint32_t)bin.size() - posBytes - norBytes;

    char json[1400];
    int jn = std::snprintf(json, sizeof json,
        "{\"asset\":{\"version\":\"2.0\",\"generator\":\"InferVK\"},"
        "\"scene\":0,\"scenes\":[{\"nodes\":[0]}],\"nodes\":[{\"mesh\":0}],"
        "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0,\"NORMAL\":1},"
        "\"indices\":2,\"material\":0}]}],"
        "\"materials\":[{\"pbrMetallicRoughness\":{\"baseColorFactor\":[0.75,0.78,0.82,1],"
        "\"metallicFactor\":0.0,\"roughnessFactor\":0.85},\"doubleSided\":false}],"
        "\"buffers\":[{\"byteLength\":%u}],"
        "\"bufferViews\":["
        "{\"buffer\":0,\"byteOffset\":0,\"byteLength\":%u,\"target\":34962},"
        "{\"buffer\":0,\"byteOffset\":%u,\"byteLength\":%u,\"target\":34962},"
        "{\"buffer\":0,\"byteOffset\":%u,\"byteLength\":%u,\"target\":34963}],"
        "\"accessors\":["
        "{\"bufferView\":0,\"componentType\":5126,\"count\":%u,\"type\":\"VEC3\","
        "\"min\":[%.6g,%.6g,%.6g],\"max\":[%.6g,%.6g,%.6g]},"
        "{\"bufferView\":1,\"componentType\":5126,\"count\":%u,\"type\":\"VEC3\"},"
        "{\"bufferView\":2,\"componentType\":5125,\"count\":%u,\"type\":\"SCALAR\"}]}",
        (uint32_t)bin.size(),
        posBytes, posBytes, norBytes, posBytes + norBytes, idxBytes,
        nv, mn[0], mn[1], mn[2], mx[0], mx[1], mx[2], nv, (uint32_t)m.indices.size());
    if (jn < 0 || jn >= (int)sizeof json) { err = "glTF json too large"; return false; }
    size_t jsonLen = (size_t)jn;
    size_t jsonReal = jsonLen;
    jsonLen = (jsonLen + 3) & ~(size_t)3;
    for (size_t i = jsonReal; i < jsonLen; i++) json[i] = ' ';  // glTF requires 0x20 padding
    size_t binPad = (bin.size() + 3) & ~(size_t)3;
    bin.resize(binPad, 0);
    uint32_t total = 12 + 8 + (uint32_t)jsonLen + 8 + (uint32_t)bin.size();

    std::ofstream g(path, std::ios::binary);
    if (!g) { err = "cannot open " + path; return false; }
    auto w32 = [&](uint32_t v) {
        unsigned char b[4] = {(unsigned char)(v & 0xff), (unsigned char)((v >> 8) & 0xff),
                              (unsigned char)((v >> 16) & 0xff), (unsigned char)((v >> 24) & 0xff)};
        g.write((const char*)b, 4);
    };
    w32(0x46546C67); w32(2); w32(total);               // "glTF", version 2, total length
    w32((uint32_t)jsonLen); w32(0x4E4F534A);            // JSON chunk
    g.write(json, (std::streamsize)jsonLen);
    w32((uint32_t)bin.size()); w32(0x004E4942);         // BIN chunk
    g.write((const char*)bin.data(), (std::streamsize)bin.size());
    if (!g) { err = "write failed: " + path; return false; }
    return true;
}

bool writePly(const std::string& path, const Mesh& m, std::string& err) {
    std::ofstream f(path);
    if (!f) { err = "cannot open " + path; return false; }
    uint32_t nv = m.vertexCount(), nt = m.triangleCount();
    f << "ply\nformat ascii 1.0\nelement vertex " << nv << "\n"
      << "property float x\nproperty float y\nproperty float z\n"
      << "property float nx\nproperty float ny\nproperty float nz\n"
      << "element face " << nt << "\nproperty list uchar int vertex_indices\nend_header\n";
    for (uint32_t i = 0; i < nv; i++)
        f << m.positions[i*3] << " " << m.positions[i*3+1] << " " << m.positions[i*3+2] << " "
          << m.normals[i*3] << " " << m.normals[i*3+1] << " " << m.normals[i*3+2] << "\n";
    for (uint32_t i = 0; i < nt; i++)
        f << "3 " << m.indices[i*3] << " " << m.indices[i*3+1] << " " << m.indices[i*3+2] << "\n";
    if (!f) { err = "write failed: " + path; return false; }
    return true;
}

bool sparseToDense(const std::vector<float>& sparse, const std::vector<int32_t>& coords, int tokens, int res,
                   int patch, float background, std::vector<float>& dense, ScatterStats& stats,
                   std::string& err) {
    stats = ScatterStats();
    if (res <= 0 || patch <= 0) { err = "res and patch must be positive"; return false; }
    if (res % patch) { err = "res must be a multiple of patch"; return false; }
    if ((int)coords.size() != tokens * 4) { err = "coords need 4 ints (batch x y z) per token"; return false; }
    const size_t perToken = (size_t)patch * patch * patch;
    if (sparse.size() != (size_t)tokens * perToken) {
        err = "sparse SDF has " + std::to_string(sparse.size()) + " values, tokens * patch^3 = " +
              std::to_string((size_t)tokens * perToken);
        return false;
    }
    const int grid = res / patch;
    dense.assign((size_t)res * res * res, background);
    std::vector<uint8_t> known((size_t)grid * grid * grid, 0);
    std::unordered_set<uint64_t> seen;
    seen.reserve((size_t)tokens);
    for (int t = 0; t < tokens; t++) {
        const int32_t b = coords[t * 4], x = coords[t * 4 + 1], y = coords[t * 4 + 2], z = coords[t * 4 + 3];
        if (b != 0 || x < 0 || y < 0 || z < 0 || x >= grid || y >= grid || z >= grid) { stats.skipped++; continue; }
        const uint64_t key = ((uint64_t)(uint32_t)x << 42) | ((uint64_t)(uint32_t)y << 21) | (uint64_t)(uint32_t)z;
        if (!seen.insert(key).second) { stats.duplicate++; continue; }
        known[((size_t)z * grid + y) * grid + x] = 1;
        const float* src = sparse.data() + (size_t)t * perToken;
        for (int dz = 0; dz < patch; dz++)
            for (int dy = 0; dy < patch; dy++)
                for (int dx = 0; dx < patch; dx++) {
                    dense[(size_t)(x * patch + dx) + (size_t)(y * patch + dy) * res +
                          (size_t)(z * patch + dz) * res * res] = src[((size_t)(dx * patch + dy)) * patch + dz];
                }
        stats.placed++;
    }

    // Flood the unknown cells from the border: anything reachable is outside the surface, the
    // remaining unknown cells are enclosed and must read as inside, or the fully interior
    // patches left uncovered would punch a spurious shell into the mesh.
    std::vector<uint8_t> outside(known.size(), 0);
    std::vector<int32_t> queue;
    queue.reserve(known.size() / 4 + 8);
    auto seed = [&](int x, int y, int z) {
        if (x < 0 || y < 0 || z < 0 || x >= grid || y >= grid || z >= grid) return;
        const size_t i = ((size_t)z * grid + y) * grid + x;
        if (known[i] || outside[i]) return;
        outside[i] = 1;
        queue.push_back((int32_t)i);
    };
    for (int z = 0; z < grid; z++)
        for (int y = 0; y < grid; y++)
            for (int x = 0; x < grid; x++)
                if (x == 0 || y == 0 || z == 0 || x == grid - 1 || y == grid - 1 || z == grid - 1) seed(x, y, z);
    for (size_t head = 0; head < queue.size(); head++) {
        const int32_t i = queue[head];
        const int x = i % grid, y = (i / grid) % grid, z = i / (grid * grid);
        seed(x - 1, y, z); seed(x + 1, y, z);
        seed(x, y - 1, z); seed(x, y + 1, z);
        seed(x, y, z - 1); seed(x, y, z + 1);
    }
    int enclosed = 0;
    for (int z = 0; z < grid; z++)
        for (int y = 0; y < grid; y++)
            for (int x = 0; x < grid; x++) {
                const size_t i = ((size_t)z * grid + y) * grid + x;
                if (known[i] || outside[i]) continue;
                enclosed++;
                const float v = -background;
                for (int dz = 0; dz < patch; dz++)
                    for (int dy = 0; dy < patch; dy++)
                        for (int dx = 0; dx < patch; dx++)
                            dense[(size_t)(x * patch + dx) + (size_t)(y * patch + dy) * res +
                                  (size_t)(z * patch + dz) * res * res] = v;
            }
    stats.enclosed = enclosed;
    return true;
}

bool synthSparse(int res, int patch, const std::string& shape, float band, std::vector<float>& sparse,
                 std::vector<int32_t>& coords, int& tokens, std::string& err) {
    if (res <= 0 || patch <= 0) { err = "res and patch must be positive"; return false; }
    if (res % patch) { err = "res must be a multiple of patch"; return false; }
    const bool torus = shape == "torus";
    if (!torus && shape != "sphere") { err = "--synth-sparse expects sphere or torus"; return false; }
    const int grid = res / patch;
    const float c = (res - 1) * 0.5f;
    const float bigR = (float)res / 3.0f, smallR = (float)res / 10.0f;
    auto field = [&](int x, int y, int z) {
        float dx = x - c, dy = y - c, dz = z - c;
        if (!torus) return std::sqrt(dx * dx + dy * dy + dz * dz) - bigR;
        float rad = std::sqrt(dx * dx + dy * dy);
        float q = rad - bigR;
        return std::sqrt(q * q + dz * dz) - smallR;
    };
    sparse.clear();
    coords.clear();
    tokens = 0;
    const size_t perToken = (size_t)patch * patch * patch;
    std::vector<float> buf(perToken);
    for (int tz = 0; tz < grid; tz++)
        for (int ty = 0; ty < grid; ty++)
            for (int tx = 0; tx < grid; tx++) {
                float lo = 1e30f, hi = -1e30f;
                for (int dz = 0; dz < patch; dz++)
                    for (int dy = 0; dy < patch; dy++)
                        for (int dx = 0; dx < patch; dx++) {
                            float v = field(tx * patch + dx, ty * patch + dy, tz * patch + dz);
                            lo = std::min(lo, v);
                            hi = std::max(hi, v);
                            buf[((size_t)(dx * patch + dy)) * patch + dz] = std::max(-1.0f, std::min(1.0f, v));
                        }
                if (!(lo < band && hi >= band)) continue;  // extraction surface does not cross this patch
                coords.push_back(0);
                coords.push_back(tx);
                coords.push_back(ty);
                coords.push_back(tz);
                sparse.insert(sparse.end(), buf.begin(), buf.end());
                tokens++;
            }
    if (!tokens) { err = "no token straddles the extraction level; raise --res or lower the iso"; return false; }
    return true;
}

bool weldVertices(Mesh& m, float positionQuantum, float normalQuantum, WeldStats& stats, std::string& err) {
    stats = WeldStats();
    stats.before = m.vertexCount();
    if (stats.before == 0) { err = "nothing to weld"; return false; }
    if (positionQuantum <= 0 || normalQuantum <= 0) { err = "weld quanta must be positive"; return false; }
    const float pq = 1.0f / positionQuantum, nq = 1.0f / normalQuantum;
    struct Key {
        int32_t v[6];
        bool operator==(const Key& o) const {
            return v[0] == o.v[0] && v[1] == o.v[1] && v[2] == o.v[2] && v[3] == o.v[3] && v[4] == o.v[4] &&
                   v[5] == o.v[5];
        }
    };
    struct KeyHash {
        size_t operator()(const Key& k) const {
            size_t h = 1469598103934665603ull;
            for (int i = 0; i < 6; i++) {
                h ^= (size_t)(uint32_t)k.v[i];
                h *= 1099511628211ull;
                h ^= h >> 29;
            }
            return h;
        }
    };
    std::unordered_map<Key, uint32_t, KeyHash> seen;
    seen.reserve((size_t)stats.before);
    std::vector<float> pos, nrm;
    pos.reserve(m.positions.size());
    nrm.reserve(m.normals.size());
    m.indices.clear();
    m.indices.reserve((size_t)stats.before);
    for (uint32_t i = 0; i < stats.before; i++) {
        const float px = m.positions[(size_t)i * 3], py = m.positions[(size_t)i * 3 + 1],
                    pz = m.positions[(size_t)i * 3 + 2];
        const float nx = m.normals[(size_t)i * 3], ny = m.normals[(size_t)i * 3 + 1],
                    nz = m.normals[(size_t)i * 3 + 2];
        const Key k{{(int32_t)std::lround(px * pq), (int32_t)std::lround(py * pq), (int32_t)std::lround(pz * pq),
                     (int32_t)std::lround(nx * nq), (int32_t)std::lround(ny * nq), (int32_t)std::lround(nz * nq)}};
        auto it = seen.find(k);
        if (it != seen.end()) {
            m.indices.push_back(it->second);
            continue;
        }
        const uint32_t idx = (uint32_t)(pos.size() / 3);
        seen.emplace(k, idx);
        pos.push_back(px); pos.push_back(py); pos.push_back(pz);
        nrm.push_back(nx); nrm.push_back(ny); nrm.push_back(nz);
        m.indices.push_back(idx);
    }
    m.positions.swap(pos);
    m.normals.swap(nrm);
    stats.after = m.vertexCount();
    return true;
}

std::vector<float> synthSphere(int res, float radius) {
    std::vector<float> sdf((size_t)res * res * res);
    float c = (res - 1) * 0.5f;
    for (int z = 0; z < res; z++) for (int y = 0; y < res; y++) for (int x = 0; x < res; x++) {
        float dx = x - c, dy = y - c, dz = z - c;
        sdf[(size_t)x + (size_t)y*res + (size_t)z*res*res] =
            std::sqrt(dx*dx + dy*dy + dz*dz) - radius;
    }
    return sdf;
}

std::vector<float> synthTorus(int res, float majorR, float minorR) {
    std::vector<float> sdf((size_t)res * res * res);
    float c = (res - 1) * 0.5f;
    for (int z = 0; z < res; z++) for (int y = 0; y < res; y++) for (int x = 0; x < res; x++) {
        float dx = x - c, dy = y - c, dz = z - c;
        float rad = std::sqrt(dx*dx + dy*dy);
        float q = std::sqrt((rad - majorR)*(rad - majorR) + dz*dz);
        sdf[(size_t)x + (size_t)y*res + (size_t)z*res*res] = q - minorR;
    }
    return sdf;
}

}  // namespace mesh
}  // namespace ofc
