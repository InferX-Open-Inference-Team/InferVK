// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 InferX Open Inference Team
// InferVK - see LICENSE at the repository root. No warranty.
// Local mesh output stage for the 3D generators (Direct3D-V3, Hunyuan3D, Step1X).
// Takes a dense SDF voxel grid and extracts an oriented triangle surface, then writes
// binary glTF 2.0 (.glb). Pure host-side C++: no CUDA, no external API, no Python at runtime.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace ofc {
namespace mesh {

struct Mesh {
    std::vector<float> positions;  // xyz xyz ...
    std::vector<float> normals;    // xyz xyz ... (one per vertex)
    std::vector<uint32_t> indices; // triangle indices

    uint32_t vertexCount() const { return (uint32_t)(positions.size() / 3); }
    uint32_t triangleCount() const { return (uint32_t)(indices.size() / 3); }
    void clear() { positions.clear(); normals.clear(); indices.clear(); }
};

// Extract the iso-surface of a dense SDF grid using marching tetrahedra.
// `sdf` is indexed as x + y*nx + z*nx*ny (slowest z). spacing is the world size of one voxel.
// Negative values are inside. Returns the number of triangles emitted.
bool marchingTetrahedra(const std::vector<float>& sdf, int nx, int ny, int nz,
                        float iso, float spacing, Mesh& out, std::string& err);

// Extract the same iso-surface with marching cubes. Fewer, larger triangles than marching
// tetrahedra for the same grid, and the topology most 3D-model toolchains expect on export.
// Uses a table-free polygonisation (per-face segments linked into loops) with the asymptotic
// decider for ambiguous faces, so the surface stays watertight across shared faces.
// `sdf` indexing and the sign convention are identical to marchingTetrahedra.
bool marchingCubes(const std::vector<float>& sdf, int nx, int ny, int nz,
                   float iso, float spacing, Mesh& out, std::string& err);

// Per-token patch SDF as emitted by the Direct3D-V3 denoiser decoder: `tokens * patch^3`
// floats, token-major, and inside a token the patch is ((dx*patch + dy)*patch + dz).
// The decoder's linear layer produces [channels, patch, patch, patch] per token, which is
// this same flat order; at one channel the two interpretations coincide.
struct ScatterStats {
    int placed = 0;
    int skipped = 0;    // batch != 0, or the token sits outside the patch grid
    int duplicate = 0;  // same patch coordinate appears twice; first wins
    int enclosed = 0;   // uncovered patch cells sealed by the surface, filled as inside
};

// Expand sparse patch tokens onto a dense cubic grid (x + y*res + z*res*res, x fastest).
// Tokens only cover the patches that straddle the surface, so the cells no token covers are
// resolved at patch granularity: unknown cells reachable from the grid border are outside
// (+background), the rest are enclosed by the surface and get -background. Without that split
// a fully interior patch would read as outside and marching would emit an inner shell.
bool sparseToDense(const std::vector<float>& sparse, const std::vector<int32_t>& coords, int tokens, int res,
                   int patch, float background, std::vector<float>& dense, ScatterStats& stats,
                   std::string& err);

// Synthetic sparse SDF for self-tests: emits the tokens whose patch box the extraction surface
// passes through, the way a coarse-mesh voxelisation would. `band` is the iso level that will be
// extracted (Direct3D-V3: mc_threshold 0.1) - a patch only counts when its values straddle it, so
// the token set matches what the pipeline would keep. Values are clamped to [-1, 1] like the model.
bool synthSparse(int res, int patch, const std::string& shape, float band, std::vector<float>& sparse,
                 std::vector<int32_t>& coords, int& tokens, std::string& err);

// ---------------------------------------------------------------- coarse mesh -> token coordinates
//
// Direct3D-V3 samples only the patches that a coarse mesh touches. VecShape normally produces
// that mesh, but any aligned OBJ/PLY/GLB can be used instead; the reference pipeline exposes the
// same escape hatch as `--coarse-mesh`.
struct PatchStats {
    int voxels = 0;    // occupied voxels before patch dilation
    int tokens = 0;    // patches emitted
    int octreeGrid = 0;  // res / patch
    float scale = 1.0f;  // 0.99 shrink factor that fit the token budget
};

// Load a triangle mesh from OBJ, PLY (ascii or binary little-endian) or GLB (triangles only,
// buffer 0 of the binary chunk, node transforms are ignored). Positions are xyz triplets.
bool loadMeshFile(const std::string& path, std::vector<float>& positions, std::vector<uint32_t>& indices,
                  std::string& err);

// Centre the mesh on its longest extent (which maps to 1.9 in model space), voxelise at `res`,
// dilate by one voxel in patch space and emit the occupied patch coordinates. When the result
// exceeds `maxTokens`, the mesh is scaled by 0.99 and retried, matching `mesh_patches`.
// `coords` is token-major, four ints per token: batch (=0), x, y, z.
bool meshPatches(const std::vector<float>& positions, const std::vector<uint32_t>& indices, int res, int patch,
                 int maxTokens, std::vector<int32_t>& coords, PatchStats& stats, std::string& err);

// Write the "n window shift" + "batch x y z" coordinate file used by the sparse DiT.
bool writeCoords(const std::string& path, const std::vector<int32_t>& coords, std::string& err);

// Write a binary glTF 2.0 file (positions + normals + uint32 indices, one PBR material).
bool writeGlb(const std::string& path, const Mesh& m, std::string& err);

// Write a PLY ascii file (useful for numeric inspection / other viewers).
bool writePly(const std::string& path, const Mesh& m, std::string& err);

// Marching tetrahedra emits one vertex per triangle corner, so a 512^3 surface carries three times
// the vertices it needs. Weld corners that share a quantised position and normal and rebuild the
// index buffer. `positionQuantum` / `normalQuantum` are the rounding steps: 1e-4 voxels keeps
// distinct corners apart while collapsing the resampled ones. Geometry is unchanged.
struct WeldStats {
    uint32_t before = 0, after = 0;
};
bool weldVertices(Mesh& m, float positionQuantum, float normalQuantum, WeldStats& stats, std::string& err);

// Synthetic SDF generators for self-tests, no model weights required.
// `res` is the grid edge length. Values are signed distance in voxel units.
std::vector<float> synthSphere(int res, float radius);
std::vector<float> synthTorus(int res, float majorR, float minorR);

}  // namespace mesh
}  // namespace ofc
