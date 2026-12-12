// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 InferX Open Inference Team
// InferVK - see LICENSE at the repository root. No warranty.
//
// Coarse mesh -> Direct3D-V3 token coordinates.
//
// The reference pipeline (VecShape, or any aligned OBJ/GLB/PLY supplied by the user) is
// voxelised at the sampling resolution, every voxel is dilated by one step along each axis in
// patch space, and the occupied patches become the sparse tokens that the denoiser samples.
// This file is a direct host-side port of `mesh_patches` / `voxelize` in the reference repo:
// same centring (longest extent -> 1.9), same triangle-box overlap test, same patch dilation
// and the same 0.99 shrink loop when the token budget is exceeded.
#include "Mesh.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace ofc {
namespace mesh {
namespace {

inline int popcount64(uint64_t v) {
#if defined(_MSC_VER)
    return (int)__popcnt64(v);
#else
    return __builtin_popcountll(v);
#endif
}

inline int ctz64(uint64_t v) {
#if defined(_MSC_VER)
    unsigned long i = 0;
    _BitScanForward64(&i, v);
    return (int)i;
#else
    return __builtin_ctzll(v);
#endif
}

// ---------------------------------------------------------------- mesh file readers

bool readWhole(const std::string& path, std::vector<uint8_t>& out, std::string& err) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        err = "cannot open " + path;
        return false;
    }
    std::streamoff n = f.tellg();
    if (n <= 0) {
        err = "empty mesh file: " + path;
        return false;
    }
    f.seekg(0);
    out.resize((size_t)n);
    f.read((char*)out.data(), n);
    if (!f) {
        err = "short read: " + path;
        return false;
    }
    return true;
}

bool loadObj(const std::string& path, std::vector<float>& pos, std::vector<uint32_t>& idx, std::string& err) {
    std::ifstream f(path);
    if (!f) {
        err = "cannot open " + path;
        return false;
    }
    std::string line;
    size_t lineNo = 0;
    while (std::getline(f, line)) {
        lineNo++;
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line);
        std::string tag;
        ss >> tag;
        if (tag == "v") {
            float x = 0, y = 0, z = 0;
            if (!(ss >> x >> y >> z)) {
                err = "bad vertex at " + path + ":" + std::to_string(lineNo);
                return false;
            }
            // extra components (w / vertex colours) are ignored on purpose
            pos.push_back(x);
            pos.push_back(y);
            pos.push_back(z);
        } else if (tag == "f") {
            std::vector<uint32_t> face;
            std::string item;
            while (ss >> item) {
                // Accept "i", "i/t", "i//n" and "i/t/n".
                char* end = nullptr;
                long n = std::strtol(item.c_str(), &end, 10);
                if (end == item.c_str() || n == 0) {
                    err = "bad face index at " + path + ":" + std::to_string(lineNo);
                    return false;
                }
                long count = (long)(pos.size() / 3);
                long vi = n > 0 ? n - 1 : count + n;
                if (vi < 0 || vi >= count) {
                    err = "face index out of range at " + path + ":" + std::to_string(lineNo);
                    return false;
                }
                face.push_back((uint32_t)vi);
            }
            if (face.size() < 3) {
                err = "face with fewer than 3 vertices at " + path + ":" + std::to_string(lineNo);
                return false;
            }
            for (size_t k = 1; k + 1 < face.size(); k++) {
                idx.push_back(face[0]);
                idx.push_back(face[k]);
                idx.push_back(face[k + 1]);
            }
        }
    }
    if (pos.empty() || idx.empty()) {
        err = "OBJ has no triangles: " + path;
        return false;
    }
    return true;
}

size_t plyTypeSize(const std::string& t) {
    if (t == "char" || t == "uchar" || t == "int8" || t == "uint8") return 1;
    if (t == "short" || t == "ushort" || t == "int16" || t == "uint16") return 2;
    if (t == "int" || t == "uint" || t == "int32" || t == "uint32" || t == "float" || t == "float32") return 4;
    if (t == "double" || t == "float64") return 8;
    return 0;
}

double plyReadValue(const uint8_t* p, const std::string& t) {
    if (t == "char" || t == "int8") return (double)*(const int8_t*)p;
    if (t == "uchar" || t == "uint8") return (double)*p;
    if (t == "short" || t == "int16") return (double)*(const int16_t*)p;
    if (t == "ushort" || t == "uint16") return (double)*(const uint16_t*)p;
    if (t == "int" || t == "int32") return (double)*(const int32_t*)p;
    if (t == "uint" || t == "uint32") return (double)*(const uint32_t*)p;
    if (t == "float" || t == "float32") return (double)*(const float*)p;
    if (t == "double" || t == "float64") return *(const double*)p;
    return 0;
}

bool loadPly(const std::string& path, std::vector<float>& pos, std::vector<uint32_t>& idx, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot open " + path;
        return false;
    }
    std::string line;
    bool ascii = false, binaryLe = false;
    size_t vertexCount = 0, faceCount = 0;
    struct Prop {
        std::string name;
        std::string type;
        bool list = false;
        std::string countType;
    };
    std::vector<Prop> vprops, fprops;
    std::string current;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::istringstream ss(line);
        std::string tag;
        ss >> tag;
        if (tag == "format") {
            std::string fmt;
            ss >> fmt;
            ascii = fmt == "ascii";
            binaryLe = fmt == "binary_little_endian";
            if (!ascii && !binaryLe) {
                err = "PLY format must be ascii or binary_little_endian: " + path;
                return false;
            }
        } else if (tag == "element") {
            std::string name;
            size_t count = 0;
            ss >> name >> count;
            current = name;
            if (name == "vertex") vertexCount = count;
            if (name == "face") faceCount = count;
        } else if (tag == "property") {
            Prop p;
            std::string a, b;
            ss >> a;
            if (a == "list") {
                p.list = true;
                ss >> p.countType >> p.type >> p.name;
            } else {
                p.type = a;
                ss >> p.name;
            }
            if (current == "vertex") vprops.push_back(p);
            if (current == "face") fprops.push_back(p);
        } else if (tag == "end_header") {
            break;
        }
    }
    if (vertexCount == 0 || faceCount == 0) {
        err = "PLY is missing vertices or faces: " + path;
        return false;
    }
    int px = -1, py = -1, pz = -1;
    for (size_t i = 0; i < vprops.size(); i++) {
        if (vprops[i].list) continue;
        if (vprops[i].name == "x") px = (int)i;
        if (vprops[i].name == "y") py = (int)i;
        if (vprops[i].name == "z") pz = (int)i;
    }
    if (px < 0 || py < 0 || pz < 0) {
        err = "PLY vertices need x/y/z properties: " + path;
        return false;
    }
    int faceList = -1;
    for (size_t i = 0; i < fprops.size(); i++)
        if (fprops[i].list) faceList = (int)i;
    if (faceList < 0) {
        err = "PLY faces need a list property: " + path;
        return false;
    }
    if (ascii) {
        std::string token;
        for (size_t v = 0; v < vertexCount; v++) {
            float xyz[3] = {0, 0, 0};
            for (size_t p = 0; p < vprops.size(); p++) {
                if (!(f >> token)) {
                    err = "PLY ends inside the vertex block: " + path;
                    return false;
                }
                if (vprops[p].list) {
                    size_t n = (size_t)std::strtoull(token.c_str(), nullptr, 10);
                    for (size_t k = 0; k < n; k++) f >> token;
                    continue;
                }
                if ((int)p == px) xyz[0] = std::strtof(token.c_str(), nullptr);
                if ((int)p == py) xyz[1] = std::strtof(token.c_str(), nullptr);
                if ((int)p == pz) xyz[2] = std::strtof(token.c_str(), nullptr);
            }
            pos.insert(pos.end(), xyz, xyz + 3);
        }
        for (size_t fi = 0; fi < faceCount; fi++) {
            std::vector<uint32_t> face;
            for (size_t p = 0; p < fprops.size(); p++) {
                if (!(f >> token)) {
                    err = "PLY ends inside the face block: " + path;
                    return false;
                }
                if (fprops[p].list) {
                    size_t n = (size_t)std::strtoull(token.c_str(), nullptr, 10);
                    face.clear();
                    for (size_t k = 0; k < n; k++) {
                        if (!(f >> token)) {
                            err = "PLY face list is truncated: " + path;
                            return false;
                        }
                        face.push_back((uint32_t)std::strtoul(token.c_str(), nullptr, 10));
                    }
                }
            }
            if (face.size() < 3) continue;
            for (size_t k = 1; k + 1 < face.size(); k++) {
                idx.push_back(face[0]);
                idx.push_back(face[k]);
                idx.push_back(face[k + 1]);
            }
        }
    } else {
        std::vector<uint8_t> data;
        std::streamoff at = f.tellg();
        f.seekg(0, std::ios::end);
        std::streamoff end = f.tellg();
        f.seekg(at);
        data.resize((size_t)(end - at));
        f.read((char*)data.data(), (std::streamsize)data.size());
        size_t off = 0;
        auto avail = [&](size_t n) { return off + n <= data.size(); };
        for (size_t v = 0; v < vertexCount; v++) {
            float xyz[3] = {0, 0, 0};
            for (size_t p = 0; p < vprops.size(); p++) {
                if (vprops[p].list) {
                    std::string ct = vprops[p].countType;
                    size_t cs = plyTypeSize(ct);
                    if (!avail(cs)) {
                        err = "PLY vertex block is truncated: " + path;
                        return false;
                    }
                    size_t n = (size_t)plyReadValue(data.data() + off, ct);
                    off += cs + n * plyTypeSize(vprops[p].type);
                    continue;
                }
                size_t sz = plyTypeSize(vprops[p].type);
                if (!avail(sz)) {
                    err = "PLY vertex block is truncated: " + path;
                    return false;
                }
                double val = plyReadValue(data.data() + off, vprops[p].type);
                off += sz;
                if ((int)p == px) xyz[0] = (float)val;
                if ((int)p == py) xyz[1] = (float)val;
                if ((int)p == pz) xyz[2] = (float)val;
            }
            pos.insert(pos.end(), xyz, xyz + 3);
        }
        for (size_t fi = 0; fi < faceCount; fi++) {
            std::vector<uint32_t> face;
            for (size_t p = 0; p < fprops.size(); p++) {
                Prop& prop = fprops[p];
                if (prop.list) {
                    size_t cs = plyTypeSize(prop.countType), is = plyTypeSize(prop.type);
                    if (!avail(cs)) {
                        err = "PLY face block is truncated: " + path;
                        return false;
                    }
                    size_t n = (size_t)plyReadValue(data.data() + off, prop.countType);
                    off += cs;
                    if (!avail(n * is)) {
                        err = "PLY face block is truncated: " + path;
                        return false;
                    }
                    face.clear();
                    for (size_t k = 0; k < n; k++) face.push_back((uint32_t)plyReadValue(data.data() + off + k * is, prop.type));
                    off += n * is;
                } else {
                    size_t sz = plyTypeSize(prop.type);
                    if (!avail(sz)) {
                        err = "PLY face block is truncated: " + path;
                        return false;
                    }
                    off += sz;
                }
            }
            if (face.size() < 3) continue;
            for (size_t k = 1; k + 1 < face.size(); k++) {
                idx.push_back(face[0]);
                idx.push_back(face[k]);
                idx.push_back(face[k + 1]);
            }
        }
    }
    if (pos.empty() || idx.empty()) {
        err = "PLY has no triangles: " + path;
        return false;
    }
    return true;
}

// Minimal JSON reader used only for the glTF chunk. Objects, arrays, strings, numbers and the
// literals are enough for mesh/accessor metadata; unknown keys are walked and skipped.
struct Json {
    enum Kind { Null, Bool, Number, String, Array, Object } kind = Null;
    bool boolean = false;
    double number = 0;
    std::string text;
    std::vector<Json> items;
    std::map<std::string, Json> fields;

    const Json* find(const std::string& key) const {
        auto it = fields.find(key);
        return it == fields.end() ? nullptr : &it->second;
    }
    double num(const std::string& key, double fallback = 0) const {
        const Json* j = find(key);
        return (j && j->kind == Number) ? j->number : fallback;
    }
    std::string str(const std::string& key, const std::string& fallback = "") const {
        const Json* j = find(key);
        return (j && j->kind == String) ? j->text : fallback;
    }
};

struct JsonParser {
    const char* p = nullptr;
    const char* end = nullptr;

    void ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
    }
    bool parse(Json& out) {
        ws();
        if (p >= end) return false;
        char c = *p;
        if (c == '{') {
            out.kind = Json::Object;
            p++;
            ws();
            if (p < end && *p == '}') { p++; return true; }
            while (p < end) {
                Json key;
                if (!parseString(key)) return false;
                ws();
                if (p >= end || *p != ':') return false;
                p++;
                Json value;
                if (!parse(value)) return false;
                out.fields[key.text] = std::move(value);
                ws();
                if (p < end && *p == ',') { p++; continue; }
                if (p < end && *p == '}') { p++; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            out.kind = Json::Array;
            p++;
            ws();
            if (p < end && *p == ']') { p++; return true; }
            while (p < end) {
                Json value;
                if (!parse(value)) return false;
                out.items.push_back(std::move(value));
                ws();
                if (p < end && *p == ',') { p++; continue; }
                if (p < end && *p == ']') { p++; return true; }
                return false;
            }
            return false;
        }
        if (c == '"') return parseString(out);
        if (c == 't' && end - p >= 4 && std::strncmp(p, "true", 4) == 0) {
            p += 4;
            out.kind = Json::Bool;
            out.boolean = true;
            return true;
        }
        if (c == 'f' && end - p >= 5 && std::strncmp(p, "false", 5) == 0) {
            p += 5;
            out.kind = Json::Bool;
            return true;
        }
        if (c == 'n' && end - p >= 4 && std::strncmp(p, "null", 4) == 0) {
            p += 4;
            out.kind = Json::Null;
            return true;
        }
        char* stop = nullptr;
        double v = std::strtod(p, &stop);
        if (stop == p) return false;
        p = stop;
        out.kind = Json::Number;
        out.number = v;
        return true;
    }
    bool parseString(Json& out) {
        ws();
        if (p >= end || *p != '"') return false;
        p++;
        out.kind = Json::String;
        out.text.clear();
        while (p < end && *p != '"') {
            char c = *p++;
            if (c == '\\' && p < end) {
                char e = *p++;
                switch (e) {
                    case 'n': out.text += '\n'; break;
                    case 't': out.text += '\t'; break;
                    case 'r': out.text += '\r'; break;
                    case 'b': out.text += '\b'; break;
                    case 'f': out.text += '\f'; break;
                    default: out.text += e; break;
                }
            } else {
                out.text += c;
            }
        }
        if (p >= end) return false;
        p++;  // closing quote
        return true;
    }
};

bool decodeAccessor(const Json& root, const std::vector<uint8_t>& bin, int accessorIndex, std::vector<float>& out,
                    std::string& err, bool indices) {
    const Json* accessors = root.find("accessors");
    const Json* views = root.find("bufferViews");
    if (!accessors || accessorIndex < 0 || (size_t)accessorIndex >= accessors->items.size()) {
        err = "glTF accessor index out of range";
        return false;
    }
    const Json& acc = accessors->items[(size_t)accessorIndex];
    int viewIndex = (int)acc.num("bufferView", -1);
    if (viewIndex < 0 || !views || (size_t)viewIndex >= views->items.size()) {
        err = "glTF accessor has no bufferView (sparse accessors are not supported)";
        return false;
    }
    const Json& view = views->items[(size_t)viewIndex];
    size_t viewOffset = (size_t)view.num("byteOffset", 0);
    size_t stride = (size_t)view.num("byteStride", 0);
    int component = (int)acc.num("componentType", 0);
    size_t count = (size_t)acc.num("count", 0);
    size_t offset = viewOffset + (size_t)acc.num("byteOffset", 0);
    std::string type = acc.str("type", "SCALAR");
    size_t comps = type == "VEC3" ? 3 : type == "VEC2" ? 2 : type == "VEC4" ? 4 : 1;
    size_t compSize = component == 5121 ? 1 : component == 5123 ? 2 : component == 5125 ? 4 : 4;
    if (stride == 0) stride = comps * compSize;
    if (component != 5126 && component != 5121 && component != 5123 && component != 5125) {
        err = "unsupported glTF componentType " + std::to_string(component);
        return false;
    }
    if (indices && comps != 1) {
        err = "glTF index accessor is not SCALAR";
        return false;
    }
    if (!indices && (component != 5126 || comps != 3)) {
        err = "glTF POSITION must be float VEC3";
        return false;
    }
    if (offset + (count ? (count - 1) * stride + comps * compSize : 0) > bin.size()) {
        err = "glTF accessor reads past the binary chunk";
        return false;
    }
    out.resize(count * comps);
    for (size_t i = 0; i < count; i++) {
        const uint8_t* base = bin.data() + offset + i * stride;
        for (size_t c = 0; c < comps; c++) {
            const uint8_t* q = base + c * compSize;
            float v = 0;
            if (component == 5126) v = *(const float*)q;
            else if (component == 5121) v = (float)*q;
            else if (component == 5123) v = (float)*(const uint16_t*)q;
            else v = (float)*(const uint32_t*)q;
            out[i * comps + c] = v;
        }
    }
    return true;
}

bool loadGlb(const std::string& path, std::vector<float>& pos, std::vector<uint32_t>& idx, std::string& err) {
    std::vector<uint8_t> data;
    if (!readWhole(path, data, err)) return false;
    if (data.size() < 20 || std::memcmp(data.data(), "glTF", 4) != 0) {
        err = "not a binary glTF file: " + path;
        return false;
    }
    auto u32 = [&](size_t at) {
        uint32_t v;
        std::memcpy(&v, data.data() + at, 4);
        return v;
    };
    size_t total = u32(8);
    if (total > data.size()) total = data.size();
    std::vector<uint8_t> jsonChunk, binChunk;
    size_t at = 12;
    while (at + 8 <= total) {
        size_t len = u32(at);
        uint32_t type = u32(at + 4);
        at += 8;
        if (at + len > total) {
            err = "glTF chunk is truncated: " + path;
            return false;
        }
        if (type == 0x4E4F534A) jsonChunk.assign(data.begin() + at, data.begin() + at + len);
        else if (type == 0x004E4942) binChunk.assign(data.begin() + at, data.begin() + at + len);
        at += len;
    }
    if (jsonChunk.empty()) {
        err = "glTF has no JSON chunk: " + path;
        return false;
    }
    Json root;
    JsonParser jp;
    jp.p = (const char*)jsonChunk.data();
    jp.end = jp.p + jsonChunk.size();
    if (!jp.parse(root) || root.kind != Json::Object) {
        err = "cannot parse the glTF JSON chunk: " + path;
        return false;
    }
    const Json* meshes = root.find("meshes");
    if (!meshes || meshes->kind != Json::Array) {
        err = "glTF has no meshes: " + path;
        return false;
    }
    for (const Json& mesh : meshes->items) {
        const Json* prims = mesh.find("primitives");
        if (!prims) continue;
        for (const Json& prim : prims->items) {
            int mode = (int)prim.num("mode", 4);
            if (mode != 4) continue;  // only triangles
            const Json* attrs = prim.find("attributes");
            if (!attrs) continue;
            const Json* posAcc = attrs->find("POSITION");
            if (!posAcc || posAcc->kind != Json::Number) continue;
            std::vector<float> p;
            if (!decodeAccessor(root, binChunk, (int)posAcc->number, p, err, false)) return false;
            std::vector<float> ind;
            const Json* indAcc = prim.find("indices");
            if (indAcc && indAcc->kind == Json::Number) {
                if (!decodeAccessor(root, binChunk, (int)indAcc->number, ind, err, true)) return false;
            }
            uint32_t base = (uint32_t)(pos.size() / 3);
            pos.insert(pos.end(), p.begin(), p.end());
            if (ind.empty()) {
                size_t vc = p.size() / 3;
                for (size_t i = 0; i + 2 < vc; i += 3) {
                    idx.push_back(base + (uint32_t)i);
                    idx.push_back(base + (uint32_t)i + 1);
                    idx.push_back(base + (uint32_t)i + 2);
                }
            } else {
                for (float v : ind) idx.push_back(base + (uint32_t)v);
            }
        }
    }
    if (pos.empty() || idx.empty()) {
        err = "glTF has no triangle primitives: " + path;
        return false;
    }
    return true;
}

// ---------------------------------------------------------------- voxelisation

struct Vec3 {
    float x, y, z;
};

Vec3 sub(const Vec3& a, const Vec3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
float dot3(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3 cross3(const Vec3& a, const Vec3& b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
Vec3 abs3(const Vec3& a) { return {std::fabs(a.x), std::fabs(a.y), std::fabs(a.z)}; }

bool overlapOnAxis(const Vec3 tri[3], const Vec3& half, const Vec3& axis) {
    if (axis.x == 0 && axis.y == 0 && axis.z == 0) return true;
    float p0 = dot3(tri[0], axis), p1 = dot3(tri[1], axis), p2 = dot3(tri[2], axis);
    float minP = std::min(p0, std::min(p1, p2));
    float maxP = std::max(p0, std::max(p1, p2));
    Vec3 a = abs3(axis);
    float r = half.x * a.x + half.y * a.y + half.z * a.z;
    return !(minP > r || maxP < -r);
}

// Separating-axis test between a triangle and the unit cell whose lower corner is cubeMin.
bool triangleIntersectsCube(const Vec3& v0, const Vec3& v1, const Vec3& v2, const Vec3& cubeMin, int dim) {
    const float cell = 1.0f / (float)(dim - 1);
    Vec3 center = {cubeMin.x + 0.5f * cell, cubeMin.y + 0.5f * cell, cubeMin.z + 0.5f * cell};
    Vec3 half = {0.5f * cell, 0.5f * cell, 0.5f * cell};
    Vec3 tv[3] = {sub(v0, center), sub(v1, center), sub(v2, center)};
    Vec3 e0 = sub(tv[1], tv[0]), e1 = sub(tv[2], tv[1]), e2 = sub(tv[0], tv[2]);
    Vec3 axes[13] = {
        {1, 0, 0},
        {0, 1, 0},
        {0, 0, 1},
        cross3(e0, e1),
        {0, -e0.z, e0.y},
        {0, -e1.z, e1.y},
        {0, -e2.z, e2.y},
        {e0.z, 0, -e0.x},
        {e1.z, 0, -e1.x},
        {e2.z, 0, -e2.x},
        {-e0.y, e0.x, 0},
        {-e1.y, e1.x, 0},
        {-e2.y, e2.x, 0},
    };
    for (const Vec3& ax : axes)
        if (!overlapOnAxis(tv, half, ax)) return false;
    return true;
}

// Voxelise a closed triangle surface into a bit grid. `scale` is applied to the raw coordinates
// before the reference's extra 0.5 factor (the model lives in [-0.5, 0.5]).
std::vector<uint64_t> voxelize(const std::vector<float>& pos, const std::vector<uint32_t>& idx, int dim, float scale,
                               size_t& occupiedOut) {
    const size_t words = ((size_t)dim * dim * dim + 63) / 64;
    std::vector<uint64_t> grid(words, 0);
    const float factor = 0.5f * scale;
    const float lim = (float)(dim - 1);
    auto set = [&](int x, int y, int z) {
        size_t i = ((size_t)x * dim + y) * dim + z;
        grid[i >> 6] |= (uint64_t)1 << (i & 63);
    };
    for (size_t t = 0; t + 2 < idx.size(); t += 3) {
        Vec3 v[3];
        for (int c = 0; c < 3; c++) {
            const float* p = &pos[(size_t)idx[t + c] * 3];
            v[c] = {p[0] * factor, p[1] * factor, p[2] * factor};
        }
        float minX = std::min(v[0].x, std::min(v[1].x, v[2].x));
        float maxX = std::max(v[0].x, std::max(v[1].x, v[2].x));
        float minY = std::min(v[0].y, std::min(v[1].y, v[2].y));
        float maxY = std::max(v[0].y, std::max(v[1].y, v[2].y));
        float minZ = std::min(v[0].z, std::min(v[1].z, v[2].z));
        float maxZ = std::max(v[0].z, std::max(v[1].z, v[2].z));
        int i0 = (int)std::floor((minX + 0.5f) * lim + 0.5f);
        int i1 = (int)std::floor((maxX + 0.5f) * lim + 0.5f);
        int j0 = (int)std::floor((minY + 0.5f) * lim + 0.5f);
        int j1 = (int)std::floor((maxY + 0.5f) * lim + 0.5f);
        int k0 = (int)std::floor((minZ + 0.5f) * lim + 0.5f);
        int k1 = (int)std::floor((maxZ + 0.5f) * lim + 0.5f);
        i0 = std::max(0, i0);
        j0 = std::max(0, j0);
        k0 = std::max(0, k0);
        i1 = std::min(dim - 1, i1);
        j1 = std::min(dim - 1, j1);
        k1 = std::min(dim - 1, k1);
        if (i0 > i1 || j0 > j1 || k0 > k1) continue;
        for (int i = i0; i <= i1; i++) {
            for (int j = j0; j <= j1; j++) {
                for (int k = k0; k <= k1; k++) {
                    Vec3 cube = {(float)i / lim - 0.5f, (float)j / lim - 0.5f, (float)k / lim - 0.5f};
                    if (triangleIntersectsCube(v[0], v[1], v[2], cube, dim)) set(i, j, k);
                }
            }
        }
    }
    occupiedOut = 0;
    for (uint64_t w : grid) occupiedOut += (size_t)popcount64(w);
    return grid;
}

}  // namespace

bool loadMeshFile(const std::string& path, std::vector<float>& positions, std::vector<uint32_t>& indices,
                  std::string& err) {
    positions.clear();
    indices.clear();
    std::string lower = path;
    for (char& c : lower) c = (char)std::tolower((unsigned char)c);
    auto ends = [&](const char* s) {
        size_t n = std::strlen(s);
        return lower.size() >= n && lower.compare(lower.size() - n, n, s) == 0;
    };
    if (ends(".obj")) return loadObj(path, positions, indices, err);
    if (ends(".ply")) return loadPly(path, positions, indices, err);
    if (ends(".glb")) return loadGlb(path, positions, indices, err);
    err = "coarse mesh must be .obj, .ply or .glb: " + path;
    return false;
}

bool meshPatches(const std::vector<float>& positions, const std::vector<uint32_t>& indices, int res, int patch,
                 int maxTokens, std::vector<int32_t>& coords, PatchStats& stats, std::string& err) {
    coords.clear();
    stats = PatchStats();
    if (res < 4 || patch < 1 || res % patch) {
        err = "res must be a positive multiple of patch";
        return false;
    }
    if (maxTokens < 1) maxTokens = 1;
    if (positions.empty() || indices.empty()) {
        err = "coarse mesh has no triangles";
        return false;
    }
    const size_t vertices = positions.size() / 3;
    for (uint32_t i : indices)
        if (i >= vertices) {
            err = "coarse mesh face index out of range";
            return false;
        }
    const int grid = res / patch;
    Vec3 low = {std::numeric_limits<float>::max(), std::numeric_limits<float>::max(),
                std::numeric_limits<float>::max()};
    Vec3 high = {-std::numeric_limits<float>::max(), -std::numeric_limits<float>::max(),
                 -std::numeric_limits<float>::max()};
    for (size_t i = 0; i < vertices; i++) {
        const float* p = &positions[i * 3];
        if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2])) {
            err = "coarse mesh has a non-finite vertex";
            return false;
        }
        low.x = std::min(low.x, p[0]);
        low.y = std::min(low.y, p[1]);
        low.z = std::min(low.z, p[2]);
        high.x = std::max(high.x, p[0]);
        high.y = std::max(high.y, p[1]);
        high.z = std::max(high.z, p[2]);
    }
    const float extent = std::max(high.x - low.x, std::max(high.y - low.y, high.z - low.z));
    if (!(extent > 0)) {
        err = "coarse mesh has zero extent";
        return false;
    }
    Vec3 center = {(low.x + high.x) * 0.5f, (low.y + high.y) * 0.5f, (low.z + high.z) * 0.5f};
    std::vector<float> centered(positions.size());
    const float fit = 1.9f / extent;
    for (size_t i = 0; i < vertices; i++) {
        centered[i * 3 + 0] = (positions[i * 3 + 0] - center.x) * fit;
        centered[i * 3 + 1] = (positions[i * 3 + 1] - center.y) * fit;
        centered[i * 3 + 2] = (positions[i * 3 + 2] - center.z) * fit;
    }

    float scale = 1.0f;
    size_t occupied = 0;
    std::vector<uint64_t> bits;
    std::vector<int32_t> local;
    for (;;) {
        bits = voxelize(centered, indices, res, scale, occupied);
        if (!occupied) {
            err = "no voxel is occupied at resolution " + std::to_string(res);
            return false;
        }
        // Dilation happens in patch space: every occupied voxel also marks the patch that its
        // positive neighbour (voxel + 1 along an axis) falls into. That is exactly the reference
        // loop over the eight lo/hi combinations, without materialising a dilated voxel grid.
        std::vector<uint8_t> patches((size_t)grid * grid * grid, 0);
        for (size_t wi = 0; wi < bits.size(); wi++) {
            uint64_t word = bits[wi];
            while (word) {
                int b = ctz64(word);
                word &= word - 1;
                size_t fi = (wi << 6) + (size_t)b;
                int x = (int)(fi / ((size_t)res * res));
                int y = (int)((fi / (size_t)res) % res);
                int z = (int)(fi % res);
                int lx = x / patch, ly = y / patch, lz = z / patch;
                int hx = (x + 1) / patch, hy = (y + 1) / patch, hz = (z + 1) / patch;
                hx = std::min(hx, grid - 1);
                hy = std::min(hy, grid - 1);
                hz = std::min(hz, grid - 1);
                for (int dx = 0; dx <= (hx != lx ? 1 : 0); dx++)
                    for (int dy = 0; dy <= (hy != ly ? 1 : 0); dy++)
                        for (int dz = 0; dz <= (hz != lz ? 1 : 0); dz++)
                            patches[((size_t)(lx + dx) * grid + (ly + dy)) * grid + (lz + dz)] = 1;
            }
        }
        local.clear();
        for (size_t x = 0; x < (size_t)grid; x++)
            for (size_t y = 0; y < (size_t)grid; y++)
                for (size_t z = 0; z < (size_t)grid; z++)
                    if (patches[(x * grid + y) * grid + z]) {
                        local.push_back(0);
                        local.push_back((int32_t)x);
                        local.push_back((int32_t)y);
                        local.push_back((int32_t)z);
                    }
        if (!local.empty() && (int)(local.size() / 4) <= maxTokens) break;
        if (scale < 1.0f / (float)(res - 1)) {
            err = "at resolution " + std::to_string(res) + " the mesh needs at least " +
                  std::to_string(local.size() / 4) + " tokens (limit " + std::to_string(maxTokens) + ")";
            return false;
        }
        scale *= 0.99f;
    }
    coords = std::move(local);
    stats.voxels = (int)occupied;
    stats.tokens = (int)(coords.size() / 4);
    stats.scale = scale;
    stats.octreeGrid = grid;
    return true;
}

bool writeCoords(const std::string& path, const std::vector<int32_t>& coords, std::string& err) {
    std::ofstream f(path);
    if (!f) {
        err = "cannot open " + path;
        return false;
    }
    size_t n = coords.size() / 4;
    f << n << " 0 0\n";
    for (size_t i = 0; i < n; i++)
        f << coords[i * 4] << ' ' << coords[i * 4 + 1] << ' ' << coords[i * 4 + 2] << ' ' << coords[i * 4 + 3]
          << '\n';
    if (!f) {
        err = "write failed: " + path;
        return false;
    }
    return true;
}

}  // namespace mesh
}  // namespace ofc
