// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 InferX Open Inference Team
// InferVK - see LICENSE at the repository root. No warranty.
//
// Host-side DINOv3 ViT-H/16plus feature tower (Direct3D-V3 `--cond`).
// See DinoV3.hpp for the contract. Weights are read from the converted safetensors release
// (`layer.N...`, F32/F16/BF16); nothing is dequantised on disk.
#include "DinoV3.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
#include <immintrin.h>
#define DINO_X86 1
#endif

namespace ofc {
namespace dino {
namespace {

constexpr int kHidden = 1280;
constexpr int kHeads = 20;
constexpr int kHeadDim = kHidden / kHeads;
constexpr int kInter = 5120;
constexpr int kPatch = 16;
constexpr int kPrefix = 5;  // CLS + 4 register tokens
constexpr float kEps = 1e-5f;

int threadCount() {
    static int n = [] {
        int hw = (int)std::thread::hardware_concurrency();
        if (hw < 1) hw = 1;
        if (hw > 8) hw = 8;
        if (const char* e = std::getenv("INFERVK_DINO_THREADS")) {
            int v = std::atoi(e);
            if (v > 0) hw = v;
        }
        return hw;
    }();
    return n;
}

// ---------------------------------------------------------------- safetensors (mmap)

struct TensorInfo {
    uint64_t begin = 0;
    uint64_t end = 0;
    std::string dtype;
    std::vector<uint64_t> shape;
};

class SafeTensors {
public:
    ~SafeTensors() {
#if defined(_WIN32)
        if (map_) UnmapViewOfFile(map_);
        if (mapping_) CloseHandle(mapping_);
        if (file_ != INVALID_HANDLE_VALUE) CloseHandle(file_);
#else
        if (map_) munmap(map_, size_);
        if (fd_ >= 0) close(fd_);
#endif
    }

    bool open(const std::string& path, std::string& err) {
#if defined(_WIN32)
        file_ = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file_ == INVALID_HANDLE_VALUE) {
            err = "cannot open " + path;
            return false;
        }
        LARGE_INTEGER size;
        if (!GetFileSizeEx(file_, &size) || size.QuadPart < 8) {
            err = "empty safetensors: " + path;
            return false;
        }
        size_ = (size_t)size.QuadPart;
        mapping_ = CreateFileMappingA(file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!mapping_) {
            err = "cannot map " + path;
            return false;
        }
        map_ = (const uint8_t*)MapViewOfFile(mapping_, FILE_MAP_READ, 0, 0, 0);
        if (!map_) {
            err = "cannot map view " + path;
            return false;
        }
#else
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            err = "cannot open " + path;
            return false;
        }
        struct stat st;
        if (fstat(fd_, &st) != 0 || st.st_size < 8) {
            err = "empty safetensors: " + path;
            return false;
        }
        size_ = (size_t)st.st_size;
        map_ = (const uint8_t*)mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (map_ == MAP_FAILED) {
            map_ = nullptr;
            err = "cannot map " + path;
            return false;
        }
#endif
        uint64_t headerLen = 0;
        std::memcpy(&headerLen, map_, 8);
        if (headerLen < 2 || headerLen > size_ - 8) {
            err = "bad safetensors header length: " + path;
            return false;
        }
        base_ = 8 + headerLen;
        if (!parseHeader(std::string((const char*)map_ + 8, (size_t)headerLen), err)) return false;
        return true;
    }

    const TensorInfo* find(const std::string& name) const {
        auto it = tensors_.find(name);
        return it == tensors_.end() ? nullptr : &it->second;
    }

    // Returns a float pointer. F32 is used in place; F16/BF16 are converted into `scratch`.
    const float* get(const std::string& name, std::vector<float>& scratch, size_t& count, std::string& err) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) {
            err = "missing tensor " + name;
            return nullptr;
        }
        const TensorInfo& t = it->second;
        uint64_t bytes = t.end - t.begin;
        if (t.begin > size_ || t.end > size_ || t.end < t.begin) {
            err = "tensor offsets out of range: " + name;
            return nullptr;
        }
        const uint8_t* p = map_ + base_ + t.begin;
        if (t.dtype == "F32") {
            count = (size_t)(bytes / 4);
            return (const float*)p;
        }
        if (t.dtype == "F16" || t.dtype == "BF16") {
            count = (size_t)(bytes / 2);
            scratch.resize(count);
            const uint16_t* h = (const uint16_t*)p;
            if (t.dtype == "F16") {
                for (size_t i = 0; i < count; i++) {
                    uint16_t v = h[i];
                    uint32_t sign = (uint32_t)(v & 0x8000) << 16;
                    uint32_t exp = (v >> 10) & 0x1F;
                    uint32_t mant = v & 0x3FF;
                    uint32_t bits;
                    if (exp == 0) {
                        if (mant == 0) {
                            bits = sign;
                        } else {
                            exp = 127 - 15 + 1;
                            while (!(mant & 0x400)) {
                                mant <<= 1;
                                exp--;
                            }
                            bits = sign | (exp << 23) | ((mant & 0x3FF) << 13);
                        }
                    } else if (exp == 31) {
                        bits = sign | 0x7F800000 | (mant << 13);
                    } else {
                        bits = sign | ((exp + 112) << 23) | (mant << 13);
                    }
                    float f;
                    std::memcpy(&f, &bits, 4);
                    scratch[i] = f;
                }
            } else {
                for (size_t i = 0; i < count; i++) {
                    uint32_t bits = (uint32_t)h[i] << 16;
                    float f;
                    std::memcpy(&f, &bits, 4);
                    scratch[i] = f;
                }
            }
            return scratch.data();
        }
        err = "unsupported dtype " + t.dtype + " for " + name;
        return nullptr;
    }

private:
    bool parseHeader(const std::string& s, std::string& err) {
        size_t p = 0;
        auto ws = [&] {
            while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) p++;
        };
        auto string = [&](std::string& out) {
            if (p >= s.size() || s[p] != '"') return false;
            p++;
            out.clear();
            while (p < s.size() && s[p] != '"') {
                char c = s[p++];
                if (c == '\\' && p < s.size()) {
                    char e = s[p++];
                    out += e == 'n' ? '\n' : e == 't' ? '\t' : e;
                } else {
                    out += c;
                }
            }
            if (p >= s.size()) return false;
            p++;
            return true;
        };
        auto number = [&](double& v) {
            char* end = nullptr;
            v = std::strtod(s.c_str() + p, &end);
            if (end == s.c_str() + p) return false;
            p = (size_t)(end - s.c_str());
            return true;
        };
        ws();
        if (p >= s.size() || s[p] != '{') return false;
        p++;
        for (;;) {
            ws();
            if (p < s.size() && s[p] == '}') {
                p++;
                break;
            }
            std::string name;
            if (!string(name)) {
                err = "bad safetensors header";
                return false;
            }
            ws();
            if (p >= s.size() || s[p] != ':') {
                err = "bad safetensors header";
                return false;
            }
            p++;
            ws();
            if (p >= s.size() || s[p] != '{') {
                err = "bad safetensors tensor entry";
                return false;
            }
            p++;
            TensorInfo info;
            for (;;) {
                ws();
                if (p < s.size() && s[p] == '}') {
                    p++;
                    break;
                }
                std::string key;
                if (!string(key)) {
                    err = "bad safetensors tensor entry";
                    return false;
                }
                ws();
                if (p >= s.size() || s[p] != ':') {
                    err = "bad safetensors tensor entry";
                    return false;
                }
                p++;
                ws();
                if (key == "dtype") {
                    if (!string(info.dtype)) return false;
                } else if (key == "shape" || key == "data_offsets") {
                    if (p >= s.size() || s[p] != '[') return false;
                    p++;
                    std::vector<uint64_t> vals;
                    for (;;) {
                        ws();
                        if (p < s.size() && s[p] == ']') {
                            p++;
                            break;
                        }
                        double v = 0;
                        if (!number(v)) return false;
                        vals.push_back((uint64_t)v);
                        ws();
                        if (p < s.size() && s[p] == ',') p++;
                    }
                    if (key == "shape") info.shape = vals;
                    else if (vals.size() == 2) {
                        info.begin = vals[0];
                        info.end = vals[1];
                    }
                } else {
                    // Skip unknown values (strings, numbers, arrays) defensively.
                    if (p < s.size() && s[p] == '"') {
                        std::string ignored;
                        if (!string(ignored)) return false;
                    } else {
                        int depth = 0;
                        while (p < s.size()) {
                            char c = s[p];
                            if (c == '[' || c == '{') depth++;
                            if (c == ']' || c == '}') {
                                if (depth == 0) break;
                                depth--;
                            }
                            if (depth == 0 && (c == ',' || c == '}')) break;
                            p++;
                        }
                    }
                }
                ws();
                if (p < s.size() && s[p] == ',') p++;
            }
            tensors_[name] = std::move(info);
            ws();
            if (p < s.size() && s[p] == ',') p++;
        }
        return true;
    }

    const uint8_t* map_ = nullptr;
    size_t size_ = 0;
    uint64_t base_ = 0;
    std::map<std::string, TensorInfo> tensors_;
#if defined(_WIN32)
    HANDLE file_ = INVALID_HANDLE_VALUE;
    HANDLE mapping_ = nullptr;
#else
    int fd_ = -1;
#endif
};

// ---------------------------------------------------------------- GEMM

// C[M,N] = A[M,K] * B[K,N], B already transposed from the safetensors [N,K] layout.
void gemmMT(const float* A, int M, int K, const float* B, int N, float* C, int start, int stride);

#if defined(DINO_X86) && defined(__GNUC__)
__attribute__((target("avx2,fma"))) void gemmMTAvx2(const float* A, int M, int K, const float* B, int N, float* C,
                                                   int start, int stride) {
    for (int m = start; m < M; m += stride) {
        int m1 = m + 1 < M ? m + 1 : m;
        // Each iteration covers 64 output columns (eight 8-wide accumulators per row), so the
        // step is 64 and the guard has to keep the whole block inside N. Stepping by 8 here
        // wrote 56 floats past the end of C on the last block and corrupted the heap.
        for (int n = 0; n + 63 < N; n += 64) {
            __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps(), c02 = _mm256_setzero_ps(),
                   c03 = _mm256_setzero_ps(), c04 = _mm256_setzero_ps(), c05 = _mm256_setzero_ps(),
                   c06 = _mm256_setzero_ps(), c07 = _mm256_setzero_ps();
            __m256 c10 = c00, c11 = c00, c12 = c00, c13 = c00, c14 = c00, c15 = c00, c16 = c00, c17 = c00;
            const float* a0 = A + (size_t)m * K;
            const float* a1 = A + (size_t)m1 * K;
            for (int k = 0; k < K; k++) {
                __m256 va0 = _mm256_broadcast_ss(a0 + k);
                __m256 va1 = _mm256_broadcast_ss(a1 + k);
                const float* b = B + (size_t)k * N + n;
                c00 = _mm256_fmadd_ps(va0, _mm256_loadu_ps(b + 0), c00);
                c01 = _mm256_fmadd_ps(va0, _mm256_loadu_ps(b + 8), c01);
                c02 = _mm256_fmadd_ps(va0, _mm256_loadu_ps(b + 16), c02);
                c03 = _mm256_fmadd_ps(va0, _mm256_loadu_ps(b + 24), c03);
                c04 = _mm256_fmadd_ps(va0, _mm256_loadu_ps(b + 32), c04);
                c05 = _mm256_fmadd_ps(va0, _mm256_loadu_ps(b + 40), c05);
                c06 = _mm256_fmadd_ps(va0, _mm256_loadu_ps(b + 48), c06);
                c07 = _mm256_fmadd_ps(va0, _mm256_loadu_ps(b + 56), c07);
                c10 = _mm256_fmadd_ps(va1, _mm256_loadu_ps(b + 0), c10);
                c11 = _mm256_fmadd_ps(va1, _mm256_loadu_ps(b + 8), c11);
                c12 = _mm256_fmadd_ps(va1, _mm256_loadu_ps(b + 16), c12);
                c13 = _mm256_fmadd_ps(va1, _mm256_loadu_ps(b + 24), c13);
                c14 = _mm256_fmadd_ps(va1, _mm256_loadu_ps(b + 32), c14);
                c15 = _mm256_fmadd_ps(va1, _mm256_loadu_ps(b + 40), c15);
                c16 = _mm256_fmadd_ps(va1, _mm256_loadu_ps(b + 48), c16);
                c17 = _mm256_fmadd_ps(va1, _mm256_loadu_ps(b + 56), c17);
            }
            float* c0 = C + (size_t)m * N + n;
            _mm256_storeu_ps(c0 + 0, c00);
            _mm256_storeu_ps(c0 + 8, c01);
            _mm256_storeu_ps(c0 + 16, c02);
            _mm256_storeu_ps(c0 + 24, c03);
            _mm256_storeu_ps(c0 + 32, c04);
            _mm256_storeu_ps(c0 + 40, c05);
            _mm256_storeu_ps(c0 + 48, c06);
            _mm256_storeu_ps(c0 + 56, c07);
            if (m1 != m) {
                float* c1 = C + (size_t)m1 * N + n;
                _mm256_storeu_ps(c1 + 0, c10);
                _mm256_storeu_ps(c1 + 8, c11);
                _mm256_storeu_ps(c1 + 16, c12);
                _mm256_storeu_ps(c1 + 24, c13);
                _mm256_storeu_ps(c1 + 32, c14);
                _mm256_storeu_ps(c1 + 40, c15);
                _mm256_storeu_ps(c1 + 48, c16);
                _mm256_storeu_ps(c1 + 56, c17);
            }
        }
        // N tail
        for (int n = (N / 8) * 8; n < N; n++) {
            float s0 = 0, s1 = 0;
            for (int k = 0; k < K; k++) {
                s0 += A[(size_t)m * K + k] * B[(size_t)k * N + n];
                if (m1 != m) s1 += A[(size_t)m1 * K + k] * B[(size_t)k * N + n];
            }
            C[(size_t)m * N + n] = s0;
            if (m1 != m) C[(size_t)m1 * N + n] = s1;
        }
    }
}
#endif

void gemmMT(const float* A, int M, int K, const float* B, int N, float* C, int start, int stride) {
#if defined(DINO_X86) && defined(__GNUC__)
    static const bool avx2 = [] {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    }();
    if (avx2) {
        gemmMTAvx2(A, M, K, B, N, C, start, stride);
        return;
    }
#endif
    for (int m = start; m < M; m += stride) {
        int m1 = std::min(m + 1, M - 1);
        for (int n = 0; n < N; n++) {
            const float* a0 = A + (size_t)m * K;
            const float* a1 = A + (size_t)m1 * K;
            const float* b = B + n;
            float s0 = 0, s1 = 0;
            for (int k = 0; k < K; k++, b += N) {
                s0 += a0[k] * *b;
                s1 += a1[k] * *b;
            }
            C[(size_t)m * N + n] = s0;
            if (m1 != m) C[(size_t)m1 * N + n] = s1;
        }
    }
}

void gemm(const float* A, int M, int K, const float* B, int N, float* C, int threads) {
    if (threads < 1) threads = 1;
    int stride = threads * 2;
    if (threads == 1 || M < 32) {
        gemmMT(A, M, K, B, N, C, 0, 2);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve((size_t)threads);
    for (int t = 0; t < threads; t++) pool.emplace_back([&, t] { gemmMT(A, M, K, B, N, C, t * 2, stride); });
    for (auto& th : pool) th.join();
}

void transposeWeight(const float* src, int rows, int cols, std::vector<float>& dst) {
    dst.resize((size_t)rows * cols);
    for (int r = 0; r < rows; r++) {
        const float* s = src + (size_t)r * cols;
        for (int c = 0; c < cols; c++) dst[(size_t)c * rows + r] = s[c];
    }
}

void addBias(float* x, const float* bias, int rows, int cols) {
    if (!bias) return;
    int threads = threadCount();
    auto work = [&](int t) {
        for (int r = t; r < rows; r += threads)
            for (int c = 0; c < cols; c++) x[(size_t)r * cols + c] += bias[c];
    };
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; t++) pool.emplace_back(work, t);
    for (auto& th : pool) th.join();
}

// y = x @ W^T + b, with W [out,in] from the checkpoint (transposed inside).
void linear(const SafeTensors& st, const std::string& name, const float* x, int rows, int in, int out, std::vector<float>& y,
            std::string& err) {
    std::vector<float> scratch, wt;
    size_t n = 0;
    const float* w = st.get(name + ".weight", scratch, n, err);
    if (!w) return;
    if (n != (size_t)in * out) {
        err = "bad shape for " + name + ".weight";
        return;
    }
    transposeWeight(w, out, in, wt);
    y.resize((size_t)rows * out);
    gemm(x, rows, in, wt.data(), out, y.data(), threadCount());
    std::vector<float> bs;
    size_t bn = 0;
    const float* b = st.get(name + ".bias", bs, bn, err);
    if (b && bn == (size_t)out) addBias(y.data(), b, rows, out);
    else err.clear();
}

// ---------------------------------------------------------------- tensor ops

void layerNorm(const float* x, const std::vector<float>& w, const std::vector<float>& b, int rows, int cols,
               std::vector<float>& y) {
    y.resize((size_t)rows * cols);
    int threads = threadCount();
    auto work = [&](int t) {
        for (int r = t; r < rows; r += threads) {
            const float* xr = x + (size_t)r * cols;
            float* yr = y.data() + (size_t)r * cols;
            double mean = 0;
            for (int c = 0; c < cols; c++) mean += xr[c];
            mean /= cols;
            double var = 0;
            for (int c = 0; c < cols; c++) {
                double d = xr[c] - mean;
                var += d * d;
            }
            float rstd = (float)(1.0 / std::sqrt(var / cols + kEps));
            for (int c = 0; c < cols; c++) yr[c] = (float)((xr[c] - mean) * rstd) * w[c] + b[c];
        }
    };
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; t++) pool.emplace_back(work, t);
    for (auto& th : pool) th.join();
}

void softmaxRows(float* x, int rows, int cols) {
    int threads = threadCount();
    auto work = [&](int t) {
        for (int r = t; r < rows; r += threads) {
            float* xr = x + (size_t)r * cols;
            float mx = xr[0];
            for (int c = 1; c < cols; c++) mx = std::max(mx, xr[c]);
            double sum = 0;
            for (int c = 0; c < cols; c++) {
                float e = std::exp(xr[c] - mx);
                xr[c] = e;
                sum += e;
            }
            float inv = (float)(1.0 / sum);
            for (int c = 0; c < cols; c++) xr[c] *= inv;
        }
    };
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; t++) pool.emplace_back(work, t);
    for (auto& th : pool) th.join();
}

std::vector<float> readVector(const SafeTensors& st, const std::string& name, size_t expect, std::string& err) {
    std::vector<float> scratch;
    std::vector<float> out;
    size_t n = 0;
    const float* p = st.get(name, scratch, n, err);
    if (!p) return out;
    if (expect && n != expect) {
        err = "bad shape for " + name;
        return out;
    }
    out.assign(p, p + n);
    return out;
}

}  // namespace

// ---------------------------------------------------------------- image -> CHW

// PNG inflate (fixed/dynamic Huffman and stored blocks). Kept local to the 3D module so the
// conditioning path has no dependency on the diffusion image loader's internals.
uint32_t be32(const uint8_t* p) {
    return (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 | (uint32_t)p[3];
}

bool inflateRaw(const uint8_t* src, size_t n, std::vector<uint8_t>& out) {
    struct Bits {
        const uint8_t* p;
        size_t n, pos = 0;
        uint32_t buf = 0;
        int cnt = 0;
        bool get(int k, uint32_t& v) {
            while (cnt < k) {
                if (pos >= n) return false;
                buf |= (uint32_t)p[pos++] << cnt;
                cnt += 8;
            }
            v = buf & (((uint32_t)1 << k) - 1);
            buf >>= k;
            cnt -= k;
            return true;
        }
    } bs{src, n};
    struct Huff {
        std::vector<uint16_t> count, symbol;
        bool build(const std::vector<uint8_t>& len) {
            count.assign(16, 0);
            symbol.assign(len.size(), 0);
            for (uint8_t l : len) count[l]++;
            if (count[0] == len.size()) return true;
            std::vector<uint16_t> off(16, 0);
            for (int i = 2; i < 16; i++) off[i] = off[i - 1] + count[i - 1];
            for (size_t i = 0; i < len.size(); i++)
                if (len[i]) symbol[off[len[i]]++] = (uint16_t)i;
            return true;
        }
        bool decode(Bits& b, int& sym) const {
            int code = 0, first = 0, index = 0;
            for (int len = 1; len < 16; len++) {
                uint32_t bit;
                if (!b.get(1, bit)) return false;
                code |= (int)bit;
                int c = count[len];
                if (code - c < first) {
                    sym = symbol[index + (code - first)];
                    return true;
                }
                index += c;
                first = (first + c) << 1;
                code <<= 1;
            }
            return false;
        }
    };
    static const uint16_t lbase[29] = {3,  4,  5,  6,  7,  8,  9,  10, 11,  13,  15,  17,  19,  23, 27,
                                       31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
    static const uint8_t lext[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2,
                                     2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
    static const uint16_t dbase[30] = {1,   2,   3,   4,   5,   7,    9,    13,   17,   25,
                                       33,  49,  65,  97,  129, 193,  257,  385,  513,  769,
                                       1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
    static const uint8_t dext[30] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6,
                                     6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
    int last = 0;
    while (!last) {
        uint32_t v;
        if (!bs.get(1, v)) return false;
        last = (int)v;
        if (!bs.get(2, v)) return false;
        int type = (int)v;
        if (type == 0) {
            bs.cnt = 0;
            bs.buf = 0;
            if (bs.pos + 4 > bs.n) return false;
            uint32_t len = src[bs.pos] | (src[bs.pos + 1] << 8);
            bs.pos += 4;
            if (bs.pos + len > bs.n) return false;
            out.insert(out.end(), src + bs.pos, src + bs.pos + len);
            bs.pos += len;
            continue;
        }
        Huff lit, dist;
        if (type == 1) {
            std::vector<uint8_t> l(288);
            for (int i = 0; i < 144; i++) l[i] = 8;
            for (int i = 144; i < 256; i++) l[i] = 9;
            for (int i = 256; i < 280; i++) l[i] = 7;
            for (int i = 280; i < 288; i++) l[i] = 8;
            lit.build(l);
            std::vector<uint8_t> d(30, 5);
            dist.build(d);
        } else if (type == 2) {
            uint32_t hlit, hdist, hclen;
            if (!bs.get(5, hlit) || !bs.get(5, hdist) || !bs.get(4, hclen)) return false;
            static const uint8_t order[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
            std::vector<uint8_t> cl(19, 0);
            for (uint32_t i = 0; i < hclen + 4; i++) {
                uint32_t b;
                if (!bs.get(3, b)) return false;
                cl[order[i]] = (uint8_t)b;
            }
            Huff ch;
            ch.build(cl);
            std::vector<uint8_t> lens;
            while (lens.size() < hlit + 257 + hdist + 1) {
                int sym;
                if (!ch.decode(bs, sym)) return false;
                if (sym < 16) {
                    lens.push_back((uint8_t)sym);
                } else {
                    uint32_t rep = 0, val = 0;
                    if (sym == 16) {
                        if (lens.empty()) return false;
                        val = lens.back();
                        if (!bs.get(2, rep)) return false;
                        rep += 3;
                    } else if (sym == 17) {
                        if (!bs.get(3, rep)) return false;
                        rep += 3;
                    } else {
                        if (!bs.get(7, rep)) return false;
                        rep += 11;
                    }
                    for (uint32_t i = 0; i < rep; i++) lens.push_back((uint8_t)val);
                }
            }
            std::vector<uint8_t> l(lens.begin(), lens.begin() + hlit + 257);
            std::vector<uint8_t> d(lens.begin() + hlit + 257, lens.begin() + hlit + 257 + hdist + 1);
            lit.build(l);
            dist.build(d);
        } else {
            return false;
        }
        while (true) {
            int sym;
            if (!lit.decode(bs, sym)) return false;
            if (sym < 256) {
                out.push_back((uint8_t)sym);
            } else if (sym == 256) {
                break;
            } else {
                int li = sym - 257;
                if (li < 0 || li > 28) return false;
                uint32_t ex = 0;
                if (lext[li] && !bs.get(lext[li], ex)) return false;
                size_t len = lbase[li] + ex;
                int ds;
                if (!dist.decode(bs, ds) || ds > 29) return false;
                uint32_t dx = 0;
                if (dext[ds] && !bs.get(dext[ds], dx)) return false;
                size_t d = dbase[ds] + dx;
                if (d > out.size()) return false;
                for (size_t i = 0; i < len; i++) out.push_back(out[out.size() - d]);
            }
        }
    }
    return true;
}

bool inflateZlib(const uint8_t* src, size_t n, std::vector<uint8_t>& out) {
    if (n < 2 || (src[0] & 0x0F) != 8) return false;
    size_t off = (src[1] & 0x20) ? 6 : 2;
    if (off >= n) return false;
    return inflateRaw(src + off, n - off, out);
}

// Decode an 8-bit non-interlaced PNG into RGBA.
bool decodePng(const std::string& path, std::vector<uint8_t>& rgba, int& width, int& height, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot open " + path;
        return false;
    }
    std::vector<uint8_t> file((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (file.size() < 8 || be32(file.data()) != 0x89504E47) {
        err = "not a PNG: " + path;
        return false;
    }
    size_t pos = 8;
    uint32_t w = 0, h = 0;
    int bitDepth = 0, colorType = 0;
    std::vector<uint8_t> idat;
    while (pos + 8 <= file.size()) {
        uint32_t len = be32(&file[pos]);
        std::string type((const char*)&file[pos + 4], 4);
        if (pos + 12 + len > file.size()) {
            err = "truncated PNG: " + path;
            return false;
        }
        const uint8_t* d = &file[pos + 8];
        if (type == "IHDR") {
            w = be32(d);
            h = be32(d + 4);
            bitDepth = d[8];
            colorType = d[9];
            if (d[12] != 0) {
                err = "interlaced PNG is not supported: " + path;
                return false;
            }
        } else if (type == "IDAT") {
            idat.insert(idat.end(), d, d + len);
        } else if (type == "IEND") {
            break;
        }
        pos += 12 + len;
    }
    if (!w || !h || bitDepth != 8) {
        err = "PNG must be 8-bit: " + path;
        return false;
    }
    int ch = colorType == 2 ? 3 : colorType == 6 ? 4 : colorType == 0 ? 1 : colorType == 4 ? 2 : 0;
    if (!ch) {
        err = "unsupported PNG colour type: " + path;
        return false;
    }
    std::vector<uint8_t> raw;
    if (!inflateZlib(idat.data(), idat.size(), raw)) {
        err = "cannot inflate PNG data: " + path;
        return false;
    }
    size_t stride = (size_t)w * ch;
    if (raw.size() < (stride + 1) * h) {
        err = "truncated PNG pixels: " + path;
        return false;
    }
    std::vector<uint8_t> px(stride * h);
    auto paeth = [](int a, int b, int c) {
        int p = a + b - c, pa = std::abs(p - a), pb = std::abs(p - b), pc = std::abs(p - c);
        return (pa <= pb && pa <= pc) ? a : (pb <= pc ? b : c);
    };
    for (uint32_t y = 0; y < h; y++) {
        int filt = raw[y * (stride + 1)];
        const uint8_t* srcRow = &raw[y * (stride + 1) + 1];
        uint8_t* outRow = &px[y * stride];
        const uint8_t* prevRow = y ? &px[(y - 1) * stride] : nullptr;
        for (size_t x = 0; x < stride; x++) {
            int a = x >= (size_t)ch ? outRow[x - ch] : 0;
            int b = prevRow ? prevRow[x] : 0;
            int c = (prevRow && x >= (size_t)ch) ? prevRow[x - ch] : 0;
            int v = srcRow[x];
            switch (filt) {
                case 1: v += a; break;
                case 2: v += b; break;
                case 3: v += (a + b) / 2; break;
                case 4: v += paeth(a, b, c); break;
                default: break;
            }
            outRow[x] = (uint8_t)v;
        }
    }
    rgba.resize((size_t)w * h * 4);
    for (size_t i = 0; i < (size_t)w * h; i++) {
        const uint8_t* s = &px[i * ch];
        uint8_t r, g, b, a = 255;
        if (ch >= 3) {
            r = s[0];
            g = s[1];
            b = s[2];
            if (ch == 4) a = s[3];
        } else {
            r = g = b = s[0];
            if (ch == 2) a = s[1];
        }
        rgba[i * 4 + 0] = r;
        rgba[i * 4 + 1] = g;
        rgba[i * 4 + 2] = b;
        rgba[i * 4 + 3] = a;
    }
    width = (int)w;
    height = (int)h;
    return true;
}

// ---------------------------------------------------------------- resampling

float cubic(float x, float a) {
    x = std::fabs(x);
    if (x < 1.0f) return ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f;
    // Standard Keys kernel for 1 <= |x| < 2: a|x|^3 - 5a|x|^2 + 8a|x| - 4a. The previous
    // ((-a*x + 5a)*x - 8a)*x + 4a is the same polynomial only when `a` is positive, so every
    // caller that passed a = -0.5 (PIL and torch both do) got the outer lobe with a flipped
    // sign: undershoot turned into overshoot and the resampled image was visibly wrong.
    if (x < 2.0f) return ((a * x - 5.0f * a) * x + 8.0f * a) * x - 4.0f * a;
    return 0.0f;
}

// Pillow-style separable resize: filter support scaled by the downscale factor, intermediate
// rows are clipped back to uint8, exactly like Image.resize(..., BICUBIC).
void resizePilBicubic(const std::vector<uint8_t>& src, int sw, int sh, int dw, int dh, std::vector<uint8_t>& dst) {
    std::vector<uint8_t> tmp((size_t)dw * sh * 3);
    float scale = (float)sw / dw;
    float fscale = std::max(1.0f, scale);
    float support = 2.0f * fscale;
    for (int oy = 0; oy < sh; oy++) {
        for (int ox = 0; ox < dw; ox++) {
            float center = ((float)ox + 0.5f) * scale;
            int lo = std::max(0, (int)std::floor(center - support));
            int hi = std::min(sw - 1, (int)std::ceil(center + support));
            float sum = 0;
            float acc[3] = {0, 0, 0};
            for (int i = lo; i <= hi; i++) {
                float wgt = cubic(((float)i + 0.5f - center) / fscale, -0.5f);
                if (wgt == 0) continue;
                sum += wgt;
                const uint8_t* p = &src[((size_t)oy * sw + i) * 3];
                acc[0] += wgt * p[0];
                acc[1] += wgt * p[1];
                acc[2] += wgt * p[2];
            }
            if (sum != 0) {
                acc[0] /= sum;
                acc[1] /= sum;
                acc[2] /= sum;
            }
            uint8_t* o = &tmp[((size_t)oy * dw + ox) * 3];
            for (int c = 0; c < 3; c++) o[c] = (uint8_t)std::clamp((int)std::lround(acc[c]), 0, 255);
        }
    }
    dst.assign((size_t)dw * dh * 3, 0);
    scale = (float)sh / dh;
    fscale = std::max(1.0f, scale);
    support = 2.0f * fscale;
    for (int oy = 0; oy < dh; oy++) {
        float center = ((float)oy + 0.5f) * scale;
        int lo = std::max(0, (int)std::floor(center - support));
        int hi = std::min(sh - 1, (int)std::ceil(center + support));
        for (int ox = 0; ox < dw; ox++) {
            float sum = 0;
            float acc[3] = {0, 0, 0};
            for (int i = lo; i <= hi; i++) {
                float wgt = cubic(((float)i + 0.5f - center) / fscale, -0.5f);
                if (wgt == 0) continue;
                sum += wgt;
                const uint8_t* p = &tmp[((size_t)i * dw + ox) * 3];
                acc[0] += wgt * p[0];
                acc[1] += wgt * p[1];
                acc[2] += wgt * p[2];
            }
            if (sum != 0) {
                acc[0] /= sum;
                acc[1] /= sum;
                acc[2] /= sum;
            }
            uint8_t* o = &dst[((size_t)oy * dw + ox) * 3];
            for (int c = 0; c < 3; c++) o[c] = (uint8_t)std::clamp((int)std::lround(acc[c]), 0, 255);
        }
    }
}

// torch F.interpolate(mode="bicubic", antialias=True) on an RGB float image in [0,1].
// Two details matter for bit-compatibility: torch's bicubic uses a = -0.5 (not the -0.75 of
// PIL), and taps that fall outside the image are dropped *and* excluded from the weight sum
// instead of being clamped to the border.
void resizeTorchBicubicAA(const std::vector<float>& src, int sw, int sh, int dw, int dh, std::vector<float>& dst) {
    std::vector<float> tmp((size_t)dw * sh * 3);
    float scale = (float)sw / dw;
    float support = 2.0f * scale;
    for (int oy = 0; oy < sh; oy++) {
        for (int ox = 0; ox < dw; ox++) {
            float center = ((float)ox + 0.5f) * scale - 0.5f;
            int lo = (int)std::floor(center - support);
            int hi = (int)std::floor(center + support);
            float sum = 0;
            float acc[3] = {0, 0, 0};
            for (int i = lo; i <= hi; i++) {
                if (i < 0 || i >= sw) continue;
                float wgt = cubic(((float)i - center) / scale, -0.5f);
                sum += wgt;
                const float* p = &src[((size_t)oy * sw + i) * 3];
                acc[0] += wgt * p[0];
                acc[1] += wgt * p[1];
                acc[2] += wgt * p[2];
            }
            if (sum != 0) {
                acc[0] /= sum;
                acc[1] /= sum;
                acc[2] /= sum;
            }
            float* o = &tmp[((size_t)oy * dw + ox) * 3];
            o[0] = acc[0];
            o[1] = acc[1];
            o[2] = acc[2];
        }
    }
    dst.assign((size_t)dw * dh * 3, 0);
    scale = (float)sh / dh;
    support = 2.0f * scale;
    for (int oy = 0; oy < dh; oy++) {
        float center = ((float)oy + 0.5f) * scale - 0.5f;
        int lo = (int)std::floor(center - support);
        int hi = (int)std::floor(center + support);
        for (int ox = 0; ox < dw; ox++) {
            float sum = 0;
            float acc[3] = {0, 0, 0};
            for (int i = lo; i <= hi; i++) {
                if (i < 0 || i >= sh) continue;
                float wgt = cubic(((float)i - center) / scale, -0.5f);
                sum += wgt;
                const float* p = &tmp[((size_t)i * dw + ox) * 3];
                acc[0] += wgt * p[0];
                acc[1] += wgt * p[1];
                acc[2] += wgt * p[2];
            }
            if (sum != 0) {
                acc[0] /= sum;
                acc[1] /= sum;
                acc[2] /= sum;
            }
            float* o = &dst[((size_t)oy * dw + ox) * 3];
            o[0] = acc[0];
            o[1] = acc[1];
            o[2] = acc[2];
        }
    }
}

bool preprocessImage(const std::string& path, int imageSize, std::vector<float>& chw, int& width, int& height,
                     std::string& err) {
    std::vector<uint8_t> rgba;
    if (!decodePng(path, rgba, width, height, err)) return false;

    // Crop to the alpha bounding box when the cutout is non-empty.
    int x0 = 0, y0 = 0, x1 = width - 1, y1 = height - 1;
    size_t fg = 0;
    for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++)
            if (rgba[((size_t)y * width + x) * 4 + 3] > 0) fg++;
    if ((double)fg / (width * height) >= 0.001) {
        x0 = width, y0 = height, x1 = -1, y1 = -1;
        for (int y = 0; y < height; y++)
            for (int x = 0; x < width; x++)
                if (rgba[((size_t)y * width + x) * 4 + 3] > 0) {
                    x0 = std::min(x0, x);
                    y0 = std::min(y0, y);
                    x1 = std::max(x1, x);
                    y1 = std::max(y1, y);
                }
    }
    int cw = x1 - x0 + 1, chh = y1 - y0 + 1;
    int side = std::max(cw, chh);
    int left = (side - cw) / 2, top = (side - chh) / 2;
    std::vector<uint8_t> squared((size_t)side * side * 3, 255);
    for (int y = 0; y < chh; y++) {
        for (int x = 0; x < cw; x++) {
            const uint8_t* p = &rgba[((size_t)(y0 + y) * width + (x0 + x)) * 4];
            float a = p[3] / 255.0f;
            uint8_t* o = &squared[((size_t)(top + y) * side + (left + x)) * 3];
            // composite over 127 then swap to BGR (reference prepare_image)
            o[0] = (uint8_t)(127.0f * (1 - a) + p[2] * a);
            o[1] = (uint8_t)(127.0f * (1 - a) + p[1] * a);
            o[2] = (uint8_t)(127.0f * (1 - a) + p[0] * a);
        }
    }
    std::vector<uint8_t> big;
    resizePilBicubic(squared, side, side, 1536, 1536, big);
    std::vector<float> fbig(big.size());
    for (size_t i = 0; i < big.size(); i++) fbig[i] = big[i] / 255.0f;
    std::vector<float> small;
    if (imageSize == 1536) small = fbig;
    else resizeTorchBicubicAA(fbig, 1536, 1536, imageSize, imageSize, small);

    static const float mean[3] = {0.485f, 0.456f, 0.406f};
    static const float stdv[3] = {0.229f, 0.224f, 0.225f};
    size_t plane = (size_t)imageSize * imageSize;
    chw.resize(plane * 3);
    for (int c = 0; c < 3; c++)
        for (size_t i = 0; i < plane; i++) chw[(size_t)c * plane + i] = (small[i * 3 + c] - mean[c]) / stdv[c];
    return true;
}

// ---------------------------------------------------------------- forward

bool extract(const std::string& weightsPath, const std::vector<float>& chw, int imageSize,
             std::vector<float>& features, Stats& stats, std::string& err) {
    auto t0 = std::chrono::steady_clock::now();
    int grid = imageSize / kPatch;
    if (grid * kPatch != imageSize || chw.size() != (size_t)3 * imageSize * imageSize) {
        err = "image size must be a multiple of 16 and the input must be CHW 3xHxW";
        return false;
    }
    SafeTensors st;
    if (!st.open(weightsPath, err)) return false;
    auto param = [&](const std::string& name, size_t count) {
        std::vector<float> v = readVector(st, name, count, err);
        return v;
    };
    auto any = [&](const std::string& a, const std::string& b, size_t count) {
        if (st.find(a)) return param(a, count);
        return param(b, count);
    };

    int tokens = kPrefix + grid * grid;
    std::vector<float> x((size_t)tokens * kHidden, 0.0f);

    // patch embedding: conv 16x16 stride 16, weight [hidden, 3, 16, 16]
    {
        std::vector<float> scratch, wt;
        size_t n = 0;
        const float* w = st.get("embeddings.patch_embeddings.weight", scratch, n, err);
        if (!w) return false;
        if (n != (size_t)kHidden * 3 * kPatch * kPatch) {
            err = "bad patch embedding shape";
            return false;
        }
        transposeWeight(w, kHidden, 3 * kPatch * kPatch, wt);
        std::vector<float> im((size_t)grid * grid * 3 * kPatch * kPatch);
        for (int py = 0; py < grid; py++)
            for (int px = 0; px < grid; px++)
                for (int c = 0; c < 3; c++)
                    for (int ky = 0; ky < kPatch; ky++)
                        for (int kx = 0; kx < kPatch; kx++) {
                            size_t dst = ((((size_t)py * grid + px) * 3 + c) * kPatch + ky) * kPatch + kx;
                            im[dst] = chw[((size_t)c * imageSize + py * kPatch + ky) * imageSize + px * kPatch + kx];
                        }
        std::vector<float> patch((size_t)grid * grid * kHidden);
        gemm(im.data(), grid * grid, 3 * kPatch * kPatch, wt.data(), kHidden, patch.data(), threadCount());
        std::vector<float> b = param("embeddings.patch_embeddings.bias", kHidden);
        if (b.empty()) return false;
        addBias(patch.data(), b.data(), grid * grid, kHidden);
        std::vector<float> cls = param("embeddings.cls_token", kHidden);
        std::vector<float> reg = param("embeddings.register_tokens", 4 * kHidden);
        if (cls.empty() || reg.empty()) return false;
        std::copy(cls.begin(), cls.end(), x.begin());
        std::copy(reg.begin(), reg.end(), x.begin() + kHidden);
        std::copy(patch.begin(), patch.end(), x.begin() + (size_t)kPrefix * kHidden);
    }

    // RoPE tables (patch centres in [-1,1], theta 100, 16 frequencies tiled twice)
    std::vector<float> cosT((size_t)grid * grid * kHeadDim), sinT((size_t)grid * grid * kHeadDim);
    {
        float inv[16];
        for (int i = 0; i < 16; i++) inv[i] = std::pow(100.0f, -(4.0f * i / kHeadDim));
        for (int py = 0; py < grid; py++)
            for (int px = 0; px < grid; px++) {
                float cy = ((py + 0.5f) / grid) * 2 - 1;
                float cx = ((px + 0.5f) / grid) * 2 - 1;
                size_t row = (size_t)py * grid + px;
                for (int i = 0; i < 16; i++) {
                    float ay = 2 * 3.14159265358979323846f * cy * inv[i];
                    float ax = 2 * 3.14159265358979323846f * cx * inv[i];
                    cosT[row * kHeadDim + i] = std::cos(ay);
                    sinT[row * kHeadDim + i] = std::sin(ay);
                    cosT[row * kHeadDim + 16 + i] = std::cos(ax);
                    sinT[row * kHeadDim + 16 + i] = std::sin(ax);
                    cosT[row * kHeadDim + 32 + i] = cosT[row * kHeadDim + i];
                    sinT[row * kHeadDim + 32 + i] = sinT[row * kHeadDim + i];
                    cosT[row * kHeadDim + 48 + i] = cosT[row * kHeadDim + 16 + i];
                    sinT[row * kHeadDim + 48 + i] = sinT[row * kHeadDim + 16 + i];
                }
            }
    }

    features.assign((size_t)tokens * 4 * kHidden, 0.0f);
    std::vector<float> normed, h, q, k, v, att, proj, gate, up, hiddenOut, layerOut;
    std::vector<float> score;
    int featSlot = 0;
    int patchCount = grid * grid;

    for (int layer = 0; layer < 32; layer++) {
        std::string p = "layer." + std::to_string(layer) + ".";
        std::vector<float> n1w = any(p + "norm1.weight", "model." + p + "norm1.weight", kHidden);
        std::vector<float> n1b = any(p + "norm1.bias", "model." + p + "norm1.bias", kHidden);
        std::vector<float> n2w = any(p + "norm2.weight", "model." + p + "norm2.weight", kHidden);
        std::vector<float> n2b = any(p + "norm2.bias", "model." + p + "norm2.bias", kHidden);
        if (n1w.empty() || n2w.empty()) {
            err = "missing layer " + std::to_string(layer) + " norms";
            return false;
        }
        layerNorm(x.data(), n1w, n1b, tokens, kHidden, normed);

        linear(st, p + "attention.q_proj", normed.data(), tokens, kHidden, kHidden, q, err);
        if (!err.empty()) return false;
        linear(st, p + "attention.k_proj", normed.data(), tokens, kHidden, kHidden, k, err);
        if (!err.empty()) return false;
        linear(st, p + "attention.v_proj", normed.data(), tokens, kHidden, kHidden, v, err);
        if (!err.empty()) return false;

        att.assign((size_t)tokens * kHidden, 0.0f);
        std::vector<float> kt((size_t)kHeadDim * tokens), ktt((size_t)kHeadDim * tokens),
            qh((size_t)tokens * kHeadDim), vh((size_t)tokens * kHeadDim), oh((size_t)tokens * kHeadDim);
        for (int head = 0; head < kHeads; head++) {
            int off = head * kHeadDim;
            for (int t = 0; t < tokens; t++) {
                std::memcpy(&qh[(size_t)t * kHeadDim], &q[(size_t)t * kHidden + off], kHeadDim * sizeof(float));
                std::memcpy(&vh[(size_t)t * kHeadDim], &v[(size_t)t * kHidden + off], kHeadDim * sizeof(float));
                std::memcpy(&kt[(size_t)t * kHeadDim], &k[(size_t)t * kHidden + off], kHeadDim * sizeof(float));
            }
            // RoPE on patch tokens only: rotate the 32/64 halves.
            for (int t = 0; t < patchCount; t++) {
                size_t row = (size_t)(kPrefix + t);
                float* qp = &qh[(size_t)row * kHeadDim];
                // k has the same prefix rows (cls + registers) as q; rotating kt[t] instead of
                // kt[kPrefix + t] rotated the prefix and left the last five patches unrotated.
                float* kp = &kt[row * kHeadDim];  // kt is transposed next; rope first below
                const float* cs = &cosT[(size_t)t * kHeadDim];
                const float* sn = &sinT[(size_t)t * kHeadDim];
                float qtmp[64], ktmp[64];
                std::memcpy(qtmp, qp, sizeof(qtmp));
                std::memcpy(ktmp, kp, sizeof(ktmp));
                for (int d = 0; d < 64; d++) {
                    float rotQ = d < 32 ? -qtmp[d + 32] : qtmp[d - 32];
                    float rotK = d < 32 ? -ktmp[d + 32] : ktmp[d - 32];
                    qp[d] = qtmp[d] * cs[d] + rotQ * sn[d];
                    kp[d] = ktmp[d] * cs[d] + rotK * sn[d];
                }
            }
            // transpose k [tokens,64] -> [64,tokens] for the GEMM
            for (int t = 0; t < tokens; t++)
                for (int d = 0; d < kHeadDim; d++) ktt[(size_t)d * tokens + t] = kt[(size_t)t * kHeadDim + d];
            score.assign((size_t)tokens * tokens, 0.0f);
            gemm(qh.data(), tokens, kHeadDim, ktt.data(), tokens, score.data(), threadCount());
            float scale = 1.0f / std::sqrt((float)kHeadDim);
            for (size_t i = 0; i < score.size(); i++) score[i] *= scale;
            softmaxRows(score.data(), tokens, tokens);
            gemm(score.data(), tokens, tokens, vh.data(), kHeadDim, oh.data(), threadCount());
            for (int t = 0; t < tokens; t++)
                std::memcpy(&att[(size_t)t * kHidden + off], &oh[(size_t)t * kHeadDim], kHeadDim * sizeof(float));
        }

        linear(st, p + "attention.o_proj", att.data(), tokens, kHidden, kHidden, proj, err);
        if (!err.empty()) return false;
        std::vector<float> ls1 = any(p + "layer_scale1.lambda1", "model." + p + "layer_scale1.lambda1", kHidden);
        if (ls1.empty()) {
            err = "missing layer_scale1 at " + p;
            return false;
        }
        for (size_t i = 0; i < x.size(); i++) x[i] += proj[i] * ls1[i % kHidden];

        layerNorm(x.data(), n2w, n2b, tokens, kHidden, normed);
        linear(st, p + "mlp.gate_proj", normed.data(), tokens, kHidden, kInter, gate, err);
        if (!err.empty()) return false;
        linear(st, p + "mlp.up_proj", normed.data(), tokens, kHidden, kInter, up, err);
        if (!err.empty()) return false;
        hiddenOut.resize((size_t)tokens * kInter);
        for (size_t i = 0; i < hiddenOut.size(); i++) {
            float g = gate[i];
            hiddenOut[i] = (g / (1.0f + std::exp(-g))) * up[i];
        }
        linear(st, p + "mlp.down_proj", hiddenOut.data(), tokens, kInter, kHidden, proj, err);
        if (!err.empty()) return false;
        std::vector<float> ls2 = any(p + "layer_scale2.lambda1", "model." + p + "layer_scale2.lambda1", kHidden);
        if (ls2.empty()) {
            err = "missing layer_scale2 at " + p;
            return false;
        }
        for (size_t i = 0; i < x.size(); i++) x[i] += proj[i] * ls2[i % kHidden];

        // Debug hook: INFERVK_DINO_DUMP=<dir> writes the post-block hidden state so the tower can
        // be diffed stage by stage against tools/dino_ref_np.py --dump (same [tokens,1280] layout).
        if (const char* dumpDir = std::getenv("INFERVK_DINO_DUMP")) {
            char path[1024];
            std::snprintf(path, sizeof(path), "%s/cpp_block_%02d.f32", dumpDir, layer + 1);
            if (FILE* f = std::fopen(path, "wb"))
                std::fwrite(x.data(), sizeof(float), x.size(), f), std::fclose(f);
        }

        int depth = layer + 1;
        if (depth == 4 || depth == 8 || depth == 16 || depth == 32) {
            std::vector<float> nw = any("norm.weight", "model.norm.weight", kHidden);
            std::vector<float> nb = any("norm.bias", "model.norm.bias", kHidden);
            if (nw.empty()) {
                err = "missing backbone norm";
                return false;
            }
            layerNorm(x.data(), nw, nb, tokens, kHidden, normed);
            // features layout is token-major [tokens, 4*hidden]
            for (int t = 0; t < tokens; t++)
                std::memcpy(&features[((size_t)t * 4 + featSlot) * kHidden], &normed[(size_t)t * kHidden],
                            kHidden * sizeof(float));
            featSlot++;
        }
    }

    stats.tokens = tokens;
    stats.dim = 4 * kHidden;
    stats.width = imageSize;
    stats.height = imageSize;
    stats.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool imageToFeatures(const std::string& weightsPath, const std::string& imagePath, int imageSize,
                     std::vector<float>& features, Stats& stats, const std::string& chwOut, std::string& err) {
    std::vector<float> chw;
    int w = 0, h = 0;
    if (!preprocessImage(imagePath, imageSize, chw, w, h, err)) return false;
    if (!chwOut.empty()) {
        std::ofstream f(chwOut, std::ios::binary);
        if (!f) {
            err = "cannot write " + chwOut;
            return false;
        }
        f.write((const char*)chw.data(), (std::streamsize)(chw.size() * sizeof(float)));
        if (!f) {
            err = "write failed: " + chwOut;
            return false;
        }
    }
    return extract(weightsPath, chw, imageSize, features, stats, err);
}

bool writeFeatures(const std::string& path, const std::vector<float>& features, std::string& err) {
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot open " + path;
        return false;
    }
    f.write((const char*)features.data(), (std::streamsize)(features.size() * sizeof(float)));
    if (!f) {
        err = "write failed: " + path;
        return false;
    }
    return true;
}

}  // namespace dino
}  // namespace ofc
