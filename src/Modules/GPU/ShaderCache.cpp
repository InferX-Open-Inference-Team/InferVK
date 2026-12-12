// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 InferX Open Inference Team
// InferVK - see LICENSE at the repository root. No warranty.
#include "ShaderCache.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <sstream>
#include <unordered_map>

#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace ofc {
namespace gpu {
namespace shadercache {

namespace fs = std::filesystem;

static const uint32_t kSpvMagic = 0x07230203u;

static std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) a++;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) b--;
    return s.substr(a, b - a);
}

static bool envGet(const char* name, std::string& out) {
    const char* v = std::getenv(name);
    if (!v || !*v) return false;
    out = v;
    return true;
}

static std::string join(const std::string& a, const std::string& b) {
    if (a.empty()) return b;
    if (b.empty()) return a;
    if (a.back() == '/' || a.back() == '\\') return a + b;
    return a + "/" + b;
}

static std::string parentDir(const std::string& p) {
    return fs::path(p).parent_path().string();
}

static bool isFile(const std::string& p) {
    std::error_code ec;
    return fs::is_regular_file(p, ec) && !ec;
}

static bool validSpv(const std::string& p) {
    std::error_code ec;
    if (!fs::is_regular_file(p, ec) || ec) return false;
    if (fs::file_size(p, ec) < 16 || ec) return false;
    std::ifstream f(p, std::ios::binary);
    uint32_t magic = 0;
    if (!f.read(reinterpret_cast<char*>(&magic), 4)) return false;
    return magic == kSpvMagic;
}

static std::string exeDir() {
#ifdef _WIN32
    char buf[4096];
    DWORD n = GetModuleFileNameA(nullptr, buf, (DWORD)sizeof(buf));
    if (n > 0 && n < sizeof(buf)) return parentDir(std::string(buf, n));
#else
    char buf[4096];
    ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n > 0) {
        buf[n] = '\0';
        return parentDir(buf);
    }
#endif
    std::error_code ec;
    return fs::current_path(ec).string();
}

static void addUnique(std::vector<std::string>& out, const std::string& p) {
    if (p.empty()) return;
    std::string q = fs::path(p).lexically_normal().string();
    if (std::find(out.begin(), out.end(), q) == out.end()) out.push_back(q);
}

std::vector<Recipe> readManifest(const std::string& path, std::string& err) {
    std::ifstream in(path);
    if (!in) {
        err = "cannot read shader manifest " + path;
        return {};
    }
    std::vector<Recipe> out;
    std::string line;
    while (std::getline(in, line)) {
        line = trim(line);
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        Recipe r;
        if (!(iss >> r.output >> r.source)) {
            err = "bad shader manifest line: " + line;
            return {};
        }
        std::string tok;
        while (iss >> tok) r.defines.push_back(tok);
        out.push_back(r);
    }
    if (out.empty()) err = "empty shader manifest: " + path;
    return out;
}

std::string userCacheRoot(std::string& err) {
    std::string v;
    if (envGet("INFERVK_CACHE", v)) return v;
#ifdef _WIN32
    if (envGet("APPDATA", v)) return join(v, "InferVK");
    if (envGet("USERPROFILE", v)) return join(join(v, "AppData"), "Roaming/InferVK");
#else
#ifdef __APPLE__
    if (envGet("HOME", v)) return join(join(v, "Library"), "Caches/InferVK");
#endif
    if (envGet("XDG_CACHE_HOME", v)) return join(v, "infervk");
    if (envGet("HOME", v)) return join(join(v, ".cache"), "infervk");
#endif
    err = "cannot locate a user cache directory (set APPDATA, XDG_CACHE_HOME or INFERVK_CACHE)";
    return {};
}

std::string cacheDirFor(const std::vector<Recipe>& recipes, std::string& err) {
    std::string root = userCacheRoot(err);
    if (root.empty()) return {};
    std::string canonical;
    for (const Recipe& r : recipes) {
        canonical += r.output + ":" + r.source;
        for (const std::string& d : r.defines) canonical += ":" + d;
        canonical += "\n";
    }
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : canonical) {
        h ^= c;
        h *= 1099511628211ull;
    }
    char tag[32];
    std::snprintf(tag, sizeof(tag), "%016llx", (unsigned long long)h);
    return join(join(root, "shaders"), std::string(tag).substr(0, 12));
}

bool isComplete(const std::string& dir, const std::vector<std::string>& required) {
    if (dir.empty() || required.empty()) return false;
    for (const std::string& name : required)
        if (!validSpv(join(dir, name + ".spv"))) return false;
    return true;
}

static std::vector<std::string> shaderDirs(const std::string& requested) {
    std::vector<std::string> out;
    addUnique(out, requested);
    std::string v;
    if (envGet("INFERVK_SHADERS", v)) addUnique(out, v);

    std::string exe = exeDir();
    std::string up1 = parentDir(exe);
    std::string up2 = parentDir(up1);
    addUnique(out, join(exe, "shaders"));
    addUnique(out, join(up1, "shaders"));
    addUnique(out, join(up2, "shaders"));
    addUnique(out, join(exe, "share/infervk/shaders"));
    addUnique(out, join(up1, "share/infervk/shaders"));

    std::error_code ec;
    addUnique(out, join(fs::current_path(ec).string(), "shaders"));

    std::string err;
    std::string root = userCacheRoot(err);
    if (!root.empty()) {
        std::string cacheRoot = join(root, "shaders");
        std::vector<std::string> cached;
        for (fs::directory_iterator it(cacheRoot, ec), end; !ec && it != end; it.increment(ec))
            if (it->is_directory(ec) && !ec) addUnique(cached, it->path().string());
        std::sort(cached.begin(), cached.end(), std::greater<std::string>());
        for (const std::string& d : cached) addUnique(out, d);
    }
    return out;
}

struct Source {
    std::string dir;
    std::vector<Recipe> recipes;
};

static Source findSource(std::string& tried) {
    std::vector<std::string> dirs;
    std::string v;
    if (envGet("INFERVK_SHADER_SRC", v)) addUnique(dirs, v);

    std::string exe = exeDir();
    std::string up1 = parentDir(exe);
    std::string up2 = parentDir(up1);
    addUnique(dirs, join(exe, "src/Modules/GPU/shaders"));
    addUnique(dirs, join(up1, "src/Modules/GPU/shaders"));
    addUnique(dirs, join(up2, "src/Modules/GPU/shaders"));
    addUnique(dirs, join(exe, "share/infervk/shaders"));
    addUnique(dirs, join(up1, "share/infervk/shaders"));

    std::error_code ec;
    std::string cwd = fs::current_path(ec).string();
    addUnique(dirs, join(cwd, "src/Modules/GPU/shaders"));
    addUnique(dirs, join(cwd, "shaders/src"));
    addUnique(dirs, join(cwd, "shaders"));

    for (const std::string& dir : dirs) {
        std::string path = join(dir, "manifest.txt");
        tried += "\n  " + path;
        std::string err;
        std::vector<Recipe> recipes = readManifest(path, err);
        if (err.empty() && !recipes.empty()) return {dir, recipes};
    }
    return {};
}

struct Compiler {
    std::string path;
    bool glslang = false;
};

static std::vector<std::string> splitPathList(const std::string& s) {
    std::vector<std::string> out;
    std::string cur;
    char sep = ';';
#ifndef _WIN32
    sep = ':';
#endif
    for (char c : s) {
        if (c == sep) {
            if (!cur.empty()) out.push_back(cur);
            cur.clear();
        } else {
            cur += c;
        }
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

static Compiler findCompiler() {
    std::string v;
    if (envGet("INFERVK_GLSLC", v))
        return {v, v.find("glslangValidator") != std::string::npos};

    std::string sdk;
    if (envGet("VULKAN_SDK", sdk) && !sdk.empty()) {
        std::string bin = join(sdk, "Bin");
        for (const char* n : {"glslc.exe", "glslc"}) {
            std::string p = join(bin, n);
            if (isFile(p)) return {p, false};
        }
        for (const char* n : {"glslangValidator.exe", "glslangValidator"}) {
            std::string p = join(bin, n);
            if (isFile(p)) return {p, true};
        }
    }

    std::string path;
    if (envGet("PATH", path)) {
        for (const std::string& dir : splitPathList(path)) {
            for (const char* n : {"glslc.exe", "glslc"}) {
                std::string p = join(dir, n);
                if (isFile(p)) return {p, false};
            }
            for (const char* n : {"glslangValidator.exe", "glslangValidator"}) {
                std::string p = join(dir, n);
                if (isFile(p)) return {p, true};
            }
        }
    }
    return {};
}

static std::string shellQuote(const std::string& s) {
    return "\"" + s + "\"";
}

static bool runCompiler(const std::string& cmd) {
#ifdef _WIN32
    STARTUPINFOA si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    std::vector<char> args(cmd.begin(), cmd.end());
    args.push_back('\0');
    if (!CreateProcessA(nullptr, args.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW,
                        nullptr, nullptr, &si, &pi))
        return false;
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 0;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return code == 0;
#else
    return std::system(cmd.c_str()) == 0;
#endif
}

static int processId() {
#ifdef _WIN32
    return (int)GetCurrentProcessId();
#else
    return (int)getpid();
#endif
}

static bool compileMissing(const Source& src,
                           const std::string& cache,
                           const std::vector<std::string>& required,
                           const Compiler& compiler,
                           std::string& err) {
    std::error_code ec;
    fs::create_directories(cache, ec);
    if (ec) {
        err = "cannot create shader cache " + cache + ": " + ec.message();
        return false;
    }
    std::string stage = join(cache, ".tmp-" + std::to_string(processId()));
    fs::create_directories(stage, ec);
    if (ec) {
        err = "cannot create shader staging dir " + stage + ": " + ec.message();
        return false;
    }

    std::unordered_map<std::string, const Recipe*> byName;
    for (const Recipe& r : src.recipes) byName[r.output] = &r;

    int todo = 0;
    for (const std::string& name : required)
        if (!validSpv(join(cache, name + ".spv"))) todo++;
    std::fprintf(stderr, "[shaders] first run: compiling %d/%zu kernels from %s\n",
                 todo, required.size(), src.dir.c_str());

    int done = 0;
    for (const std::string& name : required) {
        std::string dst = join(cache, name + ".spv");
        if (validSpv(dst)) continue;
        auto it = byName.find(name + ".spv");
        if (it == byName.end() || !it->second) {
            err = "no recipe for " + name + ".spv in " + join(src.dir, "manifest.txt");
            return false;
        }
        const Recipe& r = *it->second;
        std::string input = join(src.dir, r.source);
        if (!isFile(input)) {
            err = "shader source missing: " + input;
            return false;
        }
        std::string tmp = join(stage, r.output);
        std::string cmd = shellQuote(compiler.path);
        cmd += compiler.glslang ? " --target-env vulkan1.1 -V" : " --target-env=vulkan1.1";
        for (const std::string& d : r.defines) cmd += " -" + d;
        cmd += " " + shellQuote(input) + " -o " + shellQuote(tmp);
        if (std::getenv("INFERVK_SHADER_VERBOSE"))
            std::fprintf(stderr, "[shaders] cmd: %s\n", cmd.c_str());
        if (!runCompiler(cmd) || !validSpv(tmp)) {
            err = "failed to compile " + r.source + " -> " + r.output;
            return false;
        }
        ec.clear();
        fs::remove(dst, ec);
        ec.clear();
        fs::rename(tmp, dst, ec);
        if (ec && !validSpv(dst)) {
            err = "cannot install cached shader " + dst + ": " + ec.message();
            return false;
        }
        done++;
    }
    ec.clear();
    fs::remove_all(stage, ec);
    std::fprintf(stderr, "[shaders] cached %d kernel(s) in %s\n", done, cache.c_str());
    return true;
}

bool compileInto(const std::string& sourceDir,
                 const std::string& cacheDir,
                 const std::vector<std::string>& required,
                 const std::string& compilerPath,
                 std::string& err) {
    std::string manifest = join(sourceDir, "manifest.txt");
    std::vector<Recipe> recipes = readManifest(manifest, err);
    if (!err.empty()) return false;
    Compiler compiler;
    compiler.path = compilerPath;
    compiler.glslang = compilerPath.find("glslangValidator") != std::string::npos;
    if (compiler.path.empty()) {
        compiler = findCompiler();
        if (compiler.path.empty()) {
            err = "no GLSL compiler found; set INFERVK_GLSLC or install the Vulkan SDK";
            return false;
        }
    }
    Source src{sourceDir, recipes};
    return compileMissing(src, cacheDir, required, compiler, err);
}

std::string resolve(const std::string& requested,
                    const std::vector<std::string>& required,
                    std::string& err) {
    err.clear();
    std::vector<std::string> dirs = shaderDirs(trim(requested));
    for (const std::string& dir : dirs) {
        if (isComplete(dir, required)) {
            std::fprintf(stderr, "[shaders] using %s\n", dir.c_str());
            return dir;
        }
    }

    std::string tried;
    Source src = findSource(tried);
    if (src.recipes.empty()) {
        err = "no complete .spv directory; no shader manifest found. Looked at:" + tried +
              "\n  pass --spv, set INFERVK_SHADERS, or install with the bundled GLSL sources";
        return {};
    }

    std::string cache = cacheDirFor(src.recipes, err);
    if (cache.empty()) return {};
    if (isComplete(cache, required)) {
        std::fprintf(stderr, "[shaders] using cache %s\n", cache.c_str());
        return cache;
    }

    Compiler compiler = findCompiler();
    if (compiler.path.empty()) {
        err = "shaders are missing and no GLSL compiler was found; install the Vulkan SDK or set "
              "INFERVK_GLSLC to glslc/glslangValidator";
        return {};
    }
    if (!compileMissing(src, cache, required, compiler, err)) return {};
    if (!isComplete(cache, required)) {
        err = "shader compilation finished but cache is still incomplete: " + cache;
        return {};
    }
    return cache;
}

}  // namespace shadercache
}  // namespace gpu
}  // namespace ofc
