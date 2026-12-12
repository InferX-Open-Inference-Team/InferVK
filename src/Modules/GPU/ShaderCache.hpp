// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 InferX Open Inference Team
// InferVK - see LICENSE at the repository root. No warranty.
#pragma once

#include <string>
#include <vector>

namespace ofc {
namespace gpu {
namespace shadercache {

struct Recipe {
    std::string output;
    std::string source;
    std::vector<std::string> defines;
};

std::vector<Recipe> readManifest(const std::string& path, std::string& err);

// Find a directory that contains every required .spv. If none exists, compile the
// missing ones from the located GLSL sources into the per-user cache and use that.
std::string resolve(const std::string& requested,
                    const std::vector<std::string>& required,
                    std::string& err);

// Compile into an explicit directory (also used by the CPU-only test harness).
bool compileInto(const std::string& sourceDir,
                 const std::string& cacheDir,
                 const std::vector<std::string>& required,
                 const std::string& compilerPath,
                 std::string& err);

// Exposed for the CPU-only test harness.
std::string userCacheRoot(std::string& err);
std::string cacheDirFor(const std::vector<Recipe>& recipes, std::string& err);
bool isComplete(const std::string& dir, const std::vector<std::string>& required);

}  // namespace shadercache
}  // namespace gpu
}  // namespace ofc
