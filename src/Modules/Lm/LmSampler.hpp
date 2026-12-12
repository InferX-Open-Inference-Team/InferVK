// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 InferX Open Inference Team
// InferVK - see LICENSE at the repository root. No warranty.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace ofc {
namespace lm {

struct LmSampler {
    float temp = 0.8f;
    float topP = 0.95f;
    float repeatPenalty = 1.0f;
    int topK = 40;
    int repeatLast = 64;
    bool greedy = false;

    int pick(float* logits, int n, const std::vector<int>& recent, std::mt19937& rng) const {
        if (repeatPenalty != 1.0f && !recent.empty()) {
            const int from = std::max(0, (int)recent.size() - repeatLast);
            for (int i = from; i < (int)recent.size(); i++) {
                const int id = recent[(size_t)i];
                if (id < 0 || id >= n) continue;
                float& v = logits[id];
                v = v > 0 ? v / repeatPenalty : v * repeatPenalty;
            }
        }
        if (greedy || temp <= 0.0f) {
            int best = 0;
            for (int i = 1; i < n; i++)
                if (logits[i] > logits[best]) best = i;
            return best;
        }
        struct Cand {
            float v;
            int id;
        };
        std::vector<Cand> c((size_t)n);
        for (int i = 0; i < n; i++) c[(size_t)i] = Cand{logits[i] / temp, i};
        const int k = topK > 0 ? std::min(topK, n) : n;
        std::partial_sort(c.begin(), c.begin() + k, c.end(), [](const Cand& a, const Cand& b) { return a.v > b.v; });
        c.resize((size_t)k);
        const float mx = c[0].v;
        double sum = 0;
        for (auto& x : c) {
            x.v = std::exp(x.v - mx);
            sum += x.v;
        }
        if (topP > 0.0f && topP < 1.0f) {
            double acc = 0;
            int keep = 0;
            for (; keep < k; keep++) {
                acc += c[(size_t)keep].v / sum;
                if (acc >= topP) {
                    keep++;
                    break;
                }
            }
            keep = std::max(1, std::min(keep, k));
            c.resize((size_t)keep);
        }
        double total = 0;
        for (auto& x : c) total += x.v;
        std::uniform_real_distribution<double> u(0.0, total);
        double r = u(rng);
        double acc = 0;
        for (auto& x : c) {
            acc += x.v;
            if (acc >= r) return x.id;
        }
        return c.back().id;
    }
};

}  // namespace lm
}  // namespace ofc
