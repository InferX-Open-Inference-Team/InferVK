// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 InferX Open Inference Team
// InferVK - see LICENSE at the repository root. No warranty.
// CLIP byte-level BPE tokenizer, shared by the SDXL/SD1.5 text encoders and the Flux CLIP-L
// conditioner. Header-only so every front end that needs a 77-token context uses the same
// pre-tokenizer (the SDXL path and the DiT path must agree on ids, or the two prompts drift).
#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ofc {
namespace sdxl {

// ================================================================ CLIP BPE tokenizer

struct TokSet {
    std::map<std::string, int> vocab;
    std::map<std::pair<std::string, std::string>, int> merges;
    std::unordered_map<uint32_t, uint8_t> charByte;
};

inline void utf8Append(std::string& s, uint32_t cp) {
    if (cp < 0x80) s.push_back((char)cp);
    else if (cp < 0x800) {
        s.push_back((char)(0xC0 | (cp >> 6)));
        s.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        s.push_back((char)(0xE0 | (cp >> 12)));
        s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back((char)(0x80 | (cp & 0x3F)));
    } else {
        s.push_back((char)(0xF0 | (cp >> 18)));
        s.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
        s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back((char)(0x80 | (cp & 0x3F)));
    }
}

inline std::vector<uint32_t> utf8Decode(const std::string& s, size_t& i) {
    std::vector<uint32_t> out;
    while (i < s.size()) {
        unsigned char c = (unsigned char)s[i];
        uint32_t cp;
        size_t n;
        if (c < 0x80) {
            cp = c;
            n = 1;
        } else if ((c >> 5) == 0x6) {
            cp = c & 0x1F;
            n = 2;
        } else if ((c >> 4) == 0xE) {
            cp = c & 0x0F;
            n = 3;
        } else {
            cp = c & 0x07;
            n = 4;
        }
        if (i + n > s.size()) break;
        for (size_t k = 1; k < n; k++) cp = (cp << 6) | ((unsigned char)s[i + k] & 0x3F);
        out.push_back(cp);
        i += n;
    }
    return out;
}

inline void buildByteMap(TokSet& ts) {
    std::vector<int> bs, cs;
    for (int b = '!'; b <= '~'; b++) bs.push_back(b);
    for (int b = 0xA1; b <= 0xAC; b++) bs.push_back(b);
    for (int b = 0xAE; b <= 0xFF; b++) bs.push_back(b);
    cs = bs;
    int n = 0;
    for (int b = 0; b < 256; b++) {
        if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
            bs.push_back(b);
            cs.push_back(256 + n);
            n++;
        }
    }
    for (size_t i = 0; i < bs.size(); i++) ts.charByte[(uint32_t)cs[i]] = (uint8_t)bs[i];
}

inline std::string decodeToken(const TokSet& ts, const std::string& enc) {
    std::string raw;
    size_t i = 0;
    auto cps = utf8Decode(enc, i);
    for (uint32_t cp : cps) {
        auto it = ts.charByte.find(cp);
        if (it == ts.charByte.end()) continue;
        raw.push_back((char)it->second);
    }
    return raw;
}

inline void loadVocab(TokSet& ts, const std::string& path) {
    std::ifstream f(path);
    if (!f) {
        std::printf("FAIL: cannot open %s\n", path.c_str());
        std::exit(1);
    }
    std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    size_t i = 0;
    auto ws = [&]() {
        while (i < s.size() && std::isspace((unsigned char)s[i])) i++;
    };
    auto readStr = [&]() {
        std::string out;
        if (i >= s.size() || s[i] != '"') {
            std::printf("vocab: bad json\n");
            std::exit(1);
        }
        i++;
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < s.size()) {
                char c = s[i + 1];
                if (c == 'n') {
                    out.push_back('\n');
                    i += 2;
                } else if (c == 't') {
                    out.push_back('\t');
                    i += 2;
                } else if (c == 'r') {
                    out.push_back('\r');
                    i += 2;
                } else if (c == 'u' && i + 5 < s.size()) {
                    uint32_t cp = (uint32_t)std::stoul(s.substr(i + 2, 4), nullptr, 16);
                    i += 6;
                    if (cp >= 0xD800 && cp <= 0xDBFF && i + 5 < s.size() && s[i] == '\\' && s[i + 1] == 'u') {
                        uint32_t lo = (uint32_t)std::stoul(s.substr(i + 2, 4), nullptr, 16);
                        i += 6;
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    }
                    utf8Append(out, cp);
                } else {
                    out.push_back(c);
                    i += 2;
                }
            } else out.push_back(s[i++]);
        }
        i++;
        return out;
    };
    ws();
    if (i >= s.size() || s[i] != '{') {
        std::printf("vocab: expected object\n");
        std::exit(1);
    }
    i++;
    while (i < s.size()) {
        ws();
        if (s[i] == '}') break;
        if (s[i] == ',') {
            i++;
            continue;
        }
        std::string key = readStr();
        ws();
        if (i < s.size() && s[i] == ':') i++;
        ws();
        char* endp = nullptr;
        long id = std::strtol(s.c_str() + i, &endp, 10);
        i = (size_t)(endp - s.c_str());
        ts.vocab[decodeToken(ts, key)] = (int)id;
    }
}

inline void loadMerges(TokSet& ts, const std::string& path) {
    std::ifstream f(path);
    if (!f) {
        std::printf("FAIL: cannot open %s\n", path.c_str());
        std::exit(1);
    }
    std::string line;
    int rank = 0;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        size_t sp = line.find(' ');
        if (sp == std::string::npos) continue;
        std::string a = decodeToken(ts, line.substr(0, sp));
        std::string b = decodeToken(ts, line.substr(sp + 1));
        ts.merges[{a, b}] = rank++;
    }
}

inline std::vector<int> bpeWord(const TokSet& ts, const std::string& word) {
    if (word.empty()) return {};
    std::vector<std::string> syms;
    for (unsigned char c : word) syms.push_back(std::string(1, (char)c));
    syms.back() += "</w>";  // CLIP bpe(): word = tuple(token[:-1]) + (token[-1] + "</w>",)
    while (syms.size() > 1) {
        int bestRank = INT32_MAX;
        size_t bestAt = 0;
        for (size_t i = 0; i + 1 < syms.size(); i++) {
            auto it = ts.merges.find({syms[i], syms[i + 1]});
            if (it != ts.merges.end() && it->second < bestRank) {
                bestRank = it->second;
                bestAt = i;
            }
        }
        if (bestRank == INT32_MAX) break;
        syms[bestAt] += syms[bestAt + 1];
        syms.erase(syms.begin() + bestAt + 1);
    }
    std::vector<int> ids;
    for (auto& s : syms) {
        auto it = ts.vocab.find(s);
        if (it != ts.vocab.end()) ids.push_back(it->second);
    }
    return ids;
}

inline uint32_t utf8One(const std::string& s, size_t& i) {
    unsigned char c = (unsigned char)s[i];
    if (c < 0x80) {
        i++;
        return c;
    }
    uint32_t cp;
    size_t n;
    if ((c >> 5) == 0x6) {
        cp = c & 0x1F;
        n = 2;
    } else if ((c >> 4) == 0xE) {
        cp = c & 0x0F;
        n = 3;
    } else {
        cp = c & 0x07;
        n = 4;
    }
    if (i + n > s.size()) {
        i++;
        return 0;
    }
    for (size_t k = 1; k < n; k++) cp = (cp << 6) | ((unsigned char)s[i + k] & 0x3F);
    i += n;
    return cp;
}

inline std::vector<std::string> preTokenize(const std::string& text) {
    // CLIP pattern: 's|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+  (case-insensitive)
    std::string low;
    for (char c : text) low.push_back((char)std::tolower((unsigned char)c));
    std::vector<std::string> words;
    static const char* sufs[] = {"s", "t", "re", "ve", "m", "ll", "d"};
    size_t i = 0;
    while (i < low.size()) {
        unsigned char c = (unsigned char)low[i];
        if (std::isspace(c)) {
            i++;
            continue;
        }
        if (c == '\'' && i + 1 < low.size()) {
            bool matched = false;
            for (const char* suf : sufs) {
                size_t sl = std::strlen(suf);
                if (low.compare(i + 1, sl, suf) == 0) {
                    words.push_back("'" + std::string(suf));
                    i += 1 + sl;
                    matched = true;
                    break;
                }
            }
            if (matched) continue;
        }
        if (c < 0x80 && std::isalpha(c)) {
            std::string w;
            while (i < low.size() && std::isalpha((unsigned char)low[i])) {
                w.push_back(low[i]);
                i++;
            }
            words.push_back(w);
            continue;
        }
        if (c < 0x80 && std::isdigit(c)) {
            std::string w;
            while (i < low.size() && std::isdigit((unsigned char)low[i])) {
                w.push_back(low[i]);
                i++;
            }
            words.push_back(w);
            continue;
        }
        if (c < 0x80) {
            std::string w;
            while (i < low.size()) {
                unsigned char d = (unsigned char)low[i];
                if (d >= 0x80 || std::isalnum(d) || std::isspace(d)) break;
                w.push_back((char)d);
                i++;
            }
            words.push_back(w);
            continue;
        }
        // non-ASCII: per character (keeps CJK prompts usable)
        uint32_t cp = utf8One(low, i);
        std::string one;
        utf8Append(one, cp);
        words.push_back(one);
    }
    return words;
}

inline std::vector<int> clipTokenize(const TokSet& ts, const std::string& text) {
    std::vector<int> ids;
    ids.push_back(49406);
    for (auto& w : preTokenize(text)) {
        auto t = bpeWord(ts, w);
        for (int id : t) ids.push_back(id);
        if (ids.size() >= 76) break;
    }
    if (ids.size() > 75) ids.resize(75);
    ids.push_back(49407);
    while (ids.size() < 77) ids.push_back(49407);
    return ids;
}

}  // namespace sdxl
}  // namespace ofc
