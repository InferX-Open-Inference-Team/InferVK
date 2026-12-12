// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 InferX Open Inference Team
// InferVK - see LICENSE at the repository root. No warranty.
#include "SaBpe.hpp"

#include "Modules/Model/Gguf.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>

#ifdef _WIN32
#include <windows.h>
#endif

namespace ofc {
namespace audio {

namespace {

// GPT-2's reversible byte -> printable-unicode table.
void buildByteTable(std::unordered_map<uint32_t, std::string>& b2c,
                    std::unordered_map<uint32_t, uint32_t>& c2b) {
    std::vector<int> bs;
    for (int b = 33; b <= 126; b++) bs.push_back(b);
    for (int b = 161; b <= 172; b++) bs.push_back(b);
    for (int b = 174; b <= 255; b++) bs.push_back(b);
    std::vector<int> cs = bs;
    int n = 0;
    for (int b = 0; b < 256; b++) {
        if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
            bs.push_back(b);
            cs.push_back(256 + n);
            n++;
        }
    }
    for (size_t i = 0; i < bs.size(); i++) {
        std::string s;
        uint32_t cp = (uint32_t)cs[i];
        if (cp < 0x80) s.push_back((char)cp);
        else if (cp < 0x800) {
            s.push_back((char)(0xC0 | (cp >> 6)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        } else {
            s.push_back((char)(0xE0 | (cp >> 12)));
            s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        }
        b2c[(uint32_t)bs[i]] = s;
        c2b[cp] = (uint32_t)bs[i];
    }
}

std::vector<uint32_t> utf8Decode(const std::string& s) {
    std::vector<uint32_t> out;
    size_t i = 0;
    while (i < s.size()) {
        unsigned char c = (unsigned char)s[i];
        uint32_t cp;
        int extra;
        if (c < 0x80) { cp = c; extra = 0; }
        else if ((c & 0xE0) == 0xC0) { cp = c & 0x1F; extra = 1; }
        else if ((c & 0xF0) == 0xE0) { cp = c & 0x0F; extra = 2; }
        else if ((c & 0xF8) == 0xF0) { cp = c & 0x07; extra = 3; }
        else { cp = 0xFFFD; extra = 0; }
        i++;
        for (int k = 0; k < extra && i < s.size(); k++, i++) cp = (cp << 6) | ((unsigned char)s[i] & 0x3F);
        out.push_back(cp);
    }
    return out;
}

enum class Cls { Letter, Digit, Space, Punct };

Cls classify(uint32_t cp) {
    if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r') return Cls::Space;
    if (cp < 0x80) {
        if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z')) return Cls::Letter;
        if (cp >= '0' && cp <= '9') return Cls::Digit;
        return Cls::Punct;
    }
#ifdef _WIN32
    WORD t = 0;
    WCHAR w = (WCHAR)(cp <= 0xFFFF ? cp : '?');
    if (GetStringTypeW(CT_CTYPE1, &w, 1, &t)) {
        if (t & C1_ALPHA) return Cls::Letter;
        if (t & C1_DIGIT) return Cls::Digit;
        if (t & C1_SPACE) return Cls::Space;
    }
#endif
    return Cls::Punct;
}

}  // namespace

bool SaBpe::load(const ofc::GgufFile& gguf, std::string& err) {
    const GgufMeta* toks = gguf.meta("tokenizer.ggml.tokens");
    const GgufMeta* merges = gguf.meta("tokenizer.ggml.merges");
    if (!toks || !toks->isArray()) {
        err = "GGUF has no tokenizer.ggml.tokens array";
        return false;
    }
    buildByteTable(byteToChar_, charToByte_);
    vocab_.reserve(toks->strs.size() * 2);
    for (size_t i = 0; i < toks->strs.size(); i++) vocab_.emplace(toks->strs[i], (int)i);
    if (merges && merges->isArray()) {
        ranks_.reserve(merges->strs.size() * 2);
        for (size_t i = 0; i < merges->strs.size(); i++)
            ranks_.emplace(merges->strs[i], (int)i);
    }
    std::printf("bpe: %zu tokens, %zu merges\n", vocab_.size(), ranks_.size());
    if (std::getenv("OFC_BPE_DEBUG") && !ranks_.empty()) {
        int shown = 0;
        for (const auto& kv : ranks_) {
            if (shown++ >= 3) break;
            std::string esc;
            for (unsigned char ch : kv.first) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\x%02x", ch);
                esc += buf;
            }
            std::printf("  merge rank %d key %s\n", kv.second, esc.c_str());
        }
        auto probe = ranks_.find("\\xC4\\xA0 w");
        std::printf("  probe G-space+w: %s\n", probe != ranks_.end() ? "found" : "missing");
    }
    return true;
}

std::vector<int> SaBpe::encode(const std::string& text) const {
    // Pre-tokenise like the Qwen2 regex: a chunk is an optional single leading space followed by a
    // run of letters, one digit, or a run of punctuation; whitespace runs attach to the next chunk
    // when they are a single space, otherwise they form their own chunk.
    const std::vector<uint32_t> cps = utf8Decode(text);
    std::vector<int> out;
    size_t i = 0;
    // The GPT-2 byte table maps *bytes*, so every code point is re-encoded to UTF-8 first and each
    // byte is then looked up (a space is byte 0x20 -> U+0120, not a code point of its own).
    auto emit = [&](size_t a, size_t b) {
        std::string piece;
        for (size_t k = a; k < b; k++) {
            const uint32_t cp = cps[k];
            unsigned char buf[4];
            int n;
            if (cp < 0x80) { buf[0] = (unsigned char)cp; n = 1; }
            else if (cp < 0x800) { buf[0] = (unsigned char)(0xC0 | (cp >> 6)); buf[1] = (unsigned char)(0x80 | (cp & 0x3F)); n = 2; }
            else if (cp < 0x10000) { buf[0] = (unsigned char)(0xE0 | (cp >> 12)); buf[1] = (unsigned char)(0x80 | ((cp >> 6) & 0x3F)); buf[2] = (unsigned char)(0x80 | (cp & 0x3F)); n = 3; }
            else { buf[0] = (unsigned char)(0xF0 | (cp >> 18)); buf[1] = (unsigned char)(0x80 | ((cp >> 12) & 0x3F)); buf[2] = (unsigned char)(0x80 | ((cp >> 6) & 0x3F)); buf[3] = (unsigned char)(0x80 | (cp & 0x3F)); n = 4; }
            for (int t = 0; t < n; t++) {
                auto it = byteToChar_.find((uint32_t)buf[t]);
                piece += (it != byteToChar_.end()) ? it->second : std::string("?");
            }
        }
        for (int id : encodeChunk(piece)) out.push_back(id);
    };
    while (i < cps.size()) {
        if (classify(cps[i]) == Cls::Space) {
            size_t j = i;
            while (j < cps.size() && classify(cps[j]) == Cls::Space) j++;
            if (j < cps.size() && (j - i) == 1) {
                i = j - 1;  // single space prefixes the next chunk
            } else {
                emit(i, j);
                i = j;
                continue;
            }
        }
        const Cls c = classify(cps[i]);
        size_t j = i;
        if (c == Cls::Space) j = i + 1;  // the prefix space
        if (j < cps.size() && classify(cps[j]) == Cls::Letter) {
            if (j == i) j++;
            while (j < cps.size() && classify(cps[j]) == Cls::Letter) j++;
        } else if (j < cps.size() && classify(cps[j]) == Cls::Digit) {
            j++;
        } else if (j < cps.size()) {
            while (j < cps.size() && classify(cps[j]) == Cls::Punct) j++;
            while (j < cps.size() && (cps[j] == '\n' || cps[j] == '\r')) j++;
        }
        if (j == i) j = i + 1;
        emit(i, j);
        i = j;
    }
    return out;
}
std::vector<int> SaBpe::encodeChunk(const std::string& chunk) const {
    // split into symbols by unicode code point (each byte-mapped char is one symbol)
    std::vector<std::string> syms;
    size_t i = 0;
    while (i < chunk.size()) {
        unsigned char c = (unsigned char)chunk[i];
        size_t len = 1;
        if ((c & 0xE0) == 0xC0) len = 2;
        else if ((c & 0xF0) == 0xE0) len = 3;
        else if ((c & 0xF8) == 0xF0) len = 4;
        syms.push_back(chunk.substr(i, len));
        i += len;
    }
    while (syms.size() > 1) {
        int bestRank = INT32_MAX;
        size_t bestAt = 0;
        for (size_t k = 0; k + 1 < syms.size(); k++) {
            auto it = ranks_.find(syms[k] + " " + syms[k + 1]);
            if (it != ranks_.end() && it->second < bestRank) {
                bestRank = it->second;
                bestAt = k;
            }
        }
        if (bestRank == INT32_MAX) break;
        const std::string left = syms[bestAt], right = syms[bestAt + 1];
        std::vector<std::string> merged;
        merged.reserve(syms.size());
        for (size_t k = 0; k < syms.size();) {
            if (k + 1 < syms.size() && syms[k] == left && syms[k + 1] == right) {
                merged.push_back(left + right);
                k += 2;
            } else {
                merged.push_back(syms[k]);
                k++;
            }
        }
        syms.swap(merged);
    }    std::vector<int> ids;
    for (const auto& s : syms) {
        auto it = vocab_.find(s);
        if (it != vocab_.end()) ids.push_back(it->second);
    }
    return ids;
}

}  // namespace audio
}  // namespace ofc
