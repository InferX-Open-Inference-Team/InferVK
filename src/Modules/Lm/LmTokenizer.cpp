// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 InferX Open Inference Team
// InferVK - see LICENSE at the repository root. No warranty.
#include "LmTokenizer.hpp"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstring>

#ifdef _WIN32
#include <windows.h>
#endif

namespace ofc {
namespace lm {

namespace {

void buildByteTable(std::unordered_map<uint32_t, std::string>& b2c, std::unordered_map<uint32_t, uint32_t>& c2b) {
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

bool LmTokenizer::load(const GgufFile& g, std::string& err) {
    const GgufMeta* toks = g.meta("tokenizer.ggml.tokens");
    if (!toks || !toks->isArray()) {
        err = "GGUF has no tokenizer.ggml.tokens array";
        return false;
    }
    const std::string model = g.getStr("tokenizer.ggml.model");
    if (model == "llama") {
        spm_ = true;
        addSpacePrefix_ = g.getU64("tokenizer.ggml.add_space_prefix", 1) != 0;
        if (const GgufMeta* sc = g.meta("tokenizer.ggml.scores")) {
            scores_.resize(sc->fs.size());
            for (size_t i = 0; i < sc->fs.size(); i++) scores_[i] = (float)sc->fs[i];
        }
        if (scores_.empty()) {
            err = "SentencePiece vocabulary has no tokenizer.ggml.scores";
            return false;
        }
    } else if (model != "gpt2" && model != "qwen2") {
        err = "tokenizer model '" + model + "' is not supported (byte-level BPE or SentencePiece only)";
        return false;
    }
    buildByteTable(byteToChar_, charToByte_);
    tokens_ = toks->strs;
    vocab_.reserve(tokens_.size() * 2);
    for (size_t i = 0; i < tokens_.size(); i++) vocab_.emplace(tokens_[i], (int)i);
    const GgufMeta* merges = g.meta("tokenizer.ggml.merges");
    if (merges && merges->isArray()) {
        ranks_.reserve(merges->strs.size() * 2);
        for (size_t i = 0; i < merges->strs.size(); i++) ranks_.emplace(merges->strs[i], (int)i);
    }
    if (ranks_.empty() && !spm_) {
        err = "GGUF has no tokenizer.ggml.merges";
        return false;
    }
    eosId = (int)g.getU64("tokenizer.ggml.eos_token_id", 0);
    bosId = (int)g.getU64("tokenizer.ggml.bos_token_id", 0);
    imEndId = idOf("<|im_end|>");
    specials_.clear();
    if (const GgufMeta* tt = g.meta("tokenizer.ggml.token_type")) {
        const size_t n = std::min(tt->u64s.size(), tokens_.size());
        for (size_t i = 0; i < n; i++)
            if (tt->u64s[i] == 3 && !tokens_[i].empty()) specials_.push_back({tokens_[i], (int)i});
        std::sort(specials_.begin(), specials_.end(),
                  [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
    }
    return true;
}

std::vector<int> LmTokenizer::encodeSpecial(const std::string& text) const {
    if (specials_.empty()) return encode(text);
    std::vector<int> out;
    std::string pending;
    size_t at = 0;
    auto flush = [&]() {
        if (pending.empty()) return;
        std::vector<int> c = encode(pending);
        out.insert(out.end(), c.begin(), c.end());
        pending.clear();
    };
    while (at < text.size()) {
        const std::pair<std::string, int>* hit = nullptr;
        for (const auto& s : specials_)
            if (text.compare(at, s.first.size(), s.first) == 0) {
                hit = &s;
                break;
            }
        if (hit) {
            flush();
            out.push_back(hit->second);
            at += hit->first.size();
        } else {
            pending.push_back(text[at++]);
        }
    }
    flush();
    return out;
}

int LmTokenizer::find(const std::string& piece) const {
    auto it = vocab_.find(piece);
    return it == vocab_.end() ? -1 : it->second;
}

int LmTokenizer::idOf(const char* piece) const { return find(piece); }

std::vector<int> LmTokenizer::encode(const std::string& text) const {
    if (spm_) return encodeSpm(text);
    const std::vector<uint32_t> cps = utf8Decode(text);
    std::vector<int> out;
    size_t i = 0;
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
                i = j - 1;
            } else {
                emit(i, j);
                i = j;
                continue;
            }
        }
        const Cls c = classify(cps[i]);
        size_t j = i;
        if (c == Cls::Space) j = i + 1;
        if (j < cps.size() && classify(cps[j]) == Cls::Letter) {
            if (j == i) j++;
            while (j < cps.size() && classify(cps[j]) == Cls::Letter) j++;
        } else if (j < cps.size() && classify(cps[j]) == Cls::Digit) {
            while (j < cps.size() && classify(cps[j]) == Cls::Digit) j++;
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

std::vector<int> LmTokenizer::encodeSpm(const std::string& text) const {
    std::string src = addSpacePrefix_ ? (" " + text) : text;
    std::string u;
    for (char c : src) {
        if (c == ' ') u += "\xE2\x96\x81";
        else u.push_back(c);
    }
    std::vector<std::string> syms;
    for (size_t i = 0; i < u.size();) {
        unsigned char c = (unsigned char)u[i];
        size_t len = 1;
        if ((c & 0xE0) == 0xC0) len = 2;
        else if ((c & 0xF0) == 0xE0) len = 3;
        else if ((c & 0xF8) == 0xF0) len = 4;
        if (i + len > u.size()) len = 1;
        syms.push_back(u.substr(i, len));
        i += len;
    }
    while (syms.size() > 1) {
        float best = -1e30f;
        size_t at = 0;
        bool found = false;
        for (size_t k = 0; k + 1 < syms.size(); k++) {
            auto it = vocab_.find(syms[k] + syms[k + 1]);
            if (it == vocab_.end()) continue;
            const float sc = scores_[(size_t)it->second];
            if (!found || sc > best) {
                best = sc;
                at = k;
                found = true;
            }
        }
        if (!found) break;
        syms[at] += syms[at + 1];
        syms.erase(syms.begin() + (long)at + 1);
    }
    std::vector<int> ids;
    for (const std::string& s : syms) {
        auto it = vocab_.find(s);
        if (it != vocab_.end()) {
            ids.push_back(it->second);
            continue;
        }
        for (unsigned char b : s) {
            char hex[16];
            std::snprintf(hex, sizeof hex, "<0x%02X>", b);
            auto bit = vocab_.find(hex);
            if (bit != vocab_.end()) ids.push_back(bit->second);
        }
    }
    return ids;
}

std::vector<int> LmTokenizer::encodeChunk(const std::string& chunk) const {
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
            if (it != ranks_.end() && it->second < bestRank && vocab_.count(syms[k] + syms[k + 1])) {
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
    }
    std::vector<int> ids;
    for (const auto& s : syms) {
        auto it = vocab_.find(s);
        if (it != vocab_.end()) ids.push_back(it->second);
    }
    return ids;
}

std::string LmTokenizer::decodeOne(int id) const {
    if (id < 0 || id >= (int)tokens_.size()) return std::string();
    const std::string& s = tokens_[id];
    if (s.size() == 6 && s[0] == '<' && s[1] == '0' && s[2] == 'x' && s[5] == '>') {
        const int hi = std::isdigit((unsigned char)s[3]) ? s[3] - '0' : (std::toupper((unsigned char)s[3]) - 'A' + 10);
        const int lo = std::isdigit((unsigned char)s[4]) ? s[4] - '0' : (std::toupper((unsigned char)s[4]) - 'A' + 10);
        if (hi >= 0 && hi < 16 && lo >= 0 && lo < 16) return std::string(1, (char)((hi << 4) | lo));
    }
    if (s.size() > 1 && s.front() == '<' && s.back() == '>') return std::string();
    if (spm_) {
        std::string out;
        for (size_t i = 0; i < s.size();) {
            if (i + 2 < s.size() && (unsigned char)s[i] == 0xE2 && (unsigned char)s[i + 1] == 0x96 &&
                (unsigned char)s[i + 2] == 0x81) {
                out.push_back(' ');
                i += 3;
            } else {
                out.push_back(s[i]);
                i++;
            }
        }
        return out;
    }
    std::string out;
    size_t i = 0;
    while (i < s.size()) {
        unsigned char c = (unsigned char)s[i];
        uint32_t cp;
        int extra;
        if (c < 0x80) { cp = c; extra = 0; }
        else if ((c & 0xE0) == 0xC0) { cp = c & 0x1F; extra = 1; }
        else if ((c & 0xF0) == 0xE0) { cp = c & 0x0F; extra = 2; }
        else if ((c & 0xF8) == 0xF0) { cp = c & 0x07; extra = 3; }
        else { return out; }
        i++;
        for (int k = 0; k < extra && i < s.size(); k++, i++) cp = (cp << 6) | ((unsigned char)s[i] & 0x3F);
        auto it = charToByte_.find(cp);
        if (it == charToByte_.end()) {
            out.append(s, i - 1 - extra, (size_t)extra + 1);
            continue;
        }
        out.push_back((char)it->second);
    }
    return out;
}

std::string LmTokenizer::decode(const std::vector<int>& ids) const {
    std::string out;
    for (int id : ids) out += decodeOne(id);
    return out;
}

}  // namespace lm
}  // namespace ofc
