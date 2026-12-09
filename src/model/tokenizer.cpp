#include "model/tokenizer.h"
#include "model/unicode_ranges.h"

#include <fstream>
#include <sstream>
#include <algorithm>
#include <cstdio>

// ============================================================
//  Minimal JSON helpers (reused pattern from safetensors)
//  Just enough to parse tokenizer.json
// ============================================================

namespace {

void skip_ws(const std::string& s, size_t& i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r'))
        i++;
}

bool parse_string(const std::string& s, size_t& i, std::string& out) {
    if (i >= s.size() || s[i] != '"') return false;
    i++;
    out.clear();
    while (i < s.size() && s[i] != '"') {
        if (s[i] == '\\') {
            i++;
            if (i >= s.size()) return false;
            switch (s[i]) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'n': out += '\n'; break;
                case 't': out += '\t'; break;
                case 'r': out += '\r'; break;
                case 'u': {
                    // Parse \uXXXX
                    if (i + 4 >= s.size()) return false;
                    std::string hex = s.substr(i + 1, 4);
                    i += 4;
                    unsigned codepoint = std::stoul(hex, nullptr, 16);
                    if (codepoint < 0x80) {
                        out += (char)codepoint;
                    } else if (codepoint < 0x800) {
                        out += (char)(0xC0 | (codepoint >> 6));
                        out += (char)(0x80 | (codepoint & 0x3F));
                    } else {
                        out += (char)(0xE0 | (codepoint >> 12));
                        out += (char)(0x80 | ((codepoint >> 6) & 0x3F));
                        out += (char)(0x80 | (codepoint & 0x3F));
                    }
                    break;
                }
                default: out += s[i]; break;
            }
        } else {
            out += s[i];
        }
        i++;
    }
    if (i >= s.size()) return false;
    i++; // closing quote
    return true;
}

bool parse_int(const std::string& s, size_t& i, int& out) {
    skip_ws(s, i);
    if (i >= s.size()) return false;
    bool neg = false;
    if (s[i] == '-') { neg = true; i++; }
    if (i >= s.size() || s[i] < '0' || s[i] > '9') return false;
    int val = 0;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
        val = val * 10 + (s[i] - '0');
        i++;
    }
    out = neg ? -val : val;
    return true;
}

void skip_value(const std::string& s, size_t& i) {
    skip_ws(s, i);
    if (i >= s.size()) return;
    if (s[i] == '"') {
        std::string tmp;
        parse_string(s, i, tmp);
    } else if (s[i] == '{') {
        i++; int d = 1;
        while (i < s.size() && d > 0) {
            if (s[i] == '{') d++;
            else if (s[i] == '}') d--;
            else if (s[i] == '"') { std::string t; parse_string(s, i, t); continue; }
            i++;
        }
    } else if (s[i] == '[') {
        i++; int d = 1;
        while (i < s.size() && d > 0) {
            if (s[i] == '[') d++;
            else if (s[i] == ']') d--;
            else if (s[i] == '"') { std::string t; parse_string(s, i, t); continue; }
            i++;
        }
    } else {
        while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']'
               && s[i] != ' ' && s[i] != '\n' && s[i] != '\r' && s[i] != '\t')
            i++;
    }
}

// Find a key in a JSON object (cursor must be right after '{')
// Advances cursor past the key's value
bool find_key(const std::string& s, size_t& i, const std::string& key) {
    while (true) {
        skip_ws(s, i);
        if (i >= s.size() || s[i] == '}') return false;
        if (s[i] == ',') { i++; continue; }

        std::string k;
        if (!parse_string(s, i, k)) return false;
        skip_ws(s, i);
        if (i >= s.size() || s[i] != ':') return false;
        i++; // skip :
        skip_ws(s, i);

        if (k == key) return true;
        skip_value(s, i);
    }
}

// ============================================================
//  GPT-2 byte-level alphabet
//
//  The vocab never stores raw bytes: each byte is replaced by a printable
//  code point first (space → 'Ġ' U+0120, '\n' → 'Ċ' U+010A). Bytes 33-126,
//  161-172 and 174-255 keep their own code point; the other 68 bytes are
//  assigned U+0100 upwards in byte order.
// ============================================================

std::string utf8_encode(uint32_t cp) {
    std::string s;
    if (cp < 0x80) {
        s += (char)cp;
    } else {  // all code points here are < 0x800
        s += (char)(0xC0 | (cp >> 6));
        s += (char)(0x80 | (cp & 0x3F));
    }
    return s;
}

struct ByteAlphabet {
    std::string to_char[256];                       // byte → UTF-8 of its code point
    std::unordered_map<uint32_t, uint8_t> to_byte;  // code point → byte

    ByteAlphabet() {
        int next = 0;
        for (int b = 0; b < 256; b++) {
            bool keep = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174);
            uint32_t cp = keep ? (uint32_t)b : 256 + next++;
            to_char[b] = utf8_encode(cp);
            to_byte[cp] = (uint8_t)b;
        }
    }
};

const ByteAlphabet& byte_alphabet() {
    static const ByteAlphabet a;
    return a;
}

// Length of the UTF-8 sequence starting with lead byte c
int utf8_len(unsigned char c) {
    if (c < 0x80) return 1;
    if ((c >> 5) == 0x6) return 2;
    if ((c >> 4) == 0xE) return 3;
    if ((c >> 3) == 0x1E) return 4;
    return 1;
}

// ============================================================
//  Pre-tokenizer
//
//  tokenizer.json splits the text with this regex before BPE, and BPE
//  never merges across the pieces:
//
//    (?i:'s|'t|'re|'ve|'m|'ll|'d)            contractions
//    |[^\r\n\p{L}\p{N}]?\p{L}+              a word, with one leading non-letter
//    |\p{N}{1,3}                             numbers, at most 3 digits
//    | ?[^\s\p{L}\p{N}]+[\r\n]*               punctuation runs
//    |\s*[\r\n]+                             whitespace up to a line break
//    |\s+(?!\S)                              whitespace, leaving the last
//                                            space for the next word
//    |\s+
//
//  Matched by hand, alternatives tried in order at each position as a
//  backtracking engine does (HF tokenizers runs it on Oniguruma). \p{L}
//  and \p{N} are the Unicode categories (unicode_ranges.h); \s is
//  White_Space. scripts/check_tokenizer.py compares the pieces with HF's.
// ============================================================

constexpr uint32_t kInvalid = 0xFFFFFFFF;  // byte that isn't valid UTF-8: none of L, N, \s

template <size_t N>
bool in_ranges(const CodepointRange (&r)[N], uint32_t cp) {
    size_t lo = 0, hi = N;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (cp < r[mid].lo) hi = mid;
        else if (cp > r[mid].hi) lo = mid + 1;
        else return true;
    }
    return false;
}

bool is_letter(uint32_t c) { return c != kInvalid && in_ranges(kUnicodeLetters, c); }
bool is_number(uint32_t c) { return c != kInvalid && in_ranges(kUnicodeNumbers, c); }
bool is_space(uint32_t c) {
    return (c >= 0x09 && c <= 0x0D) || c == 0x20 || c == 0x85 || c == 0xA0 || c == 0x1680 ||
           (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F ||
           c == 0x205F || c == 0x3000;
}
bool is_newline(uint32_t c) { return c == '\r' || c == '\n'; }

// Decode UTF-8 into code points, keeping each one's byte offset (offs has one
// extra entry, the text length). An invalid byte becomes kInvalid on its own.
void decode_utf8(const std::string& t, std::vector<uint32_t>& cps, std::vector<size_t>& offs) {
    for (size_t i = 0; i < t.size();) {
        unsigned char c = (unsigned char)t[i];
        int n = utf8_len(c);
        uint32_t cp = n == 1 ? c : c & (0x7F >> n);
        bool ok = (n > 1 || c < 0x80) && i + n <= t.size();
        for (int k = 1; ok && k < n; k++) {
            unsigned char cc = (unsigned char)t[i + k];
            ok = (cc & 0xC0) == 0x80;
            cp = (cp << 6) | (cc & 0x3F);
        }
        if (!ok) { cp = kInvalid; n = 1; }
        cps.push_back(cp);
        offs.push_back(i);
        i += n;
    }
    offs.push_back(t.size());
}

// End (code point index) of the regex match starting at i
size_t pretoken_end(const std::vector<uint32_t>& cp, size_t i) {
    const size_t n = cp.size();
    auto at = [&](size_t k) { return k < n ? cp[k] : kInvalid; };
    auto L = [&](size_t k) { return k < n && is_letter(cp[k]); };
    auto N = [&](size_t k) { return k < n && is_number(cp[k]); };
    auto S = [&](size_t k) { return k < n && is_space(cp[k]); };
    auto P = [&](size_t k) { return k < n && !is_space(cp[k]) && !is_letter(cp[k]) && !is_number(cp[k]); };

    // (?i:'s|'t|'re|'ve|'m|'ll|'d); U+017F (long s) case-folds to s
    if (cp[i] == '\'') {
        auto lower = [&](size_t k) {
            uint32_t c = at(k);
            return c >= 'A' && c <= 'Z' ? c + 32 : c == 0x17F ? (uint32_t)'s' : c;
        };
        uint32_t a = lower(i + 1), b = lower(i + 2);
        if (a == 's' || a == 't') return i + 2;
        if ((a == 'r' || a == 'v') && b == 'e') return i + 3;
        if (a == 'm') return i + 2;
        if (a == 'l' && b == 'l') return i + 3;
        if (a == 'd') return i + 2;
    }

    // [^\r\n\p{L}\p{N}]?\p{L}+
    size_t j = i;
    if (!L(i) && !N(i) && !is_newline(cp[i]) && L(i + 1)) j = i + 1;
    if (L(j)) {
        while (L(j)) j++;
        return j;
    }

    // \p{N}{1,3}
    if (N(i)) {
        j = i;
        while (j < i + 3 && N(j)) j++;
        return j;
    }

    // ' ?[^\s\p{L}\p{N}]+[\r\n]*'
    j = (cp[i] == ' ' && P(i + 1)) ? i + 1 : i;
    if (P(j)) {
        while (P(j)) j++;
        while (j < n && is_newline(cp[j])) j++;
        return j;
    }

    if (S(i)) {
        size_t e = i;
        while (S(e)) e++;
        // \s*[\r\n]+ : \s* backs off to the last line break in the run
        for (size_t k = e; k > i; k--)
            if (is_newline(cp[k - 1])) return k;
        // \s+(?!\S) : the whole run at the end of the text, otherwise all but its last char
        if (e == n) return e;
        if (e - i >= 2) return e - 1;
        return e;  // \s+
    }

    return i + 1;  // not reached: every code point is L, N, \s or punctuation
}

} // anonymous namespace

std::vector<std::string> Tokenizer::pretokenize(const std::string& text) {
    std::vector<uint32_t> cps;
    std::vector<size_t> offs;
    decode_utf8(text, cps, offs);
    std::vector<std::string> pieces;
    for (size_t i = 0; i < cps.size();) {
        size_t e = pretoken_end(cps, i);
        pieces.push_back(text.substr(offs[i], offs[e] - offs[i]));
        i = e;
    }
    return pieces;
}

// ============================================================
//  Tokenizer implementation
// ============================================================

bool Tokenizer::load(const std::string& path) {
    // Read entire file
    std::ifstream f(path);
    if (!f.is_open()) {
        error_ = "Failed to open: " + path;
        return false;
    }
    std::string json((std::istreambuf_iterator<char>(f)),
                      std::istreambuf_iterator<char>());
    f.close();

    // Parse vocab from "model" -> "vocab"
    // tokenizer.json structure (simplified):
    // {
    //   "model": {
    //     "vocab": { "token": id, ... },
    //     "merges": [ "a b", "c d", ... ]
    //   },
    //   "added_tokens": [ { "id": ..., "content": ... }, ... ]
    // }

    size_t i = 0;
    skip_ws(json, i);
    if (json[i] != '{') { error_ = "Expected top-level object"; return false; }
    i++;

    // We need to find "model" and "added_tokens" sections
    // First pass: find model
    size_t saved_i = i;

    if (!find_key(json, i, "model")) {
        error_ = "Could not find 'model' key";
        return false;
    }

    // Now at the model object
    if (json[i] != '{') { error_ = "Expected model object"; return false; }
    i++;

    // Find vocab and merges within model
    size_t model_start = i;

    // Find vocab
    if (!find_key(json, i, "vocab")) {
        error_ = "Could not find 'vocab' in model";
        return false;
    }

    // Parse vocab: { "token": id, "token2": id2, ... }
    if (json[i] != '{') { error_ = "Expected vocab object"; return false; }
    i++;

    while (true) {
        skip_ws(json, i);
        if (i >= json.size() || json[i] == '}') { i++; break; }
        if (json[i] == ',') { i++; continue; }

        std::string token;
        if (!parse_string(json, i, token)) { error_ = "Failed to parse vocab token"; return false; }
        skip_ws(json, i);
        if (json[i] != ':') { error_ = "Expected ':' in vocab"; return false; }
        i++;
        int id;
        if (!parse_int(json, i, id)) { error_ = "Failed to parse vocab id"; return false; }

        token_to_id_[token] = id;
        if (id >= (int)id_to_token_.size()) {
            id_to_token_.resize(id + 1);
        }
        id_to_token_[id] = token;
    }

    printf("  Loaded %zu vocab entries\n", token_to_id_.size());

    // Find merges — go back to model start and search
    i = model_start;
    if (find_key(json, i, "merges")) {
        if (json[i] != '[') { error_ = "Expected merges array"; return false; }
        i++;

        int rank = 0;
        while (true) {
            skip_ws(json, i);
            if (i >= json.size() || json[i] == ']') { i++; break; }
            if (json[i] == ',') { i++; continue; }

            // Two encodings exist: "a b" (older tokenizers) and ["a", "b"]
            // (tokenizers >= 0.20). Byte-level tokens never contain a raw space.
            Merge m;
            if (json[i] == '[') {
                i++;
                skip_ws(json, i);
                if (!parse_string(json, i, m.a)) break;
                skip_ws(json, i);
                if (json[i] == ',') i++;
                skip_ws(json, i);
                if (!parse_string(json, i, m.b)) break;
                skip_ws(json, i);
                if (json[i] == ']') i++;
            } else {
                std::string merge_str;
                if (!parse_string(json, i, merge_str)) break;
                auto space_pos = merge_str.find(' ');
                if (space_pos == std::string::npos) continue;
                m.a = merge_str.substr(0, space_pos);
                m.b = merge_str.substr(space_pos + 1);
            }
            merge_ranks_[m.a + " " + m.b] = rank++;
            merges_.push_back(std::move(m));
        }
        printf("  Loaded %zu merges\n", merges_.size());
    }

    // ignore_merges: a pre-tokenized piece that is a vocab entry is not split by BPE
    i = model_start;
    ignore_merges_ = find_key(json, i, "ignore_merges") && json.compare(i, 4, "true") == 0;

    // Find added_tokens (special tokens like BOS, EOS)
    i = saved_i;
    if (find_key(json, i, "added_tokens")) {
        if (json[i] == '[') {
            i++;
            while (true) {
                skip_ws(json, i);
                if (i >= json.size() || json[i] == ']') { i++; break; }
                if (json[i] == ',') { i++; continue; }

                if (json[i] == '{') {
                    i++;
                    int id = -1;
                    std::string content;
                    // Parse object fields
                    while (true) {
                        skip_ws(json, i);
                        if (i >= json.size() || json[i] == '}') { i++; break; }
                        if (json[i] == ',') { i++; continue; }

                        std::string key;
                        if (!parse_string(json, i, key)) break;
                        skip_ws(json, i);
                        if (json[i] != ':') break;
                        i++;
                        skip_ws(json, i);

                        if (key == "id") {
                            parse_int(json, i, id);
                        } else if (key == "content") {
                            parse_string(json, i, content);
                        } else {
                            skip_value(json, i);
                        }
                    }

                    if (id >= 0 && !content.empty()) {
                        token_to_id_[content] = id;
                        if (id >= (int)id_to_token_.size()) {
                            id_to_token_.resize(id + 1);
                        }
                        id_to_token_[id] = content;

                        if (content == "<|begin_of_text|>") bos_id_ = id;
                        if (content == "<|end_of_text|>") eos_id_ = id;
                    }
                } else {
                    skip_value(json, i);
                }
            }
        }
    }

    printf("  BOS id: %d, EOS id: %d\n", bos_id_, eos_id_);
    printf("  Total vocab size: %d\n", vocab_size());

    return true;
}

// ============================================================
//  BPE encoding
// ============================================================

void Tokenizer::apply_bpe(std::vector<std::string>& tokens) const {
    // Repeatedly find and apply the highest-priority merge
    while (tokens.size() > 1) {
        // Find the merge with the lowest rank (highest priority)
        int best_rank = INT32_MAX;
        int best_idx = -1;

        for (int i = 0; i < (int)tokens.size() - 1; i++) {
            std::string pair = tokens[i] + " " + tokens[i + 1];
            auto it = merge_ranks_.find(pair);
            if (it != merge_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx = i;
            }
        }

        if (best_idx < 0) break;  // no more merges applicable

        // Apply the merge: combine tokens[best_idx] and tokens[best_idx+1]
        tokens[best_idx] = tokens[best_idx] + tokens[best_idx + 1];
        tokens.erase(tokens.begin() + best_idx + 1);
    }
}

std::vector<int> Tokenizer::encode(const std::string& text, bool add_bos) const {
    std::vector<int> ids;

    if (add_bos && bos_id_ >= 0) {
        ids.push_back(bos_id_);
    }

    if (text.empty()) return ids;

    // Split with the pre-tokenizer regex, then run byte-level BPE inside each piece.
    // Each byte is written as its byte-level alphabet character (that is how the
    // vocab spells it). With ignore_merges, a piece that is already a vocab entry
    // is taken whole.
    const ByteAlphabet& alpha = byte_alphabet();
    std::vector<std::string> tokens;
    for (const std::string& piece : pretokenize(text)) {
        std::string whole;
        for (unsigned char c : piece) whole += alpha.to_char[c];
        auto it = token_to_id_.find(whole);
        if (ignore_merges_ && it != token_to_id_.end()) {
            ids.push_back(it->second);
            continue;
        }
        tokens.clear();
        for (unsigned char c : piece) tokens.push_back(alpha.to_char[c]);
        apply_bpe(tokens);
        for (auto& tok : tokens) {
            auto tit = token_to_id_.find(tok);
            if (tit != token_to_id_.end()) {
                ids.push_back(tit->second);
            } else {
                // Unknown token — fall back to its single-byte characters
                for (size_t p = 0; p < tok.size();) {
                    int n = utf8_len((unsigned char)tok[p]);
                    auto bit = token_to_id_.find(tok.substr(p, n));
                    if (bit != token_to_id_.end()) ids.push_back(bit->second);
                    p += n;
                }
            }
        }
    }

    return ids;
}

std::string Tokenizer::decode(const std::vector<int>& ids) const {
    std::string result;
    for (int id : ids) {
        result += decode_token(id);
    }
    return result;
}

std::string Tokenizer::decode_token(int id) const {
    if (id < 0 || id >= (int)id_to_token_.size()) return "";

    const std::string& tok = id_to_token_[id];

    // Skip special tokens in output
    if (!tok.empty() && tok[0] == '<' && tok.back() == '>') {
        return "";
    }

    // Map byte-level alphabet characters back to raw bytes. A multi-byte
    // UTF-8 character can be split across tokens; the bytes reassemble
    // once the caller concatenates (or prints) consecutive tokens.
    const ByteAlphabet& alpha = byte_alphabet();
    std::string bytes;
    for (size_t p = 0; p < tok.size();) {
        unsigned char c = (unsigned char)tok[p];
        int n = utf8_len(c);
        uint32_t cp = (n == 2 && p + 1 < tok.size())
                    ? ((c & 0x1F) << 6) | ((unsigned char)tok[p + 1] & 0x3F)
                    : c;
        auto it = alpha.to_byte.find(cp);
        if (n <= 2 && it != alpha.to_byte.end()) {
            bytes += (char)it->second;
        } else {
            bytes += tok.substr(p, n);
        }
        p += n;
    }
    return bytes;
}
