// Tokenizer check against HF ids.
//
//   tokenizer_check <tokenizer.json>             built-in cases, expected ids from HF
//   tokenizer_check <tokenizer.json> <cases>     prints "IDS ..." and "PIECES ..." (byte
//                                                length of each pre-tokenizer piece)
//                                                per case; cases are
//                                                UTF-8 strings separated by '\0'
//                                                (scripts/check_tokenizer.py)

#include "model/tokenizer.h"

#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

struct Case {
    const char* text;
    std::vector<int> ids;  // from HF tokenizers 0.23 with the Llama-3.2-1B tokenizer.json, BOS included
};

static const std::vector<Case> kCases = {
    {"The capital of France is",
     {128000, 791, 6864, 315, 9822, 374}},
    {"In 2024, the GPU had 16,384 cores. def fib(n): return",
     {128000, 644, 220, 2366, 19, 11, 279, 23501, 1047, 220, 845, 11, 12910, 36804, 13, 711, 16178, 1471, 1680, 471}},
    {"1234567 and 3.14159 and -42 and 1e10",
     {128000, 4513, 10961, 22, 323, 220, 18, 13, 9335, 2946, 323, 482, 2983, 323, 220, 16, 68, 605}},
    {"I'm sure they'll say it's fine, we've done what you'd do. I'M SURE IT'S",
     {128000, 40, 2846, 2771, 814, 3358, 2019, 433, 596, 7060, 11, 584, 3077, 2884, 1148, 499, 4265, 656, 13, 358, 28703, 328, 4622, 8871, 13575}},
    {"  leading spaces and trailing spaces   ",
     {128000, 220, 6522, 12908, 323, 28848, 12908, 262}},
    {"tabs\tand\t\ttabs",
     {128000, 32093, 53577, 197, 3324, 3518}},
    {"line one\nline two\n\nline four\r\nwindows\r\n\r\n",
     {128000, 1074, 832, 198, 1074, 1403, 271, 1074, 3116, 319, 28176, 881}},
    {"   \n   \n",
     {128000, 5996, 5996}},
    {"na\xC3\xAFve caf\xC3\xA9 r\xC3\xA9sum\xC3\xA9 fa\xC3\xA7" "ade \xC3\x85ngstr\xC3\xB6m",
     {128000, 3458, 38672, 588, 53050, 9517, 1264, 978, 95972, 1037, 80352, 983, 496, 86684}},
    {"\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E\xE3\x81\xAE\xE3\x83\x86\xE3\x82\xAD\xE3\x82\xB9\xE3\x83\x88\xE3\x81\xA8\xE4\xB8\xAD\xE6\x96\x87\xE7\x9A\x84\xE6\x96\x87\xE6\x9C\xAC\xEF\xBC\x8C\xE8\xBF\x98\xE6\x9C\x89\xE6\xA0\x87\xE7\x82\xB9\xE3\x80\x82",
     {128000, 102433, 102158, 16144, 57933, 62903, 71634, 19732, 108891, 9554, 17161, 22656, 110235, 19361, 31944, 28542, 1811}},
    {"emoji \xF0\x9F\x8E\x89\xF0\x9F\x9A\x80 and \xF0\x9F\x91\xA9\xE2\x80\x8D\xF0\x9F\x92\xBB zwj",
     {128000, 38623, 11410, 236, 231, 9468, 248, 222, 323, 62904, 102, 102470, 93273, 119, 25398, 73}},
    {"fullwidth \xEF\xBC\x91\xEF\xBC\x92\xEF\xBC\x93 digits and \xD9\xA3\xD9\xA4\xD9\xA5 arabic-indic",
     {128000, 9054, 3175, 220, 20713, 25963, 34617, 19016, 323, 220, 117413, 124079, 124043, 52412, 292, 18251, 292}},
    {"Roman \xE2\x85\xAB and \xC2\xBD fractions and \xC2\xB2 superscript",
     {128000, 62080, 220, 71567, 104, 323, 220, 27154, 65995, 323, 220, 30556, 52790, 1250}},
    {"non\xC2\xA0" "breaking\xE2\x80\x83" "em-space\xE3\x80\x80ideographic",
     {128000, 6414, 4194, 37757, 116503, 336, 29047, 23249, 95107}},
    {"http://example.com/path?q=1&r=2#frag",
     {128000, 1277, 1129, 8858, 916, 52076, 44882, 28, 16, 61717, 28, 17, 2, 34298}},
    {"\xC5\xBF'\xC5\xBF '\xC5\xBF",
     {128000, 129, 123, 6, 129, 123, 364, 129, 123}},
};

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <tokenizer.json> [cases]\n", argv[0]);
        return 2;
    }
    Tokenizer tok;
    if (!tok.load(argv[1])) {
        fprintf(stderr, "load failed: %s\n", tok.error().c_str());
        return 2;
    }

    if (argc > 2) {
        std::ifstream f(argv[2], std::ios::binary);
        std::string all((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        size_t start = 0;
        while (true) {
            size_t end = all.find('\0', start);
            std::string text = all.substr(start, end == std::string::npos ? std::string::npos : end - start);
            printf("IDS");
            for (int id : tok.encode(text)) printf(" %d", id);
            printf("\n");
            printf("PIECES");  // byte length of each pre-tokenizer piece
            for (const auto& p : Tokenizer::pretokenize(text)) printf(" %zu", p.size());
            printf("\n");
            if (end == std::string::npos) break;
            start = end + 1;
        }
        return 0;
    }

    int bad = 0;
    for (const auto& c : kCases) {
        if (tok.encode(c.text) != c.ids) {
            fprintf(stderr, "MISMATCH: \"%s\"\n", c.text);
            bad++;
        }
    }
    printf("%zu/%zu built-in cases match HF\n", kCases.size() - bad, kCases.size());
    return bad ? 1 : 0;
}
