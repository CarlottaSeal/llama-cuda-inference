"""Compare the engine's tokenizer with HF `tokenizers` on hand-written and
random strings. Needs `pip install tokenizers`.

    python scripts/check_tokenizer.py <model_dir> <tokenizer_check binary> [num_random]
"""
import random
import subprocess
import sys
import tempfile
from pathlib import Path

from tokenizers import Tokenizer

HAND = [
    "The capital of France is",
    "In 2024, the GPU had 16,384 cores. def fib(n): return",
    "1234567 and 3.14159 and -42 and 1e10",
    "I'm sure they'll say it's fine, we've done what you'd do. I'M SURE IT'S",
    "don't  DON'T 'Twas 'S 'll ' s",
    "  leading spaces and trailing spaces   ",
    "tabs\tand\t\ttabs",
    "line one\nline two\n\nline four\r\nwindows\r\n\r\n",
    "trailing newline\n",
    "\n\n\n",
    "   \n   \n",
    "x = foo(bar, baz)  # comment\n    return x**2 + y[0]",
    "if (a != b && c <= d) { printf(\"%d\\n\", a); }",
    "naïve café résumé façade Ångström",
    "Привет, мир! Это тест.",
    "日本語のテキストと中文的文本，还有标点。",
    "한국어 텍스트",
    "مرحبا بالعالم",
    "emoji 🎉🚀 and 👩‍💻 zwj",
    "fullwidth １２３ digits and ٣٤٥ arabic-indic",
    "Roman Ⅻ and ½ fractions and ² superscript",
    "non breaking em-space　ideographic",
    "...!!!???---___***",
    " !\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~",
    "http://example.com/path?q=1&r=2#frag",
    "CamelCaseIdentifier snake_case_identifier kebab-case-identifier",
    "a",
    " ",
    "'",
    "ſ'ſ 'ſ",
]

ALPHABET = (
    list("abcxyzABCXYZ0123456789") + list(" \t\n\r") + list(".,;:!?'\"-_()[]{}<>/\\@#$%^&*+=|~`")
    + ["é", "ß", "Ω", "ж", "中", "文", "の", "١", "٢", "½", "²", "Ⅻ", "🎉", "👩", "‍", " ",
       " ", "　", "́", "ſ"]
)


def random_cases(n, seed=1234):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        length = rng.randint(1, 40)
        out.append("".join(rng.choice(ALPHABET) for _ in range(length)))
    return out


def main():
    model_dir, binary = Path(sys.argv[1]), str(Path(sys.argv[2]).resolve())
    num_random = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
    cases = HAND + random_cases(num_random)

    hf = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "cases.bin"
        path.write_bytes(b"\0".join(c.encode("utf-8") for c in cases))
        out = subprocess.run([binary, str(model_dir / "tokenizer.json"), str(path)],
                             capture_output=True, check=True).stdout.decode()
    lines = out.splitlines()
    ours = [list(map(int, l.split()[1:])) for l in lines if l.startswith("IDS")]
    pieces = [list(map(int, l.split()[1:])) for l in lines if l.startswith("PIECES")]
    assert len(ours) == len(pieces) == len(cases), f"{len(ours)} results for {len(cases)} cases"

    bad_ids = bad_pieces = 0
    for c, got, got_pieces in zip(cases, ours, pieces):
        want = hf.encode(c).ids
        # HF's pieces as byte lengths of the original substrings (offsets are in characters)
        want_pieces = [len(c[a:b].encode("utf-8")) for _, (a, b) in hf.pre_tokenizer.pre_tokenize_str(c)]
        if got != want:
            bad_ids += 1
            if bad_ids <= 10:
                print(f"IDS MISMATCH {c!r}\n  hf:   {want}\n  ours: {got}")
        if got_pieces != want_pieces:
            bad_pieces += 1
            if bad_pieces <= 10:
                print(f"PIECES MISMATCH {c!r}\n  hf:   {want_pieces}\n  ours: {got_pieces}")
    n = len(cases)
    print(f"ids match: {n - bad_ids}/{n}, pre-tokenizer pieces match: {n - bad_pieces}/{n} "
          f"({len(HAND)} hand-written, {num_random} random)")
    sys.exit(1 if bad_ids or bad_pieces else 0)


if __name__ == "__main__":
    main()
