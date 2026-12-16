"""Writes a prompts file of book excerpts with mixed lengths and token budgets, for the
chunked prefill measurements: prompt i has LENS[i % len] tokens and BUDGETS[i % len] new
tokens; both lists can be given as comma-separated numbers.

    python scripts/mixed_prompts.py <text_dir> <out.txt> [prompts=24] [lens] [budgets]
"""
import sys
from pathlib import Path

from tokenizers import Tokenizer

MODEL = Path(__file__).resolve().parent.parent / "models" / "Llama-3.2-1B" / "tokenizer.json"
LENS = [1000, 2000, 500, 8000, 1000, 4000]
BUDGETS = [256, 128, 192, 64, 256]


def main():
    text_dir, out = Path(sys.argv[1]), sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 24
    lens = [int(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else LENS
    budgets = [int(x) for x in sys.argv[5].split(",")] if len(sys.argv) > 5 else BUDGETS
    tok = Tokenizer.from_file(str(MODEL))
    books = []
    for p in sorted(text_dir.glob("*.txt")):
        t = p.read_text(encoding="utf-8")
        t = t[t.find("\n", t.find("*** START OF")) + 1 : t.find("*** END OF")]
        books.append(tok.encode(" ".join(t.split()), add_special_tokens=False).ids)
    offset = [0] * len(books)
    lines = []
    for i in range(n):
        b, length = i % len(books), lens[i % len(lens)]
        ids = books[b][offset[b] : offset[b] + length]
        if len(ids) < length:
            sys.exit(f"book {b} too short at prompt {i}")
        offset[b] += length
        lines.append(f"{budgets[i % len(budgets)]}\t{tok.decode(ids)}")
    Path(out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out}: {n} prompts, {sum(lens[i % len(lens)] for i in range(n))} prompt tokens")


if __name__ == "__main__":
    main()
