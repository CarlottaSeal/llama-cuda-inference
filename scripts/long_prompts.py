"""Writes a prompts file of long book excerpts for the batch mode, one per line.

    python scripts/long_prompts.py <text_dir> <out.txt> <tokens> <rows> [new_tokens]

Each line is "new_tokens<TAB>excerpt": `tokens` tokens of text (newlines become spaces), taken
from the books in text_dir (Project Gutenberg .txt) at different offsets. The engine adds BOS.
"""
import sys
from pathlib import Path

from tokenizers import Tokenizer

MODEL = Path(__file__).resolve().parent.parent / "models" / "Llama-3.2-1B" / "tokenizer.json"


def main():
    text_dir, out, n_tok, rows = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    new = int(sys.argv[5]) if len(sys.argv) > 5 else 128
    tok = Tokenizer.from_file(str(MODEL))
    books = []
    for p in sorted(text_dir.glob("*.txt")):
        t = p.read_text(encoding="utf-8")
        t = t[t.find("\n", t.find("*** START OF")) + 1 : t.find("*** END OF")]
        books.append(tok.encode(" ".join(t.split()), add_special_tokens=False).ids)
    lines = []
    for r in range(rows):
        ids = books[r % len(books)]
        start = (r // len(books)) * n_tok
        if start + n_tok > len(ids):
            sys.exit(f"book {r % len(books)} too short for row {r}")
        lines.append(f"{new}\t{tok.decode(ids[start : start + n_tok])}")
    Path(out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out}: {rows} prompts of {n_tok} tokens, {new} new tokens each")


if __name__ == "__main__":
    main()
