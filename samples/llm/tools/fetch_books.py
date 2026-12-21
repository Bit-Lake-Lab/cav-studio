#!/usr/bin/env python3
"""Download the public-domain books of samples/llm/books and strip them.

Each book comes from Project Gutenberg as plain text. The script keeps only
the text of the work: it drops the header and the footer that Project
Gutenberg adds around it (and every remaining line that mentions it), turns
line endings into LF, drops the byte-order mark and collapses runs of blank
lines. What remains is the public-domain text alone.

    python3 samples/llm/tools/fetch_books.py            # writes samples/llm/books
"""

from __future__ import annotations

import re
import sys
import urllib.request
from pathlib import Path

# (Gutenberg id, language, file name, author, title, author's death year)
BOOKS = [
    (2000, "es", "cervantes-don-quijote.txt", "Miguel de Cervantes", "Don Quijote", 1616),
    (13507, "es", "quiroga-cuentos-de-amor-de-locura-y-de-muerte.txt", "Horacio Quiroga",
     "Cuentos de amor de locura y de muerte", 1937),
    (17340, "es", "galdos-marianela.txt", "Benito Pérez Galdós", "Marianela", 1920),
    (53552, "es", "becquer-obras-escogidas.txt", "Gustavo Adolfo Bécquer", "Obras escogidas", 1870),
    (55514, "es", "pardo-bazan-cuentos-de-amor.txt", "Emilia Pardo Bazán", "Cuentos de amor", 1921),
    (52894, "es", "dario-azul.txt", "Rubén Darío", "Azul...", 1916),
    (11, "en", "carroll-alice-in-wonderland.txt", "Lewis Carroll",
     "Alice's Adventures in Wonderland", 1898),
    (2591, "en", "grimm-fairy-tales.txt", "Jacob and Wilhelm Grimm", "Grimms' Fairy Tales", 1863),
    (1661, "en", "doyle-adventures-of-sherlock-holmes.txt", "Arthur Conan Doyle",
     "The Adventures of Sherlock Holmes", 1930),
]

START = re.compile(r"^\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG.*$", re.M | re.I)
END = re.compile(r"^\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG.*$", re.M | re.I)


# Paragraphs that belong to the digital edition, not to the work.
EDITION_NOTE = re.compile(
    r"\.htm|archive\.org|Internet\s+Archive|illuminations|^\s*or\s*$", re.I
)
ILLUSTRATION = re.compile(r"^\s*\[(Illustration|Ilustración)", re.I)
TRANSCRIBER = re.compile(r"^\s*(NOTA DE TRANSCRIPCI|TRANSCRIBER.?S NOTE|PREPARER.?S NOTE)", re.I)


def strip(raw: str) -> str:
    text = raw.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    start, end = START.search(text), END.search(text)
    if not start or not end:
        raise ValueError("Gutenberg markers not found")
    body = text[start.end() : end.start()]
    lines = [line.rstrip() for line in body.split("\n") if "gutenberg" not in line.lower()]
    joined = re.sub(r"\[(Illustration|Ilustración)[^\]]*\]", "", "\n".join(lines), flags=re.I)
    paragraphs = re.split(r"\n\s*\n", joined)
    kept: list[str] = []
    skip_next = False
    for para in paragraphs:
        if skip_next:
            skip_next = False
            continue
        if TRANSCRIBER.search(para):
            # The note's heading, then its body in the next paragraph.
            skip_next = not para.strip().count("\n")
            continue
        if EDITION_NOTE.search(para) or ILLUSTRATION.search(para):
            continue
        if para.strip():
            kept.append(para.strip("\n"))
    return "\n\n".join(kept).strip() + "\n"


def main() -> int:
    out = Path(__file__).resolve().parent.parent / "books"
    for gid, lang, name, *_ in BOOKS:
        url = f"https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt"
        with urllib.request.urlopen(url, timeout=120) as r:
            raw = r.read().decode("utf-8")
        target = out / lang / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(strip(raw), encoding="utf-8")
        print(f"{target.relative_to(out.parent)}: {target.stat().st_size:,} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
