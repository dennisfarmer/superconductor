"""Count which chord follows which in analysed music -> server/harmony/evidence.json.

    git clone --depth 1 https://github.com/MarkGotham/When-in-Rome
    python -m tools.build_evidence When-in-Rome

The source is the "When in Rome" meta-corpus: people's Roman-numeral analyses of Bach
chorales, Lieder, piano sonatas and more, CC BY-SA 4.0. Files from collections released for
non-commercial use only (the DCML ones) are left out, and so are Monteverdi and Goudimel,
who wrote before the major-minor harmony this app is about. Only counts are kept.

Every numeral is read with this app's own parser (server/theory/vocab.py), so a chord in
the counts and a chord on the map are the same thing under the same name. A sequence is
broken where the key changes and at anything that can't be read.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

from server.theory.vocab import parse_chord, spec_of

KEY_ID = {"major": "C|major", "minor": "A|minor"}   # numerals mean the same in every key
OUT = Path(__file__).resolve().parent.parent / "server" / "harmony" / "evidence.json"
RESTRICTED = re.compile(r"NC-SA|DCML|\bABC\b|Neuwirth", re.I)
EARLY = re.compile(r"Monteverdi|Goudimel")
KEY = re.compile(r"^([A-Ga-g])[b#-]*:$")
_read: dict[tuple[str, str], str] = {}


def read(mode: str, token: str) -> str:
    """The chord id of a RomanText numeral, "" when it can't be read."""
    k = (mode, token)
    if k not in _read:
        t = re.sub(r"\[.*?\]", "", token).replace("/o", "ø").replace("%", "ø").replace("-", "b")
        t = re.sub(r"([46])/([2-5])", r"\1\2", t)   # V6/5 is V65
        t = re.sub(r"(?<=[IViv])(9|11|13)", "7", t)
        t = re.sub(r"^(Fr|Ger|It)\+?[0-9]*$", r"\g<1>6", t)
        try:
            _read[k] = parse_chord(KEY_ID[mode], t).cid if t[0] in "IViv#bNFGC" else ""
        except (ValueError, KeyError, IndexError):
            _read[k] = ""
    return _read[k]


def sequences(text: str) -> list[tuple[str, list[str]]]:
    """(mode, chord ids) for each stretch in one key; a chord held or repeated counts once."""
    out: list[tuple[str, list[str]]] = []
    mode, now = "", []

    def close() -> None:
        nonlocal now
        if len(now) > 1:
            out.append((mode, now))
        now = []

    for line in text.splitlines():
        if not re.match(r"^m\d+[a-z]?(\s|$)", line) or "=" in line:
            if re.match(r"^m\d+", line) and "var" not in line:
                close()   # "m5-8 = m1-4": music that isn't written out here
            continue
        for tok in line.split()[1:]:
            if KEY.match(tok):
                close()
                mode = "minor" if tok[0].islower() else "major"
            elif re.match(r"^b\d", tok) or set(tok) <= set("|:"):
                continue
            elif mode:
                cid = read(mode, tok)
                if not cid:
                    close()
                elif not now or now[-1] != cid:
                    now.append(cid)
    close()
    return [(m, cadential(m, s)) for m, s in out]


def cadential(mode: str, seq: list[str]) -> list[str]:
    """A tonic six-four that goes to V is the cadential six-four (Cad64); others pass."""
    kid = KEY_ID[mode]
    plain, cad = parse_chord(kid, "I64" if mode == "major" else "i64").cid, parse_chord(kid, "Cad64").cid
    out = list(seq)
    for i, cid in enumerate(seq[:-1]):
        after = spec_of(kid, seq[i + 1])
        if cid == plain and after.func == "D" and after.root_deg == 4 and after.inversion == 0:
            out[i] = cad
    return out


def pieces(root: Path) -> list[tuple[str, list[tuple[str, list[str]]]]]:
    out = []
    for f in sorted(root.glob("Corpus/**/analysis.txt")):
        text = f.read_text(encoding="utf-8", errors="replace")
        head = "\n".join(text.splitlines()[:12])
        if not RESTRICTED.search(head) and not EARLY.search(str(f)):
            out.append((str(f.relative_to(root)), sequences(text)))
    return out


def count(found: list) -> dict:
    """{mode: {"first|second": {third: n}}} over every three neighbours. "^" stands before a
    stretch and "$" after it, so the counts can be read in either direction."""
    counts: dict[str, dict[str, Counter]] = {"major": {}, "minor": {}}
    for _, seqs in found:
        for mode, seq in seqs:
            whole = ["^", *seq, "$"]
            for x, y, z in zip(whole, whole[1:], whole[2:]):
                counts[mode].setdefault(x + "|" + y, Counter())[z] += 1
    return {m: {k: dict(c.most_common()) for k, c in sorted(by.items())} for m, by in counts.items()}


def main() -> None:
    found = pieces(Path(sys.argv[1]))
    counts = count(found)
    moves = {m: sum(n for c in by.values() for z, n in c.items() if z != "$") for m, by in counts.items()}
    doc = {
        "source": "When in Rome (Gotham et al.), https://github.com/MarkGotham/When-in-Rome, CC BY-SA 4.0",
        "pieces": len(found), "moves": moves, "counts": counts,
    }
    OUT.write_text(json.dumps(doc, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"{len(found)} pieces, {moves} moves -> {OUT} ({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
