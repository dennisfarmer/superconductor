"""How often one chord follows another, counted in analysed music.

evidence.json holds the counts: for each pair of neighbouring chords, what came next (see
tools/build_evidence.py). The chance of a move is its share among everything that followed
the same *two* chords, eased towards its share after the last chord alone where that pair is
rare. Read in the other direction, the same counts say what usually comes before.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from server.theory.vocab import ADDED_BASE, ChordSpec, has_spec, is_extended, key_for, parse_chord, spec_of, vocab_for

EDGES = ("^", "$")     # in the counts: nothing before this, nothing after this
MIN_SEEN = 3           # a move seen fewer times is not suggested: it may be a slip in an analysis
MIN_CHORD = 40         # nor is a chord this rare
EASE = 12              # how many sightings of a pair weigh as much as the share after one chord
ADDED_SHARE = 0.15     # add9, add11 and 6 chords aren't in the counts. When they are switched on,
                       # each plain triad is taken to have one of them in its place this often


@dataclass(frozen=True)
class Move:
    """A chord that comes next (or, going back, before). `chance`: its share in context.
    `seen` of `of`: how often it came straight after that one chord."""
    cid: str
    chance: float
    seen: int
    of: int


class Counts:
    """One mode, read in one direction."""

    def __init__(self, mode: str, backward: bool):
        self.after: dict[str, Counter] = defaultdict(Counter)
        self.after_two: dict[tuple[str, str], Counter] = defaultdict(Counter)
        self.uses: Counter = Counter()
        for pair, thirds in document()["counts"][mode].items():
            x, a = pair.split("|")
            for b, n in thirds.items():
                before, then = (b, x) if backward else (x, b)
                if then not in EDGES:
                    self.after[a][then] += n
                    self.after_two[before, a][then] += n
                    self.uses[then] += n


@lru_cache(maxsize=None)
def document() -> dict:
    return json.loads((Path(__file__).parent / "evidence.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def counts(mode: str, backward: bool) -> Counts:
    return Counts(mode, backward)


def source() -> str:
    d = document()
    return f"{sum(d['moves'].values()):,} chord changes in {d['pieces']} pieces, from {d['source']}"


def known(key_id: str, cid: str) -> bool:
    """Can this chord be used in this key? One the vocabulary lacks (vi⁶) is read from its
    numeral and added. Left out: a six-four that isn't cadential, which has no name of its own
    ("I⁶₄*"), and I/V or IV/V, which analysts write in passing key changes: that is just V or I."""
    if has_spec(key_id, cid):
        return True
    if "*" in cid or ("/" in cid and not cid.startswith(("V", "vii"))):
        return False
    try:
        return parse_chord(key_id, cid).cid == cid
    except (ValueError, KeyError, IndexError):
        return False


@lru_cache(maxsize=4096)
def stand_in(key_id: str, cid: str, backward: bool = False) -> str:
    """The chord whose counts speak for `cid`: itself, or for one hardly seen in the corpus
    (typed in, or with an added note) the nearest that is, by function, root and shape."""
    mode = key_for(key_id).mode
    c = counts(mode, backward)
    if sum(c.after[cid].values()) >= MIN_CHORD or not has_spec(key_id, cid):
        return cid
    s = spec_of(key_id, cid)
    triad = ADDED_BASE.get(s.quality, s.quality)

    def likeness(o: ChordSpec) -> tuple:
        return (o.root_pc == s.root_pc and o.func == s.func, o.func == s.func, o.target_pc == s.target_pc,
                o.root_pc == s.root_pc, o.quality == triad, o.inversion == s.inversion, c.uses[o.cid])

    return max((spec_of(key_id, o) for o, n in c.uses.items() if n >= MIN_CHORD and known(key_id, o)), key=likeness).cid


def chance(key_id: str, before: str, cid: str, then: str, backward: bool = False) -> Move:
    """How likely `then` is after `cid`, itself after `before` ("" when nothing was)."""
    c = counts(key_for(key_id).mode, backward)
    here = stand_in(key_id, cid, backward)
    pair = (stand_in(key_id, before, backward) if before else EDGES[backward], here)
    one, two = c.after[here], c.after_two.get(pair, Counter())
    of, in_pair = sum(one.values()), sum(two.values())
    share = one[then] / of if of else 0.0
    return Move(then, (two[then] + EASE * share) / (in_pair + EASE), one[then], of)


@lru_cache(maxsize=65536)
def moves(key_id: str, before: str, cid: str, backward: bool = False) -> tuple[Move, ...]:
    """Every chord worth suggesting after `cid`, likeliest first."""
    c = counts(key_for(key_id).mode, backward)
    out: list[Move] = []
    for then, n in c.after[stand_in(key_id, cid, backward)].items():
        if n < MIN_SEEN or c.uses[then] < MIN_CHORD or then == cid or not known(key_id, then):
            continue
        m = chance(key_id, before, cid, then, backward)
        added = added_forms(key_id, then) if is_extended(key_id) else ()
        if added:
            out += [Move(a, m.chance * ADDED_SHARE / len(added), m.seen, m.of) for a in added if a != cid]
            m = Move(then, m.chance * (1 - ADDED_SHARE), m.seen, m.of)
        out.append(m)
    return tuple(sorted(out, key=lambda m: -m.chance))


@lru_cache(maxsize=None)
def added_forms(key_id: str, cid: str) -> tuple[str, ...]:
    """The add9 / add11 / 6 forms of a plain triad that this key's vocabulary has."""
    s = spec_of(key_id, cid)
    return tuple(o.cid for o in vocab_for(key_id)
                 if ADDED_BASE.get(o.quality) == s.quality and o.root_pc == s.root_pc and o.func == s.func
                 and o.inversion == s.inversion)


def chance_of(key_id: str, before: str, cid: str, then: str, backward: bool = False) -> Move:
    """`then` as `moves` lists it, or with whatever little the counts say when it doesn't."""
    for m in moves(key_id, before, cid, backward):
        if m.cid == then:
            return m
    return chance(key_id, before, cid, then, backward)


def bits(share: float) -> float:
    """Surprise: 1 bit for a 50% move, 2 for 25%, and so on."""
    return -math.log2(max(share, 1e-4))
