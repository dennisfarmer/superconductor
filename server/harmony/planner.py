"""Which chords: the options after a chord, and where each one leads.

A plan is a phrase that arrives somewhere. Going forward it ends in a cadence; going back it
starts on the tonic. Among all the ways to do that within `depth` chords, `Planner.ways`
finds the likeliest exactly, by working back from the goal (dynamic programming), so no good
path is lost to an early cut. Likelihood comes only from evidence.py.

What makes an arrival a cadence, and not just V going to I in passing:
  * the phrase, counted from its beginning, has at least four chords;
  * an authentic, half or deceptive cadence has a pre-dominant somewhere before it
    (tonic, pre-dominant, dominant, tonic is the shape of a phrase).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

from server.harmony import evidence
from server.harmony.evidence import Move
from server.theory.cadence import CADENCE_NAMES, cadence
from server.theory.vocab import ChordSpec, key_for, spec_of

PHRASE = 4        # chords in the shortest phrase that can close
RARE = 0.01       # a plan doesn't go through a move less likely than this
KIND = {"PAC": "authentic", "IAC": "authentic", "HC": "half", "PHC": "half", "PC": "plagal", "DC": "deceptive"}
FULL, SHORT = "full phrase", "short phrase"   # going back: with a pre-dominant on the way, or without
ENDS = ("authentic", FULL)                    # nothing carries on past these
assert set(KIND) == set(CADENCE_NAMES)


def is_predominant(c: ChordSpec) -> bool:
    """A six-four isn't one: IV⁶₄ only decorates the tonic around it."""
    return c.inversion != 2 and (c.func in ("PD", "NEAP", "AUG6") or (c.func == "APP" and c.target_deg == 4))


@dataclass(frozen=True)
class Plan:
    """The chords after the one we stand on, and the kind of close they reach."""
    moves: tuple[Move, ...]
    kind: str

    @property
    def cids(self) -> tuple[str, ...]:
        return tuple(m.cid for m in self.moves)

    @property
    def surprise(self) -> float:
        """Bits per chord: how unexpected the plan is on average (1 bit: a 50% move)."""
        return sum(-math.log2(m.chance) for m in self.moves) / len(self.moves)


@dataclass(frozen=True)
class Phrase:
    """Where we stand: the last two chords, and what the phrase has had so far."""
    before: str
    here: str
    predominant: bool
    length: int

    def then(self, key_id: str, cid: str) -> Phrase:
        return Phrase(self.here, cid, self.predominant or is_predominant(spec_of(key_id, cid)), min(PHRASE, self.length + 1))


def phrase_of(key_id: str, cids: list[str], backward: bool = False) -> Phrase:
    """The phrase a progression ends in the middle of: what follows its last full close. Going
    back, the progression is read from its first chord on, and all of it counts."""
    key = key_for(key_id)
    path = list(cids)
    if not backward:
        for i in range(len(path) - 1, 0, -1):
            if KIND.get(cadence(key, spec_of(key_id, path[i - 1]), spec_of(key_id, path[i]))) in ("authentic", "plagal"):
                path = path[i:]
                break
    else:
        path = path[:2][::-1]
    specs = [spec_of(key_id, c) for c in path]
    return Phrase(path[-2] if len(path) > 1 else "", path[-1], any(is_predominant(c) for c in specs), min(PHRASE, len(path)))


class Planner:
    def __init__(self, key_id: str, backward: bool):
        self.key_id = key_id
        self.key = key_for(key_id)
        self.backward = backward
        self.ways = lru_cache(maxsize=200_000)(self._ways)

    def closes(self, p: Phrase, cid: str) -> str:
        """The kind of arrival if the phrase `p` goes to `cid` and stops there ("" for none)."""
        a, b = spec_of(self.key_id, p.here), spec_of(self.key_id, cid)
        if self.backward:
            opens = b.func == "T" and b.root_deg == 0 and b.inversion == 0 and b.family != "mixture"
            return "" if not opens else FULL if p.predominant else SHORT
        kind = KIND.get(cadence(self.key, a, b), "")
        if p.length + 1 < PHRASE or (kind != "plagal" and not p.predominant):
            return ""
        return kind

    def _ways(self, p: Phrase, left: int) -> dict[tuple[str, int], tuple[float, str]]:
        """{(kind, chords used): (bits, the first of them)}: the likeliest way to reach each
        kind of close in exactly that many more chords, up to `left`."""
        best: dict[tuple[str, int], tuple[float, str]] = {}
        for m in evidence.moves(self.key_id, p.before, p.here, self.backward):
            if m.chance < RARE:
                break
            bits = -math.log2(m.chance)
            kind = self.closes(p, m.cid)
            found = {(kind, 1): bits} if kind else {}
            if left > 1 and kind not in ENDS:
                for (k, n), (more, _) in self.ways(p.then(self.key_id, m.cid), left - 1).items():
                    found[k, n + 1] = bits + more
            for goal, b in found.items():
                if goal not in best or b < best[goal][0]:
                    best[goal] = (b, m.cid)
        return best

    def plan(self, p: Phrase, goal: tuple[str, int], left: int) -> tuple[Move, ...]:
        """The moves of the likeliest way to `goal`."""
        kind, n = goal
        cid = self.ways(p, left)[goal][1]
        step = evidence.chance_of(self.key_id, p.before, p.here, cid, self.backward)
        return (step,) if n == 1 else (step, *self.plan(p.then(self.key_id, cid), (kind, n - 1), left - 1))

    def after(self, p: Phrase, first: Move, left: int) -> list[Plan]:
        """The best plan of each kind that begins with `first`, least surprising first (going
        back, a full phrase before a short one)."""
        plans: dict[str, Plan] = {}
        kind = self.closes(p, first.cid)
        if kind:
            plans[kind] = Plan((first,), kind)
        if left > 1 and kind not in ENDS:
            q = p.then(self.key_id, first.cid)
            for goal in self.ways(q, left - 1):
                plan = Plan((first, *self.plan(q, goal, left - 1)), goal[0])
                if goal[0] not in plans or plan.surprise < plans[goal[0]].surprise:
                    plans[goal[0]] = plan
        return sorted(plans.values(), key=lambda x: (x.kind == SHORT, x.surprise))


@lru_cache(maxsize=64)
def planner(key_id: str, backward: bool) -> Planner:
    return Planner(key_id, backward)


def options(key_id: str, p: Phrase, count: int, backward: bool = False) -> list[Move]:
    """The likeliest next chords, one per harmony: V and V⁶ are the same choice, so only the
    more usual inversion is shown. V and V⁷ are two."""
    out: list[Move] = []
    seen: set[str] = set()
    for m in evidence.moves(key_id, p.before, p.here, backward):
        harmony = spec_of(key_id, m.cid).harmony
        if harmony not in seen:
            seen.add(harmony)
            out.append(m)
    return out[:count]


def plans(key_id: str, p: Phrase, count: int, paths: int, depth: int, backward: bool = False) -> list[Plan]:
    """The map's paths: every option with its best plan, then the next best plans to other
    kinds of close until there are `paths`. An option that can't close in time stands alone."""
    pl = planner(key_id, backward)
    first: list[Plan] = []
    more: list[Plan] = []
    for m in options(key_id, p, count, backward):
        found = pl.after(p, m, depth)
        first.append(found[0] if found else Plan((m,), ""))
        more += found[1:]
    return first + sorted(more, key=lambda x: (x.kind == SHORT, x.surprise))[:max(0, paths - len(first))]


def swaps(key_id: str, cids: list[str], i: int, count: int) -> list[str]:
    """What could stand in place of chord `i`: chords that fit between its neighbours, by how
    likely the way in and the way out are together. One per harmony."""
    here = cids[i]
    before2, before = (cids[i - 2] if i > 1 else ""), (cids[i - 1] if i > 0 else "")
    after, after2 = (cids[i + 1] if i + 1 < len(cids) else ""), (cids[i + 2] if i + 2 < len(cids) else "")
    if before:
        ways = [(m.cid, m.chance) for m in evidence.moves(key_id, before2, before)]
        if after:
            ways = [(c, p * evidence.chance(key_id, before, c, after).chance) for c, p in ways if c != after]
    elif after:
        ways = [(m.cid, m.chance) for m in evidence.moves(key_id, after2, after, True)]
    else:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for cid, p in sorted(ways, key=lambda w: -w[1]):
        harmony = spec_of(key_id, cid).harmony
        if p > 0 and cid != here and harmony not in seen:
            seen.add(harmony)
            out.append(cid)
    return out[:count]
