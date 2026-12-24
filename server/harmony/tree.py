"""The chord map: planned and typed chords as nodes hanging off a progression.

Two trees grow from the kept chords, one onwards from the last and one back from the first.
A node is one chord with its notes, reached by one path. Paths that begin alike share nodes,
and so share notes: what you hear on the way to one is what you hear on the way to the other.
"""

from __future__ import annotations

from dataclasses import dataclass

from server.harmony import evidence, voices
from server.harmony.evidence import Move
from server.harmony.planner import Phrase, Plan, phrase_of, plans
from server.theory.cadence import cadence
from server.theory.grammar import explain
from server.theory.vocab import ADDED_TONE, QUALITY_INTERVALS, ChordSpec, analyse, key_for, parse_chord, spec_of

# Ids of the backward tree start here, so an id alone says which tree a node is in.
BACK_BASE = 100_000


@dataclass(frozen=True)
class Shape:
    """How big a map is (walker.toml): options in the first column, paths in all, columns."""
    options: int = 8
    paths: int = 12
    depth: int = 4


@dataclass(eq=False)
class Node:
    id: int
    parent: int          # -1: the kept chord a tree grows from
    layer: int
    cid: str
    notes: list[int]
    status: str          # start | plan | typed | grown (planned on from a typed chord)
    move: Move | None = None
    total: float = 0.0   # surprise of the whole path to here, in bits
    rule: str = ""
    cadence: str = ""    # set where a plan closes
    symbol: str = ""     # what was typed


def is_back(node_id: int) -> bool:
    return node_id >= BACK_BASE


def describe_move(key_id: str, a: str, b: str) -> str:
    """The name theory has for a move, or else the plain fact of how often it is seen."""
    name = explain(spec_of(key_id, a), spec_of(key_id, b), key_for(key_id))
    if name:
        return name
    m = evidence.chance(key_id, "", a, b)
    return f"seen {m.seen} times in the corpus; no textbook name" if m.seen else "not found in the corpus"


class Tree:
    """Both trees of one progression. `steps` are its (chord id, notes), in order."""

    def __init__(self, key_id: str, steps: list[tuple[str, list[int]]], shape: Shape):
        self.key_id, self.shape = key_id, shape
        self.cids = [cid for cid, _ in steps]
        self.nodes: dict[int, Node] = {}
        self._next = {False: 1, True: BACK_BASE + 1}
        for back, (cid, notes) in ((False, steps[-1]), (True, steps[0])):
            root = Node(BACK_BASE if back else 0, -1, 0, cid, notes, "start")
            self.nodes[root.id] = root
            self._hang(root, plans(key_id, phrase_of(key_id, self.cids, back), shape.options, shape.paths, shape.depth, back), "plan")

    # ------------------------------------------------------------ reading

    def chain(self, node_id: int) -> list[Node]:
        """The nodes from the kept chord (left out) to this one, in the order they are met."""
        out: list[Node] = []
        n = self.nodes.get(node_id)
        while n is not None and n.layer > 0:
            out.append(n)
            n = self.nodes[n.parent]
        return out[::-1]

    def all(self, back: bool) -> list[Node]:
        return [n for n in self.nodes.values() if is_back(n.id) == back and n.layer > 0]

    # ------------------------------------------------------------ typed chords

    def type_chord(self, parents: list[int], symbol: str, force: bool = False) -> tuple[list[Node], str]:
        """Put a typed chord after (or before) every one of `parents` that it is known to go
        with, and plan on from it. When it goes with none, its nearest other form that does
        stands in. `force` joins it to all of them regardless. Returns the new nodes, and a
        note when another form was used. Raises ValueError with what to tell the composer."""
        c = parse_chord(self.key_id, symbol)
        made = self._join(parents, c, symbol, force)
        note = ""
        if not made:
            for form, form_symbol in other_forms(self.key_id, c):
                made = self._join(parents, form, form_symbol, False)
                if made:
                    note = f"{c.symbol} ({c.rn}) isn't found next to any chord in that column, so {form.symbol} ({form.rn}) was added instead"
                    break
        if not made:
            raise ValueError(f"{c.symbol} ({c.rn}) isn't found next to any chord in that column, in any inversion. "
                             "Tick “force-add typed chords” to add it anyway.")
        best = min(made, key=lambda n: n.total)
        left = self.shape.depth - best.layer
        grown = []
        if left > 0:
            few = (max(2, self.shape.options // 2), max(3, self.shape.paths // 2))
            grown = self._hang(best, plans(self.key_id, self._phrase(best), *few, left, is_back(best.id)), "grown")
        return made + grown, note

    def _join(self, parents: list[int], c: ChordSpec, symbol: str, force: bool) -> list[Node]:
        made: list[Node] = []
        for pid in parents:
            p = self.nodes.get(pid)
            if p is None or p.cid == c.cid:
                continue
            back = is_back(pid)
            a, b = (c.cid, p.cid) if back else (p.cid, c.cid)
            m = evidence.chance(self.key_id, self._before(p), p.cid, c.cid, back)
            if not (force or m.seen or explain(spec_of(self.key_id, a), spec_of(self.key_id, b), key_for(self.key_id))):
                continue
            led = voices.lead(self.key_id, p.cid, p.notes, [c.cid], back)
            if led is not None:
                made.append(self._add(p, m, led[0], "typed", symbol))
        return made

    # ------------------------------------------------------------ building

    def _before(self, n: Node) -> str:
        """The chord met before `n` on its path, kept chords included."""
        if n.layer > 0:
            return self.nodes[n.parent].cid
        if is_back(n.id):
            return self.cids[1] if len(self.cids) > 1 else ""
        return self.cids[-2] if len(self.cids) > 1 else ""

    def _phrase(self, n: Node) -> Phrase:
        back = is_back(n.id)
        p = phrase_of(self.key_id, self.cids, back)
        for m in self.chain(n.id):
            p = p.then(self.key_id, m.cid)
        return p

    def _add(self, parent: Node, move: Move, notes: list[int], status: str, symbol: str = "") -> Node:
        back = is_back(parent.id)
        a, b = (move.cid, parent.cid) if back else (parent.cid, move.cid)
        n = Node(self._next[back], parent.id, parent.layer + 1, move.cid, notes, status, move,
                 parent.total + evidence.bits(move.chance), describe_move(self.key_id, a, b), symbol=symbol)
        self._next[back] += 1
        self.nodes[n.id] = n
        return n

    def _hang(self, root: Node, found: list[Plan], status: str) -> list[Node]:
        """Add plans under `root`, the first of them voiced first. Returns the new nodes."""
        back = is_back(root.id)
        child = {(n.parent, n.cid): n for n in self.nodes.values()}
        made: list[Node] = []
        for plan in found:
            at, todo = root, list(plan.moves)
            while todo and (at.id, todo[0].cid) in child:
                at = child[at.id, todo.pop(0).cid]
            led = voices.lead(self.key_id, at.cid, at.notes, [m.cid for m in todo], back) if todo else []
            if led is None:
                continue
            for m, notes in zip(todo, led):
                at = self._add(at, m, notes, status)
                child[at.parent, at.cid] = at
                made.append(at)
            if plan.kind and not back:
                p = self.nodes[at.parent]
                at.cadence = cadence(key_for(self.key_id), spec_of(self.key_id, p.cid), spec_of(self.key_id, at.cid), at.notes[3] % 12)
        return made


def other_forms(key_id: str, c: ChordSpec) -> list[tuple[ChordSpec, str]]:
    """Other forms of a typed chord, nearest first: its other inversions, then the seventh
    chord on the same root. Each with a symbol that reads back as it."""
    if c.func in ("CAD64", "AUG6"):
        return []
    key = key_for(key_id)
    third_up = (key.degree_pc(c.root_deg + 6) - c.root_pc) % 12
    seventh = {
        "maj": "dom7" if c.func in ("D", "APP") or third_up != 11 else "maj7", "min": "min7",
        "dim": "dim7" if third_up == 9 or c.func == "APP" else "hdim7", "sus4": "7sus4",
    }.get(c.quality)
    turns = 3 if c.quality in ADDED_TONE else len(QUALITY_INTERVALS[c.quality])
    forms = [(c.quality, i) for i in range(turns) if i != c.inversion]
    if seventh:
        forms += sorted(((seventh, i) for i in range(4)), key=lambda f: f[1] != c.inversion)
    out: list[tuple[ChordSpec, str]] = []
    for quality, inversion in forms:
        try:
            symbol = analyse(key_id, c.root_deg, c.root_pc, quality, inversion).symbol
            out.append((parse_chord(key_id, symbol), symbol))
        except ValueError:
            continue
    return out
