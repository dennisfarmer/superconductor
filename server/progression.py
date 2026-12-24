"""The kept chords, and every way to change them.

A `Step` holds only what was chosen: the chord and its notes. What can be worked out from the
chords (the name of each move, cadences, what could stand in its place) is worked out when it
is shown, so an edit can't leave it out of date.

Each edit takes a list of steps and returns a new one. ValueError carries a message for the
composer.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from server.harmony import planner, voices
from server.harmony.tree import Node, Tree, is_back
from server.theory.cadence import STOPS_ON_V, cadence
from server.theory.pitch import iabs, signed
from server.theory.transpose import transpose_chord
from server.theory.vocab import ChordSpec, has_spec, key_for, parse_chord, spec_of
from server.theory.voicing import home_voicing, voicings_for


@dataclass(eq=False)
class Alt:
    """A chord offered beside a kept one."""
    cid: str
    symbol: str = ""     # set for a chord that was typed
    kept: bool = False   # it stood here before, so it stays on offer


@dataclass(eq=False)
class Step:
    cid: str
    notes: list[int]
    symbol: str = ""     # set when the composer typed the chord
    alts: list[Alt] = field(default_factory=list)   # typed, or swapped out; the rest is worked out


Steps = list[Step]


# ---------------------------------------------------------------- reading

def cadences(key_id: str, steps: Steps) -> list[str]:
    """The cadence each step makes ("" for none). V is a half cadence only as the last chord:
    anywhere else the phrase goes on through it."""
    key = key_for(key_id)
    out = [""] * len(steps)
    for i in range(1, len(steps)):
        kind = cadence(key, spec_of(key_id, steps[i - 1].cid), spec_of(key_id, steps[i].cid), steps[i].notes[3] % 12)
        out[i] = "" if kind in STOPS_ON_V and i < len(steps) - 1 else kind
    return out


def offers(key_id: str, steps: Steps, i: int, count: int) -> list[Alt]:
    """What can take the place of step `i`: what was typed or swapped out there, then the
    chords that fit best between its neighbours."""
    own = [a for a in steps[i].alts if (a.symbol or a.kept) and has_spec(key_id, a.cid) and a.cid != steps[i].cid]
    taken = {a.cid for a in own}
    return own + [Alt(c) for c in planner.swaps(key_id, [s.cid for s in steps], i, count) if c not in taken]


def voice_at(key_id: str, steps: Steps, i: int, cid: str) -> list[int]:
    """Notes for chord `cid` standing at `i`: led from the chord before, or into the one after."""
    if i > 0:
        led = voices.lead(key_id, steps[i - 1].cid, steps[i - 1].notes, [cid])
    elif len(steps) > 1:
        led = voices.lead(key_id, steps[1].cid, steps[1].notes, [cid], backward=True)
    else:
        led = [home_voicing(key_id, spec_of(key_id, cid))] if voicings_for(key_id, spec_of(key_id, cid)) else None
    if led is None:
        raise ValueError(unplayable(spec_of(key_id, cid)))
    return led[0]


def unplayable(c: ChordSpec) -> str:
    return f"{c.symbol} has no playable four-voice voicing in this inversion"


# ---------------------------------------------------------------- editing

def revoice(key_id: str, steps: Steps, start: int) -> Steps:
    """Lead the voices again from step `start` on, out of the chord before it."""
    start = max(1, start)
    if start >= len(steps):
        return steps
    led = voices.lead(key_id, steps[start - 1].cid, steps[start - 1].notes, [s.cid for s in steps[start:]])
    return steps if led is None else steps[:start] + [replace(s, notes=n) for s, n in zip(steps[start:], led)]


def keep_path(steps: Steps, tree: Tree, node_id: int, whole: bool) -> Steps:
    """Add the path to a node of the map (or only its first chord)."""
    path = tree.chain(node_id)
    path = path if whole else path[:1]

    def step(n: Node) -> Step:
        return Step(n.cid, n.notes, n.symbol)

    if is_back(node_id):
        return [step(n) for n in reversed(path)] + steps
    return steps + [step(n) for n in path]


def put(key_id: str, steps: Steps, i: int, cid: str, symbol: str = "") -> Steps:
    """Put a chord in place of step `i`. The old one stays on offer; later chords are led again."""
    old = steps[i]
    alts = [Alt(old.cid, old.symbol, kept=True)] + [a for a in old.alts if a.cid not in (cid, old.cid) and (a.symbol or a.kept)]
    new = Step(cid, voice_at(key_id, steps, i, cid), symbol, alts)
    return revoice(key_id, steps[:i] + [new] + steps[i + 1:], i + 1) if i > 0 else [new] + steps[1:]


def swap(key_id: str, steps: Steps, i: int, cid: str, count: int) -> Steps:
    """Put one of the chords on offer in place of step `i`."""
    picked = next((a for a in offers(key_id, steps, i, count) if a.cid == cid), None)
    if picked is None:
        raise ValueError(f"{cid} isn't one of the options at step {i + 1}")
    return put(key_id, steps, i, cid, picked.symbol)


def take_out(key_id: str, steps: Steps, i: int) -> Steps:
    """Leave step `i` out. The chords after it are led from the one before."""
    rest = steps[:i] + steps[i + 1:]
    return revoice(key_id, rest, i) if i > 0 else rest


def untype(key_id: str, steps: Steps, i: int) -> Steps:
    """Take back a typed chord: what stood there before returns, or else the step goes."""
    was = next((a for a in steps[i].alts if a.kept and has_spec(key_id, a.cid)), None)
    if was is None:
        return take_out(key_id, steps, i)
    out = put(key_id, steps, i, was.cid, was.symbol)
    out[i] = replace(out[i], alts=[a for a in out[i].alts if a.cid != steps[i].cid])
    return out


def type_in(key_id: str, steps: Steps, symbols: list[str], where: str) -> Steps:
    """Typed chords "after" the last step, "before" the first, or in place of everything
    ("replace")."""
    typed = [(parse_chord(key_id, s).cid, s) for s in symbols]
    cids = [cid for cid, _ in typed]
    if where == "before":
        led = voices.lead(key_id, steps[0].cid, steps[0].notes, cids[::-1], backward=True)
        led = led and led[::-1]
    elif where == "replace":
        opening = [Step(cids[0], voice_at(key_id, [], 0, cids[0]))]
        rest = voices.lead(key_id, cids[0], opening[0].notes, cids[1:])
        led = None if rest is None else [opening[0].notes, *rest]
        steps = []
    else:
        led = voices.lead(key_id, steps[-1].cid, steps[-1].notes, cids)
    if led is None:
        raise ValueError(unplayable(next(spec_of(key_id, c) for c in cids if not voicings_for(key_id, spec_of(key_id, c)))))
    new = [Step(cid, notes, symbol) for (cid, symbol), notes in zip(typed, led)]
    return new + steps if where == "before" else steps + new


def transpose(a_kid: str, b_kid: str, steps: Steps) -> Steps:
    """The progression in another key, each chord voiced as near as it can be to where it was."""
    shift = signed(key_for(b_kid).tonic_pc - key_for(a_kid).tonic_pc)

    def move(s: Step) -> Step:
        cid, symbol = transpose_chord(a_kid, b_kid, s.cid, s.symbol)
        target = [n + shift for n in s.notes]
        near = min(voicings_for(b_kid, spec_of(b_kid, cid)),
                   key=lambda v: sum(iabs(x - y) for x, y in zip(v.notes, target)) + 0.1 * v.static_cost)
        alts = [Alt(*transpose_chord(a_kid, b_kid, a.cid, a.symbol), kept=a.kept) for a in s.alts if a.symbol or a.kept]
        return Step(cid, near.notes, symbol, alts)

    return [move(s) for s in steps]
