"""Which notes: four voices led through chords that have already been chosen.

The whole path is voiced together. The best notes for the next chord alone can leave the one
after with nowhere good to go, so a few ways are kept open until the end.
"""

from __future__ import annotations

from functools import lru_cache

from server.theory.cadence import cadence
from server.theory.pitch import iabs
from server.theory.vocab import key_for, spec_of
from server.theory.voice_leading import NEAR_BASS, NEAR_UPPER, cost
from server.theory.voicing import voicings_for

NEAREST = 18       # voicings tried from each way: those needing least movement
OPEN = 6           # ways kept open after each chord
OFF_TONIC = 1.0    # an authentic cadence would rather end with 1̂ on top


def lead(key_id: str, cid: str, notes: list[int], path: list[str], backward: bool = False) -> list[list[int]] | None:
    """Notes for each chord of `path`, which leaves `cid` (sounding `notes`); `backward`: which
    leads back in time from it. None if a chord can't be voiced."""
    led = _lead(key_id, cid, tuple(notes), tuple(path), backward)
    return None if led is None else [list(n) for n in led]


@lru_cache(maxsize=4096)
def _lead(key_id: str, cid: str, notes: tuple[int, ...], path: tuple[str, ...], backward: bool) -> list[list[int]] | None:
    key = key_for(key_id)
    ways: list[tuple[float, list[list[int]]]] = [(0.0, [list(notes)])]
    a = spec_of(key_id, cid)
    for n, name in enumerate(path):
        b = spec_of(key_id, name)
        voicings = voicings_for(key_id, b)
        found: dict[tuple[int, ...], tuple[float, list[list[int]]]] = {}
        closing = not backward and n == len(path) - 1 and cadence(key, a, b) == "IAC"
        for total, way in ways:
            held = way[-1]

            def travel(v) -> float:
                d = [iabs(v.notes[i] - held[i]) for i in range(4)]
                return v.static_cost + NEAR_UPPER * (d[1] + d[2] + d[3]) + NEAR_BASS * d[0]

            for v in sorted(voicings, key=travel)[:NEAREST]:
                step = cost(key, b, v.notes, a, held) if backward else cost(key, a, held, b, v.notes)
                if closing and v.notes[3] % 12 != key.tonic_pc:
                    step += OFF_TONIC
                t = total + v.static_cost + step
                k = tuple(v.notes)
                if k not in found or t < found[k][0]:
                    found[k] = (t, [*way, v.notes])
        if not found:
            return None
        ways = sorted(found.values(), key=lambda w: w[0])[:OPEN]
        a = b
    return ways[0][1][1:]
