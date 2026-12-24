"""Four-part (SATB) voicings of a chord.

`voicings_for` lists every one that is allowed on its own: in range, spaced, uncrossed,
complete (or only missing the 5th), with no tendency tone doubled. `static_cost` ranks them
by doubling and register. How one leads to the next is theory/voice_leading.py.
"""


from __future__ import annotations
from dataclasses import dataclass

from server.theory.pitch import Key, iabs
from server.theory.vocab import ChordSpec, key_for, ADDED_TONE

# Bass, tenor, alto, soprano ranges (MIDI, inclusive).
RANGES: list[list[int]] = [[40, 62], [48, 67], [55, 74], [60, 79]]
VOICE_NAMES: list[str] = ["bass", "tenor", "alto", "soprano"]
VOICE_ABBR: list[str] = ["B", "T", "A", "S"]


@dataclass(eq=False)
class Voicing:
    notes: list[int]
    static_cost: float
    doubling: str


_VOICINGS: dict[str, list[Voicing]] = {}


def note_name(key: Key, c: ChordSpec, midi: int) -> str:
    t = c.tone_for_pc(midi % 12)
    deg = t.deg if t is not None else 0
    return key.spell_midi(deg, midi)


def voicing_names(key_id: str, c: ChordSpec, notes: list[int]) -> list[str]:
    key = key_for(key_id)
    return [note_name(key, c, n) for n in notes]


def undoublable(c: ChordSpec) -> list[int]:
    """Tendency-tone pitch classes that must never be doubled in this chord."""
    return [t.pc for t in c.tendencies if t.kind in ["LT", "7th", "aug6", "N"]]


def doubling_cost(c: ChordSpec, role: str) -> float:
    if c.func == "CAD64":
        return 0.0 if role == c.bass_role else 1.5
    if c.func == "NEAP":
        return {"3": 0.0, "5": 0.9, "R": 2.0}.get(role, 1.0)
    if c.quality == "dim":
        return {"3": 0.0, "5": 1.2, "R": 3.0}.get(role, 1.0)
    if c.func == "AUG6":
        return 0.0 if role == "1" else 3.0
    if c.inversion == 0:
        return {"R": 0.0, "5": 0.7, "3": 1.4}.get(role, 1.0)
    return {"R": 0.0, "5": 0.2, "3": 0.9}.get(role, 1.0)


def voicings_for(key_id: str, c: ChordSpec) -> list[Voicing]:
    ck = key_id + "#" + c.cid
    if ck in _VOICINGS:
        return _VOICINGS[ck]
    pcs = c.pcs()
    pcset = set(pcs)
    role_of = {t.pc: t.role for t in c.tones}
    bass_pc = c.bass_pc()
    no_double = undoublable(c)
    fifth_pc = -1
    if c.inversion == 0 and c.quality in ["maj", "min", "dom7", "min7", "maj7"] + list(ADDED_TONE.keys()):
        fifth_pc = c.tones[2].pc
    out: list[Voicing] = []
    for b in range(RANGES[0][0], RANGES[0][1] + 1):
        if b % 12 != bass_pc:
            continue
        for t in range(max(RANGES[1][0], b + 1), RANGES[1][1] + 1):
            if t % 12 not in pcset or t - b > 19:
                continue
            for a in range(max(RANGES[2][0], t + 1), RANGES[2][1] + 1):
                if a % 12 not in pcset or a - t > 12:
                    continue
                for s in range(max(RANGES[3][0], a + 1), RANGES[3][1] + 1):
                    if s % 12 not in pcset or s - a > 12:
                        continue
                    notes = [b, t, a, s]
                    counts: dict[int, int] = {}
                    for n in notes:
                        counts[n % 12] = counts.get(n % 12, 0) + 1
                    missing = [p for p in pcs if p not in counts]
                    cost = 0.0
                    doubling = ""
                    if missing:
                        # only the fifth of a root-position chord may be left out
                        if missing != [fifth_pc]:
                            continue
                        cost += 0.9
                        doubling = "omits 5th"
                    bad = False
                    for (p, n) in counts.items():
                        if n > 1:
                            if p in no_double:
                                bad = True
                            cost += doubling_cost(c, role_of[p]) * (n - 1)
                            if not doubling:
                                doubling = "doubles " + role_of[p]
                    if bad:
                        continue
                    if s < 64:
                        cost += (64 - s) * 0.08
                    elif s > 76:
                        cost += (s - 76) * 0.08
                    if t - b > 16:
                        cost += 0.3
                    out.append(Voicing(notes=notes, static_cost=cost, doubling=doubling))
    out.sort(key=lambda v: v.static_cost)
    _VOICINGS[ck] = out
    return out


def home_voicing(key_id: str, c: ChordSpec) -> list[int]:
    """A comfortable default voicing for the first chord of a session (soprano near A4)."""
    vs = voicings_for(key_id, c)
    best = vs[0]
    best_score = 1e9
    for v in vs:
        score = v.static_cost + iabs(v.notes[3] - 69) * 0.15 + iabs(v.notes[0] - 48) * 0.05
        if score < best_score:
            best = v
            best_score = score
    return best.notes
