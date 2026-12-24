"""Cadences: how two chords close a phrase.

PAC  perfect authentic: root-position V(7) to root-position I, soprano on 1̂
IAC  imperfect authentic: the same, soprano elsewhere
HC   half cadence: the phrase stops on a root-position V triad
PHC  Phrygian half cadence (minor): iv⁶ to V
PC   plagal: IV or iv to I, or the backdoor ♭VII to I
DC   deceptive: root-position V(7) to vi (VI in minor)

V⁶₅ to I or vii°⁶ to I⁶ resolve the dominant inside a phrase; they don't close one. V is a half
cadence only where the phrase stops, so callers ask about it for the last chord alone.
"""

from __future__ import annotations

from server.theory.pitch import Key
from server.theory.vocab import ChordSpec

CADENCE_NAMES: dict[str, str] = {
    "PAC": "Perfect authentic cadence", "IAC": "Imperfect authentic cadence", "HC": "Half cadence",
    "PHC": "Phrygian half cadence", "PC": "Plagal cadence", "DC": "Deceptive cadence",
}
STOPS_ON_V = ("HC", "PHC")


def root_dominant(c: ChordSpec) -> bool:
    return c.func == "D" and c.root_deg == 4 and c.inversion == 0


def cadence(key: Key, a: ChordSpec, b: ChordSpec, soprano_pc: int | None = None) -> str:
    """The cadence a to b makes if the phrase ends on b ("" for none)."""
    if b.func == "T" and b.root_deg == 0 and b.inversion == 0:
        if root_dominant(a):
            return "PAC" if soprano_pc == key.tonic_pc else "IAC"
        if (a.func == "PD" and a.root_deg == 3 and a.inversion == 0 and not a.is_seventh) or (a.func == "MIX" and a.root_pc == key.rel(10)):
            return "PC"
    if root_dominant(b) and not b.is_seventh and a.func != "D":
        return "PHC" if key.mode == "minor" and a.func == "PD" and a.root_deg == 3 and a.inversion == 1 else "HC"
    if root_dominant(a) and b.func == "TX" and b.root_deg == 5 and b.inversion == 0:
        return "DC"
    return ""
