"""The names of harmonic moves: "pre-dominant → dominant", "deceptive motion (V → vi)".

This says what a move *is*. How usual it is comes from real music (harmony/evidence.py), so
there are no costs here, and a move without a name is not forbidden.
"""

from __future__ import annotations

from server.theory.cadence import root_dominant
from server.theory.pitch import Key
from server.theory.vocab import ADDED_BASE, ChordSpec


def explain(a: ChordSpec, b: ChordSpec, key: Key) -> str:
    """What theory calls the move from a to b ("" when it has no name for it)."""
    if a.cid == b.cid:
        return ""

    # Same harmony, new inversion or an added seventh: prolongation.
    if a.root_pc == b.root_pc and a.func == b.func and a.target_pc == b.target_pc and a.func != "CAD64":
        if a.quality == b.quality:
            return "prolongation: same harmony, new inversion"
        base_a = QUALITY_BASE.get(a.quality, a.quality)
        if b.is_seventh and not a.is_seventh and QUALITY_BASE.get(b.quality, "") == base_a:
            return "adds the chordal 7th over a held harmony"
        if not a.is_seventh and not b.is_seventh and base_a == QUALITY_BASE.get(b.quality, b.quality):
            if b.quality in ADDED_BASE:
                return "colours the held harmony with an added tone"
            return "the added tone settles into the plain triad"
        if not b.is_seventh and a.is_seventh:
            return ""

    # Cadential 6/4 is a double suspension over 5̂: it can only go to V.
    if a.func == "CAD64":
        if root_dominant(b):
            return "cadential ⁶₄ resolves (6–5, 4–3 over the bass)"
        return ""
    if b.func == "CAD64":
        if a.func in ["PD", "NEAP", "AUG6"] or (a.func == "APP" and a.target_deg == 4):
            return "pre-dominant → cadential ⁶₄"
        return ""

    # Applied chords are obligated to their target.
    if a.func == "APP":
        if b.func != "APP" and b.root_pc == a.target_pc and b.root_deg == a.target_deg:
            return "applied chord resolves to the chord it tonicizes"
        if b.func == "APP" and b.root_pc == a.target_pc:
            return "chain of applied dominants (descending fifths)"
        if b.func != "APP" and b.root_pc == (a.target_pc + 9) % 12:
            return "deceptive resolution of an applied chord"
        return ""

    if a.func == "AUG6":
        if root_dominant(b):
            return "augmented sixth expands outward to the octave on 5̂"
        return ""

    if a.func == "NEAP":
        if b.func == "D" and b.root_deg == 4:
            return "Neapolitan → V (♭2̂ falls to 7̂)"
        if b.func == "APP" and b.target_deg == 4 and b.quality == "dim7":
            return "Neapolitan → vii°⁷/V"
        return ""

    if a.func == "D":
        if b.func == "T":
            return "authentic resolution (D → T)"
        if b.func == "TX" and b.root_deg == 5 and a.root_deg == 4:
            return "deceptive motion (V → vi)"
        if b.func == "D":
            return "dominant expansion"
        if b.func == "PD" and b.root_deg == 3 and b.inversion == 1 and a.root_deg == 4 and not a.is_seventh:
            return "passing IV⁶ (V–IV⁶–I⁶ bass descent)"
        if b.func == "PD":
            return "retrogression (D → PD)"
        return ""

    if a.func == "PD":
        if b.func == "D":
            return "pre-dominant → dominant"
        if b.func == "APP" and b.target_deg == 4:
            return "pre-dominant → applied V/V (intensified approach)"
        if b.func == "AUG6":
            # iv6 / ♭VI already hold ♭6̂ in the bass: the augmented sixth grows out of them
            return "pre-dominant intensifies to an augmented sixth"
        if b.func == "NEAP":
            return "pre-dominant → Neapolitan"
        if b.func == "PD":
            fall = (a.root_pc - b.root_pc) % 12
            if fall in [3, 4]:
                return "pre-dominant expansion (descending third, e.g. IV → ii)"
            if a.root_pc == b.root_pc:
                return "modal mixture within the pre-dominant (IV → iv)"
            return "weak pre-dominant succession"
        if b.func == "T" and b.root_deg == 0 and a.root_deg == 3:
            return "plagal motion (IV → I)"
        if b.func == "MIX":
            if a.root_pc == key.rel(8) and b.root_pc == key.rel(10):
                return "♭VI → ♭VII (Aeolian ascent to the tonic)"
            return "pre-dominant → borrowed colour chord"
        if b.func == "TX":
            return "retrogression (PD → tonic extension)"
        return ""

    if a.func == "T" and a.family == "mixture":
        # A Picardy third is an arrival; the only way on is to hear it as V of iv.
        if b.func == "PD" and b.root_deg == 3:
            return "Picardy I heard as V/iv"
        return ""

    if a.func == "T":
        if b.func == "T":
            return "change of tonic mode (Picardy / mixture)"
        return {
            "TX": "tonic → tonic extension",
            "PD": "tonic → pre-dominant",
            "D": "tonic → dominant",
            "APP": "tonicization of a diatonic chord",
            "MIX": "borrowed chord (modal mixture)",
            "NEAP": "tonic → Neapolitan",
            "AUG6": "tonic → augmented sixth"
        }.get(b.func, "")

    if a.func == "TX":
        fall = (a.root_pc - b.root_pc) % 12
        if b.func == "PD":
            return "tonic extension → pre-dominant"
        if b.func == "TX":
            return "tonic extension succession (e.g. iii → vi)"
        if b.func == "D":
            return "tonic extension → dominant"
        if b.func == "APP":
            return "tonic extension → applied chord"
        if b.func == "AUG6":
            return "VI → augmented sixth (♭6̂ held in the bass)"
        if b.func == "MIX":
            return "tonic extension → borrowed chord"
        if b.func == "NEAP":
            return "tonic extension → Neapolitan"
        if b.func == "T":
            return "retrogression (back to the tonic)"
        return ""

    if a.func == "MIX":
        subtonic = a.root_pc == key.rel(10)
        if b.func == "T" and b.inversion == 0:
            if subtonic:
                return "♭VII → I (backdoor / Mixolydian cadence)"
            return "borrowed chord → tonic"
        if b.func == "PD":
            return "♭VII → IV (double plagal)" if subtonic and b.root_pc == key.rel(5) else "borrowed chord → pre-dominant"
        if b.func == "TX":
            fall = (a.root_pc - b.root_pc) % 12
            return "descending fifth into a tonic extension (VII → III)" if fall == 7 else "borrowed chord → tonic extension"
        if b.func == "MIX":
            return "succession of borrowed chords"
        if b.func == "D":
            return "borrowed chord → dominant"
        return ""
    return ""


QUALITY_BASE: dict[str, str] = {
    "dom7": "maj", "min7": "min", "maj7": "maj", "hdim7": "dim", "dim7": "dim", "7sus4": "sus4", **ADDED_BASE
}
