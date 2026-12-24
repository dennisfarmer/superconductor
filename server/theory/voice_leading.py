"""Voice leading: the rules, what they find in one chord change, and what that costs.

`findings` looks at a change once (voicing `va` of chord a to voicing `vb` of chord b). The
same findings price the change (`cost`), so the best voicing can be chosen, and explain it
(`leads`, the diagram behind each dot on the map): what you read is what was scored.

These costs choose which *notes* a chord is played with. They never choose the chord.

The rules are the common-practice ones of Aldwell & Schachter (Harmony and Voice Leading),
Kostka & Payne (Tonal Harmony) and Laitz (The Complete Musician). The costs only rank faults:
20 is never acceptable, 5 to 8 is a clear error, 3 or less is a blemish.
"""

from __future__ import annotations

from dataclasses import dataclass

from server.theory.pitch import Key, iabs, signed
from server.theory.vocab import ChordSpec, key_for
from server.theory.voicing import VOICE_ABBR, VOICE_NAMES, note_name

# Nearness: per semitone moved in S, A and T, per semitone in the bass (which may leap),
# and per upper voice that keeps its note.
NEAR_UPPER, NEAR_BASS, HELD = 0.3, 0.08, -0.2
BASS_BEYOND_OCTAVE = 2.0


@dataclass(eq=False)
class Rule:
    """kind: good (a rule followed), hold (a common tone kept), warn (a licensed exception or
    a mild fault), bad (a fault)."""
    kind: str
    title: str
    text: str
    cost: float = 0.0


RULES: dict[str, Rule] = {
    # --- tendency tones ---
    "lt": Rule(
        kind="good", title="Leading tone rises to the tonic",
        text="7̂ lies a half step below 1̂. When the next chord contains 1̂, the leading tone resolves up by step."
    ),
    "lt_app": Rule(
        kind="good", title="Applied leading tone rises",
        text="The third of an applied dominant is the leading tone of the tonicized chord and rises a half step to its root."
    ),
    "lt_frustrated": Rule(
        cost=0.8, kind="warn", title="Frustrated leading tone",
        text="In an inner voice, 7̂ may fall a third to 5̂ in V(7)–I so the tonic triad is complete. Not acceptable in an outer voice."
    ),
    "lt_unresolved": Rule(
        cost=4.0, kind="bad", title="Leading tone left unresolved",
        text="The leading tone is the most active tone of the dominant; when 1̂ is available it should rise to it, above all in an outer voice."
    ),
    "sev": Rule(
        kind="good", title="Chordal seventh resolves down by step",
        text="The seventh is a dissonance against the root and resolves down by step into the next chord."
    ),
    "sev_held": Rule(
        cost=1.5, kind="warn", title="Chordal seventh held",
        text="The seventh stays as a common tone instead of falling by step, so its resolution is postponed to a later chord."
    ),
    "sev_unresolved": Rule(
        cost=8.0, kind="bad", title="Chordal seventh left unresolved",
        text="A chordal seventh should resolve down by step; leaping away from it or rising leaves the dissonance unresolved."
    ),
    "d5": Rule(
        kind="good", title="Diminished fifth falls",
        text="The fifth of a diminished chord falls by step, so the diminished fifth above the root contracts to a third."
    ),
    "d5_up": Rule(
        cost=1.0, kind="warn", title="Diminished fifth does not fall",
        text="The fifth of a diminished chord normally falls by step. Rising is acceptable where the tritone sounds as an augmented fourth, which expands to a sixth."
    ),
    "aug6": Rule(
        kind="good", title="Augmented sixth expands to the octave",
        text="♭6̂ (6̂ in minor) falls a half step and ♯4̂ rises a half step; the augmented sixth opens to an octave on 5̂."
    ),
    "aug6_unresolved": Rule(
        cost=8.0, kind="bad", title="Augmented sixth not expanded",
        text="Both tones of the augmented sixth are directed: ♭6̂ (6̂ in minor) down to 5̂, ♯4̂ up to 5̂, each by half step."
    ),
    "cad6": Rule(
        kind="good", title="Cadential ⁶₄: the sixth falls to the fifth",
        text="Over the held bass 5̂, the sixth above the bass (3̂) falls by step to 2̂, the fifth of V (6–5)."
    ),
    "cad4": Rule(
        kind="good", title="Cadential ⁶₄: the fourth falls to the third",
        text="Over the held bass 5̂, the fourth above the bass (1̂) falls by step to 7̂, the third of V (4–3)."
    ),
    "cad_unresolved": Rule(
        cost=5.0, kind="bad", title="Cadential ⁶₄ not resolved",
        text="The sixth and fourth above the bass of a cadential ⁶₄ are non-chord tones over V and resolve down by step (6–5, 4–3)."
    ),
    "neap": Rule(
        kind="good", title="♭2̂ of the Neapolitan descends",
        text="♭2̂ moves down: through 1̂ as a passing tone, or directly to 7̂ of V by a diminished third."
    ),
    "neap_unresolved": Rule(
        cost=3.0, kind="warn", title="♭2̂ of the Neapolitan does not descend",
        text="♭2̂ tends downward, to 1̂ or to 7̂; moving it up or away weakens the chord's pull to the dominant."
    ),
    "b6": Rule(
        kind="good", title="Borrowed ♭6̂ falls to 5̂",
        text="Modal mixture's ♭6̂ is a half step above 5̂ and resolves down to it."
    ),
    "b6_unresolved": Rule(
        cost=1.0, kind="warn", title="Borrowed ♭6̂ does not fall",
        text="♭6̂ borrowed from the minor mode tends down by half step to 5̂."
    ),
    # --- common tones ---
    "common": Rule(
        kind="hold", title="Common tone kept",
        text="A pitch shared by both chords stays in the same voice, which keeps the voice leading smooth."
    ),
    # --- faults ---
    "par5": Rule(
        cost=20.0, kind="bad", title="Parallel fifths",
        text="Two voices move in the same direction from a perfect fifth to another perfect fifth and lose their independence."
    ),
    "par8": Rule(
        cost=20.0, kind="bad", title="Parallel octaves",
        text="Two voices move in the same direction from an octave or unison to another and merge into one line."
    ),
    "con5": Rule(
        cost=5.0, kind="bad", title="Fifths by contrary motion",
        text="Consecutive perfect fifths reached by contrary motion are still consecutive fifths and are avoided in strict four-part writing."
    ),
    "con8": Rule(
        cost=5.0, kind="bad", title="Octaves by contrary motion",
        text="Consecutive octaves reached by contrary motion are still consecutive octaves and are avoided in strict four-part writing."
    ),
    "unequal5": Rule(
        cost=1.5, kind="warn", title="Unequal fifths against the bass",
        text="A diminished fifth moving to a perfect fifth (d5–P5) is avoided when it involves the bass. P5–d5 is acceptable."
    ),
    "direct5": Rule(
        cost=3.0, kind="bad", title="Direct fifths in the outer voices",
        text="Bass and soprano reach a perfect fifth in similar motion with the soprano leaping. Acceptable only when the soprano moves by step."
    ),
    "direct8": Rule(
        cost=3.0, kind="bad", title="Direct octaves in the outer voices",
        text="Bass and soprano reach an octave in similar motion with the soprano leaping. Acceptable only when the soprano moves by step."
    ),
    "overlap": Rule(
        cost=2.0, kind="warn", title="Voice overlap",
        text="A voice moves past the note its neighbouring voice just sounded, which blurs which line is which."
    ),
    "tritone": Rule(
        cost=3.0, kind="bad", title="Melodic tritone",
        text="An augmented fourth or diminished fifth as a melodic interval is avoided in the upper voices."
    ),
    "aug2": Rule(
        cost=6.0, kind="bad", title="Augmented second",
        text="♭6̂ to ♯7̂ in minor is an augmented second; it is avoided as a melodic interval."
    ),
    "leap8": Rule(
        cost=8.0, kind="bad", title="Leap larger than an octave",
        text="Upper voices move by step or small leap; leaps beyond an octave are avoided."
    ),
    "leap": Rule(
        kind="warn", title="Large leap",
        text="Upper voices move mostly by step or small leap; leaps larger than a fifth are used sparingly."
    ),
    "cross": Rule(
        cost=2.5, kind="bad", title="Cross relation",
        text="A note and its chromatic alteration sound in successive chords in different voices; the inflection should stay within one voice."
    ),
    "similar_all": Rule(
        cost=1.5, kind="warn", title="All voices in similar motion",
        text="All four voices move in the same direction; at least one should move in contrary or oblique motion against the others."
    )
}


@dataclass(eq=False)
class Finding:
    """A rule that bears on this change: the voices it concerns (0 = bass … 3 = soprano).
    `pair`: about the interval between two voices rather than one voice's step."""
    rule: str
    voices: tuple[int, ...]
    cost: float
    pair: bool = False


@dataclass(eq=False)
class Lead:
    """A rule applied to one voice, with the notes it concerns, for the diagram."""
    voice: int
    rule: str
    detail: str


def degree_label(key: Key, c: ChordSpec, midi: int) -> str:
    """Scale degree of `midi` in chord `c` (1̂…7̂, with ♭/♯ when it is altered)."""
    t = c.tone_for_pc(midi % 12)
    if t is None:
        return ""
    acc = signed(midi % 12 - key.degree_pc(t.deg))
    return {-2: "𝄫", -1: "♭", 1: "♯", 2: "𝄪"}.get(acc, "") + str(t.deg + 1) + "̂"


def tendency_rule(key: Key, kind: str, applied: bool, targets: list[int], step: int, dest: int, inner: bool, b: ChordSpec) -> str:
    """The rule a tendency tone's motion falls under."""
    there = dest in targets
    down = there and -2 <= step < 0
    if kind == "LT":
        if there and 0 < step <= 2:
            return "lt_app" if applied else "lt"
        return "lt_frustrated" if inner and b.func == "T" and dest == key.rel(7) and step < 0 else "lt_unresolved"
    if kind == "7th":
        return "sev" if down else "sev_held" if step == 0 else "sev_unresolved"
    if kind == "aug6":
        return "aug6" if there and iabs(step) == 1 else "aug6_unresolved"
    if kind in ("cad6", "cad4"):
        return kind if down else "cad_unresolved"
    if kind == "N":
        return "neap" if there and -3 <= step < 0 else "neap_unresolved"
    if kind == "d5":
        return "d5" if down else "d5_up"
    return "b6" if down else "b6_unresolved"


def findings(key: Key, a: ChordSpec, va: list[int], b: ChordSpec, vb: list[int]) -> list[Finding]:
    d = [vb[i] - va[i] for i in range(4)]
    bpcs = b.pcs()
    out: list[Finding] = []

    def add(rule: str, *voices: int, cost: float | None = None, pair: bool = False) -> None:
        out.append(Finding(rule, voices, RULES[rule].cost if cost is None else cost, pair))

    # Tendency tones: where the next chord offers the resolution, the voice must take it.
    tended: list[int] = []
    for t in a.tendencies:
        if not any(p in bpcs for p in t.targets):
            continue
        for i in range(4):
            if va[i] % 12 == t.pc:
                inner = i in (1, 2)
                rule = tendency_rule(key, t.kind, a.func == "APP", t.targets, d[i], vb[i] % 12, inner, b)
                add(rule, i, cost=8.0 if rule == "lt_unresolved" and not inner else None)
                tended.append(i)
    for i in range(4):
        if d[i] == 0 and i not in tended:
            add("common", i)

    # Consecutive and unequal perfect intervals.
    for i in range(4):
        for j in range(i + 1, 4):
            if d[i] * d[j] == 0:
                continue
            was, now = (va[j] - va[i]) % 12, (vb[j] - vb[i]) % 12
            if was == now and was in (0, 7):
                add(("par" if d[i] * d[j] > 0 else "con") + ("5" if was == 7 else "8"), i, j, pair=True)
            if i == 0 and was == 6 and now == 7 and d[i] * d[j] > 0:
                add("unequal5", i, j, pair=True)
    outer = (vb[3] - vb[0]) % 12
    if d[0] * d[3] > 0 and outer in (0, 7) and iabs(d[3]) > 2:
        add("direct8" if outer == 0 else "direct5", 0, 3, pair=True)
    for i in range(3):
        if vb[i] > va[i + 1] or vb[i + 1] < va[i]:
            add("overlap", i, i + 1, pair=True)

    # Melodic intervals.
    for i in range(4):
        m = iabs(d[i])
        if i > 0 and m > 12:
            add("leap8", i)
        elif i > 0 and m > 7:
            add("leap", i, cost=(m - 7) * (0.6 if i == 3 else 0.5))
        if i > 0 and m == 6:
            add("tritone", i)
        if m == 3 and {va[i] % 12, vb[i] % 12} == {key.rel(8), key.rel(11)}:
            add("aug2", i)

    # Cross relations: a letter is altered chromatically and no single voice carries the change.
    for i in range(4):
        ta = a.tone_for_pc(va[i])
        for j in range(4):
            tb = b.tone_for_pc(vb[j])
            if ta is None or tb is None or j == i or tb.deg != ta.deg or tb.pc == ta.pc:
                continue
            if not any(va[k] % 12 == ta.pc and vb[k] % 12 == tb.pc for k in range(4)):
                add("cross", i, j)
    if all(x > 0 for x in d) or all(x < 0 for x in d):
        add("similar_all", 0, 3)
    return out


def cost(key: Key, a: ChordSpec, va: list[int], b: ChordSpec, vb: list[int]) -> float:
    """How good a change this is: faults, plus how far the voices travel. Lower is better."""
    d = [iabs(vb[i] - va[i]) for i in range(4)]
    travel = NEAR_UPPER * (d[1] + d[2] + d[3]) + NEAR_BASS * d[0] + HELD * d[1:].count(0)
    if d[0] > 12:
        travel += BASS_BEYOND_OCTAVE
    return travel + sum(f.cost for f in findings(key, a, va, b, vb))


def leads(key_id: str, a: ChordSpec, va: list[int], b: ChordSpec, vb: list[int]) -> list[Lead]:
    """The findings of a change in words, one entry per voice concerned."""
    key = key_for(key_id)

    def move(i: int) -> str:
        return (f"{VOICE_NAMES[i]}: {note_name(key, a, va[i])} ({degree_label(key, a, va[i])}) → "
                f"{note_name(key, b, vb[i])} ({degree_label(key, b, vb[i])})")

    out: list[Lead] = []
    for f in findings(key, a, va, b, vb):
        i, j = f.voices[0], f.voices[-1]
        if f.rule == "common":
            detail = f"{VOICE_NAMES[i]}: {note_name(key, a, va[i])} ({degree_label(key, a, va[i])}) held"
        elif f.rule == "cross":
            detail = f"{note_name(key, a, va[i])} ({VOICE_ABBR[i]}) against {note_name(key, b, vb[j])} ({VOICE_ABBR[j]})"
        elif f.rule == "similar_all":
            detail = "all four voices " + ("rise" if vb[0] > va[0] else "fall")
        elif f.pair:
            detail = (f"{VOICE_ABBR[i]}–{VOICE_ABBR[j]}: {note_name(key, a, va[i])}/{note_name(key, a, va[j])} → "
                      f"{note_name(key, b, vb[i])}/{note_name(key, b, vb[j])}")
        else:
            detail = move(i)
        out += [Lead(voice=v, rule=f.rule, detail=detail) for v in f.voices]
    return out
