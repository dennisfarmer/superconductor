"""server/harmony (what comes next) and server/progression.py (editing the kept chords)."""

import itertools

import pytest

from server import progression as P
from server.harmony import evidence, planner, voices
from server.harmony.tree import BACK_BASE, Shape, Tree
from server.theory.vocab import has_spec, key_for, parse_chord, spec_of, vocab_for
from server.theory.voice_leading import findings
from server.theory.voicing import RANGES, home_voicing

STARTS = [("C|major", "I"), ("C|major", "I vi IV"), ("B♭|major", "IV V"), ("F♯|major", "V⁷/V"), ("A|minor", "i"),
          ("E♭|minor", "i iv"), ("C|minor", "V"), ("G|major|ext", "I")]


def steps_for(kid, text):
    vocab_for(kid)
    return P.type_in(kid, [], text.split(), "replace")


def tree_for(kid, text, shape=Shape()):
    return Tree(kid, [(s.cid, s.notes) for s in steps_for(kid, text)], shape)


@pytest.mark.parametrize("backward", [False, True])
def test_chances_are_shares(backward):
    """After any two chords, the chances of everything that can follow add up to at most 1."""
    for kid in ("C|major", "A|minor", "C|major|ext"):
        for before, cid in (("", "I"), ("I", "V"), ("ii⁶", "V")) if "major" in kid else (("", "i"), ("i", "V")):
            ms = evidence.moves(kid, before, cid, backward)
            assert ms and 0.8 < sum(m.chance for m in ms) <= 1.0001
            assert all(0 < m.seen <= m.of for m in ms) and list(ms) == sorted(ms, key=lambda m: -m.chance)


def test_the_obvious_chords_are_offered():
    names = {spec_of("C|major", m.cid).harmony for m in planner.options("C|major", planner.phrase_of("C|major", ["I"]), 8)}
    assert {"V", "V⁷", "IV", "vi", "ii"} <= names
    first = planner.options("C|major", planner.phrase_of("C|major", ["ii⁶", "I⁶₄"]), 8)[0]
    assert spec_of("C|major", first.cid).harmony in ("V", "V⁷")


@pytest.mark.parametrize("kid,text", STARTS)
def test_every_path_arrives_somewhere(kid, text):
    t = tree_for(kid, text)
    for back in (False, True):
        nodes = t.all(back)
        parents = {n.parent for n in nodes}
        leaves = [n for n in nodes if n.id not in parents]
        assert 5 <= len([n for n in nodes if n.layer == 1]) <= 8 and len(leaves) <= 12
        for n in leaves:
            c = spec_of(kid, n.cid)
            assert (c.func == "T" and c.inversion == 0) if back else n.cadence, [x.cid for x in t.chain(n.id)]


@pytest.mark.parametrize("kid,text", STARTS)
def test_the_map_is_sound(kid, text):
    """One node per chord and path, notes in range and in the chord, and no parallel fifths or
    octaves anywhere."""
    t = tree_for(kid, text)
    assert len({(n.parent, n.cid) for n in t.nodes.values() if n.layer}) == len(t.nodes) - 2
    key = key_for(kid)
    for n in t.nodes.values():
        c = spec_of(kid, n.cid)
        assert all(lo <= x <= hi for x, (lo, hi) in zip(n.notes, RANGES))
        assert {x % 12 for x in n.notes} <= set(c.pcs()) and n.notes[0] % 12 == c.bass_pc()
        if n.layer:
            p = t.nodes[n.parent]
            a, b = (n, p) if n.id > BACK_BASE else (p, n)
            rules = {f.rule for f in findings(key, spec_of(kid, a.cid), a.notes, spec_of(kid, b.cid), b.notes)}
            assert not rules & {"par5", "par8"}, (a.cid, a.notes, b.cid, b.notes)


def test_a_plan_is_the_likeliest():
    """The planner's best plan of each kind and length beats every other, by brute force."""
    kid, p = "C|major", planner.phrase_of("C|major", ["I", "vi"])
    pl = planner.planner(kid, False)
    best = {}

    def walk(q, bits, n):
        for m in evidence.moves(kid, q.before, q.here):
            if m.chance < planner.RARE:
                break
            b = bits + evidence.bits(m.chance)
            kind = pl.closes(q, m.cid)
            if kind:
                best[kind, n] = min(b, best.get((kind, n), 1e9))
            if n < 3 and kind not in planner.ENDS:
                walk(q.then(kid, m.cid), b, n + 1)

    walk(p, 0.0, 1)
    found = {goal: bits for goal, (bits, _) in pl.ways(p, 3).items()}
    assert found.keys() == best.keys() and all(found[k] == pytest.approx(best[k]) for k in best)


def test_same_question_same_answer():
    a, b = (tree_for("D|major", "I IV") for _ in range(2))
    assert [(n.id, n.cid, n.notes) for n in a.nodes.values()] == [(n.id, n.cid, n.notes) for n in b.nodes.values()]


def test_keys_agree():
    """The same numerals are suggested in every key."""
    want = [n.cid for n in tree_for("C|major", "I vi").all(False)]
    for tonic in ("G", "F♯", "A♭"):
        assert [n.cid for n in tree_for(f"{tonic}|major", "I vi").all(False)] == want


def test_typed_chords():
    t = tree_for("C|major", "I")
    made, note = t.type_chord([0], "Dm7")
    assert made[0].cid == "ii⁷" and made[0].status == "typed" and not note
    assert any(n.cadence for n in made[1:]) and all(n.status == "grown" for n in made[1:])
    with pytest.raises(ValueError):
        t.type_chord([0], "H7")
    cadential = tree_for("C|major", "ii6 Cad64")
    with pytest.raises(ValueError, match="force-add"):
        cadential.type_chord([0], "E♭m")
    assert cadential.type_chord([0], "E♭m", force=True)[0][0].status == "typed"
    before, _ = t.type_chord([BACK_BASE], "G7")
    assert before[0].id > BACK_BASE and before[0].cid == "V⁷"


def test_cadences_are_only_where_a_phrase_closes():
    kid = "C|major"
    names = lambda text: P.cadences(kid, steps_for(kid, text))  # noqa: E731
    assert names("I ii6 V I")[1:3] == ["", ""] and names("I ii6 V I")[3] in ("PAC", "IAC")
    assert names("I ii6 V")[-1] == "HC"
    assert names("I V65 I")[-1] == ""       # the dominant resolves inside the phrase
    assert names("I IV V vi")[-1] == "DC" and names("I IV I")[-1] == "PC"


def test_edits_keep_the_rest():
    kid = "C|major"
    steps = steps_for(kid, "I vi ii6 V I")
    assert [s.cid for s in P.take_out(kid, steps, 1)] == ["I", "ii⁶", "V", "I"]
    offered = [a.cid for a in P.offers(kid, steps, 2, 8)]
    assert "IV" in offered and "ii⁶" not in offered
    swapped = P.swap(kid, steps, 2, "IV", 8)
    assert [s.cid for s in swapped] == ["I", "vi", "IV", "V", "I"] and steps[2].cid == "ii⁶"
    assert P.offers(kid, swapped, 2, 8)[0].cid == "ii⁶"       # what was there can come back
    typed = P.put(kid, steps, 1, parse_chord(kid, "Am7").cid, "Am7")
    assert [s.cid for s in P.untype(kid, typed, 1)] == [s.cid for s in steps]
    with pytest.raises(ValueError):
        P.swap(kid, steps, 2, "nonsense", 8)


def test_transposing_there_and_back():
    steps = steps_for("C|major", "I vi ii65 V7/V V7 I")
    there = P.transpose("C|major", "E♭|major", steps)
    assert [s.cid for s in there] == [s.cid for s in steps]
    assert [[n - 3 for n in s.notes] for s in there][0] == steps[0].notes
    kept = [P.Step(s.cid, s.notes) for s in steps]     # clicked on the map rather than typed
    minor = P.transpose("C|major", "C|minor", kept)
    assert minor[0].cid == "i" and all(has_spec("C|minor", s.cid) for s in minor)


def test_voices_look_ahead():
    """Voicing a path as a whole is never worse than one chord at a time."""
    from server.theory.voice_leading import cost
    kid, path = "C|major", ["ii⁶₅", "V⁷", "vi", "IV", "V", "I"]
    key, home = key_for(kid), home_voicing(kid, spec_of(kid, "I"))

    def total(led):
        chain = [("I", home), *zip(path, led)]
        return sum(cost(key, spec_of(kid, a), va, spec_of(kid, b), vb) for (a, va), (b, vb) in itertools.pairwise(chain))

    step, at = [], ("I", home)
    for c in path:
        step.append(voices.lead(kid, at[0], at[1], [c])[0])
        at = (c, step[-1])
    assert total(voices.lead(kid, "I", home, path)) <= total(step) + 1.0
