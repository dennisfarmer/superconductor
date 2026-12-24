"""Moving chords to another key, or to the other mode."""

from __future__ import annotations

from server.theory.pitch import Key
from server.theory.vocab import ChordSpec, has_spec, is_roman, key_for, parse_chord, read_note, spec_of, tonic_cid, vocab_for


def transpose_note(text: str, a: Key, b: Key) -> str:
    """A note name moved from key `a` to key `b`, keeping its scale degree (and any text
    after it), so the spelling follows the new key."""
    (letter, pc, used) = read_note(text)
    name = b.spell((letter - a.tonic_letter) % 7, (pc + b.tonic_pc - a.tonic_pc) % 12)
    if name[1:] not in ["", "♭", "♯"]:
        raise ValueError(f"{text} has no plain spelling in {b.name()}")
    return name + text[used:]


def transpose_symbol(text: str, a: Key, b: Key) -> str:
    """A typed chord symbol ("F♯m7/A", "Bb") moved from key `a` to key `b`."""
    return "/".join([transpose_note(part, a, b) for part in text.split("/")])


def counterpart(kid: str, c: ChordSpec) -> ChordSpec | None:
    """The chord of the new key's vocabulary that plays the same part as `c` did in a key
    of the other mode (I → i, ♭VI → VI, V⁷/vi → V⁷/VI), or None if it has none."""
    best: ChordSpec | None = None
    best_score = -1
    for n in vocab_for(kid):
        if n.root_deg != c.root_deg or n.is_seventh != c.is_seventh or n.target_deg != c.target_deg:
            continue
        if (n.func == "CAD64") != (c.func == "CAD64"):
            continue
        score = (
            8 * int(n.inversion == c.inversion)
            + 4 * int(n.family == c.family or (c.family == "mixture" and n.family == "diatonic"))
            + 2 * int(n.func == c.func)
            + int(n.quality == c.quality)
        )
        if score > best_score:
            best = n
            best_score = score
    return best


def transpose_chord(a_kid: str, b_kid: str, cid: str, symbol: str) -> tuple[str, str]:
    """A chord (cid, typed symbol) of key `a` as it stands in key `b`: the same Roman
    numeral in the same mode, its counterpart across modes, else the same chord moved
    literally with the tonic."""
    (a, b) = (key_for(a_kid), key_for(b_kid))
    if not has_spec(a_kid, cid):
        return (tonic_cid(b_kid), "")
    old = spec_of(a_kid, cid)
    tries: list[str] = []
    if symbol and is_roman(symbol):
        tries.append(symbol)
    elif not symbol and a.mode == b.mode and has_spec(b_kid, cid):
        return (cid, "")
    elif not symbol and a.mode != b.mode:
        twin = counterpart(b_kid, old)
        if twin is not None:
            return (twin.cid, "")
    for text in [symbol, old.symbol]:
        if text and not is_roman(text):
            try:
                tries.append(transpose_symbol(text, a, b))
            except ValueError:
                continue
    tries.append(old.rn)
    for text in tries:
        try:
            return (parse_chord(b_kid, text).cid, text)
        except ValueError:
            continue
    return (tonic_cid(b_kid), "")
