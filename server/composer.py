"""SuperConductor Composer server API: the session, and one function per endpoint.

The composer's session is one `Session`, kept in memory and saved as JSON by `server.store`
(server/app.py saves it after each call). The functions here load, call and show; the
thinking is elsewhere: server/harmony (what comes next), server/progression.py (editing the
kept chords) and server/theory (what chords and rules are).
"""

from __future__ import annotations

import json
import tomllib
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from composer.model import Composer
from server import progression, store
from server.engine_client import (
    ENGINE_PUBLIC_URL,
    engine_online,
    restart_engine as relaunch_engine,
    send_composer,
    send_settings,
    send_style_layers,
)
from server.harmony import evidence
from server.harmony.tree import BACK_BASE, Node, Shape, Tree, describe_move, is_back
from server.models import AltView, ChordView, LeadView, OptionResult, PathStory, SavedView, SearchView, SessionView, StepView
from server.narrate import narrate_path
from server.progression import Alt, Step
from server.theory.cadence import CADENCE_NAMES
from server.theory.pitch import MAJOR_TONICS, MINOR_TONICS, r2
from server.theory.vocab import alias_chord, has_spec, key_for, key_id_of, parse_chord, spec_of, tonic_cid
from server.theory.voice_leading import RULES, degree_label, leads
from server.theory.voicing import home_voicing, voicing_names


@dataclass(eq=False)
class Saved:
    """A committed progression: kept, in its own key, while a new one is written."""
    name: str
    tonic: str
    mode: str
    steps: list[Step]
    extended: bool = False   # written with the added-note chords switched on

    def key_id(self) -> str:
        return key_id_of(self.tonic, self.mode, self.extended)


@dataclass(eq=False)
class Session:
    tonic: str = "C"
    mode: str = "major"
    style_texts: list[str] = field(default_factory=lambda: ["warm grand piano, intimate, slow"])
    style_weights: list[float] = field(default_factory=lambda: [1.0])
    texture: str = "block"
    drum_grid: str = ""   # the Drums page's grid, as JSON ("" = engine default: no drums)
    llm_enabled: bool = False
    synth: bool = False      # local mode: the engine plays the built-in synth, not Magenta
    extended: bool = False   # added-note chords (add9, add11, 6) may be suggested
    bpm: float = 84.0
    beats_per_chord: int = 4
    steps: list[Step] = field(default_factory=list)
    history: list[list[Step]] = field(default_factory=list)
    saved: list[Saved] = field(default_factory=list)
    loop_from: int = -1   # loop range start (-1: just the last chord)
    loop_to: int = -1     # loop range end (-1: to the last chord)

    def key_id(self) -> str:
        return key_id_of(self.tonic, self.mode, self.extended)


# How the engine plays inside each chord (audio_engine/engine.py TEXTURES).
TEXTURES: list[str] = ["block", "arpeggio", "improvise"]

# Local mode (`python -m server.app --local`, make run-local): the engine runs Magenta
# itself. Otherwise SuperConductor mode: the engine is a sink, SuperConductor makes the
# sound, and the engine restart and the LLM descriptions are not offered.
LOCAL: bool = False

_SESSION: Session | None = None
_TREE: Tree | None = None     # the map the page shows
_TREE_ID: int = 0


def require_local(what: str) -> None:
    if not LOCAL:
        raise RuntimeError(f"{what}: only in local mode (make run-local)")


# ---------------------------------------------------------------- the session

def session() -> Session:
    global _SESSION
    if _SESSION is None:
        _SESSION = store.load(Session)
        for kid, steps in [(_SESSION.key_id(), st) for st in [_SESSION.steps, *_SESSION.history]] + [(k.key_id(), k.steps) for k in _SESSION.saved]:
            for st in steps:
                for c in [st, *st.alts]:
                    recall(kid, c.cid, c.symbol)
    s = _SESSION
    if not s.steps:
        kid = s.key_id()
        cid = tonic_cid(kid)
        s.steps = [Step(cid, home_voicing(kid, spec_of(kid, cid)))]
    if s.texture not in TEXTURES:
        s.texture = "block"
    return s


def recall(kid: str, cid: str, symbol: str) -> None:
    """Make a saved chord known again after a restart. One stored under an older analysis
    (C(add9) in E♭ was VI(add9), now V(add9)/ii) is found by that id too."""
    if symbol:
        c = parse_chord(kid, symbol)
        if not has_spec(kid, cid):
            alias_chord(kid, cid, c)
    else:
        evidence.known(kid, cid)


def save_session() -> None:
    """Write the session to disk (server/app.py calls this after each request)."""
    if _SESSION is not None:
        store.save(_SESSION)


def shape() -> Shape:
    """The map's size, from walker.toml. A missing or broken file, or key, gives the default."""
    try:
        with open("walker.toml", "rb") as f:
            cfg = tomllib.load(f)
    except (OSError, tomllib.TOMLDecodeError) as e:
        print(f"walker.toml not read ({e}); using the defaults")
        cfg = {}
    limits = {"options": (2, 14), "paths": (2, 40), "depth": (1, 6)}
    return Shape(**{k: max(lo, min(hi, int(cfg[k]))) for k, (lo, hi) in limits.items() if k in cfg})


def change(edit: Callable[[str, list[Step]], list[Step]]) -> SessionView:
    """Apply an edit to the progression, so that undo can take it back. An edit that can't be
    done says why, and changes nothing."""
    s = session()
    try:
        steps = edit(s.key_id(), list(s.steps))
    except ValueError as e:
        return session_view(s, str(e))
    s.history = (s.history + [s.steps])[-40:]
    s.steps = steps
    return session_view(s)


def move_loop(lo: int, hi: int) -> None:
    s = session()
    s.loop_from, s.loop_to = lo, hi


# ---------------------------------------------------------------- views

def lead_views(kid: str, a_cid: str, a_notes: list[int], b_cid: str, b_notes: list[int]) -> list[LeadView]:
    """The voice-leading rules on the change from a to b (in time order)."""
    return [
        LeadView(voice=l.voice, kind=RULES[l.rule].kind, title=RULES[l.rule].title, text=RULES[l.rule].text, detail=l.detail)
        for l in leads(kid, spec_of(kid, a_cid), a_notes, spec_of(kid, b_cid), b_notes)
    ]


def chord_fields(kid: str, cid: str, notes: list[int]) -> dict[str, Any]:
    """What every view of a chord with notes shows."""
    c = spec_of(kid, cid)
    return {
        "cid": cid, "rn": c.rn.rstrip("*"), "symbol": c.symbol, "func": c.func, "notes": notes, "alt_rn": c.alt_rn,
        "names": voicing_names(kid, c, notes), "degrees": [degree_label(key_for(kid), c, n) for n in notes],
    }


def step_views(kid: str, steps: list[Step], options: int = 0) -> list[StepView]:
    """The steps of a progression; with `options`, also what could stand in place of each."""
    closes = progression.cadences(kid, steps)
    out: list[StepView] = []
    for i, st in enumerate(steps):
        prev = steps[i - 1] if i > 0 else None
        alts: list[AltView] = []
        for a in progression.offers(kid, steps, i, options) if options else []:
            try:
                notes = progression.voice_at(kid, steps, i, a.cid)
            except ValueError:
                continue
            alts.append(AltView(**chord_fields(kid, a.cid, notes), leads=lead_views(kid, prev.cid, prev.notes, a.cid, notes) if prev else []))
        out.append(StepView(
            **chord_fields(kid, st.cid, st.notes), index=i, cadence=closes[i], also=spec_of(kid, st.cid).also,
            rule=describe_move(kid, prev.cid, st.cid) if prev else "", alts=alts, typed=bool(st.symbol),
            leads=lead_views(kid, prev.cid, prev.notes, st.cid, st.notes) if prev else [],
        ))
    return out


def session_view(s: Session, notice: str = "") -> SessionView:
    s = session()   # an emptied progression starts again on the tonic
    kid = s.key_id()
    n = len(s.steps)
    lo = s.loop_from if 0 <= s.loop_from < n else -1
    return SessionView(
        tonic=s.tonic, mode=s.mode, key_name=key_for(kid).name(),
        style_texts=s.style_texts, style_weights=s.style_weights, texture=s.texture, drum_grid=s.drum_grid,
        llm_enabled=s.llm_enabled, synth=s.synth, extended=s.extended, bpm=s.bpm, beats_per_chord=s.beats_per_chord,
        steps=step_views(kid, s.steps, shape().options if n > 1 else 0),
        loop_from=lo, loop_to=s.loop_to if 0 <= lo <= s.loop_to < n else -1,
        can_undo=bool(s.history) or n > 1,
        saved=[SavedView(index=i, name=k.name, key_name=key_for(k.key_id()).name(), steps=step_views(k.key_id(), k.steps)) for i, k in enumerate(s.saved)],
        notice=notice, engine_url=ENGINE_PUBLIC_URL, engine_online=engine_online(), local=LOCAL,
        major_tonics=MAJOR_TONICS, minor_tonics=MINOR_TONICS,
    )


def node_view(tree: Tree, n: Node) -> ChordView:
    kid = tree.key_id
    edge: list[LeadView] = []
    if n.layer > 0:
        p = tree.nodes[n.parent]
        a, b = (n, p) if is_back(n.id) else (p, n)
        edge = lead_views(kid, a.cid, a.notes, b.cid, b.notes)
    c = spec_of(kid, n.cid)
    return ChordView(
        **chord_fields(kid, n.cid, n.notes), id=n.id, parent=n.parent, layer=n.layer, status=n.status, family=c.family, also=c.also,
        chance=round(n.move.chance, 4) if n.move else 0.0, seen=n.move.seen if n.move else 0, out_of=n.move.of if n.move else 0,
        total=r2(n.total), rule=n.rule, cadence=n.cadence, cadence_name=CADENCE_NAMES.get(n.cadence, ""), leads=edge,
    )


# ---------------------------------------------------------------- settings

def get_state() -> SessionView:
    s = session()
    send_style_layers(s.style_texts, s.style_weights)
    settings: dict[str, Any] = {"bpm": s.bpm, "beats_per_chord": s.beats_per_chord, "texture": s.texture}
    if LOCAL:
        settings["synth"] = synth_on(s)
    if s.drum_grid:
        settings["drum_grid"] = json.loads(s.drum_grid)
    send_settings(settings)
    try:
        send_composer(store.load_composer().model_dump(mode="json"))
    except ValueError as e:
        print(e)  # the Composer page shows it too (get_composer)
    return session_view(s)


def set_extended(on: bool) -> SessionView:
    """Let the added-note chords (add9, add11, 6) be suggested or not. The progression is
    carried over: a chord the other vocabulary lacks becomes the same chord typed in."""
    s = session()
    return rekey(s.tonic, s.mode, on)


def set_key(tonic: str, mode: str) -> SessionView:
    """Change key: the progression (and its undo history) is transposed, not cleared."""
    return rekey(tonic, "minor" if mode == "minor" else "major", session().extended)


def rekey(tonic: str, mode: str, extended: bool) -> SessionView:
    s = session()
    a, b = s.key_id(), key_id_of(tonic, mode, extended)
    if a != b:
        s.steps = progression.transpose(a, b, s.steps)
        s.history = [progression.transpose(a, b, past) for past in s.history]
    s.tonic, s.mode, s.extended = tonic, mode, extended
    return session_view(s)


def set_tempo(bpm: float, beats_per_chord: int) -> SessionView:
    s = session()
    s.bpm = max(40.0, min(180.0, bpm))
    s.beats_per_chord = max(1, min(8, beats_per_chord))
    send_settings({"bpm": s.bpm, "beats_per_chord": s.beats_per_chord})
    return session_view(s)


def set_texture(texture: str) -> SessionView:
    """How the engine plays inside each chord: block | arpeggio | improvise."""
    s = session()
    if texture in TEXTURES:
        s.texture = texture
        send_settings({"texture": texture})
    return session_view(s)


def set_drums(grid: str) -> SessionView:
    """The Drums page's grid (JSON: mode, bars, per_beat, cells, after_hit; see
    audio_engine/engine.py), sent to the engine as its drum_pianoroll input. Kept only
    if the engine accepts it (or is offline: it gets it with the state on reconnect)."""
    s = session()
    parsed = json.loads(grid)
    if send_settings({"drum_grid": parsed}) or not engine_online():
        s.drum_grid = json.dumps(parsed)
    return session_view(s)


def set_synth(on: bool) -> SessionView:
    """Play the progression on the engine's built-in synth instead of Magenta (which then
    generates nothing), or go back to Magenta. Local mode only."""
    require_local("the built-in synth")
    s = session()
    s.synth = on
    send_settings({"synth": on})
    return session_view(s)


def set_llm(enabled: bool) -> SessionView:
    """Allow or forbid LLM calls. Ollama shares the GPU with Magenta, so turning this
    off guarantees the LLM never competes with real-time generation. Local mode only."""
    require_local("LLM path descriptions")
    s = session()
    s.llm_enabled = enabled
    return session_view(s)


def set_style_layers(texts: list[str], weights: list[float]) -> SessionView:
    """Set the sound as a blend of MusicCoCa prompts, each with a weight (0..1)."""
    s = session()
    keep: list[str] = []
    amounts: list[float] = []
    for (t, w) in zip(texts, weights):
        if t.strip():
            keep.append(t.strip())
            amounts.append(max(0.0, min(1.0, float(w))))
    if keep:
        s.style_texts = keep
        s.style_weights = amounts
        send_style_layers(s.style_texts, s.style_weights)
    return session_view(s)


# ---------------------------------------------------------------- prompts and cues

def get_composer() -> Composer:
    """The Composer page's always-on prompts and cues (data/composer.json)."""
    return store.load_composer()


def set_composer(composer: Composer) -> Composer:
    """Save the prompts and cues and give them to the engine. An offline engine gets them with the
    rest of the state when it is back."""
    store.save_composer(composer)
    send_composer(composer.model_dump(mode="json"))
    return composer


# ---------------------------------------------------------------- the map

def explore() -> SearchView:
    """The chord map: what can follow the last chord, and what can lead to the first."""
    global _TREE, _TREE_ID
    s = session()
    _TREE = Tree(s.key_id(), [(st.cid, st.notes) for st in s.steps], shape())
    _TREE_ID += 1
    return SearchView(
        search_id=_TREE_ID, key_name=key_for(_TREE.key_id).name(), depth=_TREE.shape.depth, source=evidence.source(),
        start=node_view(_TREE, _TREE.nodes[0]), nodes=[node_view(_TREE, n) for n in _TREE.all(False)],
        back_start=node_view(_TREE, _TREE.nodes[BACK_BASE]), back_nodes=[node_view(_TREE, n) for n in _TREE.all(True)],
    )


def tree_for(search_id: int) -> Tree | None:
    """The map the page is looking at, unless it has been replaced since."""
    return _TREE if search_id == _TREE_ID else None


def add_path(search_id: int, node_id: int, whole: bool) -> SessionView:
    """Keep the path to `node_id` in the progression (whole=True) or only its first chord."""
    s = session()
    tree = tree_for(search_id)
    if tree is None or not tree.chain(node_id):
        return session_view(s)
    before, lo, hi = len(s.steps), s.loop_from, s.loop_to
    view = change(lambda kid, steps: progression.keep_path(steps, tree, node_id, whole))
    if is_back(node_id) and lo >= 0:
        by = len(s.steps) - before
        move_loop(lo + by, hi + by if hi >= 0 else -1)
        view = session_view(s)
    return view


def add_option(search_id: int, parent_ids: list[int], text: str, force: bool = False) -> OptionResult:
    """Type a chord into a column of the map. It joins every chord of the column before it
    that it is known to go with (`force`: all of them), and is planned on from."""
    tree = tree_for(search_id)
    if tree is None:
        return OptionResult(nodes=[], notice="that map has been replaced; try again")
    try:
        made, note = tree.type_chord(parent_ids, text.strip(), force)
    except ValueError as e:
        return OptionResult(nodes=[], notice=str(e))
    return OptionResult(nodes=[node_view(tree, n) for n in made], notice="", info=note)


def describe(search_id: int, node_id: int) -> PathStory:
    """Ask the LLM (server.narrate) to characterise the path to a node of the map. It only
    puts into words what the map already says. Local mode only."""
    require_local("LLM path descriptions")
    s = session()
    if not s.llm_enabled:
        return PathStory(title="", mood="", explanation="LLM calls are switched off (so Magenta keeps the GPU).")
    tree = tree_for(search_id)
    if tree is None or not tree.chain(node_id):
        return PathStory(title="", mood="", explanation="That map has been replaced.")
    root = tree.nodes[BACK_BASE if is_back(node_id) else 0]
    path = [root, *tree.chain(node_id)]
    if is_back(node_id):
        path.reverse()
    kid = tree.key_id
    chords = " → ".join(f"{spec_of(kid, n.cid).rn} ({spec_of(kid, n.cid).symbol})" for n in path)
    notes = [f"{l.title}: {l.detail}" for a, b in zip(path, path[1:]) for l in lead_views(kid, a.cid, a.notes, b.cid, b.notes) if l.kind != "hold"]
    try:
        return narrate_path(key_for(kid).name(), chords, path[-1].cadence and CADENCE_NAMES[path[-1].cadence] or "open",
                            [n.rule for n in path if n.rule], list(dict.fromkeys(notes))[:12])
    except Exception as e:
        return PathStory(title="", mood="", explanation=f"The language model is unavailable ({str(e)[:160]}).")


# ---------------------------------------------------------------- editing the progression

def undo() -> SessionView:
    s = session()
    move_loop(-1, -1)
    if s.history:
        s.steps, s.history = s.history[-1], s.history[:-1]
    elif len(s.steps) > 1:
        s.steps = s.steps[:-1]
    return session_view(s)


def clear_progression() -> SessionView:
    move_loop(-1, -1)
    return change(lambda kid, steps: [])


def split_symbols(text: str) -> list[str]:
    """Split typed input like "Gm/D -> Cm/Eb, Gm/Bb  D/A" into chord symbols."""
    for mark in ("→", "->", ",", "|", ";"):
        text = text.replace(mark, " ")
    return [t for t in text.split() if t != "-"]


def add_chords(text: str, where: str) -> SessionView:
    """Add typed chords to the progression: "after" the last chord, "before" the first,
    "first" in place of the first chord, or "replace" the whole progression."""
    s = session()
    symbols = split_symbols(text)
    if not symbols:
        return session_view(s, "type one or more chord symbols, e.g. Gm/D Cm/Eb D/A")
    before, lo, hi = len(s.steps), s.loop_from, s.loop_to

    def edit(kid: str, steps: list[Step]) -> list[Step]:
        if where != "first":
            return progression.type_in(kid, steps, symbols, where)
        steps = progression.put(kid, steps, 0, parse_chord(kid, symbols[-1]).cid, symbols[-1])
        return progression.type_in(kid, steps, symbols[:-1], "before") if symbols[1:] else steps

    view = change(edit)
    by = len(s.steps) - before
    if view.notice or (lo < 0 and where != "replace"):
        return view
    if where == "replace":
        move_loop(-1, -1)
    elif where in ("before", "first"):
        move_loop(lo + by, hi + by if hi >= 0 else -1)
    return session_view(s)


def replace_step(index: int, text: str) -> SessionView:
    """Replace the kept chord at `index` with a typed one. The old one stays on offer."""
    symbol = text.strip()
    if not 0 <= index < len(session().steps) or not symbol:
        return session_view(session())
    return change(lambda kid, steps: progression.put(kid, steps, index, parse_chord(kid, symbol).cid, symbol))


def swap_step(index: int, cid: str) -> SessionView:
    """Swap the kept chord at `index` for one of those on offer beside it."""
    if not 0 <= index < len(session().steps):
        return session_view(session())
    return change(lambda kid, steps: progression.swap(kid, steps, index, cid, shape().options))


def remove_step(index: int) -> SessionView:
    """Take back a typed chord: the chord it replaced returns, or else the step goes."""
    s = session()
    if not 0 <= index < len(s.steps) or not s.steps[index].symbol:
        return session_view(s)
    move_loop(-1, -1)
    return change(lambda kid, steps: progression.untype(kid, steps, index))


def drop_step(index: int) -> SessionView:
    """Take the kept chord at `index` out of the progression (the last one left stays)."""
    s = session()
    if not 0 <= index < len(s.steps) or len(s.steps) < 2:
        return session_view(s)
    lo, hi = s.loop_from, s.loop_to
    if index in (lo, hi):
        lo = hi = -1   # the loop keeps its chords where it can
    move_loop(lo - 1 if lo > index else lo, hi - 1 if hi > index else hi)
    return change(lambda kid, steps: progression.take_out(kid, steps, index))


def set_loop(start: int, end: int) -> SessionView:
    """Set the loop range: steps `start`..`end` (end -1: to the last chord; start -1:
    the default, just the last chord). The Progression bar decides what clicks mean."""
    move_loop(start, end)
    return session_view(session())


# ---------------------------------------------------------------- saved progressions

def new_progression(s: Session) -> None:
    s.steps, s.history = [], []
    move_loop(-1, -1)


def commit_progression(name: str) -> SessionView:
    """Commit the progression: keep it (named, in its key) and start a fresh one."""
    s = session()
    s.saved = s.saved + [Saved(name.strip() or f"Progression {len(s.saved) + 1}", s.tonic, s.mode, s.steps, s.extended)]
    new_progression(s)
    return session_view(s)


def rename_saved(index: int, name: str) -> SessionView:
    """Rename a committed progression (a blank name leaves it as it was)."""
    s = session()
    if 0 <= index < len(s.saved) and name.strip():
        s.saved[index].name = name.strip()
    return session_view(s)


def delete_saved(index: int) -> SessionView:
    """Forget a committed progression."""
    s = session()
    s.saved = [kept for i, kept in enumerate(s.saved) if i != index]
    return session_view(s)


def resume_saved(index: int) -> SessionView:
    """Make a committed progression current again. The current one is committed in its
    place first, unless it is still just the opening tonic."""
    s = session()
    if not 0 <= index < len(s.saved):
        return session_view(s)
    kept = s.saved.pop(index)
    if len(s.steps) > 1:
        s.saved.append(Saved(f"Progression {len(s.saved) + 2}", s.tonic, s.mode, s.steps, s.extended))
    new_progression(s)
    s.tonic, s.mode, s.extended, s.steps = kept.tonic, kept.mode, kept.extended, kept.steps
    return session_view(s)


def restart_engine() -> bool:
    """Restart the audio engine process (for when the audio glitches). The client calls
    get_state once the engine is back, which re-sends the sound, settings and chord.
    Local mode only: it starts the local Magenta engine."""
    require_local("Restarting the engine")
    return relaunch_engine()
