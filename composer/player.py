"""Plays cues on the beat clock.

`event()` may be called from any thread. `tick()` is called by the engine's conductor once
per 40 ms frame with the beat position; it starts and ends cues and leaves the result in
`mix`: what the cues ask for on this frame. A cue starts on the next beat or bar
and ends exactly `bars` bars later.
"""

from __future__ import annotations

import math
import threading
from collections import deque
from dataclasses import dataclass, field, replace

from composer.model import BAR_BEATS, Composer, Cue, event_name

EPS = 1e-6
WEIGHT_STEP = 0.02  # fading weights are rounded to this, so a fade is a few dozen steps


@dataclass(frozen=True)
class Mix:
    """What the prompts and cues ask for now. Compared frame to frame: equal means nothing to send."""
    prompts: tuple = ()                    # ((text, weight), ...), summed over all sources
    prompt_sources: tuple = ()             # ((text, weight, source), ...), one per source
    others: float = 1.0                    # x the always-on prompts, the Drums page's included
    notes_play: str = "keep"
    note_range: tuple | None = None        # (low, high) MIDI, or None
    drums_play: str = "keep"
    controls: tuple = ()                   # ((name, value), ...) the cues set
    sources: tuple = ()                    # ((lane, cue name), ...) who set notes/drums/controls

    def notes_key(self) -> tuple:
        return self.notes_play, self.note_range


@dataclass
class Playing:
    cue: Cue
    by: str            # the event (or "page", or the cue before it) that started it
    start: float       # beat position
    end: float         # beat position; inf: until stopped

    def level(self, beat: float) -> float:
        """0..1: how far the cue's prompts are faded in."""
        fade = self.cue.fade_beats
        if math.isfinite(self.end):
            fade = min(fade, (self.end - self.start) / 2)  # a short cue still reaches full level
        if fade <= 0:
            return 1.0
        level = min(1.0, (beat - self.start) / fade)
        if math.isfinite(self.end):
            level = min(level, (self.end - beat) / fade)
        return max(0.0, level)


@dataclass
class Armed:
    cue: Cue
    by: str
    at: float          # the beat position it starts at


@dataclass
class Heard:
    """One event, as the log shows it."""
    n: int
    name: str
    beat: float
    did: list = field(default_factory=list)   # what it caused, in words


class CuePlayer:
    def __init__(self, composer: Composer | None = None):
        self._lock = threading.RLock()
        self.composer = composer or Composer()
        self.beat = 0.0
        self.playing: list[Playing] = []
        self.armed: list[Armed] = []
        self.heard: deque[Heard] = deque(maxlen=100)
        self._n = 0
        self._why: list[str] = []
        self.mix = self._make_mix()

    # ------------------------------------------------------------ any thread

    def load(self, composer: Composer) -> None:
        """Replace the prompts and cues. Cues that are playing go on, with their new contents."""
        with self._lock:
            by_id = {c.id: c for c in composer.cues}
            self.composer = composer
            kept = []
            for p in self.playing:
                cue = by_id.get(p.cue.id)
                if cue is None:
                    continue
                if cue.bars != p.cue.bars:
                    p.end = self._end(cue, p.start)
                p.cue = cue
                kept.append(p)
            self.playing = kept
            self.armed = [replace(a, cue=by_id[a.cue.id]) for a in self.armed if a.cue.id in by_id]
            self._why.append("Composer page edited")

    def event(self, name: str) -> Heard:
        """Something happened (an object was touched): start the cues that listen for it."""
        with self._lock:
            name = event_name(name)
            if not name:
                raise ValueError("an event needs a name")
            heard = self._hear(name)
            for cue in self.composer.cues:
                if name in cue.on:
                    heard.did.append(self._trigger(cue, name))
            return heard

    def start(self, cue_id: str) -> Heard:
        """Start one cue by hand, as its event would."""
        with self._lock:
            cue = self._cue(cue_id)
            heard = self._hear("page")
            heard.did.append(self._trigger(cue, "page"))
            return heard

    def stop(self, cue_id: str = "") -> Heard:
        """Stop one cue, or all of them, on the next frame. Nothing follows a stopped cue."""
        with self._lock:
            name = self._cue(cue_id).name if cue_id else ""
            heard = self._hear("stop")
            gone = [x.cue.name for x in [*self.playing, *self.armed] if not cue_id or x.cue.id == cue_id]
            self.playing = [p for p in self.playing if cue_id and p.cue.id != cue_id]
            self.armed = [a for a in self.armed if cue_id and a.cue.id != cue_id]
            for g in dict.fromkeys(gone):
                heard.did.append(f"{g} stopped")
                self._why.append(f"cue {g} stopped")
            if not gone:
                heard.did.append(f"{name} was not playing" if name else "nothing was playing")
            return heard

    def view(self) -> dict:
        """For the page: what is playing, what is about to, and the events heard."""
        with self._lock:
            bar = self.beat / BAR_BEATS
            return {
                "beat": round(self.beat, 3),
                "bar_beat": int(math.floor(self.beat + EPS)) % BAR_BEATS,
                "bar": int(math.floor(bar + EPS / BAR_BEATS)),
                "playing": [{
                    "id": p.cue.id, "name": p.cue.name, "by": p.by,
                    "beats_in": round(self.beat - p.start, 2),
                    "beats": None if math.isinf(p.end) else round(p.end - p.start, 2),
                    "level": round(p.level(self.beat), 2),
                } for p in self.playing],
                "armed": [{"id": a.cue.id, "name": a.cue.name, "by": a.by,
                           "beats_left": round(max(0.0, a.at - self.beat), 2)} for a in self.armed],
                "events": [{"n": h.n, "name": h.name, "did": list(h.did)} for h in list(self.heard)[-30:]],
                "mix": {
                    "prompts": [{"text": t, "weight": w, "source": s} for t, w, s in self.mix.prompt_sources],
                    "others": self.mix.others,
                    "sources": dict(self.mix.sources),
                },
            }

    # ------------------------------------------------------------ the frame clock

    def tick(self, beat: float) -> list[str]:
        """Move to this beat position. Returns why the mix changed (empty: it didn't)."""
        with self._lock:
            self.beat = beat
            # ends first: a cue that follows starts at the exact beat the last one ends
            for p in [p for p in self.playing if beat >= p.end - EPS]:
                if p not in self.playing:
                    continue  # replaced by a cue that followed one that ended just now
                self.playing.remove(p)
                self._why.append(f"cue {p.cue.name} ended")
                if p.cue.then:
                    self._begin(self._cue(p.cue.then), f"after {p.cue.name}", p.end)
            for a in [a for a in self.armed if beat >= a.at - EPS]:
                self.armed.remove(a)
                self._begin(a.cue, a.by, beat if a.cue.start == "now" else a.at)
            mix = self._make_mix()
            why, self._why = self._why, []
            if mix == self.mix:
                return []
            self.mix = mix
            # no cue began or ended, so the weights moved: the cues that fade did it
            return why or [f"cue {p.cue.name} fading" for p in self.playing if p.cue.fade_beats > 0]

    # ------------------------------------------------------------ inside the lock

    def _cue(self, cue_id: str) -> Cue:
        for c in self.composer.cues:
            if c.id == cue_id:
                return c
        raise ValueError(f"no cue {cue_id!r}")

    def _hear(self, name: str) -> Heard:
        self._n += 1
        h = Heard(self._n, name, self.beat)
        self.heard.append(h)
        return h

    @staticmethod
    def _end(cue: Cue, start: float) -> float:
        return start + cue.bars * BAR_BEATS if cue.bars else math.inf

    def _trigger(self, cue: Cue, by: str) -> str:
        now = next((p for p in self.playing if p.cue.id == cue.id), None)
        if now is not None and cue.again == "ignore":
            return f"{cue.name} is already playing"
        if now is not None and cue.again == "extend":
            now.end += cue.bars * BAR_BEATS  # inf stays inf
            return f"{cue.name} extended by {cue.bars} bars" if cue.bars else f"{cue.name} is already playing"
        if any(a.cue.id == cue.id for a in self.armed):
            return f"{cue.name} is already about to start"
        # strictly after `beat`: the current frame has been made already
        unit = {"now": 0, "beat": 1, "bar": BAR_BEATS}[cue.start]
        at = self.beat if not unit else (math.floor(self.beat / unit + EPS) + 1) * unit
        self.armed.append(Armed(cue, by, at))
        when = {"now": "now", "beat": "on the next beat", "bar": "on the next bar"}[cue.start]
        return f"{cue.name} {'starts' if now is None else 'restarts'} {when}"

    def _begin(self, cue: Cue, by: str, at: float) -> None:
        self.playing = [p for p in self.playing if p.cue.id != cue.id]
        self.playing.append(Playing(cue, by, at, self._end(cue, at)))
        self._why.append(f"cue {cue.name} started ({by})")

    def _make_mix(self) -> Mix:
        order = {c.id: i for i, c in enumerate(self.composer.cues)}
        cues = sorted(self.playing, key=lambda p: order[p.cue.id])  # the top of the list first
        others = 1.0
        for p in cues:
            others *= 1.0 + (p.cue.others - 1.0) * p.level(self.beat)
        rows: list[tuple] = [(p.text, _step(p.weight * others), "always on") for p in self.composer.prompts if p.text]
        for p in cues:
            level = p.level(self.beat)
            rows += [(q.text, _step(q.weight * level), p.cue.name) for q in p.cue.prompts if q.text]
        total: dict[str, float] = {}
        for text, weight, _ in rows:
            total[text] = round(total.get(text, 0.0) + weight, 3)
        notes = next((p for p in cues if p.cue.notes.play != "keep"), None)
        ranged = next((p for p in cues if p.cue.notes.low is not None), None)
        drums = next((p for p in cues if p.cue.drums.play != "keep"), None)
        controls, sources = {}, {}
        for p in cues:
            for name, value in p.cue.controls.model_dump(exclude_none=True).items():
                if name not in controls:
                    controls[name], sources[name] = value, p.cue.name
        if notes or ranged:
            sources["notes_lane"] = " + ".join(dict.fromkeys(p.cue.name for p in (notes, ranged) if p))
        if drums:
            sources["drums_lane"] = drums.cue.name
        return Mix(
            prompts=tuple((t, w) for t, w in total.items() if w > 0),
            prompt_sources=tuple(rows),
            others=_step(others),
            notes_play=notes.cue.notes.play if notes else "keep",
            note_range=(ranged.cue.notes.low, ranged.cue.notes.high) if ranged else None,
            drums_play=drums.cue.drums.play if drums else "keep",
            controls=tuple(controls.items()),
            sources=tuple(sources.items()),
        )


def _step(weight: float) -> float:
    return round(round(weight / WEIGHT_STEP) * WEIGHT_STEP, 3)


def fold(pitch: int, low: int, high: int) -> int:
    """`pitch` moved by octaves into low..high (which spans at least an octave)."""
    while pitch < low:
        pitch += 12
    while pitch > high:
        pitch -= 12
    return pitch


def fold_chord(notes: list, low: int, high: int) -> list:
    """A voicing moved into a range: first as a whole, by octaves, so its shape is kept;
    then any voice still outside is moved alone. Voices that meet become one."""
    if not notes:
        return []
    middle = (min(notes) + max(notes)) / 2
    shift = 12 * round(((low + high) / 2 - middle) / 12)
    return sorted({fold(n + shift, low, high) for n in notes})
