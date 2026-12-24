"""The prompts and cues as data (saved by the app server as data/composer.json).

There are two parts:

* `prompts`: the style prompts that always play.
* `cues`: named changes that an event starts. "When the piano is touched, high piano for
  4 bars" is one cue. For its length a cue adds its own prompts, can turn the always-on
  prompts down, and can take over the notes, the drums and the sampling controls.

When several cues play at once their prompts add up and their `others` multiply. For
notes, drums and each sampling control, the cue nearest the top of the list wins.
"""

from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# The MRT2 server embeds a prompt the first time its weight is above 0, and generates
# nothing meanwhile (about 1 s, longer than the audio buffered ahead). So the prompts of
# cues that aren't playing are sent along at this weight, too small to hear: they are
# embedded when they are loaded, not when an event starts the cue.
READY_WEIGHT = 1e-6

BAR_BEATS = 4  # a bar is 4 beats, as on the Drums page


class Part(BaseModel):
    # a misspelt key in a hand-edited file is an error, not a setting that does nothing
    model_config = ConfigDict(extra="forbid")


class Prompt(Part):
    """One MusicCoCa text prompt and its weight in the style blend."""
    text: str = Field(max_length=300)
    weight: float = Field(default=1.0, ge=0.0, le=2.0)

    @field_validator("text")
    @classmethod
    def _strip(cls, v: str) -> str:
        return v.strip()


class Notes(Part):
    """What a cue does to the NOTES lane.

    play: keep (the texture in the top bar) | block | arpeggio | improvise (that texture)
          | free (the model chooses every pitch in the range) | silent
    low, high: the MIDI range the notes are kept in; chords move by octaves to fit
    """
    play: Literal["keep", "block", "arpeggio", "improvise", "free", "silent"] = "keep"
    low: int | None = Field(default=None, ge=0, le=127)
    high: int | None = Field(default=None, ge=0, le=127)

    @model_validator(mode="after")
    def _range(self) -> "Notes":
        lo, hi = self.low, self.high
        if (lo is None) != (hi is None):
            raise ValueError("a note range needs both low and high")
        if lo is not None and hi is not None and hi - lo < 11:
            raise ValueError("a note range must span an octave (high at least low + 11), so every chord tone fits")
        return self


class Drums(Part):
    """What a cue does to the DRUMS lane: keep (the Drums page) | free (the model drums as
    it likes) | silent | grid (the Drums page's grid, even while that page is off)."""
    play: Literal["keep", "free", "silent", "grid"] = "keep"


class Controls(Part):
    """Sampling controls a cue sets, under MRT2's names. None leaves one as it is."""
    musiccoca: float | None = Field(default=None, ge=-1.0, le=7.0)
    notes: float | None = Field(default=None, ge=-1.0, le=7.0)
    drums: float | None = Field(default=None, ge=-1.0, le=7.0)
    temperature: float | None = Field(default=None, ge=0.1, le=3.0)


class Cue(Part):
    id: str = Field(min_length=1, max_length=60)
    name: str = Field(default="New cue", max_length=80)
    on: list[str] = []                 # the events that start it, e.g. "piano.touched"
    start: Literal["now", "beat", "bar"] = "bar"   # when it comes in after the event
    bars: int = Field(default=4, ge=0, le=128)     # its length; 0: until it is stopped
    again: Literal["restart", "extend", "ignore"] = "restart"   # its event, while it plays
    then: str = ""                     # the id of the cue that follows it ("": none)
    prompts: list[Prompt] = []
    others: float = Field(default=1.0, ge=0.0, le=1.0)   # x the always-on prompts meanwhile
    fade_beats: float = Field(default=0.0, ge=0.0, le=64.0)   # prompts fade in and out over this
    notes: Notes = Notes()
    drums: Drums = Drums()
    controls: Controls = Controls()

    @field_validator("on")
    @classmethod
    def _events(cls, v: list[str]) -> list[str]:
        return list(dict.fromkeys(e for e in (event_name(x) for x in v) if e))


class Composer(Part):
    prompts: list[Prompt] = []
    # add: on top of the recipe the camera page sends (client_midi /prompts).
    # own: these prompts are the whole recipe (client_midi /recipe).
    prompt_route: Literal["add", "own"] = "add"
    cues: list[Cue] = []

    def texts(self) -> list[str]:
        """Every prompt in it, once."""
        every = [*self.prompts, *(p for c in self.cues for p in c.prompts)]
        return list(dict.fromkeys(p.text for p in every if p.text))

    @model_validator(mode="after")
    def _links(self) -> "Composer":
        ids = [c.id for c in self.cues]
        if len(set(ids)) != len(ids):
            raise ValueError("two cues have the same id")
        for c in self.cues:
            if c.then and c.then not in ids:
                raise ValueError(f"cue {c.name!r}: the cue that follows it ({c.then!r}) doesn't exist")
            if c.then and c.bars == 0:
                raise ValueError(f"cue {c.name!r}: it plays until stopped, so nothing can follow it")
        return self


def event_name(text: str) -> str:
    """Events are compared in this form: lower case, no spaces around."""
    return str(text).strip().lower()


def starter() -> Composer:
    """What a new session starts with: one cue, to try and to edit."""
    return Composer(cues=[Cue(
        id="high-piano", name="High piano", on=["piano.touched"], bars=4, others=0.3, fade_beats=2,
        prompts=[Prompt(text="bright solo piano, high register")],
        notes=Notes(play="arpeggio", low=72, high=96),
    )])


def loads(text: str) -> Composer:
    return Composer.model_validate(json.loads(text))
