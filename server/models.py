"""Wire types: what the endpoints return to the page.

FastAPI publishes them as the OpenAPI schema the client's TypeScript types are
generated from (client/src/api-types.ts, `npm run gen-types`).
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class ChordView(BaseModel):
    """A chord on the map."""
    id: int
    parent: int
    layer: int
    status: str        # start | plan | typed | grown (planned on from a typed chord)
    cid: str
    rn: str
    symbol: str
    func: str
    family: str
    notes: list[int]
    names: list[str]
    degrees: list[str] = []      # scale degree of each voice
    alt_rn: str = ""   # the other Roman numeral for the same pitches (VI for V/ii)
    also: str = ""     # why each name applies
    chance: float      # its share of what comes there, given the two chords before
    seen: int          # how often it came straight after the chord before, ...
    out_of: int        # ... out of how many
    total: float       # surprise of the whole path to here, in bits (lower: more usual)
    rule: str          # what theory calls the move
    cadence: str       # where the plan closes ("" along the way)
    cadence_name: str
    leads: list[LeadView] = []   # the edge between this chord and its parent, in time order


class SearchView(BaseModel):
    search_id: int
    key_name: str
    depth: int
    source: str        # what the chances were counted in
    start: ChordView
    nodes: list[ChordView]
    # the backward tree: what could come before the first chord (ids from BACK_BASE)
    back_start: ChordView
    back_nodes: list[ChordView]


class AltView(BaseModel):
    cid: str
    rn: str
    symbol: str
    func: str
    notes: list[int]   # voiced from the chord before (or into the one after)
    alt_rn: str = ""
    names: list[str] = []
    degrees: list[str] = []
    leads: list[LeadView] = []   # the edge into it from the kept chord before


class LeadView(BaseModel):
    """One voice-leading rule bearing on one voice of a chord change (theory.leading)."""
    voice: int
    kind: str
    title: str
    text: str
    detail: str


class StepView(BaseModel):
    index: int
    cid: str
    rn: str
    symbol: str
    func: str
    notes: list[int]
    names: list[str]
    rule: str
    cadence: str
    degrees: list[str] = []      # scale degree of each voice, e.g. "2̂", "♯4̂"
    alt_rn: str = ""             # the other Roman numeral for the same pitches
    also: str = ""               # why each name applies
    alts: list[AltView] = []
    leads: list[LeadView] = []   # the edge into this chord from the one before
    typed: bool = False          # typed in by the composer (removable)


class SavedView(BaseModel):
    index: int
    name: str
    key_name: str
    steps: list[StepView]


class SessionView(BaseModel):
    tonic: str
    mode: str
    key_name: str
    style_texts: list[str]
    style_weights: list[float]
    texture: str
    drum_grid: str
    llm_enabled: bool
    synth: bool = False   # local mode: the built-in synth plays instead of Magenta
    extended: bool
    bpm: float
    beats_per_chord: int
    steps: list[StepView]
    loop_from: int
    loop_to: int
    can_undo: bool
    saved: list[SavedView]
    notice: str
    engine_url: str
    engine_online: bool
    local: bool
    major_tonics: list[str]
    minor_tonics: list[str]


class OptionResult(BaseModel):
    nodes: list[ChordView]
    notice: str
    info: str = ""   # set when another form of the typed chord was used


class PathStory(BaseModel):
    title: str = Field(description="An evocative 2-5 word name for the progression, like a chapter title.")
    mood: str = Field(description="One sentence on the emotional character of the progression.")
    explanation: str = Field(
        description="Two sentences a composer would find useful: why the progression works in terms of "
        "harmonic function, voice leading, and how it closes."
    )
