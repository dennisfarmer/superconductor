"""composer/ (cues on the beat clock) and what the engine makes of it."""

import json
import math
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "audio_engine"))
from composer.model import Composer, Cue, starter  # noqa: E402
from composer.player import CuePlayer, fold_chord  # noqa: E402
from engine import Chord, Conductor, Settings, SinkEngine, Timeline, loop_frames  # noqa: E402

STEP = 0.056  # beats per frame at 84 bpm


def comp(*cues, prompts=(), route="add"):
    return Composer(cues=list(cues), prompts=list(prompts), prompt_route=route)


def run(player, start, end):
    """Tick from start to end (beats); the beats at which the mix changed, with why."""
    out = []
    for i in range(round(start / STEP), round(end / STEP)):
        why = player.tick(i * STEP)
        if why:
            out.append((i * STEP, why))
    return out


def test_cue_starts_on_the_next_bar_and_lasts_its_bars():
    p = CuePlayer(comp(Cue(id="a", on=["Piano.Touched "], bars=2, prompts=[{"text": "piano"}])))
    run(p, 0, 1.5)
    assert p.event("piano.touched").did == ["New cue starts on the next bar"]
    changes = run(p, 1.5, 20)
    assert [round(b) for b, _ in changes] == [4, 12]
    assert 4 <= changes[0][0] < 4 + STEP and 12 <= changes[1][0] < 12 + STEP
    assert p.mix.prompts == ()


def test_event_nobody_listens_for_is_kept():
    p = CuePlayer(comp())
    p.event("lamp.moved")
    assert p.view()["events"] == [{"n": 1, "name": "lamp.moved", "did": []}]


def test_again():
    def cue(again):
        return Cue(id="a", on=["x"], bars=1, start="now", again=again, prompts=[{"text": "p"}])
    ends = {}
    for again in ("restart", "extend", "ignore"):
        p = CuePlayer(comp(cue(again)))
        p.event("x")
        run(p, 0, 3)
        p.event("x")
        ends[again] = round(run(p, 3, 20)[-1][0])
    assert ends == {"restart": 7, "extend": 8, "ignore": 4}


def test_chain_has_no_gap_and_stop_ends_it():
    p = CuePlayer(comp(Cue(id="a", on=["x"], bars=1, then="b", prompts=[{"text": "one"}]),
                       Cue(id="b", bars=1, then="a", prompts=[{"text": "two"}])))
    p.event("x")
    heard = []
    for i in range(round(4.1 / STEP), round(30 / STEP)):
        p.tick(i * STEP)
        heard.append(p.mix.prompts)
    assert all(len(m) == 1 for m in heard) and {m[0][0] for m in heard} == {"one", "two"}
    p.stop()
    p.tick(31)
    p.tick(60)
    assert p.mix.prompts == () and not p.playing


def test_overlapping_cues_add_prompts_and_the_top_one_wins_the_lanes():
    p = CuePlayer(comp(
        Cue(id="top", on=["x"], start="now", others=0.5, prompts=[{"text": "t"}], notes={"play": "free"}, controls={"notes": 5}),
        Cue(id="low", on=["x"], start="now", others=0.5, prompts=[{"text": "l"}, {"text": "t"}], notes={"play": "silent"},
            drums={"play": "free"}, controls={"notes": 1, "temperature": 0.8}),
        prompts=[{"text": "base", "weight": 0.8}]))
    p.event("x")
    p.tick(0.1)
    assert dict(p.mix.prompts) == {"base": 0.2, "t": 2.0, "l": 1.0}
    assert (p.mix.notes_play, p.mix.drums_play) == ("free", "free")
    assert dict(p.mix.controls) == {"notes": 5, "temperature": 0.8}


def test_fade_rises_and_returns_within_the_cue():
    p = CuePlayer(comp(Cue(id="a", on=["x"], start="now", bars=2, fade_beats=2, others=0, prompts=[{"text": "p"}]),
                       prompts=[{"text": "base"}]))
    p.event("x")
    at = {}
    for i in range(0, round(9 / STEP)):
        p.tick(i * STEP)
        at[round(i * STEP, 1)] = dict(p.mix.prompts)
    assert at[1.0]["p"] == pytest.approx(0.5, abs=0.05) and at[1.0]["base"] == pytest.approx(0.5, abs=0.05)
    assert at[4.0] == {"p": 1.0} and at[8.5] == {"base": 1.0}


def test_editing_keeps_a_playing_cue():
    p = CuePlayer(comp(Cue(id="a", on=["x"], start="now", bars=2, prompts=[{"text": "p"}])))
    p.event("x")
    p.tick(0.1)
    p.load(comp(Cue(id="a", bars=1, prompts=[{"text": "q"}])))
    assert p.tick(0.2) and dict(p.mix.prompts) == {"q": 1.0}
    p.tick(4.2)
    assert not p.playing
    p.load(comp())
    p.tick(5)


@pytest.mark.parametrize("bad", [
    {"cues": [{"id": "a"}, {"id": "a"}]},
    {"cues": [{"id": "a", "then": "b"}]},
    {"cues": [{"id": "a", "notes": {"low": 60, "high": 65}}]},
    {"cues": [{"id": "a", "notes": {"low": 60}}]},
    {"cues": [{"id": "a", "barz": 3}]},
])
def test_bad_input_are_refused(bad):
    with pytest.raises(ValidationError):
        Composer.model_validate(bad)


def test_fold_chord():
    assert fold_chord([48, 55, 64, 72], 72, 96) == [72, 79, 88, 96]
    for low in range(0, 116):
        assert all(low <= n <= low + 11 for n in fold_chord([36, 52, 67, 96], low, low + 11))


# ------------------------------------------------------------ the conductor

def frames(c, n):
    return [c.next_frame() for _ in range(n)]


def test_chords_stay_on_the_beat_clock():
    s = Settings(bpm=84.0)
    c = Conductor(s)
    c.idle = Timeline("idle", [Chord([48, 60]), Chord([50, 62])], "t")
    last, n = 0, 0
    for _ in range(25 * 600):
        _, m = c.next_frame()
        if m.index != last:
            last, n = m.index, n + 1
            assert abs(m.beat_pos - round(m.beat_pos / 4) * 4) < STEP  # never drifts off the bar
    assert n > 200


def test_loops_come_out_even():
    for bpm in range(40, 181):
        fpb = 1500 / bpm
        for beats in (1, 3, 4, 16):
            n = loop_frames(beats, fpb, 1500)
            repeats = round(n / (beats * fpb))
            slip_per_minute = abs(n - repeats * beats * fpb) / n * 1500  # frames
            assert slip_per_minute < 1.0, (bpm, beats)


def test_a_cue_restrikes_the_chord_in_its_range():
    c = Conductor(Settings(bpm=60.0))
    c.idle = Timeline("idle", [Chord([48, 55, 64, 72])], "t")
    c.player.load(comp(Cue(id="a", on=["x"], start="beat", bars=1, notes={"play": "block", "low": 72, "high": 96})))
    frames(c, 30)
    c.take_changes()
    c.player.event("x")
    out = frames(c, 100)
    hit = next(i for i, (t, _) in enumerate(out) if 2 in t)
    assert out[hit][1].beat_pos == pytest.approx(2.0)
    assert [p for p, v in enumerate(out[hit][0]) if v] == [72, 79, 88, 96]
    assert [p for p, v in enumerate(out[hit + 1][0]) if v == 3] == [72, 79, 88, 96]
    assert any("started (x)" in w for w in c.take_changes()["pattern"])


# ------------------------------------------------------------ the whole way to client_midi

class FakeClient:
    """client_midi, as far as the sink can tell. Keeps what it was sent."""

    def __init__(self):
        self.got = []
        self.rows = []  # the camera page's prompts, GET /input
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def reply(self, body):
                data = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self.reply({"rows": outer.rows} if self.path == "/input" else {"connected": True, "model": "fake"})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.got.append((self.path, body))
                self.reply({"ok": True})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def last(self, path):
        return next((b for p, b in reversed(self.got) if p == path), None)


def until(fn, seconds=8.0):
    end = time.time() + seconds
    while time.time() < end:
        if fn():
            return
        time.sleep(0.02)
    raise AssertionError("timed out")


@pytest.fixture
def sink():
    client = FakeClient()
    e = SinkEngine(client.url, 600, {"settings": {"bpm": 180.0, "beats_per_chord": 2}}, "http://127.0.0.1:9")
    threading.Thread(target=e.run, daemon=True).start()
    yield e, client
    e.running = False
    client.server.shutdown()


def server_module():
    """The real mrt2_server.py's checks, when its worktree is beside this one."""
    p = Path(__file__).resolve().parents[2] / "superconductor_server" / "mrt2_server.py"
    if not p.exists():
        return None
    import ast
    tree = ast.parse(p.read_text())
    want = {"_state", "NOTE_STATES", "DRUM_STATES", "CFG_SCALE_KEYS", "expand_lane", "parse_controls"}
    keep = [n for n in tree.body if getattr(n, "name", None) in want
            or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) in want)]
    ns = {}
    exec(compile(ast.Module(keep, []), str(p), "exec"), ns)
    return ns


def test_event_to_client_and_back(sink):
    e, client = sink
    e.set_composer(comp(
        Cue(id="hp", name="High piano", on=["piano.touched"], bars=2, others=0.5, prompts=[{"text": "bright piano"}],
            notes={"play": "arpeggio", "low": 72, "high": 96}, drums={"play": "free"}, controls={"temperature": 0.9}),
        prompts=[{"text": "warm strings"}]))
    e.settings.drum_prompt = 0.4
    resting = {"warm strings": 1.0, "drums": 0.4, "bright piano": 1e-6}
    until(lambda: client.last("/prompts") == resting)
    until(lambda: client.last("/pattern") and client.last("/controls"))
    assert set(client.last("/pattern")["notes"]["steps"][0]["pitches"]) == {"48", "55", "64", "72"}
    e.conductor.player.event("piano.touched")
    until(lambda: client.last("/prompts") == {"warm strings": 0.5, "bright piano": 1.0, "drums": 0.2})
    until(lambda: client.last("/controls")["temperature"] == 0.9)
    until(lambda: client.last("/pattern")["drums"]["steps"][0]["first"] == -1)
    pitches = {int(p) for s in client.last("/pattern")["notes"]["steps"] for p in s["pitches"]}
    assert pitches and min(pitches) >= 72 and max(pitches) <= 96
    until(lambda: client.last("/prompts") == resting)
    until(lambda: client.last("/controls")["temperature"] == 1.3)
    until(lambda: "48" in client.last("/pattern")["notes"]["steps"][0]["pitches"])

    # the ledger is exactly what arrived, each with a reason
    until(lambda: len(e.ledger.since(0)["entries"]) == len(client.got))
    sent = e.ledger.since(0)
    key = lambda x: json.dumps(x, sort_keys=True)  # noqa: E731
    assert sorted(key([x["path"], x["body"]]) for x in sent["entries"]) == sorted(key([p, b]) for p, b in client.got)
    assert all(x["why"] and x["ok"] for x in sent["entries"])
    assert any("cue High piano started (piano.touched)" in x["why"] for x in sent["entries"] if x["path"] == "/pattern")
    assert sent["now"]["prompts"]["value"]== {
        "path": "/prompts", "weights": {"warm strings": 1.0, "drums": 0.4}, "ready": ["bright piano"]}

    real = server_module()
    if real:
        for path, body in client.got:
            if path == "/pattern":
                for lane in ("notes", "drums"):
                    if body.get(lane):
                        real["expand_lane"](lane, body[lane])
            elif path == "/controls":
                real["parse_controls"](body)


def test_waiting_prompts_never_become_the_style(sink):
    e, client = sink
    e.set_composer(comp(Cue(id="a", on=["x"], prompts=[{"text": "piano"}])))
    until(lambda: any(p == "/prompts" for p, _ in client.got))
    assert client.last("/prompts") == {}  # alone, the server would scale it up to full weight
    client.rows = [{"prompt": "jazz", "source": "base", "value": 0.6}]
    until(lambda: client.last("/prompts") == {"piano": 1e-6})


def test_own_route_and_released_drums(sink):
    e, client = sink
    e.set_composer(comp(prompts=[{"text": "strings"}], route="own"))
    until(lambda: client.last("/recipe") == {"strings": 1.0} and client.last("/prompts") == {})
    e.settings.drum_prompt = 0.4
    e.drum_prompt_changed(["test"])
    until(lambda: client.last("/recipe") == {"strings": 1.0, "drums": 0.4})
    e.set_output(drums=False)
    until(lambda: client.last("/recipe") == {"strings": 1.0} or client.last("/recipe").get("drums") == 0)
    until(lambda: "drums" in client.last("/pattern") and client.last("/pattern")["drums"] is None)


def test_starter_round_trips(tmp_path, monkeypatch):
    from server import store
    monkeypatch.setenv("COMPOSER_DATA", str(tmp_path))
    c = store.load_composer()
    assert c == starter()
    c.cues[0].bars = 9
    store.save_composer(c)
    assert store.load_composer().cues[0].bars == 9
    store.composer_path().write_text("{oops")
    with pytest.raises(ValueError, match="left alone"):
        store.load_composer()
    assert store.composer_path().read_text() == "{oops"
    assert math.isinf(CuePlayer._end(Cue(id="x", bars=0), 0))
