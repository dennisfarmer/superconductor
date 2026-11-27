"""Magenta RealTime 2 streaming server.

Replaces the MRT1 `superconductor_server.py` + `scheduler.py` pair for MRT2.
The same script runs locally (`--backend mlx`, e.g. mrt2_small on a MacBook)
and on the cluster (`--backend jax`, e.g. mrt2_base on a GPU); only the flags
differ, and only `load_model` knows which backend is in use.

Why there is no scheduler / fork logic any more:
  * MRT1 generated 2s chunks, so the queue held ~10s of audio and a recipe
    change had to rewind to a saved state to be heard in time. MRT2 generates
    40ms frames (sent in small blocks), the lead over playback is a few
    hundred ms, and a new recipe simply applies to the next block.
  * The generation state never leaves this process: passing it per block over
    HTTP would cost more than generating, and the JAX backend donates the state
    buffer to each step, so old states can't be replayed without copying.
  * Buffered client audio is never dropped: the model state has already moved
    past it, so dropping it would be an audible jump.

Flow control is credit-based. The playback socket's `Credits` grants N blocks,
and every `ReceivedChunk` (sent when that player finishes a block) grants one
more. The player paces generation, and the lead (~control latency) is N blocks.
Nothing is generated until a playback socket is attached, a lead has been
granted, and a recipe has been set. A new recipe, controls or pattern applies
to the next block; blocks already sent still play out.

Websocket protocol, JSON text frames {"type": ..., "body": ...} unless noted:

  GET /stream/playback   the player. One at a time; a second is closed with
                         "Session already active".
    player -> server:
      Credits        {"credits": N}    once per connection: set the lead
      ReceivedChunk  null              one more block of credit
    server -> player:
      Ready   {"type": "Ready", "body": {model, backend, sample_rate, frames_per_block, host}}
      Stats   {"type": "Stats", "body": {rtf, gen_ms_per_frame}}   about once a second
      Error   {"type": "Error", "body": {error}}
      binary  [uint32 LE seq][float32 LE samples, row-major (num_samples, 2)]
    UpdateRecipe, UpdateControls, Pattern, Pause, Resume and EndSession on this
    socket get an Error and change nothing.
    When the playback socket closes, generation stops and the lead is cleared.
    The recipe, controls, pattern and model state stay, and the block sequence
    keeps climbing. The next playback socket continues from there.

  GET /stream/input   the client that steers generation.
    client -> server:
      UpdateRecipe    {recipe}                        e.g. {"jazz": 0.6, "flute": 0.3}
      UpdateControls  {temperature?, top_k?, cfg_scales?: {musiccoca?, notes?, drums?}}   below
      Pattern         {notes?, drums?, id?}           NOTES / DRUMS input, below
      Pause           null                            stop generating (session and state kept)
      Resume          null                            continue from where it paused
      EndSession      null                            reset state and close playback
    server -> client:
      Ready and Error, as on the playback socket.
    Credits and ReceivedChunk on this socket get an Error and do not add credit.
    The input socket closing does not stop playback.

Controls (UpdateControls): MRT2's own generate() arguments, under MRT2's own
names, used from the next block on:
  temperature   sampling temperature (model default 1.3)
  top_k         top-k sampling threshold (model default 40)
  cfg_scales    classifier-free guidance per conditioning input, -1 to 7
                (magenta_rt/config.py; model defaults in brackets):
                  musiccoca  how strongly to follow the style (the recipe) [3.0], steps of 0.2
                  notes      how strongly to follow the NOTES lane [1.0], steps of 0.2
                  drums      how strongly to follow the DRUMS lane [1.0], steps of 1
A message changes only the keys it carries; a key set to null goes back to the
model default. A bad message gets an `Error` reply and changes nothing.

NOTES / DRUMS (Pattern): besides the style, MRT2 takes two inputs per 40ms frame.
  notes: 128 slots (MIDI pitch), each -1 model chooses, 0 off, 1 held,
         2 onset (attack now), 3 on (model picks onset or held)
  drums: 1 slot, -1 model chooses, 0 no hit, 1 hit now
A Pattern sets either lane or both; each lane loops on its own:
  {"notes": {"loop": true, "steps": [{"frames": 36, "pitches": {"36": 2, "60": -1}, "default": 0}]},
   "drums": {"loop": true, "steps": [{"frames": 9, "first": 1, "rest": 0}]}}
  notes step: `frames` x 40ms; `pitches` sets some slots, `default` (-1) the rest;
      after the first frame an onset (2) becomes held (1)
  drums step: `first` on its first frame, `rest` on the others (0 after a hit, else `first`)
  loop false: play once, then back to the lane's last looping steps
  a lane left out is unchanged; a lane set to null is cleared (all -1, as with no Pattern)
A change applies from the next generated frame (heard after the client's lead).

Tempo (see tempo.py): every block is time-stretched toward a target tempo
before it is sent, so blocks are 200ms / speed long. Plain HTTP, any client:
  GET  /tempo           test page: set an exact bpm, watch the estimated bpm
  GET  /conduct         conductor page: space bar = one beat
  POST /tempo/beat      {t?}     one conductor beat (t: seconds, sender's clock)
  POST /tempo/target    {bpm}    exact target tempo
  POST /tempo/free      null     no target (speed 1)
  POST /tempo/half_time {enabled}  true: a target may be met at half or double
                        time (whichever needs the least stretching); false
                        (default): the target is the quarter-note tempo
  GET  /tempo/status    mode, speed, stretching, conductor_holding, model_bpm,
                        heard_bpm, conductor_bpm, half_time, ...; inputs: what shapes the
                        generation (session, recipe, controls, notes, drums,
                        pattern_id);
                        and the beat being heard: playing, beat (0 = beat one),
                        beat_frac, beats_per_bar, meter_confidence, meter_source,
                        downbeat_source
  POST /tempo/meter     {beats}  pin 3 or 4 beats per bar (default 4); {beats: null} = detect
  POST /tempo/downbeat  null     the beat heard now is beat one (until cleared)
  POST /tempo/override/clear null  back to 4/4 and the detected beat one
"""

import asyncio
import json
import logging
import queue
import re
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
from absl import app as absl_app
from absl import flags
from aiohttp import web

import memlog
from tempo import TempoController

SAMPLE_RATE = 48000
CHANNELS = 2
FRAME_SAMPLES = 1920  # one MRT2 frame = 40ms @ 48kHz
MODELS = ["mrt2_small", "mrt2_base"]
PAGES = Path(__file__).parent / "pages"

_BACKEND = flags.DEFINE_enum(
    "backend", "mlx", ["mlx", "jax"], "mlx: Apple Silicon; jax: NVIDIA GPU (cluster)."
)
_MODEL = flags.DEFINE_enum("model", "mrt2_small", MODELS, "MRT2 model size.")
_PORT = flags.DEFINE_integer("port", 9000, "Port to listen on.")
_FRAMES_PER_BLOCK = flags.DEFINE_integer(
    "frames_per_block", 5, "MRT2 frames (40ms each) generated and sent per block."
)
_MEM_LOG = flags.DEFINE_float(
    "mem_log", 30, "Seconds between memory (RAM / GPU) log lines; 0 = off. See memlog.py."
)

logger = logging.getLogger(__name__)


def _forwarded_port(spec):
    """Local port of one ssh -L spec (`[bind:]port:host:hostport`), or None."""
    fields = spec.split(":")
    if len(fields) == 3 and fields[0].isdigit():
        return int(fields[0])
    if len(fields) == 4 and fields[1].isdigit():
        return int(fields[1])
    return None


def is_lighthouse_tunnel(command, port):
    """True when `command` is an ssh client forwarding `port` toward Lighthouse.

    The laptop tunnel is `ssh -L 9000:lh2300:9000 ...@lighthouse.arc-ts.umich.edu`,
    or the outer hop of the two-step tunnel (`-L 9000:127.0.0.1:19100` to lighthouse).
    """
    command = (command or "").strip()
    if not command:
        return False
    if Path(command.split()[0]).name != "ssh":
        return False
    specs = re.findall(r"-L\s*(\S+)", command)
    if not any(_forwarded_port(spec) == port for spec in specs):
        return False
    if "lighthouse" in command.lower():
        return True
    return re.search(r"\blh\d+\b", command) is not None


def _listening_commands(port):
    """Full command lines of ssh processes listening on `port`."""
    try:
        listed = subprocess.run(
            ["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-Fp", "-Fc"],
            capture_output=True, text=True, timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    if listed.returncode not in (0, 1):
        return []
    pid = None
    commands = []
    for line in listed.stdout.splitlines():
        if line.startswith("p"):
            pid = line[1:].strip()
        elif line.startswith("c") and line[1:].strip() == "ssh" and pid:
            try:
                ps = subprocess.run(
                    ["ps", "-p", pid, "-ww", "-o", "args="],
                    capture_output=True, text=True, timeout=5,
                )
            except (OSError, subprocess.TimeoutExpired):
                continue
            if ps.returncode == 0 and ps.stdout.strip():
                commands.append(ps.stdout.strip())
    return commands


def lighthouse_tunnel_message(port):
    """A message when the Lighthouse SSH tunnel already holds `port`, else None."""
    if not any(is_lighthouse_tunnel(command, port) for command in _listening_commands(port)):
        return None
    return (
        f"Port {port} is already taken by an SSH tunnel to the Lighthouse server. "
        "That is the remote server, not one on this laptop. "
        "Stop the tunnel, then start the server again."
    )


def load_model(backend, model):
    """The only backend-specific code."""
    if backend == "jax":
        from magenta_rt import MagentaRT2Jax
        import padded_projections
        # the streaming step is compiled in the constructor: compile it with the
        # temporal attention projections padded to 2 rows (PADDED_PROJECTIONS.md)
        with padded_projections.enabled():
            mrt = MagentaRT2Jax(size=model)
        if padded_projections.padded:
            print(f"Padded attention projections: {padded_projections.padded}", flush=True)
        return mrt

    from magenta_rt import MagentaRT2StdMlxfn
    return MagentaRT2StdMlxfn(size=model)


def _blend_styles(embed, cache, recipe):
    """Weighted average of MusicCoCa embeddings, e.g. {"jazz": 0.6, "flute": 0.3}."""
    total = sum(w for w in recipe.values() if w > 0)
    if total <= 0:
        return None
    mix = None
    for prompt, weight in recipe.items():
        if weight <= 0:
            continue
        if prompt not in cache:
            cache[prompt] = np.asarray(embed(prompt), dtype=np.float32)
        term = cache[prompt] * (weight / total)
        mix = term if mix is None else mix + term
    return mix


NOTE_STATES = (-1, 0, 1, 2, 3)
DRUM_STATES = (-1, 0, 1)


def _state(value, allowed, where):
    value = int(value)
    if value not in allowed:
        raise ValueError(f"{where}: {value} is not one of {allowed}")
    return value


CFG_SCALE_KEYS = ("musiccoca", "notes", "drums")  # MRT2's cfg_scales keys (magenta_rt/config.py)


def parse_controls(body):
    """Validate an UpdateControls body: {temperature?, top_k?, cfg_scales?: {...}}.
    Returns the same shape; None marks a key to reset. Raises ValueError."""
    if not isinstance(body, dict):
        raise ValueError("body must be an object")
    unknown = sorted(set(body) - {"temperature", "top_k", "cfg_scales"})
    if unknown:
        raise ValueError(f"unknown keys {unknown}; the controls are temperature, top_k, cfg_scales")
    out = {}
    if "temperature" in body:
        t = body["temperature"]
        if t is not None and not float(t) > 0:
            raise ValueError("temperature must be > 0")
        out["temperature"] = None if t is None else float(t)
    if "top_k" in body:
        k = body["top_k"]
        if k is not None and int(k) < 1:
            raise ValueError("top_k must be >= 1")
        out["top_k"] = None if k is None else int(k)
    if "cfg_scales" in body:
        scales = body["cfg_scales"]
        if scales is None:
            scales = dict.fromkeys(CFG_SCALE_KEYS)
        if not isinstance(scales, dict):
            raise ValueError("cfg_scales must be an object or null")
        unknown = sorted(set(scales) - set(CFG_SCALE_KEYS))
        if unknown:
            raise ValueError(f"unknown cfg_scales keys {unknown}; MRT2's are {list(CFG_SCALE_KEYS)}")
        out["cfg_scales"] = {k: None if v is None else min(7.0, max(-1.0, float(v))) for k, v in scales.items()}
    return out


def merge_controls(controls, update):
    """`controls` with a parsed update applied: keys it carries change, None removes."""
    merged = {k: v for k, v in controls.items() if k != "cfg_scales"}
    scales = dict(controls.get("cfg_scales") or {})
    for key, value in update.items():
        if key == "cfg_scales":
            for name, scale in value.items():
                if scale is None:
                    scales.pop(name, None)
                else:
                    scales[name] = scale
        elif value is None:
            merged.pop(key, None)
        else:
            merged[key] = value
    if scales:
        merged["cfg_scales"] = scales
    return merged


def expand_lane(kind, lane):
    """Validate one Pattern lane and expand it to one value per frame.

    Returns (frames, loop): for "notes" each frame is a 128-tuple, for "drums"
    an int. Raises ValueError on bad input."""
    if not isinstance(lane, dict) or not lane.get("steps"):
        raise ValueError(f"{kind}: needs a non-empty 'steps' list")
    frames = []
    for i, step in enumerate(lane["steps"]):
        where = f"{kind} step {i}"
        n = int(step.get("frames", 1))
        if n < 1:
            raise ValueError(f"{where}: frames must be >= 1")
        if kind == "notes":
            first = [_state(step.get("default", -1), NOTE_STATES, where)] * 128
            for pitch, value in (step.get("pitches") or {}).items():
                pitch = int(pitch)
                if not 0 <= pitch < 128:
                    raise ValueError(f"{where}: pitch {pitch} outside 0-127")
                first[pitch] = _state(value, NOTE_STATES, where)
            later = tuple(1 if v == 2 else v for v in first)  # an onset happens once
            frames += [tuple(first)] + [later] * (n - 1)
        else:
            first = _state(step.get("first", -1), DRUM_STATES, where)
            rest = _state(step.get("rest", 0 if first == 1 else first), DRUM_STATES, where)
            frames += [first] + [rest] * (n - 1)
    return frames, bool(lane.get("loop", True))


class Lane:
    """One Pattern lane (notes or drums), consumed one frame at a time."""

    def __init__(self):
        self.set(None)

    def set(self, frames, loop=True):
        """frames=None clears the lane (model chooses, as with no Pattern)."""
        if frames is None or loop:
            self.fallback = frames  # where a play-once lane returns to
        self.frames, self.loop, self.pos = frames, loop, 0

    def next(self):
        """Value for the next generated frame; None = no instruction (masked)."""
        if self.frames is not None and self.pos >= len(self.frames):
            if not self.loop:
                self.frames, self.loop = self.fallback, True
            self.pos = 0
        if self.frames is None:
            return None
        value = self.frames[self.pos]
        self.pos += 1
        return value


def _lane_info(lane):
    """A Pattern lane for the status page: None when the model chooses freely."""
    if lane.frames is None:
        return None
    return {"loop": lane.loop, "frames": len(lane.frames)}


class Generator:
    """Owns the model and the generation state; runs on one dedicated thread.

    Loading, embedding and generation all happen on this thread (as in the old
    in-process client), so the model is never used from two threads; MLX
    streams are thread-local, so the model must also be *loaded* here. The
    websocket handler only posts control messages to `control_q`.
    """

    def __init__(self, load, frames_per_block):
        from magenta_rt.config import DRUM_PIANOROLL, MUSICCOCA, PIANOROLL_WITH_ONSETS
        self._load = load
        self._mrt = None
        self._musiccoca_key = MUSICCOCA.key
        self._notes_key = PIANOROLL_WITH_ONSETS.key
        self._drums_key = DRUM_PIANOROLL.key
        self._frames_per_block = frames_per_block
        self._cache = {}
        self.tempo = TempoController()
        self.inputs = {"session": "none"}  # what is shaping the music now (see `_publish_inputs`)
        self.control_q = queue.Queue()
        self.load_error = None
        self.loaded = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def _embed(self, prompt):
        return self._mrt.embed_style(prompt, use_mapper=True)

    def _run(self):
        try:
            self._mrt = self._load()
        except BaseException as e:
            self.load_error = e
            return
        finally:
            self.loaded.set()
        emit = None  # callback of the active session; None = no session
        style, controls, state = None, {}, None
        notes, drums = Lane(), Lane()  # NOTES / DRUMS input (Pattern)
        recipe, pattern_id = None, None
        paused = False
        credits, seq = 0, 0
        gen_time = gen_audio = 0.0
        last_stats = time.time()
        while True:
            # apply all pending control messages (latest wins); block while idle
            idle = emit is None or credits <= 0 or style is None or paused
            try:
                while True:
                    msg = self.control_q.get(timeout=0.5) if idle else self.control_q.get_nowait()
                    idle = False  # drain the rest without blocking
                    kind = msg["type"]
                    if kind == "attach":
                        emit = msg["emit"]
                    elif kind == "grant":
                        credits = msg["credits"]
                    elif kind == "detach":
                        if emit is msg["emit"]:  # a newer playback may already be attached
                            emit = None
                            credits = 0
                    elif kind == "end":
                        emit, state, credits, paused = None, None, 0, False
                        notes, drums = Lane(), Lane()
                        style, controls = None, {}
                        recipe, pattern_id = None, None
                        seq = 0
                        self.tempo.reset()
                    elif kind == "pattern":
                        # lanes were validated and expanded by the websocket handler
                        for name, lane in (("notes", notes), ("drums", drums)):
                            if name in msg["lanes"]:
                                lane.set(*msg["lanes"][name])
                        pattern_id = msg.get("id") or pattern_id
                    elif kind == "recipe":
                        new_style = _blend_styles(self._embed, self._cache, msg["recipe"])
                        if new_style is not None:
                            style, recipe = new_style, msg["recipe"]
                    elif kind == "controls":
                        controls = merge_controls(controls, msg["controls"])
                    elif kind == "credit":
                        if emit is not None:
                            credits += 1
                            self.tempo.played(msg["t"])
                    elif kind == "pause":
                        # the state is kept, so Resume continues the music; credits keep
                        # coming in while the client plays out its buffer, so Resume
                        # starts with the full lead again
                        paused = msg["paused"]
            except queue.Empty:
                pass
            self.inputs = {
                "session": "none" if emit is None else ("paused" if paused else "generating"),
                "recipe": recipe,  # style prompts and weights (from the client)
                "controls": controls if emit is not None else {},  # temperature, top_k, cfg_scales
                "notes": _lane_info(notes),  # NOTES lane of the Pattern, None = model chooses
                "drums": _lane_info(drums),
                "pattern_id": pattern_id,
            }
            if emit is None or credits <= 0 or style is None or paused:
                continue

            t0 = time.time()
            # generate() uses one conditioning for all the frames it makes, so the
            # block is split wherever the notes / drums input changes. Without a
            # Pattern this is a single call, as before.
            frame_inputs = [(notes.next(), drums.next()) for _ in range(self._frames_per_block)]
            pieces = []
            i = 0
            while i < len(frame_inputs):
                j = i + 1
                while j < len(frame_inputs) and frame_inputs[j] == frame_inputs[i]:
                    j += 1
                note_tokens, drum_token = frame_inputs[i]
                conditioning = {self._musiccoca_key: style}
                if note_tokens is not None:
                    conditioning[self._notes_key] = list(note_tokens)
                if drum_token is not None:
                    conditioning[self._drums_key] = [drum_token]
                wav, state = self._mrt.generate(
                    conditioning=conditioning,
                    cfg_scales=controls.get("cfg_scales"),  # missing keys: the model's defaults
                    temperature=controls.get("temperature"),
                    top_k=controls.get("top_k"),
                    frames=j - i,
                    state=state,
                )
                pieces.append(np.asarray(wav.samples, dtype="<f4").reshape(-1, CHANNELS))
                i = j
            samples = np.concatenate(pieces) if len(pieces) > 1 else pieces[0]
            samples = self.tempo.process(samples).astype("<f4")
            emit(struct.pack("<I", seq) + samples.tobytes())
            seq += 1
            credits -= 1
            gen_time += time.time() - t0
            gen_audio += self._frames_per_block * FRAME_SAMPLES / SAMPLE_RATE

            now = time.time()
            if now - last_stats > 1.0:
                # realtime factor > 1.0 means generating faster than playback
                frames = gen_audio * SAMPLE_RATE / FRAME_SAMPLES
                emit(json.dumps({"type": "Stats", "body": {
                    "rtf": gen_audio / max(gen_time, 1e-6),
                    "gen_ms_per_frame": 1000 * gen_time / max(frames, 1),
                }}))
                gen_time = gen_audio = 0.0
                last_stats = now


class MRT2Server:
    """Websocket front-end for a `Generator`: playback on one socket, input on another."""

    def __init__(self, generator, ready_info, port):
        self._generator = generator
        self._ready_info = ready_info
        self._port = port
        self._playback_ws = None
        self._playback_lock = asyncio.Lock()
        self._app = web.Application()
        self._app.router.add_get("/stream/playback", self._handle_playback)
        self._app.router.add_get("/stream/input", self._handle_input)
        self._app.router.add_get("/tempo", self._page("tempo.html"))
        self._app.router.add_get("/conduct", self._page("conduct.html"))
        self._app.router.add_post("/tempo/beat", self._beat)
        self._app.router.add_post("/tempo/target", self._target)
        self._app.router.add_post("/tempo/free", self._free)
        self._app.router.add_post("/tempo/half_time", self._half_time)
        self._app.router.add_get("/tempo/status", self._status)
        self._app.router.add_post("/tempo/meter", self._meter)
        self._app.router.add_post("/tempo/downbeat", self._downbeat)
        self._app.router.add_post("/tempo/override/clear", self._clear_override)

    def run(self):
        web.run_app(self._app, port=self._port)

    def _post(self, msg):
        self._generator.control_q.put(msg)

    @staticmethod
    def _page(name):
        async def handler(request):
            return web.FileResponse(PAGES / name)
        return handler

    async def _beat(self, request):
        body = await request.json() if request.can_read_body else {}
        self._generator.tempo.beat((body or {}).get("t"))
        return web.json_response(self._generator.tempo.status())

    async def _target(self, request):
        self._generator.tempo.set_target((await request.json())["bpm"])
        return web.json_response(self._generator.tempo.status())

    async def _free(self, request):
        self._generator.tempo.set_free()
        return web.json_response(self._generator.tempo.status())

    async def _half_time(self, request):
        body = await request.json() if request.can_read_body else None
        if not isinstance(body, dict) or not isinstance(body.get("enabled"), bool):
            return web.json_response({"error": 'expected {"enabled": true | false}'}, status=400)
        self._generator.tempo.set_half_time(body["enabled"])
        return web.json_response(self._generator.tempo.status())

    async def _status(self, request):
        return web.json_response({**self._generator.tempo.status(), "inputs": self._generator.inputs})

    async def _meter(self, request):
        self._generator.tempo.set_meter((await request.json() or {}).get("beats"))
        return web.json_response(self._generator.tempo.status())

    async def _downbeat(self, request):
        self._generator.tempo.downbeat()
        return web.json_response(self._generator.tempo.status())

    async def _clear_override(self, request):
        self._generator.tempo.clear_override()
        return web.json_response(self._generator.tempo.status())

    @staticmethod
    def _parse_pattern(body):
        """Pattern body -> generator message; a null body clears both lanes."""
        if body is None:
            body = {"notes": None, "drums": None}
        if not isinstance(body, dict):
            raise ValueError("body must be an object or null")
        moved = sorted({"cfg_notes", "cfg_drums"} & set(body))
        if moved:
            raise ValueError(f"{moved} moved to UpdateControls: {{\"cfg_scales\": {{\"notes\": ..., \"drums\": ...}}}}")
        lanes = {}
        for kind in ("notes", "drums"):
            if kind in body:
                lanes[kind] = (None, True) if body[kind] is None else expand_lane(kind, body[kind])
        if body.get("id"):
            print(f"Pattern {body['id']}: {', '.join(lanes) or 'nothing'}")
        return {"type": "pattern", "lanes": lanes, "id": body.get("id")}

    @staticmethod
    async def _send_error(ws, error):
        if not ws.closed:
            await ws.send_str(json.dumps({"type": "Error", "body": {"error": error}}))

    async def _send_ready(self, ws):
        await ws.send_str(json.dumps({"type": "Ready", "body": self._ready_info}))

    async def _close_playback(self):
        async with self._playback_lock:
            ws = self._playback_ws
        if ws is not None and not ws.closed:
            await ws.close()

    @staticmethod
    def _parse_credits(body):
        n = body.get("credits") if isinstance(body, dict) else None
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError("credits must be a positive integer")
        return n

    async def _messages(self, ws, client_id):
        async for msg in ws:
            if msg.type != web.WSMsgType.TEXT:
                if msg.type == web.WSMsgType.ERROR:
                    print(f"WS error from {client_id}: {ws.exception()}")
                    return
                if msg.type in (web.WSMsgType.CLOSE, web.WSMsgType.CLOSING, web.WSMsgType.CLOSED):
                    return
                continue
            try:
                data = json.loads(msg.data)
            except json.JSONDecodeError:
                print(f"WS bad json: {msg.data!r}")
                continue
            if not isinstance(data, dict):
                await self._send_error(ws, "message must be an object")
                continue
            yield data

    async def _handle_playback(self, request):
        ws = web.WebSocketResponse(compress=False)  # float audio doesn't compress
        await ws.prepare(request)

        async with self._playback_lock:
            if self._playback_ws is not None and not self._playback_ws.closed:
                await ws.close(message=b"Session already active")
                return ws
            self._playback_ws = ws

        client_id = f"{request.remote}"
        print(f"playback connected: {client_id}")

        # The generator thread hands frames to this queue; one sender task keeps
        # them in order.
        loop = asyncio.get_running_loop()
        outbox = asyncio.Queue()

        def emit(frame):
            loop.call_soon_threadsafe(outbox.put_nowait, frame)

        async def sender():
            while True:
                frame = await outbox.get()
                if ws.closed:
                    return
                if isinstance(frame, bytes):
                    await ws.send_bytes(frame)
                else:
                    await ws.send_str(frame)

        send_task = asyncio.create_task(sender())
        self._post({"type": "attach", "emit": emit})
        granted = False
        try:
            await self._send_ready(ws)
            async for data in self._messages(ws, client_id):
                msg_type = data.get("type")
                body = data.get("body") or {}
                if msg_type == "Credits":
                    if granted:
                        await self._send_error(ws, "Credits already granted")
                        continue
                    try:
                        credits = self._parse_credits(body)
                    except ValueError as e:
                        await self._send_error(ws, str(e))
                        continue
                    granted = True
                    self._post({"type": "grant", "credits": credits})
                elif msg_type == "ReceivedChunk":
                    if not granted:
                        await self._send_error(ws, "ReceivedChunk before Credits")
                        continue
                    self._post({"type": "credit", "t": time.time()})  # when the block was played
                elif msg_type in ("UpdateRecipe", "UpdateControls", "Pattern", "Pause", "Resume", "EndSession"):
                    await self._send_error(ws, f"{msg_type} is not accepted on /stream/playback")
                else:
                    print(f"playback unknown message type: {msg_type}")
        finally:
            self._post({"type": "detach", "emit": emit})
            send_task.cancel()
            async with self._playback_lock:
                if self._playback_ws is ws:
                    self._playback_ws = None
            if not ws.closed:
                await ws.close()
            print(f"playback disconnected: {client_id}")
        return ws

    async def _handle_input(self, request):
        ws = web.WebSocketResponse(compress=False)
        await ws.prepare(request)
        client_id = f"{request.remote}"
        print(f"input connected: {client_id}")
        try:
            await self._send_ready(ws)
            async for data in self._messages(ws, client_id):
                msg_type = data.get("type")
                body = data.get("body") or {}
                if msg_type in ("Credits", "ReceivedChunk"):
                    await self._send_error(ws, f"{msg_type} is not accepted on /stream/input")
                elif msg_type == "UpdateRecipe":
                    if body.get("recipe"):
                        self._post({"type": "recipe", "recipe": dict(body["recipe"])})
                elif msg_type == "UpdateControls":
                    try:
                        self._post({"type": "controls", "controls": parse_controls(body)})
                    except (ValueError, TypeError) as e:
                        print(f"WS bad UpdateControls: {e}")
                        await self._send_error(ws, f"UpdateControls: {e}")
                elif msg_type in ("Pause", "Resume"):
                    self._post({"type": "pause", "paused": msg_type == "Pause"})
                elif msg_type == "Pattern":
                    try:
                        self._post(self._parse_pattern(data.get("body")))
                    except (ValueError, TypeError, AttributeError) as e:
                        print(f"WS bad Pattern: {e}")
                        await self._send_error(ws, f"Pattern: {e}")
                elif msg_type == "EndSession":
                    self._post({"type": "end"})
                    await self._close_playback()
                else:
                    print(f"input unknown message type: {msg_type}")
        finally:
            if not ws.closed:
                await ws.close()
            print(f"input disconnected: {client_id}")
        return ws


def main(_):
    blocked = lighthouse_tunnel_message(_PORT.value)
    if blocked:
        print(blocked, file=sys.stderr, flush=True)
        sys.exit(1)
    logging.basicConfig(level=logging.INFO)
    generator = Generator(
        lambda: load_model(_BACKEND.value, _MODEL.value),
        _FRAMES_PER_BLOCK.value,
    )
    generator.loaded.wait()
    if generator.load_error is not None:
        raise generator.load_error
    memlog.start(_BACKEND.value, _MEM_LOG.value)
    ready_info = {
        "model": _MODEL.value,
        "backend": _BACKEND.value,
        "sample_rate": SAMPLE_RATE,
        "frames_per_block": _FRAMES_PER_BLOCK.value,
        "host": socket.gethostname(),  # lets the client tell a local server from a remote one
    }
    print(f"Serving {_MODEL.value} ({_BACKEND.value}) on port {_PORT.value}", flush=True)
    MRT2Server(generator, ready_info, _PORT.value).run()


if __name__ == "__main__":
    absl_app.run(main)
