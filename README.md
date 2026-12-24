# SuperConductor Composer

Structures the music that SuperConductor's model plays: which sounds, which chords, which
drum hits, when they change, and what makes them change. When something happens (an object
is touched), a **cue** can bring in, say, high piano for four bars and then go back. Every
message this sends to the SuperConductor client is shown on the page, with its reason and
its exact body.

> **This is a remaster of SuperConductor Atlas.** The last version of Atlas is commit
> `cc7d742` ("voice leading hints on each connection, simplified UI/UX"), kept on the local
> branch `z/atlas` (`origin/atlas` on GitHub). Everything after it is Composer, on the
> branch `composer`. Atlas's harmony graph, drum grid and tempo sync are still here, as
> the layers it is built from.

## Run

```bash
bash setup_env.sh          # once: creates the conda env sc_env_composer
make run                   # SuperConductor mode (default), app on http://localhost:9103
make run-local             # standalone: local Magenta RT 2, no SuperConductor needed
make dev                   # development: API reloads on change, client hot-reloads
```

The client is built into `client/dist` (needs Node and npm) whenever its sources
changed; `make run` and `make start` do this first.

For `make run`, start `make server` and `make client` in `../superconductor_client`
first (Composer starts anyway and connects once they are up). Restarting the engine and the
LLM path descriptions are only offered in local mode (`make run-local`, the app's
`--local`): with SuperConductor there is no model here to restart. `make start` / `make
start-local` run in the background; `make stop`, `make status` and `make logs` work
for both.

## Cues and prompts

| | |
|---|---|
| **Always on** | the style prompts that play all the time |
| **Cues** | named changes, each started by one or more events |
| **Harmony, Drums** | the chords and the drum grid that play unless a cue takes them over |

A cue has a length in bars and a start (next bar, next beat, or at once). While it plays it can:

- add prompts, and turn the always-on prompts down, both faded over some beats;
- change the notes: texture, or a pitch range the chords are moved into (`high` = C5-C7);
- free, silence or switch on the drums;
- set `cfg_scales` and `temperature`;
- hand over to another cue when it ends, so cues can be chained into a form.

When several cues play at once, their prompts add up. For notes, drums and each control, the
cue nearest the top of the list wins. They are saved in `data/composer.json`,
which can be edited by hand (reload the page afterwards).

### Events

An event is a name; `object.action` is the convention. Any program can send one to the engine:

```bash
curl -X POST localhost:9104/event -d '{"name": "piano.touched"}'
# {"ok": true, "event": "piano.touched", "did": ["High piano starts on the next bar"]}
```

"Send event" on the page does the same. An event no cue listens for is still listed, with a
button that makes a cue for it.

### Prompts: added, or the whole recipe

- **An addition to the camera's prompts** (default): sent to client_midi's `/prompts`. The
  camera page adds them to its own recipe, so it has to be running, and a cue can't turn the
  camera's prompts down.
- **The whole recipe**: sent to `/recipe`. For running without the camera page, which would
  otherwise replace it four times a second.

The MRT2 server stops for about 1 s the first time it meets a prompt, longer than the audio
buffered ahead (0.6 s). So the prompts of cues that aren't playing are sent along at a weight
of 0.000001, which gets them embedded beforehand. The page lists them as "kept ready".

### What is sent

"To client" (on the Composer page, and a tab on the Harmony page) reads the engine's record
of its own requests, `GET :9104/sent`: what the client has now for prompts, notes, drums and
controls, which cue or page set it, and each message. A message marked as taken was accepted
by the client; the MRT2 server's own errors appear only in the client's console.

## How it connects to SuperConductor

```
browser (Composer / Harmony / Drums pages)
   │  app: React client (client/) + FastAPI server (server/app.py, server/composer.py):
   │  progression, chord map, session
   ▼
audio_engine/engine.py --sink superconductor        (port 9104)
   │  HTTP POST /pattern, /controls, /prompts or /recipe
   ▼
superconductor_client  client_midi                  (port 9105)
   │  websocket "Pattern", "UpdateControls", "UpdateRecipe"
   ▼
mrt2_server.py  ──▶  audio
```

In SuperConductor mode the engine runs no model. It keeps a 40 ms frame clock, and
each time playback changes (a new chord hovered, kept or played, or new settings)
it renders what should sound into one Pattern and POSTs it to client_midi. Hovering
and the loop are sent as looping lanes; "Play all" is sent once (`loop: false`), and
SuperConductor then falls back to the loop. The sampling controls (the controls row) go
separately, to `/controls`, so turning a knob doesn't resend the Pattern. The format is the established protocol in
[`MIDI_MSG_PROTOCOL.md`](https://github.com/dennisfarmer/superconductor/blob/main/MIDI_MSG_PROTOCOL.md)
(`../superconductor_client/MIDI_MSG_PROTOCOL.md` locally).

## What this changes in the MRT2 input

MRT2 takes, every 40 ms frame, a style embedding plus two control inputs, and is
sampled with `generate()`'s `cfg_scales`, `temperature` and `top_k`. Composer sets the two
control inputs, the sampling controls, and its own part of the style (or all of it, see
"Prompts" above).

| MRT2 input | Set here | Values |
|---|---|---|
| **NOTES** (128 pitch slots) | the voiced chord progression, by texture | see below |
| **DRUMS** (one slot) | the Drums page | `-1` model chooses, `0` no hit, `1` hit |
| `cfg_scales.musiccoca` | the controls row under the top bar | how strictly the model follows the style (MRT2 default 3.0) |
| `cfg_scales.notes` | the controls row | how strictly it follows NOTES (Composer starts at 3.0; MRT2 default 1.0) |
| `cfg_scales.drums` | the controls row | how strictly it follows DRUMS (-1 to 7 in whole steps; default 1.0) |
| `temperature`, `top_k` | the controls row | sampling (MRT2 defaults 1.3 and 40; the `warm_piano` preset uses 1.2) |
| style / prompts | the Composer page, and the Drums page's "drums" prompt | text and weight |

**NOTES, by texture** (the top bar's texture menu):

- **block chords:** on each chord change every pitch of the voicing is `2` (onset),
  then `3` (on, the model picks the articulation; `1`, held, with articulation set
  to "hold") until the next chord. All other pitches are `0`.
- **arpeggio:** the bass is held; the upper chord tones are broken into eighth notes
  (`2` per note), up and down over two octaves.
- **improvise:** the bass is struck (`2`), then `3`. Every pitch in MIDI 36–96 whose
  pitch class is in the chord is `-1`, so the model may play it, and everything else
  is `0`. The model
  improvises inside the harmony instead of playing a given voicing.

Chord lengths come from the tempo and "beats" in the top bar. The **BPM page** (click "BPM"
in the top bar) can sync Composer's tempo and beat one to the tempo the SuperConductor server
hears, and explains the delays between a message and the audio.

**DRUMS** (Drums page): *Free* is `-1` on every frame, *Silent* is `0`, and *Grid* is
a 4/4 step grid on the same beat clock. A hit cell is `1` on its first frame and `0`
for the rest of the cell; free and rest cells hold `-1` / `0` for the whole cell.
The model picks the drum sounds; the lane only says when hits happen.

## Configuration

- `walker.toml`: the size of the chord map (options, paths, depth). It is read each time the
  map is drawn.
- `Makefile` variables: `PORT`, `ENGINE_PORT`, `CLIENT_MIDI`, `SC_SERVER` (the MRT2 server's
  HTTP address, for tempo sync), `PRESET` (local mode).
- Environment: `COMPOSER_ENGINE_URL` (where the app reaches the engine, default
  `http://127.0.0.1:9104`), `COMPOSER_ENGINE_PUBLIC_URL` (where the page reaches it, since it
  sends timelines and reads `/status` itself; default the same, `/engine` behind the
  SuperConductor container's gateway), `COMPOSER_DATA`, `OLLAMA_URL`, `LLM_MODEL`.
- More detail: `docs/ENGINE.md` (engine), `docs/CRITERIA.md` (how chords are scored),
  `docs/VOICE.md` (local-mode sound presets).

## Layout

- `composer/`: the Composer layer. `model.py` is the data, `player.py` plays cues on
  the beat clock, `ledger.py` records what was sent.
- `server/theory/`: what chords, cadences and voice-leading rules are.
- `server/harmony/`: what comes next. `evidence.py` is how often one chord follows another in
  analysed music, `planner.py` finds the likeliest ways to a cadence, `voices.py` picks the
  notes, `tree.py` is the map. `docs/CRITERIA.md` explains it.
- `server/progression.py`: the kept chords, and every way to edit them.
- `server/composer.py`: the session and every endpoint; `server/app.py` serves them as
  `POST /function/<name>`, plus `/healthz` and the built client. The session is saved
  to `data/session.json` (`COMPOSER_DATA` sets the folder).
- `server/narrate.py`: the optional LLM description of a path (Ollama, `LLM_MODEL`).
- `client/src/`: the React + TypeScript page. `api-types.ts` is generated from the
  server's OpenAPI schema with `npm --prefix client run gen-types` (API on :8763).
- `tests/`: `pytest tests/` checks the session file, the chord map, the cues' timing, and what
  reaches a stand-in client.

## Credits

The chord counts in `server/harmony/evidence.json` come from
[When in Rome](https://github.com/MarkGotham/When-in-Rome) (Mark Gotham et al., CC BY-SA 4.0), so
that file is under CC BY-SA 4.0 too.

## Left for later

- The camera page doesn't send events yet.
