# SuperConductor: Graphics Engine

A real-time graphics engine, built from scratch on WebGPU, that visualizes SuperConductor's music as it is
generated. It runs on a Mac mini at 4K. It covers the same ground as the TouchDesigner visualizers (`touchdesigner`
branch), written as code instead of node networks.

## Running it

```bash
make             # starts the page and opens it in Chrome, playing the test song: http://localhost:9110. Ctrl+C stops it
make flux        # the same, but straight into FluxDesigner, the editor
make safari      # the same in Safari
make music       # in a second terminal: the local music server (small model), for live music
```

`make` keeps running until Ctrl+C. If the page already runs in another terminal, it moves to this one. `make stop`
stops one left running elsewhere, and `make test` runs the tests.

Chrome is the default. Checked in Safari 27's engine on 2026-12-22 at 2400x1350, 60 fps: aquarium, singing sand,
loom, ferrofluid and ink, with right-click and switching effects. The page reloads by itself when its code is
edited, which stops the music. The benchmarks and GPU budget were measured in Chrome. Open one copy at a
time: two compete for the GPU.

New here? Start with [the graphics engine](docs/graphics-engine.md) and [FluxDesigner, its editor](docs/fluxdesigner.md). All effects, with pictures and sliders: [docs/effects.md](docs/effects.md).

**Music:** press **s** for the local SuperConductor (start it with `make server` in `superconductor_server`; a
panel sets prompts, temperature and tempo), **a** for the test songs (press again for the next one; the menu lists them) or drop any audio file on the page, **b** for a
silent made-up beat, **space** to pause. An audio file has a bar at the bottom to pause and
jump around in it (**←** and **→** move 5 s); **t** hides it with the debug text. The server has one player at a time, so the Tracking page's sound and the
Playback app have to be off. The test songs are instrumentals of Don Toliver's
"No Idea" (`public/audio/test.m4a`, [YouTube](https://www.youtube.com/watch?v=4us1P_eJOsw)), which plays first, and "No Pole"
(`test2.m4a`, [YouTube](https://www.youtube.com/watch?v=cxkYt6_-w1o)). Add more in `SONGS` in `src/main.ts`.

**Sound at the start:** the page starts with the first test song. `make` opens it in Chrome with a profile of its own (`var/chrome`)
that may play sound right away. Any other browser, Safari included, waits for the first click or key press, and the
page says so. On 2026-12-23 Dennis heard nothing in Safari; the cause isn't known yet, so use Chrome.

**Windows:** the same `make` works, with Node.js, Google Chrome and GNU make installed (not tried on a Windows machine yet).
`make safari`, `make thumbnails` and the music server (`make music`) don't work there.

| Input | Does |
|---|---|
| Click / drag / scroll | Add a **circle** (a stand-in for a tracked object) / move it / resize it |
| Right-click a circle | Remove it, change what it **acts as** (food, predator, push, pull ...), or give it an effect of its own |
| Right-click elsewhere, Control-click, or `m` | Menu: everything, with its shortcut key |
| `1` to `8` | Choose an effect from the current page; the music keeps playing. The old one changes into it over 5 s, starting on a beat; `e` has the sliders for that |
| `0` | Shows the current page of effects; press again for the next ones. It starts over once the list fades |
| `9` | View all: every effect with a picture. Click one, or press `9` again to close. The extras (rhythm_x, aquarium bright) are only here |
| `o` | Every object its own effect, circles and tracked objects alike. It opens round the object, moves with it and closes when it leaves |
| `t` / `r` | Hide the text / the circles (they still work) |
| `l` | Preview of the LED strip under the table: its light on the floor, from the picture's edge |
| `h` | HDR on or off: the brightest light goes beyond white, on a screen that can show it. Off at first |
| `w` | **FluxDesigner:** see what the music does, change what it does to the effect, and save that as a look ([docs/fluxdesigner.md](docs/fluxdesigner.md)) |
| `p` / `e` | Sliders of the effects on screen, with a button to reset them / only those for transitions and circles with their own effect |
| `y` | Opens the video an effect was modelled on, at the right moment, if there is one. In view all (`9`) the extras show it as ▶ and a time. The list is `src/effects/sources.ts` |
| `d` | Two objects that move by themselves |
| `c` | Match the camera to the screen (below) |
| `f` / backspace | Full screen / remove all circles |

Circles, their roles and own effects, the background effect and what is hidden are remembered between visits.
The first visit starts with object ink. Circles are labelled musiccoca1, musiccoca2 and so on; right-click one to see what it acts as.
Address options: `?effect=name`, `?clean` (no text or circles), `?fluxdesigner`, `?look=name` (one of the effect's looks), `?demo`, `?own` (like `o`), `?hdr`, `?music=beat` or `live`, `?tracking=ws://host:port/path`.
`npm test` runs the unit tests, `npm run check` the types. `npm run fake-tracking` imitates the
client's tracking on port 9111.

The branch is checked out as `superconductor_graphics/`, next to
`superconductor_client/`, by `make worktrees` in the client.

## FluxDesigner

![FluxDesigner](docs/images/fluxdesigner_overview.jpg)

Run `make flux`, or press **w** in the page, to change what the music does to an effect, by telling Fluxbot (Claude) what you want to see or by hand, and save that as a look. **[docs/fluxdesigner.md](docs/fluxdesigner.md)**
explains it with pictures, and how to set up Fluxbot with a token of your own.

- In **Create** mode Fluxbot rewrites the code of a copy, and what you keep becomes an effect in `created/`. Drafts may go over the budget below; the engine still
  lowers the quality of whatever runs outside that mode. Their GPU time is that of the computer they were made on, not the Mac mini.
- Only **singing sand** has all its reactions in FluxDesigner so far.
- The Claude token lives in `~/.config/superconductor/ai-music-lab-claude-token`, outside the repository on purpose: never copy it in.

## Target hardware

The display case: a Mac mini driving a 4K TV.

| | |
|---|---|
| Chip | M5 Pro: 15-core CPU, 16-core GPU |
| Memory | 24 GB, shared by CPU and GPU |
| Memory bandwidth | 307 GB/s |
| Display output | 4K at 60 Hz and above over HDMI or Thunderbolt |
| TV | Insignia NS-43F501NA26 (F50 series, Fire TV): 43" LED LCD, 3840x2160 at 60 Hz, HDR10 |

The Mac mini's chip, memory and core count are as Dennis reported them. Chip figures are from [Apple's specs](https://support.apple.com/en-us/128108).

**The Mac mini also runs the music model (`mrt2_base`) at the same time,** on the same GPU and
memory bandwidth. That sets the rendering budget:

- **Budget: 4 ms of GPU time per frame at 60 fps, and never over 6 ms.** Measured on the Mac mini
  on 2026-12-22 (`bench/README.md`); a full-screen 4K rgba16f pass takes about 0.5 ms there.
- The model alone takes 27 ms per 40 ms frame. About 3 ms of graphics per frame made that 31 ms
  (worst 35), and about 6 ms made it 34 ms (worst 42), with no gaps in the music.
- Not covered by that test: long runs in the closed case, where heat may slow the chip, and the
  other programs that will run there (client, tracking, Playback app).

**Development machine:** MacBook Pro (Mac15,6), M3 Pro with 12-core CPU and 18-core GPU, 18 GB
memory, macOS 27.4, Chrome 159. Performance has to be measured on the Mac mini, not here.

## Display setup

Checked on 2026-12-22 with a MacBook Pro (M3 Pro) on its HDMI port, not yet with the Mac mini.

- **Use the TV's HDMI 1, with its HDMI input mode set to 2.0.** Before that change the TV only
  offered 4K at 24, 25 and 30 Hz. The mode may be per port, so another port may need it too.
  After changing it, unplug and reconnect the cable so the Mac reads the TV again.
  On the TV, with HDMI 1 showing, the setting is in the quick menu (the one listing Inputs,
  Sleep Timer, Picture, Sound):
  **Picture > Advanced Settings > HDMI Input Mode > (press enter again) > Mode 2 (2.0)**
- **Check:** the TV's info banner should say `UHD 2160p 60Hz`. On the Mac, it's in System
  Settings > Displays > INSIGNIA-TV > Refresh Rate.
- **If it drops back to 30 Hz:** check the input mode, then bypass the adapter in the display
  case. A replacement needs to be HDMI 2.0 (18 Gbps, 4K60 4:4:4) or better.

What the TV reports with that mode on:

| | |
|---|---|
| Mode in use | 3840x2160 at 60 Hz, looks like 1920x1080 (2x) |
| HDMI | 2.0, 600 MHz maximum (340 MHz before the change) |
| HDR signals | HDR10 and HLG, BT.2020; peak brightness not reported |
| Variable refresh rate | Lists a 48 Hz minimum and automatic low-latency mode (ALLM); neither tested |
| Audio over HDMI | 8 channels, 48 kHz |
| Image size | 938 x 528 mm |

**HDR:** the TV accepts 4K60 HDR, but it hasn't been tried. At 4K60, HDMI 2.0 has no room for
10-bit RGB, so HDR uses reduced colour resolution (4:2:2 or 4:2:0). The plan is SDR.
The page has an HDR mode (`h`, `src/engine/hdr.ts`), off by default. On 2026-12-23 macOS reported HDR range for the MacBook's
own screen and none for the ASUS VG34V. Not tried on the TV, and its cost on the Mac mini isn't measured.

The TV's raw EDID with the 2.0 mode on, to compare against if something changes:

```
00ffffffffffff00085930000100000014230103815e35780ecf74a3574cb023
09484cafcf0081c08100810f814081809500b300010108e80030f2705a80b058
8a00ad113200001e023a801871382d40582c4500ad113200001e000000fc0049
4e5349474e49412d54560a20000000fd003b461f8c3c000a202020202020018e
02035af250615f5d66646210222005043e3c020106350f7f0715075057040067
04003d07c05f7e075f7e0183010000e200ffe305ff016e030c002000f8442000
80010203046ad85dc40178800f023000e3060f01e50f09000000011d007251d0
1e206e285500ad113200001e662150b051001b3040703600ad113200001e0014
```

Still to check: overscan, motion smoothing and sharpening off, a PC or Game picture mode, sleep
timer and screensaver off, and that the TV returns to HDMI 1 after a power cut.

## Visual reference: depth

Dennis likes how the macOS wallpaper seems to have real depth inside the display case, and may
want that look. It's the dark Golden Gate graphic wallpaper, a slow 120 s video (4480x3088,
240 fps, 10-bit HEVC, Display P3). Local copies are in `reference/`, which git ignores because
it's Apple's artwork: use it as a reference and don't ship it. On another Mac, the original is
`~/Library/Application Support/com.apple.wallpaper/aerials/videos/C6AECFD2-A365-4504-9E2C-F86343F9421F.mov`,
if that wallpaper has been downloaded there.

**Cause: the display case's thick glass** (Dennis confirmed it with the test pages on 2026-12-22). Light from
the screen reflects between the glass and the screen, adding faint, offset copies of bright
shapes that seem to sit at another depth and shift as the viewer moves. Photos of the TV show
such a copy beside white text. What that should mean for the visuals:

- use bright shapes on a dark background: the copy still shows on 25% grey and is gone at 50%
- the copy was roughly 25 mm (about 100 px) away from roughly eye level, so leave at least that
  much dark space around bright shapes
- most people will stand over the display, so the copy shifts up or down: horizontal lines, curves
  and dots show it, vertical lines hide it
- small text will look doubled, so keep text large or dimmer
- it can only be judged in the case, not on a laptop or in a screenshot

**Test pages, keep these:** `test_patterns/glass_depth.html`, six patterns to show full screen
on the TV. `test_patterns/README.md` describes each one, how to open it, and the results so far.
Dennis likes how they look in the case, so they're also a starting point for scenes.

What the wallpaper itself contributes, to recreate in a shader:

- a few large overlapping curved sheets, each hiding part of the one behind
- a thin bright line along each sheet's edge, with a second, fainter edge that reads as thickness
- wide soft shadows falling from each edge onto the sheet behind
- dark, low-contrast blue and violet, with broad soft light
- very slow movement, with the sheets shifting separately

## Objects on the screen

Tracked objects, hands and test circles all reach an effect the same way: position, velocity,
size, colour and `presence` (0-1, fading in and out). Up to 16 at once. An effect can't tell a
test circle from a real object.

- **Tracking** comes from the client's `ws://localhost:9100/ws/tracking`, about 15 times a second.
  `src/engine/objects.ts` keeps objects moving in between, using their measured velocity.
- **Calibration** (`c`): put one object in each of four circles and press space. It handles a camera
  at an angle, rotated or mirrored, and is remembered. Tested with simulated positions only.
- The object detector also runs on the GPU (WebGPU, in the Tracking page). If it runs on the Mac
  mini too, its cost has to fit beside the model and the graphics. Not measured yet.

Tracked objects always take an effect's first role for now. Only test circles can change theirs.

## The graphics engine

Every effect is one file that runs on the graphics engine (`src/engine/`). [docs/graphics-engine.md](docs/graphics-engine.md) explains it, how to add
an effect, and what has been learned so far. **Read it before writing an effect.**

## Design

These decisions come from the measurements in `bench/README.md`.

| Decision | Evidence |
|---|---|
| **Music comes first.** Every effect has a GPU time budget, and the renderer lowers resolution, then frame rate, when the model slows down | The model loses time to graphics before any frame is late |
| **WebGPU with WGSL**, not Metal | Same compute and quad speed; full-screen passes and pixel particles 8-22% slower; same effect on the model. It gives instant reload and runs in the pages we already have |
| **State lives in GPU buffers** and compute shaders update it; the CPU only sends forces | 4M particles move in 1 ms |
| **Particles are added into a buffer as pixels.** Quads only for a few large sprites | 2.8x faster at 1M, 5.8x at 4M |
| **Few passes, each doing more** | A 9-tap blur costs the same as a plain copy: memory is the limit, not maths |
| **rg11b10f for colour**, rgba16f only where alpha or negative values are needed | Half the cost |
| **Simulate and blur at 1080p or 1440p**, draw thin bright lines at 4K | Cost follows pixel count |
| **Bulk sand is a grid**, updated in 2x2 blocks that shift every step | 0.05 ms at 1080p, and no grain is lost |
| **Colliding grains are for small counts**, about 16k | Deep piles of 64k and more collapsed in the first solver |
| **Physics uses a fixed time step** with small substeps | [Small Steps in Physics Simulation](https://diglib.eg.org/handle/10.1145/3309486-3340247) |

**Audio:** this page plays the live music itself, so it can tell kick, snare, hi-hat and single notes apart. An
earlier plan used the Playback app and its OSC messages; those carry loudness, bands, hits and tempo only.

**Running unattended:** start on boot, full screen, reconnect when the server drops, and an idle
scene when no music is playing.
