# The framework

All effects run on the code in `src/core/`. An effect is one file in `src/effects/`, listed in
`src/effects/index.ts`; it never touches WebGPU itself.

```
tracking (15/s) ┐
test circles    ┼► Objects: smoothing, velocity, presence ┐
demo objects    ┘                                         ├► World (one uniform) ► effect ► glow ► screen
music ───────────► Signals: kick, snare, notes, beat ... ─┘         ▲
sliders ─────────► P ───────────────────────────────────────────────┘
```

| File | Holds |
|---|---|
| `effect.ts` | What an effect has to provide. Start here |
| `engine.ts` | The frame: 120 Hz steps, glow, final picture, GPU timing |
| `particles.ts` | Particle effects, and the dust inside scenes |
| `fluid.ts` | Fluid effects: velocity on 480x270, colour on 1280x720 |
| `scene.ts` | Painted scenes: simulated things, background, layers of shapes |
| `world.wgsl.ts` | `W`: size, time, music and objects, as every shader sees them |
| `forces.wgsl.ts` | `flow`, `objectForce`, `shockwave` |
| `shapes.wgsl.ts` | For scenes: `over`, `ball` (glossy glass), `caustic` (light net), `rainbow` |
| `objects.ts`, `mapping.ts` | Objects from every source; camera to screen |
| `points.ts`, `menu.ts` | Test circles and the right-click menu |
| `leds.ts`, `led-preview.ts` | Colours for LEDs under the table's rim, and the `l` preview |
| `budget.ts` | When to lower quality |

## Music (`src/music/`)

Three sources give the same `Signals`: `audio-file.ts` (any file, standalone), `superconductor.ts` (plays and steers
the local server) and a made-up beat. `analysis.ts` does the listening and has tests. In WGSL:

| Name | Meaning |
|---|---|
| `W.kick` `W.snare` `W.hat` | Jump to 0.25-1 on a hit, then fade over ~0.15 s (hat ~0.07 s) |
| `W.kickAge` `W.snareAge` `W.hatAge` | Seconds since the last one: use these for things that travel outward |
| `W.hit` `W.hitAge` | The last kick or snare |
| `band(i)` | 0-15, low to high, 40 Hz to 16 kHz, 0-1 |
| `note(i)` | 0-47, semitones from C2, 0-1. Usually only a few are lit |
| `harmony(i)` | 0-11, C to B, held for ~2 s: for colour and slow shapes |
| `W.level` `W.energy` `W.build` | Loudness now; over seconds; -1 calming to 1 building |
| `W.bass` `W.treble` `W.brightness` | 0-1 |
| `W.beat` `W.bar` `W.beats` | 0-1 through the beat and the bar; beats so far |

Give each musical thing its own visible thing. If everything follows loudness, nothing looks in sync.

## Three kinds of effect

- **`particles`**: `force` and `color`, up to millions of points. Example: `momentum`.
- **`scene`**: up to a few hundred things that know about each other (`state` and `step`), a `background`, and
  `layers` drawn back to front. Optional `dust` adds particles that can read `state[i]`. Example: `aquarium`.

- **`fluid`**: moving water with colour in it. `stir` pushes it, `drip` adds colour (`.a` adds water, which pushes
  outward), `look` paints it. Could also make smoke, fire or lava. Example: `ink`.

Not built yet: falling sand that piles up on a grid.

## Adding an effect

1. Copy the closest example, rename it, and add it to the page it belongs to in `src/effects/index.ts` (more than
   eight make another page). `make thumbnails NAME="its name"` takes its picture for the overview.
2. List its `roles` (what an object can act as; the first is the default). In WGSL, `o.role` is the place in
   that list. The menu shows them by itself.
3. Put anything worth tuning in `params`. Each gets a slider and is `P.name` in WGSL. `from` names what drives it (a
   part of the music, circles, random, or nothing) and `about` says in plain words what the slider changes; both
   are shown under it, and the types insist on them.
4. Check it without the TV. This prints shader errors and the GPU time, and saves a picture:
   ```bash
   node tools/screenshot.mjs "http://localhost:9110/?effect=NAME" out.png 10 '[{"x":0.3,"y":0.4,"radius":0.04,"role":0}]'
   ```
5. Add it to `docs/pages.md` with a picture.

## Things already learned

**WGSL**
- `from`, `final`, `target`, `move` and many other ordinary words are reserved. The error points at the name.
- `throw` is reserved too, so it can't be a slider name. A scene's own `step(i)` hides WGSL's `step()` in its `state`
  code (the error talks about a cyclic dependency): use `select`.
- When a shader is wrong the page prints an error every frame. Only the first one matters.
- Bind group layouts are written out (`effectLayout`). Automatic ones drop any buffer a shader doesn't use,
  and then nothing binds.

**Drawing**
- The world is always 3840x2160, one unit per TV pixel, whatever resolution is drawn.
- Things are drawn in index order, so a higher index is nearer. That avoids sorting.
- Layer colours are already multiplied by alpha. Alpha 0 with a colour adds light.
- The final step brightens dark values a lot (gamma): 0.01 is clearly visible and 0.05 looks like haze. For a
  black background use about 0.0005-0.003.
- Bright values get paler as they roll off. `look.saturation` puts colour back.
- Particle light is stored as whole numbers, so steps have to be fine (4096 per unit) or faint colours lose
  their red and green and turn blue.

**Movement**
- Tracking is 15 updates a second. Use `o.vel` and `o.presence` from `Objects`, never raw positions.
- Slow objects should attract and fast ones scare: `smoothstep(700., 2600., length(o.vel))`. A lower
  threshold makes fish flee from ordinary movement and crowd the edges.
- Dust that loops over things costs particles x things x 2 steps a frame. The pond is 220,000 x 20.

**LEDs round the table**
- `leds.ts` averages the outer 12% of the picture into 176 colours, clockwise from the top left (56 across, 32
  down: 60 a metre round this TV). Bright parts count for more. `engine.leds.colors` is what a controller
  would be sent; nothing sends it yet, and it is only updated while `engine.ledsOn` is set.
- They shine best when the picture's edge has one family of colours and is never quite black. See `deep-ink`:
  colours settle on one hue near the rim, and a faint light lines it.

**Input**
- Use `onRightClick` (`menu.ts`) for right-clicks. It listens for the press itself, on the whole page.
  With the browser's `contextmenu` event alone, right-click failed for Dennis in the full-screen window on
  the TV. Two causes were found and fixed (text over the picture blocked it, and a Control-click also added a
  circle), but which one he hit isn't known.
- Give every visible part of an effect its own slider, named for what it looks like (`crease`, `pulse`), so it can
  be turned off. Dennis dislikes straight wave fronts crossing the picture.
- Give every menu item its key (`keys`), so nobody has to remember them.

- An outward push on dust at every kick slowly empties the middle. Push out, then back.
- Radial pushes do nothing in a fluid, because it can't be squeezed. Add water instead (`drip().a`).

**Performance**
- Aim for 4 ms and stay under 6 (README, Target hardware). Memory traffic is the limit, not maths.
- Time one effect at a time; two pages open at once distort both.

**Look, for this display case**
- Bright, thin, moving shapes on near black, with dark space around them. People look down from above.
