# The graphics engine

SuperConductor's graphics engine is our own, written from scratch in TypeScript and WGSL on WebGPU. It simulates and draws music-reactive
visuals at 4K and 60 fps, on the same GPU that generates the music. It has:

- **Simulation on the GPU:** particles, fluids, trail networks and scenes, in fixed steps of 1/120 s
- **A compositor:** up to five effects on the screen at once, blended as light
- **Post-processing:** glow, tone mapping and HDR output
- **A frame budget:** it measures GPU time and lowers quality before the music suffers
- **Live inputs:** music analysis, tracked objects, and connections between music and picture that can be edited while it runs
- **FluxDesigner**, its editor: [fluxdesigner.md](/docs/fluxdesigner.md)

All effects run on the code in `src/engine/`. An effect is one file in `src/effects/`, listed in
`src/effects/index.ts`; it never touches WebGPU itself.

```
tracking (15/s) ┐
test circles    ┼► Objects: smoothing, velocity, presence ┐
demo objects    ┘                                         ├► World (one per effect) ► effects ► mixer ► glow ► screen
music ───────────► Signals: kick, snare, notes, beat ... ─┘         ▲
sliders ─────────► P ───────────────────────────────────────────────┘
```

| File | Holds |
|---|---|
| `effect.ts` | What an effect has to provide. Start here |
| `graphics-engine.ts` | The frame: runs the effects that are needed, 120 Hz steps, glow, final picture, GPU timing |
| `connections.ts` | What the music does to an effect, as data: connections, looks, mute and solo. No drawing |
| `stage.ts` | What is on the screen: changes of background, and effects round objects. Their sliders. No drawing |
| `mixer.ts` | One picture from several effects |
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

## Four kinds of effect

- **`particles`**: `force` and `color`, up to millions of points. Example: `momentum`.
- **`scene`**: up to a few hundred things that know about each other (`state` and `step`), a `background`, and
  `layers` drawn back to front. Optional `dust` adds particles that can read `state[i]`. Example: `aquarium`.

- **`fluid`**: moving water with colour in it. `stir` pushes it, `drip` adds colour (`.a` adds water, which pushes
  outward), `look` paints it. Could also make smoke, fire or lava. Example: `ink`.

  `solid: false` lets it run on under objects; `keep` stores four numbers of your own in place of colour (`marbled-silk`).
- **`trails`**: hundreds of thousands of agents that leave trails and follow them, which grows networks. Example:
  `mycelium`.

A scene can use letters: `glyphs: { symbols, font }` draws them once as distance maps, and `glyph(k, q)` in WGSL gives the
distance to the edge of symbol `k` (`glyphs.ts`). Sharp at any size, cheap to blur, outline or light. Examples: `matrix`,
`neon-signs`. `makeMatrix` in `matrix.ts` makes a new kind of falling code from symbols, a colour and a layout.

Two options for any kind: `inside` fills objects with the picture round them in the last step (`ink`), and
`o.hue` in WGSL is a hue no other object has, which never changes (`object-ink`).

Not built yet: falling sand that piles up on a grid.

## Changing effects, and several at once

Any effect can change into any other, and up to five can be on the screen together: a background and up to four
round objects. An effect needs nothing for this, and knows nothing about it. Each draws its own full picture of light,
and the mixer gives every pixel a share of each.

- **Background:** `stage.show(effect)`. The new one runs unseen for `warmUp` seconds, waits for a beat, then grows out from
  the objects. `stage.show(effect, { seconds: 12, spread: 0 })` overrides the sliders once.
- **Round an object:** `stage.choose(key, effect)`, or null to take it away. `stage.auto = [effects]` gives every object
  one by itself. An effect only notices the objects that have it; the background notices all (`behind`).
- **HDR** (`h`, `hdr.ts`): only the last step in `graphics-engine.ts` knows about it, so every effect has it. Light up to 0.6 looks the same
  as without; above that it goes on past white. Measured over 12 effects, highlights (the top 1-2%) are mostly at 1 to 2.5.
- **Sliders:** `STAGE_PARAMS` in `stage.ts`, shown with `e`, and with `p` under the effect's own.

What keeps it free of glitches. Please keep these true:

- Shares add up to 1 at every pixel, and mixing is done on light, before glow and roll-off.
- A change during a change is a new layer on top. Nothing is ever restarted or cut short.
- Anything that can switch (an object leaving, a role, the quality) is eased, never set.
- Shaders compile in the background. The page also starts every effect once, unseen, after it loads, which takes some
  10-20 s; until then a frame may be late. An effect that can't run is left out, and what is on stays on.
- An effect may start at any time, so it must look right after a second or so, and its constructor must be quick. Keep
  slow preparations (over a few ms) for the next time, as `glyphs.ts` does.

`node tools/transitions.mjs` changes through all effects in Chrome and looks at every frame for jumps, dark frames and
stalls. Give it names to check only those. The unit tests in `tests/stage.test.ts` do the same for the numbers alone.

**GPU time** (M3 Pro, 4K, headless Chrome, full quality, one reading each): aquarium alone 4.8 ms; with loom in one circle 5.7;
with ferrofluid and marbled silk in two more 7.2; halfway into color ink 12. An effect round an object is only drawn there,
but still simulated everywhere. Above 6 ms the quality drops as usual. Not measured on the Mac mini beside the model.

## Connections and looks

FluxDesigner (`src/fluxdesigner/`, key `w`) can only change what isn't fixed in a shader. So an effect should say *what it can do*, and leave
*when it does it* to `connections`. `singing-sand` is the example.

- **More or less of something:** a slider in `params`. Its value is where it rests; connections add to it, together, within its range.
- **Something at one moment:** `triggers`. In WGSL `P.leap` is how strong the last one was and `P.leapAge` the seconds since. Use these, not
  `W.kick` and `W.kickAge`. A name may not be a WGSL word, and `nameAge` must be free.
- **Part of the form itself**, such as the chord that draws a figure, or one stream for each note: read it from `W` as before, and
  list it in `reactions`. `P.name` goes from 1 to 0 when it is muted; multiply by it.
- `connections` holds what the music does at first. Signals and moments to choose from are `LEVELS` and `MOMENTS` in `connections.ts`.

To convert an effect: move each `W.kick`, `W.level` and so on out of its shader this way, with first connections that give the same
numbers, and compare them with the old formulas while made-up music plays. `rise: 0, fall: 0` follows a signal exactly.

A look (`looks/EFFECT/NAME.json`) has `sliders` (only those that differ), `connections` and `off` (muted reactions). In a connection `by` is what is
added at most, not where it ends up, and `rise` and `fall` are the seconds until it is 95% there.
`tools/looks-plugin.ts` reads and saves them, so that needs the dev server.

Fluxbot: `src/fluxdesigner/brief.ts` tells Claude what the effect can do, from the same `params`, `triggers`, `reactions` and their `about` texts, so clear texts
make better answers. The brief must stay the same during a conversation, or the cache is lost; what changes goes in each message.
Every tab is an agent with a conversation of its own (`chat.ts`; `tools/claude-plugin.ts` keeps a process for each).

Create mode (`src/fluxdesigner/create.ts`, `src/engine/draft.ts`): Claude has no tools there either. It answers with a change to the effect, which is made on a copy
held as plain data, and `tryOut` in `graphics-engine.ts` runs that unseen and reports mistakes with the line they are in. When the functions or names an effect's WGSL
can use change, change `KINDS` in `create.ts` too. While it is open, `fullQuality` keeps the budget from lowering anything.

- An endless loop in a shader jams the GPU for the whole Mac; Chrome and macOS hadn't stopped one after 25 s. So loops in effects from Create mode end after 20,000 rounds
  (`guarded` in `draft.ts`). Those in `src/effects` run as written: look at theirs yourself.
- `created/NAME.json` holds a kept effect with all it needs, a scene's starting values included.

`tools/claude-chat.ts` runs the process, and its tests use a stand-in, so they need no account.

## Adding an effect

1. Copy the closest example, rename it, and add it to the page it belongs to in `src/effects/index.ts` (more than
   eight make another page). `make thumbnails NAME="its name"` takes its picture for the overview.
2. List its `roles` (what an object can act as; the first is the default). In WGSL, `o.role` is the place in
   that list. The menu shows them by itself.
3. Put anything worth tuning in `params`. Each gets a slider and is `P.name` in WGSL. `from` names what drives it (a
   part of the music, circles, random, or nothing) and `about` says in plain words what the slider changes; both
   are shown under it, and the types insist on them.
   Put what the music does in `connections` (above), so it can be changed in FluxDesigner.
4. Check it without the TV. This prints shader errors and the GPU time, and saves a picture:
   ```bash
   node tools/screenshot.mjs "http://localhost:9110/?effect=NAME" out.png 10 '[{"x":0.3,"y":0.4,"radius":0.04,"role":0}]'
   ```
5. If it is modelled on a video, picture or place, add that to `src/effects/sources.ts`, with the link and the time.
6. `make thumbnails NAME="its name"` and `make docs`.

## Things already learned

**WGSL**
- `from`, `final`, `target`, `move` and many other ordinary words are reserved. The error points at the name.
- `throw` is reserved too, so it can't be a slider name. A scene's own `step(i)` hides WGSL's `step()` in its `state`
  code (the error talks about a cyclic dependency): use `select`.
- When a shader is wrong the page prints the error and keeps showing the effect before it.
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

- Rings and bands carried by water: store a direction (cos, sin) that turns once per ring, not a growing count. It keeps its
  precision, its length says how much is left, and `look` can work out pixels to the nearest edge from it. See `deep-suminagashi`.
- Depth like the macOS wallpaper: a bright edge with a fainter second one beside it, light that fades across the sheet, and a
  wide shadow on the plane below. Deeper planes that are flipped, cropped parts of the same water never show a border.

**Movement**
- Tracking is 15 updates a second. Use `o.vel` and `o.presence` from `Objects`, never raw positions.
- Slow objects should attract and fast ones scare: `smoothstep(700., 2600., length(o.vel))`. A lower
  threshold makes fish flee from ordinary movement and crowd the edges.
- Dust that loops over things costs particles x things x 2 steps a frame. The pond is 220,000 x 20.

**Objects**
- The default role has to change the picture a lot, as it is the only one tracked objects get. Blocking or lighting things
  up was too little for Dennis. What works: bend what is there, stain it with the object's colour, throw things off
  it, and let `o.vel` drag it along. An object that touches nothing should still do something.
- Maps: `makeMap` in `map-land.ts` gives a new effect land that objects raise and drag, and `ground(p)` its height, slope and owner.
- Values that change by less than about 0.001 a frame turn grainy in the fluid's 16-bit grid. Mix in a little of the neighbours each frame.
- To make a pattern stream round an object, shift where you look it up by `d * R² / r²`: outward along the flow, inward across it (`bend` in `matrix.ts`):
  the streamlines round a post. It keeps angles, so symbols turn but don't distort.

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
