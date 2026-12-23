# Every page

Pictures are from headless Chrome at 4K. GPU times are single readings on the MacBook Pro (M3 Pro)
and vary by 1 ms or more from run to run. The first three were taken with made-up music, the rest with a test song. None has been timed on the Mac mini.

## Effects: `npm run dev`, then http://localhost:9110

Press the number, use the right-click menu, or add `?effect=name`. Every effect takes test circles
and tracked objects; right-click a circle to change what it **acts as**.

### 1. momentum (`src/effects/momentum.ts`)

![momentum](images/momentum.jpg)

A million points of light with momentum, drifting in long streams. Objects shove and drag them,
and every hit in the music sends out a ring. About 2.5-3 ms.

| Acts as | Effect |
|---|---|
| push | Clears a space and shoves the dust |
| pull | Draws dust into a bright ring |
| swirl | Stirs it round |

Sliders: `drift` stream speed, `drag` how fast momentum fades, `push`, `carry` how much dust a moving
object takes along, `swirl`, `shock` strength of the rings, `brightness`.

### 2. aquarium (`src/effects/aquarium.ts`)

![aquarium](images/aquarium.jpg)

A dark pond from above, for people standing over the display: 20 koi and 130 small glowing fish in
the same drifting light as momentum (220,000 points), which the koi stir up as they pass. Glossy
backs, glass bubbles and lily pads are the Frutiger Aero part. About 2.5-4 ms.

| Acts as | Effect |
|---|---|
| food | Fish gather; flakes float round it |
| predator | Fish scatter |
| bubbles | Bubbles rise round it |
| light | It glows and fish circle it |

Anything moving fast also scares the fish. Music: loudness speeds the fish up and brightens the
light net, and hits light up the small fish, start rings and make some fish dart.

Sliders: `speed`, `schooling`, `curiosity` pull of food and light, `fear`, `wake` how much koi stir the
dust, `drift`, `dust` and `fish` brightness, `gloss`, `caustics` the light net.

### 3. aquarium bright (`src/effects/aquarium-bright.ts`)

![aquarium bright](images/aquarium-bright.jpg)

The first version: full Frutiger Aero seen from the side, with tropical fish, sunbeams, swooshes and
green plants. Same roles as the pond. Its background is too bright for the glass to add depth
(README, Visual reference). About 3-4 ms.

Sliders: `speed`, `schooling`, `curiosity`, `fear`, `sunlight`, `swooshes`, `gloss`, `water` brightness.

### 4. singing sand (`src/effects/singing-sand.ts`)

![singing sand](images/singing-sand.jpg)
![singing sand, one circle per role](images/singing-sand-roles.jpg)

700,000 grains on a vibrating plate settle on the lines that stand still. The notes that sound decide the figure.

| Music | What you see |
|---|---|
| Notes and chords | The figure; the sand flows to new lines when they change |
| Kick | Some grains fly up and fall back |
| Snare | A white crack runs out |
| Hi-hat | Single grains glint |
| Loudness | How much loose sand trembles |

| Acts as | Effect |
|---|---|
| finger | Holds the plate still: rings form round it and lines bend to it |
| shaker | Shakes the sand into a trembling bank |
| magnet | Pulls the sand into spokes |

Sliders: `settle`, `width`, `detail`, `purity` how much the strongest notes dominate, `creep`, `shake`, `toss` kick, `crack` snare, `sparkle` hats, `brightness`.

### 5. loom (`src/effects/loom.ts`)

![loom](images/loom.jpg)
![loom, one circle per role](images/loom-roles.jpg)

48 strings, one per semitone, low notes at the bottom. Made for the glass: thin horizontal lines on black.

| Music | What you see |
|---|---|
| A note starts | Its string is plucked, lights up in its colour and rings out |
| Chord | The same notes glow faintly in every octave |
| Kick | A warm wave runs along the low strings |
| Snare | A white cross-thread shoots down |
| Hi-hat | Star glints on the strings |
| Beat | A faint shuttle crosses |

| Acts as | Effect |
|---|---|
| pluck | Dragged across strings, it plucks them; faster is harder |
| mute | Silences the strings it touches |
| peg | A wider bend that holds strings still |

Sliders: `swing`, `speed`, `ring` seconds, `light`, `threads` resting strings, `kick`, `snare`, `hats`, `shuttle`, `dust`, `throwing`.

### 6. constellations (`src/effects/constellations.ts`)

![constellations](images/constellations.jpg)
![constellations, one circle per role](images/constellations-roles.jpg)

288 stars, six per note, over a slow galaxy. Notes light stars and lines join the ones that sound together or in turn.

| Music | What you see |
|---|---|
| A note starts | One of its stars flares |
| Chords, melodies | Lines grow from star to star and fade over seconds |
| Kick | A ripple through stars and dust |
| Snare | A shooting star |
| Hi-hat | Tiny stars twinkle |
| Loudness over time, bar | The galaxy brightens; its arms turn |

| Acts as | Effect |
|---|---|
| gravity | Stars and dust orbit it, lines bend round it |
| sun | Nearby stars stay lit and connect to it |
| void | A dark hole with a bright ring |

Sliders: `trace` how long lines last (lower it if busy music looks crowded), `fade`, `spacing`, `stars`, `lines`, `spikes`, `dust`, `turn`, `drift`, `ripple`, `gather`.

### 7. ferrofluid (`src/effects/ferrofluid.ts`)

![ferrofluid](images/ferrofluid.jpg)
![ferrofluid, one circle per role](images/ferrofluid-roles.jpg)

A black mirror of liquid, seen only through the lights it reflects. Magnets raise it into spikes.

| Music | What you see |
|---|---|
| 16 bands | Heights of the rings of spikes, bass in the middle |
| Kick | The spikes jump |
| Snare | A ring runs over the surface and bends the reflections |
| Hi-hat | Glints on the tips |
| Notes | Colours of the reflected lights |
| Quiet | The spikes melt |

| Acts as | Effect |
|---|---|
| magnet | Its own dome of spikes |
| repel | A clean hole with a bright rim |
| stir | A vortex |

Sliders: `height`, `spacing`, `reach`, `lean`, `kick`, `ripple`, `waves`, `swirl`, `lights`, `colour`, `glints`.

### 8. ink (`src/effects/ink.ts`)

![ink](images/ink.jpg)
![ink, one circle per role](images/ink-roles.jpg)

Glowing ink in black water, a real fluid. Each part of the music drips its own colour.

| Music | What you see |
|---|---|
| Kick | A red ring that breaks into fingers |
| Snare | Three blue jets that curl into mushrooms |
| Hi-hat | Small gold darts |
| Melody | A thin stream per note: colour by note, place by pitch |
| Bass | Slowly turns the whole pool |
| Quiet | It settles and fades |

| Acts as | Effect |
|---|---|
| kick, snare, hats, melody | The object drips that part of the music. All are solid and drag the water |

Sliders: `fade`, `curl`, `burst` kick, `jets` snare and hats, `stream` melody, `swirl` bass, `line` thickness, `brightness`.

## Test patterns: `test_patterns/glass_depth.html`

They show how the display case's glass adds a second copy of bright shapes. How to open them, the
keys and the results: [test_patterns/README.md](../test_patterns/README.md).

| | |
|---|---|
| ![1](images/glass_1.jpg) **1** Thickness | ![1h](images/glass_1h.jpg) **1**, horizontal (`L`) |
| ![2](images/glass_2.jpg) **2** Distance, with a ruler | ![2h](images/glass_2h.jpg) **2**, horizontal |
| ![3](images/glass_3.jpg) **3** Background grey | ![3h](images/glass_3h.jpg) **3**, horizontal |
| ![4](images/glass_4.jpg) **4** Colour and brightness | ![4h](images/glass_4h.jpg) **4**, horizontal |
| ![5](images/glass_5.jpg) **5** Movement | ![6](images/glass_6.jpg) **6** Calibrate the copy's distance |

## Benchmarks: `bench/`

`bench.html` times the building blocks and `load.html` is a steady graphics load for the test beside the
music model. They're run by scripts and have nothing to look at: [bench/README.md](../bench/README.md).
