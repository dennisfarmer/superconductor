# Every page

Pictures are from headless Chrome at 4K. GPU times are single readings on the MacBook Pro (M3 Pro)
with made-up music, and vary by about 1 ms from run to run. None has been timed on the Mac mini.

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
