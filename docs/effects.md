# Every effect

Written by `make docs` from the code; don't edit it by hand.

## ink

### ink

![ink](../public/thumbs/ink.jpg)

Glowing ink in black water. Each part of the music drips its own ink: kicks burst into rings, snares shoot out jets that curl into mushrooms, hats pop small drops, and every sounding note draws a thin stream in the colour of its pitch. Bass turns the whole pool.

`src/effects/ink.ts`, kind `fluid`. Circles act as: kick, snare, hats, melody.

| Slider | Driven by | What it changes | Default |
|---|---|---|---|
| `fade` | nothing: a fixed setting | How quickly ink disappears. Higher is faster. | 0.5 |
| `curl` | nothing: a fixed setting | How strongly the water curls into small whirls. | 0.8 |
| `burst` | kick | How hard a kick pushes its red ring of ink outward. | 1 |
| `jets` | snare and hi-hat | How hard snares shoot their three blue jets, and hi-hats their gold darts. The directions change at random. | 1 |
| `stream` | notes | How much ink each note lets out, and how fast it flows. | 1 |
| `swirl` | bass | How strongly bass turns the whole pool. | 1 |
| `line` | nothing: a fixed setting | Thickness of the glowing lines. | 3.5 |
| `brightness` | nothing: a fixed setting | Brightness of the ink. | 1 |

### color ink

![color ink](../public/thumbs/color-ink.jpg)

Ink whose colours follow the harmony and flow into each other, floating at three heights in deep black water. The parts keep their shapes from `ink`: kicks push rings out, snares shoot jets, hats throw darts, notes draw streams, and bass turns the pool.

`src/effects/color-ink.ts`, kind `fluid`. Circles act as: all, kick, snare, hats, melody, prism, sink.

| Slider | Driven by | What it changes | Default |
|---|---|---|---|
| `fade` | nothing: a fixed setting | How quickly ink disappears. Higher is faster. | 0.42 |
| `curl` | nothing: a fixed setting | How strongly the water curls into small whirls. | 0.8 |
| `burst` | kick | How hard a kick pushes its ring of ink outward. | 1 |
| `jets` | snare and hi-hat | How hard snares shoot their three jets, and hi-hats their darts. The directions change at random. | 1 |
| `stream` | notes | How much ink each note lets out, and how fast it flows. | 1 |
| `swirl` | bass | How strongly bass turns the whole pool. | 1 |
| `line` | nothing: a fixed setting | Thickness of the glowing lines. | 5 |
| `depth` | nothing: a fixed setting | Distance between the layers. | 1 |
| `bounce` | kick | How far a kick shoves the deeper layers apart for a moment. 0 keeps them steady. | 0 |
| `shadow` | nothing: a fixed setting | How dark the shadows are that upper ink throws on the ink below. | 0.85 |
| `colorSpeed` | nothing: a fixed setting | How fast colours run along the threads. | 1 |
| `colorRange` | chord | How far colours stray from the main one, which the chord chooses. | 1 |
| `recolor` | chord | How much old ink changes to the new colour when the chord changes. | 0.85 |
| `brightness` | loudness over time and build-up | Brightness of the ink. The top layer also dims in quiet music and brightens in a build-up. | 1 |

### deep ink

![deep ink](../public/thumbs/deep-ink.jpg)

`color ink` with seven heights instead of three, like looking down a well of ink. Towards the edges every colour settles on one slowly turning hue, and a faint light of that hue lines the rim, so LEDs under the table that copy the edge (engine/leds.ts) shine in one family of colours.

`src/effects/deep-ink.ts`, kind `fluid`. Circles act as: all, kick, snare, hats, melody, prism, sink.

| Slider | Driven by | What it changes | Default |
|---|---|---|---|
| `fade` | nothing: a fixed setting | How quickly ink disappears. Higher is faster. | 0.42 |
| `curl` | nothing: a fixed setting | How strongly the water curls into small whirls. | 0.8 |
| `burst` | kick | How hard a kick pushes its ring of ink outward. | 1 |
| `jets` | snare and hi-hat | How hard snares shoot their three jets, and hi-hats their darts. The directions change at random. | 1 |
| `stream` | notes | How much ink each note lets out, and how fast it flows. | 1 |
| `swirl` | bass | How strongly bass turns the whole pool. | 1 |
| `line` | nothing: a fixed setting | Thickness of the glowing lines. | 5 |
| `depth` | nothing: a fixed setting | Distance between the layers. | 1 |
| `bounce` | kick | How far a kick shoves the deeper layers apart for a moment. 0 keeps them steady. | 0 |
| `shadow` | nothing: a fixed setting | How dark the shadows are that upper ink throws on the ink below. | 0.85 |
| `colorSpeed` | nothing: a fixed setting | How fast colours run along the threads. | 1 |
| `colorRange` | chord | How far colours stray from the main one, which the chord chooses. | 1 |
| `recolor` | chord | How much old ink changes to the new colour when the chord changes. | 0.85 |
| `brightness` | loudness over time and build-up | Brightness of the ink. The top layer also dims in quiet music and brightens in a build-up. | 1 |
| `layers` | nothing: a fixed setting | How many layers of ink lie below the top one. | 6 |
| `fog` | nothing: a fixed setting | How quickly deeper layers turn blue and dark. | 1 |
| `edgeCalm` | chord | How much all colours near the edges agree on one, which the chord chooses. For the LEDs. | 1 |
| `edgeLight` | loudness over time, kick and snare | Brightness of the light along the rim. For the LEDs. | 1 |
| `edgeWidth` | nothing: a fixed setting | How far in from the edges the calm colours reach, in TV pixels. | 520 |

### object ink

![object ink](../public/thumbs/object-ink.jpg)

`deep ink` in which every object drips a colour of its own. An object's hue is chosen when it arrives, as far as possible from those already there, and stays (engine/objects.ts). All hues turn together, slowly, so the colours keep shifting while no two objects ever share one.

`src/effects/object-ink.ts`, kind `fluid`. Circles act as: all, kick, snare, hats, melody, prism, sink.

| Slider | Driven by | What it changes | Default |
|---|---|---|---|
| `fade` | nothing: a fixed setting | How quickly ink disappears. Higher is faster. | 0.42 |
| `curl` | nothing: a fixed setting | How strongly the water curls into small whirls. | 0.8 |
| `burst` | kick | How hard a kick pushes its ring of ink outward. | 1 |
| `jets` | snare and hi-hat | How hard snares shoot their three jets, and hi-hats their darts. The directions change at random. | 1 |
| `stream` | notes | How much ink each note lets out, and how fast it flows. | 1 |
| `swirl` | bass | How strongly bass turns the whole pool. | 1 |
| `line` | nothing: a fixed setting | Thickness of the glowing lines. | 5 |
| `depth` | nothing: a fixed setting | Distance between the layers. | 1 |
| `bounce` | kick | How far a kick shoves the deeper layers apart for a moment. 0 keeps them steady. | 0 |
| `shadow` | nothing: a fixed setting | How dark the shadows are that upper ink throws on the ink below. | 0.85 |
| `colorSpeed` | slow steady turn, and chord | How fast all colours shift together. Each object always keeps a colour different from the others. | 1 |
| `colorRange` | nothing: a fixed setting | How far colours stray along a thread from their object's own. | 1 |
| `brightness` | loudness over time and build-up | Brightness of the ink. The top layer also dims in quiet music and brightens in a build-up. | 1 |
| `layers` | nothing: a fixed setting | How many layers of ink lie below the top one. | 6 |
| `fog` | nothing: a fixed setting | How quickly deeper layers turn blue and dark. | 1 |
| `edgeCalm` | nearest circles | How much colours near the edges settle on that of the nearest circle. For the LEDs. | 0.6 |
| `edgeLight` | loudness over time, kick and snare | Brightness of the light along the rim. For the LEDs. | 1 |
| `edgeWidth` | nothing: a fixed setting | How far in from the edges the calm colours reach, in TV pixels. | 520 |

## suminagashi

### marbled silk

![marbled silk](../public/thumbs/marbled-silk.jpg)

Marbled fabric that fills the picture: orange and violet paint on water, printed on silk that lies in slow folds. The cloth itself has no edge and nothing lies on it.

After: [Rhythm X, WGI World Championships 2023: the marbled mat and silk, at 4:50](https://www.youtube.com/watch?v=bjjwVKMnIRg&t=290s).

`src/effects/marbled-silk.ts`, kind `fluid`. Circles act as: drag, lift, spin.

| Slider | Driven by | What it changes | Default |
|---|---|---|---|
| `fade` | nothing: a fixed setting | How quickly the paint drifts back to where it started. Higher is faster and tidier. | 0.15 |
| `curl` | nothing: a fixed setting | How strongly the paint curls into small whirls. | 0.5 |
| `flow` | bass | How strongly bass moves the marbling. The direction drifts slowly at random. | 1 |
| `notes` | notes | How brightly notes light up the bands. Low notes are on the left, high ones on the right. | 1 |
| `circles` | circles | How strongly circles shove, twist, lift and tint the pattern around them. | 1 |
| `folds` | loudness over time | Depth of the folds. They wander slowly at random and rise a little with the music. | 1 |
| `lines` | nothing: a fixed setting | How many contour lines the marbling has. | 8.5 |
| `thickness` | nothing: a fixed setting | Thickness of the dark contour lines. | 3.4 |
| `night` | nothing: a fixed setting | Darkens the bands, up to glowing lines on black. | 0.4 |
| `brightness` | nothing: a fixed setting | Overall brightness. | 1 |
| `goldGlow` | kick | How much every second band of gold lights up on a kick. | 1 |
| `veinGlow` | snare | How much the second colour and its veins light up on a snare. | 1 |
| `swell` | kick | How much a kick lifts the cloth in a round swell, at a random place. Off by default. | 0 |
| `ripple` | snare | Strength of the ring a snare sends through the cloth, from a random place. Off by default. | 0 |
| `sheen` | hi-hat | Shine along the folds. It flickers on hi-hats. | 1 |
| `violet` | chord | How much violet runs through the orange. The chord leans it towards copper or violet. | 1 |

### shifting silk

![shifting silk](../public/thumbs/shifting-silk.jpg)

`marbled silk` in which the gold stays gold and its second colour, violet there, never stops changing.

After: [Rhythm X, WGI World Championships 2023: the marbled mat and silk, at 4:50](https://www.youtube.com/watch?v=bjjwVKMnIRg&t=290s).

`src/effects/shifting-silk.ts`, kind `fluid`. Circles act as: drag, lift, spin.

| Slider | Driven by | What it changes | Default |
|---|---|---|---|
| `fade` | nothing: a fixed setting | How quickly the paint drifts back to where it started. Higher is faster and tidier. | 0.15 |
| `curl` | nothing: a fixed setting | How strongly the paint curls into small whirls. | 0.5 |
| `flow` | bass | How strongly bass moves the marbling. The direction drifts slowly at random. | 1 |
| `notes` | notes | How brightly notes light up the bands. Low notes are on the left, high ones on the right. | 1 |
| `circles` | circles | How strongly circles shove, twist, lift and tint the pattern around them. | 1 |
| `folds` | loudness over time | Depth of the folds. They wander slowly at random and rise a little with the music. | 1 |
| `lines` | nothing: a fixed setting | How many contour lines the marbling has. | 8.5 |
| `thickness` | nothing: a fixed setting | Thickness of the dark contour lines. | 3.4 |
| `night` | nothing: a fixed setting | Darkens the bands, up to glowing lines on black. | 0.4 |
| `brightness` | nothing: a fixed setting | Overall brightness. | 1 |
| `goldGlow` | kick | How much every second band of gold lights up on a kick. | 1 |
| `veinGlow` | snare | How much the second colour and its veins light up on a snare. | 1 |
| `swell` | kick | How much a kick lifts the cloth in a round swell, at a random place. Off by default. | 0 |
| `ripple` | snare | Strength of the ring a snare sends through the cloth, from a random place. Off by default. | 0 |
| `sheen` | hi-hat | Shine along the folds. It flickers on hi-hats. | 1 |
| `violet` | nothing: a fixed setting | How much of the changing colour runs through the gold. | 1 |
| `colorSpeed` | slow steady change, and chord | How fast the second colour changes. The gold always stays gold. | 1 |
| `colorRange` | nothing: a fixed setting | How much the second colour differs from place to place. 0 makes it the same everywhere. | 1 |

### molten mirror

![molten mirror](../public/thumbs/molten-mirror.jpg)

Marbled paint that is also a mirror: "reflections" and "marbled silk" as one surface.

After: [Rhythm X, WGI World Championships 2023: the marbled mat and silk, at 4:50](https://www.youtube.com/watch?v=bjjwVKMnIRg&t=290s).

`src/effects/molten-mirror.ts`, kind `fluid`. Circles act as: drag, calm, lift, twist.

| Slider | Driven by | What it changes | Default |
|---|---|---|---|
| `night` | nothing: a fixed setting | From full colour (0) to glowing lines on dark water (1). | 0.65 |
| `mirror` | nothing: a fixed setting | How much the waves bend the paint into rings and lenses. 0 leaves flat marbling. | 1 |
| `bands` | 16 bands | How much the music adds to the waves. Low sounds make long swells, high sounds fine ripples. | 1 |
| `flow` | bass and loudness | How strongly the paint flows. The direction drifts slowly at random. | 1 |
| `curl` | nothing: a fixed setting | How strongly the paint curls into small whirls. | 0.5 |
| `fade` | nothing: a fixed setting | How quickly the paint drifts back to where it started. Higher is faster and tidier. | 0.16 |
| `goldGlow` | kick | How much every second band of gold lights up on a kick. | 1 |
| `violetGlow` | snare | How much some bands light up blue-violet on a snare. | 1 |
| `pulse` | kick | Strength of a ring that runs out from a drag circle, or from a slowly wandering place if there is none. Off by default. | 0 |
| `shiver` | snare | Strength of the small patch of tight ripples a snare makes. Its place is random. Off by default. | 0 |
| `glints` | hi-hat | How brightly the silver flashes. Which parts flash is random. | 1 |
| `notes` | notes | How brightly notes light up the paint. Low notes are on the left, high ones on the right. | 1 |
| `harmony` | chord | How much the chord colours some of the bands: gold, rose or violet. | 1 |
| `swell` | build-up and slow random drift | Height of the slow, silky swell that stretches the pattern and catches the light. | 1 |
| `circles` | circles | How strongly circles drag, calm, lift or twist what is around them. | 1 |
| `silver` | nothing: a fixed setting | Width of the liquid silver ribbons. | 1 |
| `sky` | nothing: a fixed setting | Size of the small sky-blue and cream patches. | 1 |
| `lines` | nothing: a fixed setting | How many contour lines the marbling has. | 7 |
| `thickness` | nothing: a fixed setting | Thickness of the dark contour lines. | 3.4 |
| `brightness` | nothing: a fixed setting | Overall brightness. | 1 |

### reflections

![reflections](../public/thumbs/reflections.jpg)

The cover of Bishop's "Pattern Recognition and Machine Learning": an orange building mirrored in rippling water. Nothing here is a picture. `scene` paints a plain facade (wall, brown band, windows, silver pipes, patches of sky), and every pixel looks it up at its own place plus the slope of the water there. Where the slope changes fast the lookup folds back on itself, and that alone makes the ovals, nested rings and packs of fine lines.

After: the cover of Bishop, "Pattern Recognition and Machine Learning".

`src/effects/reflections.ts`, kind `scene`. Circles act as: stone, calm, breeze.

| Slider | Driven by | What it changes | Default |
|---|---|---|---|
| `night` | nothing: a fixed setting | From the daylight colours of the book cover (0) to glowing lines on black water (1). | 0 |
| `waves` | nothing: a fixed setting | How much the water bends the picture. 0 shows the building behind it. | 1 |
| `music` | 16 bands | How much the music adds to the waves. Low sounds make long swells, high sounds fine ripples. | 1 |
| `speed` | loudness | How fast the water flows. | 1 |
| `pulse` | kick | Strength of the ring that runs out from a stone, or from the middle if there is none. | 1 |
| `rings` | stone circles and bass | Strength of the steady ripples round a stone. | 1 |
| `crease` | snare | Strength of a straight wave that crosses the whole picture. Off by default. | 0 |
| `windows` | notes | Brightness of the windows that light up. The note sets the place. | 1 |
| `harmony` | chord | How much the chord makes the windows and sky warmer or cooler. | 1 |
| `glints` | hi-hat | Brightness of the sparkles on the silver, at random places. | 1 |
| `lines` | nothing: a fixed setting | Strength of the thin outlines and mouldings. | 1 |

### ferrofluid

![ferrofluid](../public/thumbs/ferrofluid.jpg)

A pool of black ferrofluid seen from above. Magnets under it pull it into domes of spikes; the rest is a smooth mirror. You only see it by what it reflects: thin coloured strip lights.

`src/effects/ferrofluid.ts`, kind `scene`. Circles act as: magnet, repel, stir.

| Slider | Driven by | What it changes | Default |
|---|---|---|---|
| `height` | 16 bands, bass and kick | Height of the spikes. Low sounds raise the middle rings, high sounds the outer ones. | 1 |
| `spacing` | nothing: a fixed setting | Distance between spikes, in TV pixels. | 104 |
| `reach` | nothing: a fixed setting | How wide an area each magnet raises. | 1 |
| `lean` | nothing: a fixed setting | How far the spikes lean outward from the magnet. | 1 |
| `kick` | kick | How much the spikes jump. | 1 |
| `ripple` | snare | Strength of the ring that runs over the smooth surface. | 1 |
| `waves` | loudness over time | Size of the slow swell on the smooth surface. Its shape drifts at random. | 1 |
| `swirl` | stir circles | Strength of the vortex round a stir circle. | 1 |
| `lights` | chord and loudness | Brightness of the lights mirrored in the fluid. There is one for each note of the scale. | 1 |
| `colour` | chord | How coloured those lights are. 0 makes them all white. | 1 |
| `glints` | hi-hat | Brightness of the sparkles on the tips. Which tips is random. | 1 |

### deep suminagashi

![deep suminagashi](../public/thumbs/deep-suminagashi.jpg)

Suminagashi, rings of ink floated on water, as broad coloured sheets with real depth. Rings well up slowly, push the older ones outward and fill the picture. The look comes from the macOS wallpaper (README, "Visual reference: depth"): each ring is a thin sheet with a bright edge, a fainter second edge that gives it thickness, light that fades across it, and a soft shadow on the sheets below, which show between the rings.

`src/effects/deep-suminagashi.ts`, kind `fluid`. Circles act as: pour, stir, drain.

| Slider | Driven by | What it changes | Default |
|---|---|---|---|
| `fade` | nothing: a fixed setting | How quickly thin, tangled strands melt together into broad shapes. | 1 |
| `curl` | nothing: a fixed setting | How strongly the water curls into small whirls. | 0.03 |
| `pour` | nothing: a fixed setting | How fast new rings well up and push the older ones outward. | 1 |
| `swell` | kick | How much further each kick pushes the rings outward. | 1 |
| `drift` | bass, and slow random drift | How strongly the water bends the rings into marbling. | 1 |
| `ringBeats` | beat | Beats from one ring to the next. Higher gives fewer, wider sheets. | 8 |
| `ink` | nothing: a fixed setting | How much of each ring is ink. The sheets below show through the rest. | 0.66 |
| `kickLight` | kick | How bright the ink is that wells up during a kick. It keeps its light while it moves outward. | 1 |
| `notes` | notes | How brightly notes light up the sheets. Low notes are on the left, high ones on the right. | 1 |
| `edgeLight` | snare and hi-hat | How much the edges of all sheets light up on a snare, and a little on a hi-hat. | 1 |
| `line` | nothing: a fixed setting | Thickness of the bright line along each edge. 0 removes it. | 4.5 |
| `thickness` | nothing: a fixed setting | How thick the sheets look: distance to the fainter second edge, in TV pixels. 0 removes it. | 22 |
| `body` | nothing: a fixed setting | Brightness of the colour that fills the sheets. | 1 |
| `layers` | nothing: a fixed setting | How many planes of sheets lie below the top one. | 2 |
| `depth` | slow steady drift | Distance between the planes: how far their shadows fall and how much they shift against each other. | 1 |
| `shadow` | nothing: a fixed setting | How dark the soft shadows are that sheets throw on those below. | 0.8 |
| `fog` | nothing: a fixed setting | How quickly deeper sheets turn blue, dim and soft. | 1 |
| `colorRange` | chord | How far the rings differ in colour from each other. The chord chooses the main colour. | 1 |
| `colour` | chord | From the pale violet of the wallpaper (0) to full colour (1). | 0.85 |
| `brightness` | nothing: a fixed setting | Overall brightness. | 1 |

## living things

### aquarium

![aquarium](../public/thumbs/aquarium.jpg)

A dark pond seen from above, for people standing over the display. Koi and small glowing fish swim through the same drifting light as `momentum` and stir it as they pass. Glossy backs, glass bubbles and lily pads are the Frutiger Aero part; the black water is for the display case's glass (README, Visual reference: depth).

`src/effects/aquarium.ts`, kind `scene`. Circles act as: food, predator, bubbles, light.

| Slider | Driven by | What it changes | Default |
|---|---|---|---|
| `speed` | loudness | How fast the fish swim. Each fish has its own pace, at random, and some dart on a kick or snare. | 1 |
| `schooling` | nothing: a fixed setting | How closely the small fish stay together and swim the same way. | 1 |
| `curiosity` | food and light circles | How strongly fish are drawn to food and circle a light. | 1 |
| `fear` | predators and fast circles | How strongly fish flee from a predator, or from any circle moved quickly. | 1 |
| `wake` | nothing: a fixed setting | How much the koi stir up the dust as they swim through it. | 1 |
| `drift` | loudness and bass | How fast the dust flows. Its paths wander at random. | 60 |
| `dust` | nothing: a fixed setting | Brightness of the dust. Moving dust is brighter. | 0.085 |
| `fish` | kick and snare | Brightness of all the fish. The stripes of the small ones flash on hits. | 0.7 |
| `gloss` | nothing: a fixed setting | Shine on the backs of the koi, the bubbles and the lily pads. | 1 |
| `caustics` | loudness | Brightness of the moving net of light in the water. Its shape changes at random. | 1 |

### garden

![garden](../public/thumbs/garden.jpg)

A night garden seen from above, grown by the music. Every pitch class has a plant: a note sends a new vine curling out of it, a kick opens a bud in the colour of the harmony, a snare shakes pollen out of the flowers, hats are fireflies. Everything has a life: plants, vines and flowers wilt, sooner when the music calms down, and new ones come up elsewhere. Shapes are drawn from each one's age (`state`).

`src/effects/garden.ts`, kind `scene`. Circles act as: sun, water, shears.

| Slider | Driven by | What it changes | Default |
|---|---|---|---|
| `growth` | notes | How fast vines grow. A new vine starts with a note. | 1 |
| `life` | loudness over time and build-up | How long plants and flowers live. Loud music keeps flowers longer, and calming down ages them faster. | 1 |
| `flowers` | kick and loudness over time | How many flowers may be open at once. A kick opens them; louder music allows more. | 11 |
| `size` | nothing: random | Size of the flowers. Each differs at random. | 1 |
| `vines` | notes | Length of the vines. Low notes make longer ones. | 1 |
| `light` | nothing: a fixed setting | Brightness of the plants and flowers. | 1 |
| `stems` | notes | Brightness of the vines and leaves. A note sends light through its plant. | 1 |
| `pollen` | snare | Brightness of the pollen that snares shake loose. | 1 |
| `flies` | hi-hat | Brightness of the fireflies. Which ones light up is random. | 1 |
| `swell` | beat and kick | How much buds swell on the beat and flowers on a kick. | 1 |

### mycelium

![mycelium](../public/thumbs/mycelium.jpg)

A living network of glowing threads that grows between the objects. Every beat runs outward along the threads as light, kicks make them swell and branch, snares cut them, hats glint at the tips, and notes are fruiting bodies in the colour of their pitch. Energy sets how dense it all is.

`src/effects/mycelium.ts`, kind `trails`. Circles act as: food, light, spore.

| Slider | Driven by | What it changes | Default |
|---|---|---|---|
| `density` | loudness over time | How much thread is laid down. Quiet music leaves only a few long threads. | 1 |
| `speed` | loudness over time and kick | How fast the threads grow, in TV pixels a second. | 210 |
| `reach` | loudness over time | How far growing tips feel ahead, in TV pixels. Higher gives a wider mesh. | 46 |
| `spread` | nothing: a fixed setting | How much threads blur into their surroundings. Higher is softer and thicker. | 0.16 |
| `fade` | nothing: a fixed setting | How quickly unused threads die away. Higher is faster. | 1.7 |
| `pull` | food circles | How strongly threads head for food. With no food circles, a few unseen ones wander at random. | 0.2 |
| `pulse` | beat | Brightness of the light that runs along the threads. | 1 |
| `wave` | beat | Distance that light travels in one beat, in TV pixels. | 900 |
| `swell` | kick | How much a kick thickens the threads and starts new branches. | 1 |
| `cuts` | snare | How much thread a snare cuts. The places are random, and it heals. | 1 |
| `fruit` | notes | Size of the round caps, and how strongly threads grow to them. The note sets their place and colour. | 1 |
| `brightness` | nothing: a fixed setting | Brightness of the network. | 1 |

## cyberpunk

### momentum

![momentum](../public/thumbs/momentum.jpg)

Dust with momentum: it drifts in long horizontal streams, objects shove it and drag it along, and every hit in the music sends a ring out from each object.

`src/effects/momentum.ts`, kind `particles`. Circles act as: push, pull, swirl.

| Slider | Driven by | What it changes | Default |
|---|---|---|---|
| `drift` | loudness and bass | How fast the dust streams flow. The streams themselves wander at random. | 90 |
| `drag` | nothing: a fixed setting | How quickly dust loses its momentum and falls back in with the stream. Each grain differs a little, at random. | 0.9 |
| `push` | circles | How hard a circle pushes dust away, or pulls it in if it acts as pull. | 6000 |
| `carry` | moving circles | How much dust a circle drags along when you move it. | 9 |
| `swirl` | circles | How strongly dust circles round each circle. Below zero it turns the other way. | 500 |
| `shock` | kick and snare | Strength of the ring that runs out from each circle on a hit. | 6000 |
| `brightness` | nothing: a fixed setting | How bright each grain is. Faster grains are always brighter. | 0.035 |

### singing sand

![singing sand](../public/thumbs/singing-sand.jpg)

Sand on a vibrating plate (a Chladni plate), from above. It gathers on the lines where the plate stands still. Every pitch class has its own vibration, so a chord draws a figure and the next chord redraws it. Kicks throw the sand up, snares crack the plate, hats glint.

`src/effects/singing-sand.ts`, kind `particles`. Circles act as: finger, shaker, magnet.

| Slider | Driven by | What it changes | Default |
|---|---|---|---|
| `settle` | nothing: a fixed setting | How quickly sand moves to the still lines after the notes change. | 7 |
| `width` | nothing: a fixed setting | Width of the lines of sand, in TV pixels. | 9 |
| `detail` | chord | How many lines a figure has. The chord decides which figure it is. | 1 |
| `purity` | chord | How much the strongest notes decide the figure. High: only they count. Low: all of them mix. | 3 |
| `creep` | nothing: random | How fast grains wander along the lines, each at its own random pace. | 420 |
| `shake` | loudness | How much the sand trembles where the plate moves. Loudness adds to this. | 36 |
| `toss` | kick | How far grains are thrown up, in TV pixels. | 130 |
| `crack` | snare | Strength of the jagged white crack. It starts somewhere new, at random, each time. | 1 |
| `sparkle` | hi-hat | Brightness of the single grains that glint. Which ones is random. | 1 |
| `shimmer` | nothing: a fixed setting | Grains that glint all the time, without a hi-hat. | 0 |
| `gleam` | brightness of the sound | How pale and bright the lit side of each line is. | 0.45 |
| `brightness` | nothing: a fixed setting | Brightness of the sand. | 0.03 |
| `bank` | bass | Circles that act as a shaker: how far out the bank of sand round them stands. | 0 |
| `tremble` | loudness | Circles that act as a shaker: how much the sand round them trembles. | 200 |

At a moment:

- `leap`, the sand leaps: Some of the grains are thrown up and fall back. `toss` is how far.
- `split`, the plate cracks: A jagged white crack runs out from a new place. `crack` is how strong it looks.
- `glint`, grains glint: Single grains flash. `sparkle` is how bright.

What the music does, until it is changed in FluxDesigner (key w):

- On every kick, the sand leaps.
- On every snare, the plate cracks, the same every time.
- On every hi-hat, grains glint.
- When loudness goes from 0 to 1, shake goes from 36 to 636, in 0 s and back in 0 s.
- When brightness goes from 0 to 1, gleam goes from 0.45 to 1, in 0 s and back in 0 s.
- When bass goes from 0 to 1, bank goes from 0 to 1, in 0 s and back in 0 s.
- When loudness goes from 0 to 1, tremble goes from 200 to 1100, in 0 s and back in 0 s.
- Built in: The chord draws the figure. Without it the plate keeps to one plain figure.

### loom

![loom](../public/thumbs/loom.jpg)

A loom of light: one glowing string for each of the 48 semitones, low notes at the bottom. A note plucks its string, which swings slowly and rings out. Kicks run along the low strings, snares shoot a cross-thread through them, hats glint, and a faint shuttle crosses on every beat. Thin level lines on black are what the display case's glass doubles best.

`src/effects/loom.ts`, kind `scene`. Circles act as: pluck, mute, peg.

| Slider | Driven by | What it changes | Default |
|---|---|---|---|
| `swing` | notes | How far a plucked string swings, in TV pixels. There is one string for each note. | 60 |
| `speed` | nothing: a fixed setting | How fast the strings swing. It is slowed down so you can see it, so it is not the real pitch. | 1 |
| `ring` | nothing: a fixed setting | How long a string keeps ringing after its note, in seconds. | 1.6 |
| `light` | notes | Brightness of the strings that sound. | 1.3 |
| `threads` | chord | Brightness of the strings at rest. Those of the current chord are lightly tinted. | 1 |
| `kick` | kick | Strength of the warm wave that runs along the low strings. | 1 |
| `snare` | snare | Brightness of the white thread that shoots down across the strings. | 1 |
| `hats` | hi-hat | Brightness of the small stars on the strings. Their places are random. | 1 |
| `shuttle` | beat | Brightness of the shuttle that crosses once every beat. | 1 |
| `dust` | notes and kick | Brightness of the dust on the strings. It takes the colour of strings that sound. | 1 |
| `throwing` | notes and kick | How far swinging strings and kicks throw the dust, in random directions. | 1 |

### constellations

![constellations](../public/thumbs/constellations.jpg)

Deep space from above. Every star belongs to a note. A note lights one of its stars, and lines draw themselves between stars that sound together or one after another: a chord is a constellation, a melody a path, and the lines of the last bars fade slowly. Points and thin lines on black, because the display case's glass gives those the most depth (README, Visual reference: depth).

`src/effects/constellations.ts`, kind `scene`. Circles act as: gravity, sun, void.

| Slider | Driven by | What it changes | Default |
|---|---|---|---|
| `trace` | nothing: a fixed setting | How long the lines between stars last, in seconds. Lower it if busy music looks crowded. | 3 |
| `fade` | nothing: a fixed setting | How long a star glows after its note, in seconds. | 3 |
| `spacing` | notes | How far apart stars light up when notes follow each other, in TV pixels. | 430 |
| `stars` | notes | Brightness of the stars. A star flares when its note starts. | 1 |
| `lines` | notes | Brightness of the lines that join notes heard together or in turn. | 1 |
| `spikes` | notes | Length and brightness of the rays on the brightest stars. | 1 |
| `dust` | loudness over time and chord | Brightness of the galaxy. The chord tints it. | 0.05 |
| `turn` | bar | How far the arms of the galaxy turn with every bar. | 1 |
| `drift` | slow random drift | How fast stars wander, and how fast things orbit gravity and void circles. | 1 |
| `ripple` | kick | Strength of the ripple that pushes stars and dust outward. | 1 |
| `gather` | build-up | How far stars are drawn to the middle while the music builds. | 1 |

### storm

![storm](../public/thumbs/storm.jpg)

A thunderstorm at night, seen from straight above. The clouds are puffs that ride one slow wind and stay black until something lights them: kicks glow inside, snares are bolts that crawl over the tops, notes are small coloured fires. Behind them, in the gaps, are the lights of towns.

`src/effects/storm.ts`, kind `scene`. Circles act as: rod, eye, front.

| Slider | Driven by | What it changes | Default |
|---|---|---|---|
| `turn` | build-up | How fast the storm goes round. Faster while the music builds. | 1 |
| `clouds` | loudness over time | How much of the sky the clouds cover. Quiet music clears it. | 1 |
| `swell` | bass | How much the clouds swell and roll. | 1 |
| `spiral` | build-up | How tightly the clouds wind into a spiral. A drop lets them go. | 1 |
| `edges` | bass | Brightness of the blue light on the rims of the clouds. | 1 |
| `glow` | kick | Brightness of the red glow inside a cloud. Which cloud is random. | 1 |
| `lightning` | snare | Brightness of the lightning. Its path is random, unless a rod attracts it. | 1 |
| `branches` | nothing: random | How many side branches the lightning has. | 1 |
| `rain` | hi-hat | Brightness of the rain and its splashes, at random places. | 1 |
| `fires` | notes | Brightness of the coloured sparks. The note sets their place and colour. | 1 |
| `towns` | loudness over time | Brightness of the town lights below. Quiet music uncovers more of them. | 1 |

### night city

![night city](../public/thumbs/night-city.jpg)

A city at night from an aircraft straight above. Traffic flows along the avenues one step a beat, notes light up blocks in their own colour, a kick sends a surge out along the main streets, a snare switches districts off and on again, hats flash the beacons, and bass lights the river.

`src/effects/night-city.ts`, kind `scene`. Circles act as: plaza, blackout, tower.

| Slider | Driven by | What it changes | Default |
|---|---|---|---|
| `traffic` | loudness over time | How many cars are on the road. More when the city is awake. | 1 |
| `speed` | beat | How far cars drive each beat. At 1, one group of cars takes the place of the next. | 1 |
| `pulse` | beat | How much cars surge on the beat. 0 is a steady flow. | 0.7 |
| `cars` | nothing: a fixed setting | Brightness of the headlights and tail lights. | 1 |
| `lamps` | loudness over time | Brightness of the street lamps. They dim when the city sleeps. | 1 |
| `windows` | nothing: random | Brightness of ordinary windows. Which ones are lit is random. | 1 |
| `notes` | notes | Brightness of the coloured blocks. Each note has its own buildings. | 1 |
| `ring` | nothing: a fixed setting | How long a note's windows take to go out, in seconds. | 1.3 |
| `surge` | kick | Brightness of the light that runs out from the centre along the avenues. | 1 |
| `snare` | snare | Strength of the blackout and the white line that brings a district back. Which districts is random. | 1 |
| `beacons` | hi-hat | Brightness of the flashing lights on tall roofs. Which ones is random. | 1 |
| `river` | bass | Brightness of the lights on the river. | 1 |
| `sleep` | loudness over time | How far the city goes dark in quiet passages. 0 keeps it awake. | 1 |
| `height` | nothing: a fixed setting | How tall the buildings look. | 1 |
| `sway` | slow random drift | How far the viewpoint drifts, in TV pixels. 0 holds it still. | 70 |

## matrix

### matrix

![matrix](../public/thumbs/matrix.jpg)

Falling code, after the film. A grid of 72 x 36 symbols stands still; drops run down its columns, and each symbol lights up as a drop passes and then fades. Notes start drops of their own, kicks make everything rush, snares flash blocks of code and hi-hats turn symbols into others. Objects are in the way: columns part and stream round them, rain that touches one takes its colour and splashes, and moving one drags the code along.

`src/effects/matrix.ts`, kind `scene`. Circles act as: stone, lens, vortex.

| Slider | Driven by | What it changes | Default |
|---|---|---|---|
| `speed` | nothing: a fixed setting | How fast the code falls. | 1 |
| `rain` | loudness | How many drops fall. Loud music makes it pour. Columns and moments are random. | 1 |
| `trail` | nothing: random | How long the symbols behind a drop stay lit. | 1 |
| `heads` | nothing: a fixed setting | Brightness of the pale symbol at the front of each drop. | 1 |
| `notes` | notes | Brightness of the drops that notes start: low notes left, high notes right (round the shaft in matrix shaft). | 1 |
| `rush` | kick | How much a kick makes everything fall faster and shine for a moment. | 1 |
| `glitch` | snare | How many blocks of code flash and change on a snare, at random places. | 1 |
| `flicker` | hi-hat | How many symbols turn into others. A few always do, many on a hi-hat. | 1 |
| `hue` | nothing: a fixed setting | The colour of the code: 0 red, 0.37 the green of the film, 0.5 cyan, 0.8 magenta. New drops take it. | 0.37 |
| `bend` | circles | How far the columns bend round objects, how much a moving object drags them along, and how hard hits shake them. | 1 |
| `stain` | circles | How much code takes the colour of an object: round it, in the rain that has touched it, and in the trail it leaves when it moves. | 1 |
| `splash` | circles, kick and snare | How many symbols fly off objects: a few all the time, more on hits, most when they move. Directions are random. | 1 |
| `brightness` | nothing: a fixed setting | Brightness of everything. | 1 |

### matrix colors

![matrix colors](../public/thumbs/matrix-colors.jpg)

`matrix` in changing colours: the rain drifts round the colour wheel from left to right and with the chord, and every note's drop has the colour of its pitch. A drop keeps the colour it started with.

`src/effects/matrix-colors.ts`, kind `scene`. Circles act as: stone, lens, vortex.

| Slider | Driven by | What it changes | Default |
|---|---|---|---|
| `speed` | nothing: a fixed setting | How fast the code falls. | 1 |
| `rain` | loudness | How many drops fall. Loud music makes it pour. Columns and moments are random. | 1 |
| `trail` | nothing: random | How long the symbols behind a drop stay lit. | 1 |
| `heads` | nothing: a fixed setting | Brightness of the pale symbol at the front of each drop. | 1 |
| `notes` | notes | Brightness of the drops that notes start: low notes left, high notes right (round the shaft in matrix shaft). | 1 |
| `rush` | kick | How much a kick makes everything fall faster and shine for a moment. | 1 |
| `glitch` | snare | How many blocks of code flash and change on a snare, at random places. | 1 |
| `flicker` | hi-hat | How many symbols turn into others. A few always do, many on a hi-hat. | 1 |
| `change` | slow steady change, and chord | How fast the colour moves on. A drop keeps the colour it started with; notes have colours of their own. | 1 |
| `range` | nothing: a fixed setting | How much the colour differs from left to right. 0 makes the plain rain one colour. | 1 |
| `bend` | circles | How far the columns bend round objects, how much a moving object drags them along, and how hard hits shake them. | 1 |
| `stain` | circles | How much code takes the colour of an object: round it, in the rain that has touched it, and in the trail it leaves when it moves. | 1 |
| `splash` | circles, kick and snare | How many symbols fly off objects: a few all the time, more on hits, most when they move. Directions are random. | 1 |
| `brightness` | nothing: a fixed setting | Brightness of everything. | 1 |

### matrix depth

![matrix depth](../public/thumbs/matrix-depth.jpg)

`matrix` with depth: sheets of rain one behind the other, that you slowly fly through. Far code is small and dim, near code large and out of focus, and the sheets slide over each other as the view drifts.

`src/effects/matrix-depth.ts`, kind `scene`. Circles act as: stone, lens, vortex.

| Slider | Driven by | What it changes | Default |
|---|---|---|---|
| `speed` | nothing: a fixed setting | How fast the code falls. | 1 |
| `rain` | loudness | How many drops fall. Loud music makes it pour. Columns and moments are random. | 1 |
| `trail` | nothing: random | How long the symbols behind a drop stay lit. | 1 |
| `heads` | nothing: a fixed setting | Brightness of the pale symbol at the front of each drop. | 1 |
| `notes` | notes | Brightness of the drops that notes start: low notes left, high notes right (round the shaft in matrix shaft). | 1 |
| `rush` | kick | How much a kick makes everything fall faster and shine for a moment. | 1 |
| `glitch` | snare | How many blocks of code flash and change on a snare, at random places. | 1 |
| `flicker` | hi-hat | How many symbols turn into others. A few always do, many on a hi-hat. | 1 |
| `hue` | nothing: a fixed setting | The colour of the code: 0 red, 0.37 the green of the film, 0.5 cyan, 0.8 magenta. New drops take it. | 0.37 |
| `fly` | slow steady movement | How fast you move forward through the rain. Below 0 goes backwards. | 1 |
| `sway` | slow steady movement | How far the view drifts sideways, which makes near code slide over far code. | 1 |
| `blur` | nothing: a fixed setting | How out of focus the nearest and farthest code is. | 1 |
| `bend` | circles | How far the columns bend round objects, how much a moving object drags them along, and how hard hits shake them. | 1 |
| `stain` | circles | How much code takes the colour of an object: round it, in the rain that has touched it, and in the trail it leaves when it moves. | 1 |
| `splash` | circles, kick and snare | How many symbols fly off objects: a few all the time, more on hits, most when they move. Directions are random. | 1 |
| `brightness` | nothing: a fixed setting | Brightness of everything. | 1 |

### matrix shaft

![matrix shaft](../public/thumbs/matrix-shaft.jpg)

`matrix` seen from above, for people standing over the display: the code runs down the walls of a deep round shaft, away from you, to a light at the bottom that bass and kicks brighten.

`src/effects/matrix-shaft.ts`, kind `scene`. Circles act as: stone, lens, vortex.

| Slider | Driven by | What it changes | Default |
|---|---|---|---|
| `speed` | nothing: a fixed setting | How fast the code falls. | 1 |
| `rain` | loudness | How many drops fall. Loud music makes it pour. Columns and moments are random. | 1 |
| `trail` | nothing: random | How long the symbols behind a drop stay lit. | 1 |
| `heads` | nothing: a fixed setting | Brightness of the pale symbol at the front of each drop. | 1 |
| `notes` | notes | Brightness of the drops that notes start: low notes left, high notes right (round the shaft in matrix shaft). | 1 |
| `rush` | kick | How much a kick makes everything fall faster and shine for a moment. | 1 |
| `glitch` | snare | How many blocks of code flash and change on a snare, at random places. | 1 |
| `flicker` | hi-hat | How many symbols turn into others. A few always do, many on a hi-hat. | 1 |
| `hue` | nothing: a fixed setting | The colour of the code: 0 red, 0.37 the green of the film, 0.5 cyan, 0.8 magenta. New drops take it. | 0.37 |
| `twist` | slow steady movement | How much the shaft winds, and how fast it turns. | 1 |
| `wander` | slow steady movement | How far the bottom of the shaft drifts from the middle of the screen. | 1 |
| `floor_` | kick and bass | Brightness of the light at the bottom. | 1 |
| `bend` | circles | How far the columns bend round objects, how much a moving object drags them along, and how hard hits shake them. | 1 |
| `stain` | circles | How much code takes the colour of an object: round it, in the rain that has touched it, and in the trail it leaves when it moves. | 1 |
| `splash` | circles, kick and snare | How many symbols fly off objects: a few all the time, more on hits, most when they move. Directions are random. | 1 |
| `brightness` | nothing: a fixed setting | Brightness of everything. | 1 |

### matrix music

![matrix music](../public/thumbs/matrix-music.jpg)

`matrix` written in music: notes, rests, clefs, accidentals and dynamics, in amber.

`src/effects/matrix-music.ts`, kind `scene`. Circles act as: stone, lens, vortex.

| Slider | Driven by | What it changes | Default |
|---|---|---|---|
| `speed` | nothing: a fixed setting | How fast the code falls. | 1 |
| `rain` | loudness | How many drops fall. Loud music makes it pour. Columns and moments are random. | 1 |
| `trail` | nothing: random | How long the symbols behind a drop stay lit. | 1 |
| `heads` | nothing: a fixed setting | Brightness of the pale symbol at the front of each drop. | 1 |
| `notes` | notes | Brightness of the drops that notes start: low notes left, high notes right (round the shaft in matrix shaft). | 1 |
| `rush` | kick | How much a kick makes everything fall faster and shine for a moment. | 1 |
| `glitch` | snare | How many blocks of code flash and change on a snare, at random places. | 1 |
| `flicker` | hi-hat | How many symbols turn into others. A few always do, many on a hi-hat. | 1 |
| `hue` | nothing: a fixed setting | The colour of the code: 0 red, 0.37 the green of the film, 0.5 cyan, 0.8 magenta. New drops take it. | 0.09 |
| `bend` | circles | How far the columns bend round objects, how much a moving object drags them along, and how hard hits shake them. | 1 |
| `stain` | circles | How much code takes the colour of an object: round it, in the rain that has touched it, and in the trail it leaves when it moves. | 1 |
| `splash` | circles, kick and snare | How many symbols fly off objects: a few all the time, more on hits, most when they move. Directions are random. | 1 |
| `brightness` | nothing: a fixed setting | Brightness of everything. | 1 |

### matrix runes

![matrix runes](../public/thumbs/matrix-runes.jpg)

`matrix` in ice blue runes: the elder futhark and some of its later relatives.

`src/effects/matrix-runes.ts`, kind `scene`. Circles act as: stone, lens, vortex.

| Slider | Driven by | What it changes | Default |
|---|---|---|---|
| `speed` | nothing: a fixed setting | How fast the code falls. | 1 |
| `rain` | loudness | How many drops fall. Loud music makes it pour. Columns and moments are random. | 1 |
| `trail` | nothing: random | How long the symbols behind a drop stay lit. | 1 |
| `heads` | nothing: a fixed setting | Brightness of the pale symbol at the front of each drop. | 1 |
| `notes` | notes | Brightness of the drops that notes start: low notes left, high notes right (round the shaft in matrix shaft). | 1 |
| `rush` | kick | How much a kick makes everything fall faster and shine for a moment. | 1 |
| `glitch` | snare | How many blocks of code flash and change on a snare, at random places. | 1 |
| `flicker` | hi-hat | How many symbols turn into others. A few always do, many on a hi-hat. | 1 |
| `hue` | nothing: a fixed setting | The colour of the code: 0 red, 0.37 the green of the film, 0.5 cyan, 0.8 magenta. New drops take it. | 0.56 |
| `bend` | circles | How far the columns bend round objects, how much a moving object drags them along, and how hard hits shake them. | 1 |
| `stain` | circles | How much code takes the colour of an object: round it, in the rain that has touched it, and in the trail it leaves when it moves. | 1 |
| `splash` | circles, kick and snare | How many symbols fly off objects: a few all the time, more on hits, most when they move. Directions are random. | 1 |
| `brightness` | nothing: a fixed setting | Brightness of everything. | 1 |

### matrix hex

![matrix hex](../public/thumbs/matrix-hex.jpg)

`matrix` as a red memory dump: only the sixteen hexadecimal digits.

`src/effects/matrix-hex.ts`, kind `scene`. Circles act as: stone, lens, vortex.

| Slider | Driven by | What it changes | Default |
|---|---|---|---|
| `speed` | nothing: a fixed setting | How fast the code falls. | 1 |
| `rain` | loudness | How many drops fall. Loud music makes it pour. Columns and moments are random. | 1 |
| `trail` | nothing: random | How long the symbols behind a drop stay lit. | 1 |
| `heads` | nothing: a fixed setting | Brightness of the pale symbol at the front of each drop. | 1 |
| `notes` | notes | Brightness of the drops that notes start: low notes left, high notes right (round the shaft in matrix shaft). | 1 |
| `rush` | kick | How much a kick makes everything fall faster and shine for a moment. | 1 |
| `glitch` | snare | How many blocks of code flash and change on a snare, at random places. | 1 |
| `flicker` | hi-hat | How many symbols turn into others. A few always do, many on a hi-hat. | 1 |
| `hue` | nothing: a fixed setting | The colour of the code: 0 red, 0.37 the green of the film, 0.5 cyan, 0.8 magenta. New drops take it. | 0.985 |
| `bend` | circles | How far the columns bend round objects, how much a moving object drags them along, and how hard hits shake them. | 1 |
| `stain` | circles | How much code takes the colour of an object: round it, in the rain that has touched it, and in the trail it leaves when it moves. | 1 |
| `splash` | circles, kick and snare | How many symbols fly off objects: a few all the time, more on hits, most when they move. Directions are random. | 1 |
| `brightness` | nothing: a fixed setting | Brightness of everything. | 1 |

## neon

### circuit

![circuit](../public/thumbs/circuit.jpg)

A dark circuit board from above. Three chips send light along the copper: every trace belongs to a note and carries a pulse outward when it sounds, kicks send a hot surge through many traces at once, snares spark at the holes where traces end, and the largest chip shows the spectrum.

`src/effects/circuit.ts`, kind `scene`. Circles act as: power, antenna, cut.

| Slider | Driven by | What it changes | Default |
|---|---|---|---|
| `speed` | nothing: a fixed setting | How fast pulses run along the traces. | 1 |
| `tail` | nothing: a fixed setting | Length of the light behind each pulse. | 1 |
| `notes` | notes | Brightness of the pulses that notes send. The pitch chooses the traces and the colour. | 1 |
| `surge` | kick | Brightness of the hot pulses a kick sends through a third of the traces, chosen at random. | 1 |
| `sparks` | snare and hi-hat | Brightness of the flashes where traces end, at random places. Many on a snare, a few on a hi-hat. | 1 |
| `copper` | bass | Brightness of the resting traces. Bass makes them breathe. | 1 |
| `spectrum` | the 16 bands | Brightness of the lit cells on the chips, low notes on the left. | 1 |

### neon signs

![neon signs](../public/thumbs/neon-signs.jpg)

A narrow street at night, hung with neon signs in the rain, and their reflections on the wet ground. Every sign belongs to a note and lights up in its colour when it sounds. The largest one says superconductivity (超伝導) and lights on kicks. Snares make the signs flicker, and hi-hats throw up splashes. Objects feed the signs round them through crackling arcs, light the wet street in their colour, and set signs swinging as they pass.

`src/effects/neon-signs.ts`, kind `scene`. Circles act as: power, short, umbrella.

| Slider | Driven by | What it changes | Default |
|---|---|---|---|
| `signs` | notes | How brightly a sign lights up when its note sounds, in any octave pair. | 1 |
| `idle` | nothing: a fixed setting | How much the signs glow while their note is silent. | 0.16 |
| `thump` | kick | How much the large sign in the middle flares on a kick. | 1 |
| `flicker` | snare | How many signs stutter on a snare, chosen at random. A few always buzz a little. | 1 |
| `frames` | nothing: a fixed setting | Brightness of the tubes round each sign. | 1 |
| `arcs` | circles, kick and snare | Brightness of the sparks between an object and the signs round it. Their path is random. | 1 |
| `rain` | loudness over time | How much rain is visible. Louder music makes it heavier. | 1 |
| `splashes` | hi-hat | Brightness of the rings where drops hit the ground, at random places. | 1 |
| `wet` | nothing: a fixed setting | Brightness of the reflections on the ground. | 1 |
| `ripple` | bass | How much the reflections waver. Bass shakes them. | 1 |

### hologram

![hologram](../public/thumbs/hologram.jpg)

A projected figure of light, turning above its projector. Every eight bars it folds into another shape: a globe, a ring, a shell, a knot. The spectrum pushes its surface out, kicks make it swell, notes light up points on it, and snares tear the picture into slices whose red, green and blue come apart. The figure stretches towards objects, and each of them projects a small globe of its own, tied to the figure by beams.

`src/effects/hologram.ts`, kind `scene`. Circles act as: project, repel, jam.

| Slider | Driven by | What it changes | Default |
|---|---|---|---|
| `turn` | slow steady movement | How fast the figure turns. | 1 |
| `size` | nothing: a fixed setting | Size of the figure. | 1 |
| `bulge` | the 16 bands | How far the spectrum pushes the surface out, bass at one end and treble at the other. | 1 |
| `swell` | kick | How much the whole figure swells on a kick. | 1 |
| `glitch` | snare | How far slices of the picture jump aside on a snare, at random, and how far its colours come apart. | 1 |
| `points` | notes | Brightness of the points of light on the figure, one for every note. | 1 |
| `reach` | circles | How far the figure stretches towards objects, and brightness of the beams between them. | 1 |
| `globes` | circles | Brightness of the small globe round each object. It swells on hits and spins faster when the object moves. | 1 |
| `scan` | beat | Strength of the fine dark lines, and of the bright band that climbs the figure once a beat. | 1 |
| `hue` | nothing: a fixed setting | Main colour: 0.33 green, 0.52 cyan, 0.8 magenta. The far side is shifted towards violet. | 0.52 |
| `brightness` | nothing: a fixed setting | Brightness of the lines. | 1 |

## map table

### survey map

![survey map](../public/thumbs/survey-map.jpg)

A large monitor set into a table, showing a green computerized map, after the Underfoot Monitor of the Ranger Union in Pokemon Ranger: Shadows of Almia. Objects raise land, drawn in contour lines, and each opens a window with an enlarged view of its land and its measurements. Notes light the contour of their height, low notes in the sea and high ones on the summits, and kicks run uphill.

After: [Pokemon Ranger: Shadows of Almia: the Underfoot Monitor of the Ranger Union, at 13:39](https://www.youtube.com/watch?v=PODL3z7ORoI&t=819s).

`src/effects/survey-map.ts`, kind `fluid`. Circles act as: land, trench, atoll.

| Slider | Driven by | What it changes | Default |
|---|---|---|---|
| `fade` | circles | How fast land sinks again after an object has moved on or gone. Low leaves long trails of land. | 0.09 |
| `curl` | circles | How much land twists into whirls when a moving object drags it. | 0 |
| `land` | circles | Size of the land an object raises. | 1 |
| `rise` | circles | How fast land comes up round an object. | 1 |
| `rugged` | nothing: random | How ragged the coasts and hills are. | 1 |
| `islands` | nothing: random | How much small land there is without any objects. At 0 almost none. | 0.5 |
| `tide` | bass | How far bass floods the coasts. | 1 |
| `contours` | nothing: a fixed setting | Brightness of the resting contour lines. | 1 |
| `notes` | notes | How brightly a note lights the contour of its height: low notes deep in the sea, high notes on summits. | 1 |
| `climb` | kick | Brightness of the light that runs from the deep up to the summits on a kick. | 1 |
| `windows` | circles | How far the window of each object opens. 0 closes them all. | 1 |
| `zoom` | circles | How much the windows enlarge the land. | 2.6 |
| `stations` | hi-hat | Brightness of the small crosses on the land. Random ones blink on a hi-hat. | 1 |
| `spectrum` | the 16 bands | Brightness of the window with the spectrum, lower left. 0 removes it. | 1 |
| `grid` | nothing: a fixed setting | Strength of the seams between the panels of the screen, and of the numbers at the edge. | 1 |
| `sheen` | slow steady movement | Strength of the broad reflections that lie across the glass. | 1 |
| `hue` | nothing: a fixed setting | Colour of the screen: 0.37 green, 0.1 amber, 0.52 cyan. | 0.37 |

### color tides

![color tides](../public/thumbs/color-tides.jpg)

A sea chart in which every object sends out waves of its own colour, one for each beat. They bend with the depth of the water, cross each other in woven patterns, and light up the hills when they run ashore.

After: [Pokemon Ranger: Shadows of Almia: the Underfoot Monitor of the Ranger Union, at 13:39](https://www.youtube.com/watch?v=PODL3z7ORoI&t=819s).

`src/effects/color-tides.ts`, kind `fluid`. Circles act as: land, trench, atoll.

| Slider | Driven by | What it changes | Default |
|---|---|---|---|
| `fade` | circles | How fast land sinks again after an object has moved on or gone. Low leaves long trails of land. | 0.09 |
| `curl` | circles | How much land twists into whirls when a moving object drags it. | 0 |
| `land` | circles | Size of the land an object raises. | 1 |
| `rise` | circles | How fast land comes up round an object. | 1 |
| `rugged` | nothing: random | How ragged the coasts and hills are. | 1 |
| `islands` | nothing: random | How much small land there is without any objects. At 0 almost none. | 0.5 |
| `tide` | bass | How far bass floods the coasts. | 1 |
| `waves` | beat, and circles | Brightness of the waves. Each object sends out one in its own colour on every beat. | 1 |
| `spacing` | nothing: a fixed setting | Distance between one wave and the next. They also run faster when it is larger. | 1.45 |
| `reach` | nothing: a fixed setting | How far waves run before they fade. | 0.75 |
| `bend` | nothing: random | How much the sea floor bends the waves. At 0 they are perfect circles. | 0.55 |
| `swell` | kick | Brightness of the broad surge each object sends out on a kick. | 1 |
| `ashore` | waves | How strongly waves light the contour lines when they pass over land. | 1 |
| `contours` | notes | Brightness of the contour lines on land. They have the colour of the object that raised it; notes light the line of their height. | 1 |
| `foam` | snare and hi-hat | Brightness of the broken lines of surf along the coasts. | 1 |

### territories

![territories](../public/thumbs/territories.jpg)

A strategic map: every object holds a territory, marked with a pattern and colour of its own. Each one grows with its part of the spectrum, so the borders push back and forth with the music, and they flash where a snare hits.

After: [Pokemon Ranger: Shadows of Almia: the Underfoot Monitor of the Ranger Union, at 13:39](https://www.youtube.com/watch?v=PODL3z7ORoI&t=819s).

`src/effects/territories.ts`, kind `fluid`. Circles act as: land, trench, atoll.

| Slider | Driven by | What it changes | Default |
|---|---|---|---|
| `fade` | circles | How fast land sinks again after an object has moved on or gone. Low leaves long trails of land. | 0.09 |
| `curl` | circles | How much land twists into whirls when a moving object drags it. | 0 |
| `land` | circles | Size of the land an object raises. | 1 |
| `rise` | circles | How fast land comes up round an object. | 1 |
| `rugged` | nothing: random | How ragged the coasts and hills are. | 1 |
| `islands` | nothing: random | How much small land there is without any objects. At 0 almost none. | 0.5 |
| `tide` | bass | How far bass floods the coasts. | 1 |
| `power` | the 16 bands | How far borders move when the part of the spectrum that belongs to an object gets louder. | 1 |
| `ragged` | nothing: random | How crooked the borders are. | 1 |
| `reach` | nothing: a fixed setting | How far from an object its territory can stretch. | 1 |
| `patterns` | bass | Brightness of the hatching. Each object has one of six patterns. | 1 |
| `borders` | beat | Brightness of the borders. Dashes march along them with the beat. | 1 |
| `clashes` | snare | Brightness of the flashes along borders between two objects, at random places. | 1 |
| `fronts` | kick | Brightness of the wave each object sends through its own territory on a kick. It stops at the border. | 1 |
| `contours` | notes | Brightness of the contour lines. Notes light the line of their height. | 1 |

### sonar map

![sonar map](../public/thumbs/sonar-map.jpg)

An unknown sea floor in the dark. Every object is a ship that sends out a ping on every other beat, and only where one passes does the ground show, as points measured by an echo sounder, coloured by their depth. Then it fades again.

After: [Pokemon Ranger: Shadows of Almia: the Underfoot Monitor of the Ranger Union, at 13:39](https://www.youtube.com/watch?v=PODL3z7ORoI&t=819s).

`src/effects/sonar-map.ts`, kind `fluid`. Circles act as: land, trench, atoll.

| Slider | Driven by | What it changes | Default |
|---|---|---|---|
| `fade` | circles | How fast land sinks again after an object has moved on or gone. Low leaves long trails of land. | 0.09 |
| `curl` | circles | How much land twists into whirls when a moving object drags it. | 0 |
| `land` | circles | Size of the land an object raises. | 1 |
| `rise` | circles | How fast land comes up round an object. | 1 |
| `rugged` | nothing: random | How ragged the coasts and hills are. | 1.35 |
| `islands` | nothing: random | How much small land there is without any objects. At 0 almost none. | 0.9 |
| `tide` | bass | How far bass floods the coasts. | 1 |
| `pings` | beat, and circles | Brightness of the ping itself. It has the colour of its object. | 1 |
| `memory` | nothing: a fixed setting | Seconds the ground stays visible after a ping. | 5 |
| `range` | loudness over time | How far pings carry. Louder music carries them further. | 1 |
| `echo` | nothing: a fixed setting | How much brighter slopes are that face the object that pinged. | 1 |
| `points` | nothing: a fixed setting | Brightness of the measured points. | 1 |
| `colors` | nothing: a fixed setting | How many colours lie between the deep, in violet, and the summits, in red. | 1 |
| `noise` | hi-hat | How many false echoes sparkle in the dark, at random places. More on a hi-hat. | 1 |
| `contacts` | notes | Brightness of the contacts, one for each note. Low notes are left, high ones right. | 1 |

### storm map

![storm map](../public/thumbs/storm-map.jpg)

A weather map. Every object is the centre of a low: a storm that turns over the land it has raised and winds rain round itself, measured by radar in coarse squares. Isobars close round the centres and arrows show the wind. The rain is carried by a real flow, so storms that come close tear at each other.

After: [Pokemon Ranger: Shadows of Almia: the Underfoot Monitor of the Ranger Union, at 13:39](https://www.youtube.com/watch?v=PODL3z7ORoI&t=819s).

`src/effects/storm-map.ts`, kind `fluid`. Circles act as: land, trench, atoll.

| Slider | Driven by | What it changes | Default |
|---|---|---|---|
| `fade` | circles | How fast land sinks again after an object has moved on or gone. Low leaves long trails of land. | 0.09 |
| `curl` | circles | How much land twists into whirls when a moving object drags it. | 0.6 |
| `land` | circles | Size of the land an object raises. | 1 |
| `rise` | circles | How fast land comes up round an object. | 1 |
| `rugged` | nothing: random | How ragged the coasts and hills are. | 1 |
| `islands` | nothing: random | How much small land there is without any objects. At 0 almost none. | 0.5 |
| `tide` | bass | How far bass floods the coasts. | 1 |
| `wind` | loudness | How hard the storms turn. Louder music drives them faster; neighbours turn opposite ways. | 1 |
| `rain` | kick and bass | How much rain falls. Kicks let a burst fall round each object. | 1 |
| `clearing` | nothing: a fixed setting | How fast rain dries up. | 1.2 |
| `squares` | nothing: a fixed setting | Size of the squares the radar measures, in TV pixels. | 16 |
| `radar` | nothing: a fixed setting | Brightness of the rain: green for light, yellow, red, and violet for the heaviest. | 1 |
| `isobars` | beat | Brightness of the lines of equal pressure. They close in a little on every beat. | 1 |
| `arrows` | wind | Brightness of the wind arrows. They are longer where the wind is stronger. | 1 |
| `lightning` | snare | Brightness of the strikes, small crosses at random places in the heaviest rain. | 1 |
| `contours` | notes | Brightness of the land below. Notes light the line of their height. | 1 |

### ridge map

![ridge map](../public/thumbs/ridge-map.jpg)

The land measured in rows: every line is one profile through the ground, seen at a slant, and hides what lies behind it. Notes shake the rows of their height, and every kick is an earthquake that starts below the objects.

After: [Pokemon Ranger: Shadows of Almia: the Underfoot Monitor of the Ranger Union, at 13:39](https://www.youtube.com/watch?v=PODL3z7ORoI&t=819s).

`src/effects/ridge-map.ts`, kind `fluid`. Circles act as: land, trench, atoll.

| Slider | Driven by | What it changes | Default |
|---|---|---|---|
| `fade` | circles | How fast land sinks again after an object has moved on or gone. Low leaves long trails of land. | 0.09 |
| `curl` | circles | How much land twists into whirls when a moving object drags it. | 0 |
| `land` | circles | Size of the land an object raises. | 1.25 |
| `rise` | circles | How fast land comes up round an object. | 1 |
| `rugged` | nothing: random | How ragged the coasts and hills are. | 1.2 |
| `islands` | nothing: random | How much small land there is without any objects. At 0 almost none. | 0.5 |
| `tide` | bass | How far bass floods the coasts. | 1 |
| `height` | nothing: a fixed setting | How high the land stands. | 1 |
| `quake` | kick | How strongly a kick shakes the ground. The shock runs outward from every object. | 1 |
| `tremble` | the 16 bands | How much the rows tremble: bass in the rows at the front, treble at the back. | 1 |
| `lines` | nothing: a fixed setting | Brightness of the lines. | 1 |
| `glints` | notes | Brightness of the lights that run along the rows, one row for each note. | 1 |
| `summits` | snare | How brightly the summits flash on a snare. | 1 |
| `fill` | nothing: a fixed setting | Brightness of the slopes between the lines. | 1 |

### hex map

![hex map](../public/thumbs/hex-map.jpg)

A map of raised hexagonal tiles, like the board of a strategy table. Land stands up in steps, and each object sends waves of its own colour from tile to tile. Where the waves of two objects meet, the tiles take turns.

After: [Pokemon Ranger: Shadows of Almia: the Underfoot Monitor of the Ranger Union, at 13:39](https://www.youtube.com/watch?v=PODL3z7ORoI&t=819s).

`src/effects/hex-map.ts`, kind `fluid`. Circles act as: land, trench, atoll.

| Slider | Driven by | What it changes | Default |
|---|---|---|---|
| `fade` | circles | How fast land sinks again after an object has moved on or gone. Low leaves long trails of land. | 0.09 |
| `curl` | circles | How much land twists into whirls when a moving object drags it. | 0 |
| `land` | circles | Size of the land an object raises. | 1.15 |
| `rise` | circles | How fast land comes up round an object. | 1 |
| `rugged` | nothing: random | How ragged the coasts and hills are. | 1 |
| `islands` | nothing: random | How much small land there is without any objects. At 0 almost none. | 0.5 |
| `tide` | bass | How far bass floods the coasts. | 1 |
| `waves` | beat, and circles | Brightness of the waves that run from tile to tile, one on every fourth beat, in the colour of their object. | 1 |
| `lift` | waves and kick | How far tiles jump up when a wave passes or a kick hits. | 1 |
| `height` | nothing: a fixed setting | How high the land stands above the sea. | 1 |
| `sides` | nothing: a fixed setting | Brightness of the sides of raised tiles. | 1 |
| `tops` | nothing: a fixed setting | Brightness of the tops of the tiles on land. | 1 |
| `sea` | bass | Brightness of the outlines of sea tiles. Bass makes them glow. | 1 |
| `notes` | notes | Brightness of the tiles that notes light, a few for each note, in its colour, at random places. | 1 |
| `sparks` | snare and hi-hat | Brightness of the single tiles that flash, at random places. | 1 |

## extras (only in the overview, key 9)

### rhythm_x

![rhythm_x](../public/thumbs/rhythm-x.jpg)

The scene of an indoor percussion show (Rhythm X, 2023) from above: a marbled floor mat with silk of the same pattern over it. `marbled-silk` is only the fabric. The mat is paint on water, and the silk lifts into domes wherever something is under it.

After: [Rhythm X, WGI World Championships 2023: the marbled mat and silk, at 4:50](https://www.youtube.com/watch?v=bjjwVKMnIRg&t=290s).

`src/effects/rhythm-x.ts`, kind `fluid`. Circles act as: performer, lift, spin.

| Slider | Driven by | What it changes | Default |
|---|---|---|---|
| `fade` | nothing: a fixed setting | How quickly the paint drifts back to where it started. Higher is faster and tidier. | 0.15 |
| `curl` | nothing: a fixed setting | How strongly the paint curls into small whirls. | 0.5 |
| `flow` | bass | How strongly bass moves the marbling. The direction drifts slowly at random. | 1 |
| `kick` | kick | How high a kick lifts the silk, and how hard the air under it pushes the paint away. | 1 |
| `snare` | snare | Strength of the small curved ripple a snare sends over the silk. It starts at a varying place. | 1 |
| `flutter` | hi-hat | How much the glowing edge of the mat trembles and flickers. | 1 |
| `notes` | notes | How brightly notes light up the bands. Low notes are on the left, high ones on the right. | 1 |
| `silk` | loudness, build-up and kick | Height of the silk, and of the swell over lift circles. | 1 |
| `circles` | circles | How strongly circles shove, twist, lift and tint the pattern around them. | 1 |
| `folds` | nothing: a fixed setting | Depth of the folds and creases in the silk. | 1 |
| `lines` | nothing: a fixed setting | How many contour lines the marbling has. | 8.5 |
| `thickness` | nothing: a fixed setting | Thickness of the dark contour lines. | 3.4 |
| `night` | nothing: a fixed setting | Darkens the bands, up to glowing lines on black. | 0.4 |
| `brightness` | nothing: a fixed setting | Overall brightness. | 1 |

### aquarium bright

![aquarium bright](../public/thumbs/aquarium-bright.jpg)

A bright Frutiger Aero aquarium from the side: sunlit aqua water, glossy fish and bubbles, swooshes of light and bright green plants. Fish school with their own kind and react to objects by role.

After: [the Frutiger Aero style, at 0:00](https://www.youtube.com/watch?v=CvDACkw4aGs&t=0s).

`src/effects/aquarium-bright.ts`, kind `scene`. Circles act as: food, predator, bubbles, light.

| Slider | Driven by | What it changes | Default |
|---|---|---|---|
| `speed` | loudness | How fast the fish swim. Each has its own pace, at random, and some dart on a kick or snare. | 1 |
| `schooling` | nothing: a fixed setting | How closely fish of one kind stay together and swim the same way. | 1 |
| `curiosity` | food and light circles | How strongly fish are drawn to food and circle a light. | 1 |
| `fear` | predators and fast circles | How strongly fish flee from a predator, or from any circle moved quickly. | 1 |
| `sunlight` | loudness | Strength of the sun, its beams and the light net on the sand. | 1 |
| `swooshes` | bass | Brightness of the curved bands of light across the water. | 1 |
| `gloss` | high sounds | Shine on fish, plants and bubbles. High sounds also brighten the floating spots of light. | 1 |
| `water` | nothing: a fixed setting | Brightness of the water. | 1 |

### ranger union

![ranger union](../public/thumbs/ranger-union.jpg)

The Underfoot Monitor of the Ranger Union in Pokemon Ranger: Shadows of Almia, redrawn: a floor that is one large screen, between grey walls with blue lamps, in the colours and the coarse pixels of the Nintendo DS. Every so often the briefing opens over the map. Objects raise hills in the contour lines and open a small window of their own.

After: [Pokemon Ranger: Shadows of Almia: the Underfoot Monitor of the Ranger Union, at 13:39](https://www.youtube.com/watch?v=PODL3z7ORoI&t=819s).

`src/effects/ranger-union.ts`, kind `fluid`. Circles act as: land, trench, atoll.

| Slider | Driven by | What it changes | Default |
|---|---|---|---|
| `fade` | circles | How fast land sinks again after an object has moved on or gone. Low leaves long trails of land. | 0.09 |
| `curl` | circles | How much land twists into whirls when a moving object drags it. | 0 |
| `land` | circles | Size of the land an object raises. | 0.9 |
| `rise` | circles | How fast land comes up round an object. | 1 |
| `rugged` | nothing: random | How ragged the coasts and hills are. | 0.85 |
| `islands` | nothing: random | How much small land there is without any objects. At 0 almost none. | 0.5 |
| `tide` | bass | How far bass floods the coasts. | 0.5 |
| `pixel` | nothing: a fixed setting | Size of one pixel, in TV pixels. At 12 the picture is about as coarse as on a Nintendo DS. | 12 |
| `briefing` | beat | The large window with the machine. It opens for 24 of every 64 beats; 0 keeps it closed. | 1 |
| `windows` | circles | How solid the small window beside each object is. 0 closes them. | 1 |
| `contours` | notes | Strength of the contour lines. Notes brighten the line of their height a little. | 1 |
| `sheen` | slow steady movement | Strength of the slanted reflections that glide over the floor. | 1 |
| `lamps` | kick | Brightness of the blue lamps in the walls. They flare on kicks. | 1 |
| `walls` | nothing: a fixed setting | The walls left and right. At 0 the floor fills the whole screen. | 1 |
