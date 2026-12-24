Yes, there are a few big decisions to make, but **the framework isn't spaghetti**. It has a small core, one file per effect, typed contracts, a measured GPU budget and passing tests. The bigger risk is ending up with 100 disconnected effects and nothing that feels authored. You have 39 now, 14 of them matrix or map variations.

I read the code and looked at the thumbnails, but haven't seen the effects in motion or on the TV.

## Don't clone TouchDesigner
TouchDesigner is a general tool for people wiring nodes by hand. You're building one instrument: a table, objects, live generated music and a tight GPU budget. Borrow its live tuning, presets and reusable building blocks, and skip the node editor.

## Decisions to make, in order

1. **Add a director.** Today the background changes only when someone picks one. Nothing decides what the next ten minutes look like. A director would choose looks, intensity and transitions from the music's energy, the prompts and the objects, and hold back so big moments land. `stage.ts` can already carry out the transitions.

2. **Separate looks from effects.** A look would be a saved file: effect, slider values, palette, glow and how the music drives it.
   - Slider changes are currently lost on reload, so good tuning disappears.
   - Colours are mostly written into each shader. Loom, night city, storm, constellations and garden each carry their own 12-note colour table.
   - Shared palettes would make the whole piece feel related, and many new "effects" would become just new looks.

3. **Use what only generated music gives you.**
   - **Lookahead:** the page asks for three 200 ms blocks in advance, so it holds roughly 400–600 ms of music nobody has heard yet. It only analyses what is already playing. Analysing blocks on arrival would let visuals gather before a kick and land exactly on it.
   - **Prompts:** the page knows the prompt mix, but no effect uses it. "Jazz + flute" could shape palette, motion and density.
   - **Steady timing:** analysis runs once per drawn frame, so hit detection depends on frame rate. It should follow the audio clock.

4. **Decide how effects combine.** Each effect is one of four fixed kinds, and the mixer only blends finished pictures. Ink can't push another effect's particles, for example. I'd let effects share a few named fields, such as velocity, density and light, but only once a specific piece needs it.

5. **Make visual quality a gate.** The tests catch errors and glitches, not ugliness. Render the same song section with a fixed clock and random seed, then compare clips before and after each change. Someone with taste then approves it **on the TV under the glass**. The handoff notes say most effects were judged from still pictures.

## Rules for spending tokens
- **Set a cap:** aim for 6–8 excellent pieces, and have each new one replace a weaker one. From stills, I'd start with singing sand, deep suminagashi, molten mirror and ridge map. Molten mirror needs optimizing: it ran at 52% quality on your MacBook.
- **Start with a brief:** give each piece a reference, one main idea, a palette, and what kick, melody and build each do. Also say what stays still.
- **Share on second use:** move a helper into the core when a second effect needs it. The same `dir` function is already in eight effect files.
- **Keep new features out of `main.ts`:** it mixes shortcuts, menus, calibration, sliders and the frame loop. Each command is also repeated in the menu, key handler and help text, so define them once.

I'd keep WebGPU, the effect files, the mixer and the GPU budget as they are.

## What I'd do first
Pause new effects and take **one** piece all the way: saved look, shared palette, lookahead timing and a simple calm → build → release director. Judge it on the table with live music. If it's clearly better than what you have, use that structure for the rest.
