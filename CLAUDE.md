This is SuperConductor's graphics engine: call it that in code, docs and commits. The hardware, display setup, rendering budget and design decisions are in the README. Keep it up to
date when a spec is confirmed or measured, and mark estimates as estimates.

Before writing or changing an effect, read docs/graphics-engine.md. Build on the engine in src/engine, check the result with
tools/screenshot.mjs, add new lessons to docs/graphics-engine.md, then run `make thumbnails NAME="..."` and
`make docs`.

@README.md
