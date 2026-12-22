# Benchmarks

The numbers behind the design decisions in the main README.

## On the Mac mini: how much graphics fits beside the model

```bash
# once: superconductor_server's environment and the model weights. It recognises this Mac mini
# (M5 Pro) and downloads mrt2_base (2.8 GB) as well as mrt2_small.
make -C ../superconductor_server setup

# about a minute; quit other apps and stop the music server first
python3 bench/contention.py
```

It runs the graphics load alone, `mrt2_base` alone (paced like the server: 5-frame blocks, 3
ahead), then both, in native Metal and in WebGPU, and saves `bench/results/*.json`. Needs Xcode's
command line tools and Google Chrome. **The model has to stay under 40 ms per frame with 0 gaps.**

## Results: the display case Mac mini, M5 Pro (16 GPU cores, 307 GB/s), 2026-12-22

`mrt2_base` with graphics at 60 fps, 5 seconds per row. A "pass" reads and writes one 4K
rgba16f texture, about 0.5 ms of GPU time here.

| Load | Model, ms per 40 ms frame (worst block) | Gaps in the music | Graphics frames late |
|---|---|---|---|
| Model alone | 27.0 (29.3) | 1 of 26 blocks | |
| + 2 passes, Metal / WebGPU | 28.4 (28.5) / 28.3 (32.3) | 0 / 0 | 0% / 0% |
| + 6 passes, Metal / WebGPU | 30.5 (30.6) / 30.9 (34.5) | 0 / 0 | 0% / 0% |
| + 12 passes, Metal / WebGPU | 33.4 (38.5) / 34.2 (41.8) | 0 / 0 | 0% / 0% |

The one gap was with no graphics running, and its cause isn't known.

## Results: MacBook Pro M3 Pro (18 GPU cores, 150 GB/s), on battery, 2026-12-22

`mrt2_base` with graphics at 60 fps. A "pass" reads and writes one 4K rgba16f texture.

| Load | Model, ms per 40 ms frame | Graphics frames late |
|---|---|---|
| Model alone | 45.1 (already too slow on this chip) | |
| + 2 passes | 49.6 Metal, 49.8 WebGPU | 0%, 0% |
| + 6 passes | 61.3 Metal, 62.0 WebGPU | 0%, 0% |
| + 12 passes | 94.1 Metal, 96.1 WebGPU | 67%, 64% |

At 6 passes the picture is still perfect while the music has slowed by a third. The model gives
way to the graphics, so smooth visuals don't show that the music is safe.

Building blocks, graphics alone, ms (`node bench/run.mjs`, and `swift -O bench/bench.swift`):

| Work at 3840x2160 | WebGPU | Metal |
|---|---|---|
| Move 1M / 4M particles | 0.27 / 1.04 | 0.25 / 1.01 |
| Draw 1M / 4M particles as 3 px blended quads | 6.05 / 32.0 | 5.92 / 31.6 |
| Draw 1M / 4M particles as pixels, atomic add, 1 channel | 2.13 / 5.50 | 1.76 / 5.10 |
| The same, 3 channels | 3.52 / 7.61 | |
| Full-screen pass, rgba16f | 1.05 | 0.86 |
| Full-screen pass, rg11b10f | 0.49 | |
| Full-screen pass, rgba16f, 9-tap blur | 1.05 | |
| Bloom, 6 levels down and up | 1.59 | |
| Grid sand, one step, 1920x1080 / 3840x2160 | 0.05 / 0.36 | |
| Colliding grains, 4 substeps, 16k | 0.15 | |

- Grid sand kept every grain (829,553 and 3,318,542 before and after).
- Colliding grains held up at 16k (0 missed). At 64k and 128k the deep piles crushed and grains
  were lost, so those timings don't count and are left out.
