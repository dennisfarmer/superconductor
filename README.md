# SuperConductor: Graphics

A small real-time graphics library that visualizes SuperConductor's music, running on a
Mac mini at 4K. It covers the same ground as the TouchDesigner visualizers (`touchdesigner`
branch), written as code instead of node networks.

Nothing is built yet. The branch is checked out as `superconductor_graphics/`, next to
`superconductor_client/`, by `make worktrees` in the client.

## Target hardware

The display case: a Mac mini driving a 4K TV.

| | |
|---|---|
| Chip | M5 Pro: 15-core CPU / 16-core GPU, or the 18-core / 20-core option (not confirmed which) |
| Memory | 24 GB, shared by CPU and GPU |
| Memory bandwidth | 307 GB/s |
| Display output | 4K at 60 Hz and above over HDMI or Thunderbolt |
| TV | 4K (3840x2160); model and refresh rate not recorded yet |

Chip figures are from [Apple's specs](https://support.apple.com/en-us/128108).

**Rendering budget (an estimate, not measured):** a full-screen pass that reads and writes one
16-bit float RGBA texture at 4K60 moves about 8 GB/s. Plan on roughly 15-25 such passes per
frame (120-200 GB/s), leaving the rest for everything else. Run heavy effects
(raymarching, fluids, wide blurs) at 1080p or 1440p and upscale.
