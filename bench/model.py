"""Generates music the way mrt2_server.py does: 5-frame blocks, at most 3 blocks ahead of
playback. Prints one line per block: finish time, ms per frame, blocks still queued.
Needs the server's environment (magenta_rt). Usage: model.py mrt2_base"""
import sys
import time

import numpy as np
from magenta_rt import MagentaRT2StdMlxfn
from magenta_rt.config import MUSICCOCA

FRAMES, LEAD, BLOCK = 5, 3, 0.2
mrt = MagentaRT2StdMlxfn(size=sys.argv[1])
style = np.asarray(mrt.embed_style("warm ambient synth pads with a steady beat", use_mapper=True), dtype=np.float32)
state = None
for _ in range(4):
    wav, state = mrt.generate(conditioning={MUSICCOCA.key: style}, frames=FRAMES, state=state)
    np.asarray(wav.samples)
print("ready", flush=True)
ready_until = time.time()  # when the audio generated so far will have been played
while True:
    now = time.time()
    if ready_until - now > (LEAD - 1) * BLOCK:
        time.sleep(ready_until - now - (LEAD - 1) * BLOCK)
    t = time.time()
    wav, state = mrt.generate(conditioning={MUSICCOCA.key: style}, frames=FRAMES, state=state)
    np.asarray(wav.samples)
    end = time.time()
    gap = end > ready_until  # playback ran dry while this block was being made
    ready_until = max(ready_until, end) + BLOCK
    print(f"{end:.3f} {(end - t) * 1000 / FRAMES:.2f} {int(gap)}", flush=True)
