"""The Composer layer: what goes to the SuperConductor client, when, and why.

  model.py    what is saved: always-on prompts, and cues that events start
  player.py   plays the cues on the beat clock and works out the current Mix
  ledger.py   every message that was sent, with its reason and the client's answer

Nothing in here talks to the network or to a model: audio_engine/engine.py asks the
player for the Mix on every 40 ms frame, and writes what it posts into the ledger.
"""
