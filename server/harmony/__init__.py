"""What comes next: the engine behind the chord map.

  evidence.py   how often one chord follows another in analysed music
  planner.py    which chords: the options, and the likeliest way from each to a cadence
  voices.py     which notes: four voices led through chords that are already chosen
  tree.py       the map itself: planned and typed chords as nodes the page can draw

Each step uses only the ones above it. Every number shown is a share of real music.
"""
