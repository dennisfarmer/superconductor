# Test patterns

Pages to show on the display case TV. Each is a single HTML file with no build step and no
server.

## `glass_depth.html`

Shows how the case's thick glass adds a faint, offset copy of bright shapes, which gives the
picture its depth. It only shows in the case: a laptop or a screenshot won't have it.

| Key | Pattern | What it shows | What to look for |
|---|---|---|---|
| 1 | Thickness | White lines and dots, 2, 4, 8, 16, 32 and 64 px | Which sizes give a clear copy |
| 2 | Distance | One 8 px line over a ruler, 200 mm each way, marked every 5 mm | How far the copy is from the line, from the front and from the side |
| 3 | Background | The same line and dot on 0, 6, 13, 25 and 50% grey | The grey where the copy disappears |
| 4 | Colour | White, 50%, 25%, red, green, blue, violet | Which copies are easiest to see |
| 5 | Movement | Four thin curves drifting at different speeds, and a moving dot | Whether the shapes seem to float |

Other keys: left/right change the pattern, **H** hides the text, **F** toggles full screen,
**Cmd+Q** quits. Add `#3` to the address to start on pattern 3.

**Open it on the TV:** open the file in Chrome, drag the window to the TV, click the page and
press **F**. Or, from this folder, straight to full screen on a TV placed to the right of the
MacBook's screen (change `2000,200` to any point on the TV):

```bash
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --user-data-dir=/tmp/sc_test_patterns \
  --no-first-run --window-position=2000,200 --kiosk --app="file://$PWD/glass_depth.html"
```

**Sizes:** the page is drawn at 3840x2160, so 1 px is one TV pixel at full screen. The ruler
uses the 938 mm image width the TV reports. On another screen, change `MM` in the file.

**Results**

| Date | Finding |
|---|---|
| 2026-12-22 | Dennis confirmed the glass causes the depth, and likes how the patterns look in the case |

Still to record: the copy's distance in pattern 2 (and where the viewer stood), the best line
thickness, and the grey where the copy disappears.
