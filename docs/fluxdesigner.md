# FluxDesigner

FluxDesigner is the editor of SuperConductor's [graphics engine](graphics-engine.md). It's where you decide what the music does to a visual,
without writing code. You see the music as moving graphs, connect it to what the visual can do, and save the result as a **look**.
([Why the name?](#where-the-name-comes-from))

![FluxDesigner with its parts numbered](images/fluxdesigner_overview.jpg)

| | |
|---|---|
| **1** Music | What the page hears. *Moments* happen at one instant, such as a kick. *Levels* are always there, more or less, such as energy |
| **2** Picture | The visual, live |
| **3** What it can do | At a moment (the sand leaps), or more and less (the width of the lines) |
| **4** Song | Jump around in it, or repeat a part while you work on it |
| **5** Connections | What the music does, one sentence each |
| **6** Looks | Choose, name and save a look |

## Start

You need Node.js and Google Chrome. In the `superconductor_graphics` folder:

```bash
make
```

The page opens in Chrome and plays the test song. Press **9** and choose **singing sand**, then press **w** for FluxDesigner. Press **w** again to
leave it. Everything works right away except Ask Claude, which needs [a token](#set-up-ask-claude).

Only **singing sand** can be changed completely so far. In other effects you can connect the sliders, but the reactions written in
their code can't be muted or changed yet. FluxDesigner says so when that is the case.

## Connect the music to the picture

Drag a signal from the left onto something on the right. It becomes a sentence:

![Connections as sentences](images/fluxdesigner_connections.jpg)

Every part of a sentence can be changed. In the first one:

- **energy goes from 0.5 to 0.9**: below 0.5 nothing happens yet, at 0.9 it has its full effect. The graph beside it shows where the music is,
  with that range shaded.
- **width goes from 6 to 18**: 6 is where the slider on the right rests, 18 is how far the music takes it.
- **in 4 s, and back in 4 s**: how slowly it follows. Use 0 to follow at once.
- **always**: or only when something else is high or low, such as "only when energy is above 0.6".

Several connections can move the same thing. They add up, within the range of the slider.

**To find out what does what:**

- **Solo** silences everything else. **End solo** brings it back.
- **Mute** silences one connection.
- **Try it** sets off a leap, a crack or a glint by hand.
- Point at a signal, a control or a sentence to light up what belongs to it.

![One connection on solo](images/fluxdesigner_solo.jpg)

## Repeat a part of the song

Click in the song to jump there. Drag across it to repeat that part; it snaps to whole bars. **Repeat 8 bars** does that from where you are, and
**Whole song** ends it. This works for the test songs and for any audio file you drop on the page, not for live music.

## Save a look

Type a name at the top and press **Save**. The look is saved as `looks/EFFECT/NAME.json`, which you can commit and share. **original** in the list is the
effect as it was made, and `slow-burn` is an example.

- Unsaved changes stay in your browser, also after a reload.
- **Cmd+Z** (Ctrl+Z on Windows) undoes a change.
- You can edit the file while FluxDesigner is open: the picture follows when you save it, and a mistake is explained at the top.

## Ask Claude

Press **Ask Claude** and say what you want to see. Claude changes the look, the sentences follow, and one undo takes it back.

![Asking Claude for a change](images/fluxdesigner_ask.jpg)

You can go on from there with "a bit less" or "only in the loud parts". Claude can change anything a look holds. New colours, shapes or kinds
of motion need a change to the effect's code, and it tells you so.

| | |
|---|---|
| **Enter** | Send, in every mode |
| **Shift+Enter** | New line |
| **Escape** | From insert to normal mode; once more closes the box and keeps your text |
| **Vim keys** | The box starts in insert mode. The current mode is in its corner |
| **Model** | Haiku, Sonnet or Opus. You can switch at any time, and the conversation goes on |
| **New chat** | Claude forgets the conversation. The look stays |

The circle fills up with the account's 5-hour limit. It turns amber when the 5-hour or weekly limit reaches 75%, and red at 90%. Click it for both:

![The usage panel](images/fluxdesigner_usage.jpg)

The numbers are for the whole account and as old as the last answer.

## Set up Ask Claude

Do this once on each computer. You need a paid Claude plan (Pro, Max, Team or Enterprise). Requests count towards that plan's limits; no API
key is used.

**1. Install Claude Code**, if `claude --version` doesn't work yet. See [the instructions](https://code.claude.com/docs/en/setup).

**2. Make a token.** This prints a link and opens it in your browser:

```bash
claude setup-token
```

Sign in with the account that should be used. If your browser is signed in to another one, paste the link into a private window. Then copy
the token that appears in the terminal. It starts with `sk-ant-oat`.

**3. Save it.** With the token copied, run this on a Mac:

```bash
mkdir -p ~/.config/superconductor && (umask 077; pbpaste | tr -d '[:space:]' > ~/.config/superconductor/claude-token)
```

On another system, put the token in a file at that path: `.config/superconductor/claude-token` in your home folder.

**4. Try it.** Open FluxDesigner, press **Ask Claude** and ask something. There is no need to restart the page.

Good to know:

- **Treat the token like a password.** Anyone who has it can use your plan. The file is outside the project so that it can't end up in git. Don't copy it
  into the project, a chat or a message.
- **Use your own account,** or one you are allowed to use. Don't let visitors use Ask Claude: a plan is for its own users.
- **Your normal `claude` login isn't touched or used.** You can be signed in there with another account, or not at all.
- **The token lasts a year.** After that, repeat steps 2 and 3.
- **To remove it,** delete the file.

## If something doesn't work

| You see | Do |
|---|---|
| "There is no Claude token in ..." | Do step 3 above |
| "The claude command is not installed here" | Do step 1, then start `make` again in a new terminal |
| A message about authentication or an invalid token | Make a new token: steps 2 and 3 |
| "This only works while the page is run with make" | Start the page with `make` |
| No sound, and still graphs | Click the page once; the browser waits for that. Press **space** if it is paused |
| "To repeat a part, play a song" | Press **a** for a test song, or drop an audio file on the page |

## Where the name comes from

It's our take on TouchDesigner, by way of physics. Superconductors are famous for what they do with **magnetic flux**, which is roughly how much
magnetic field passes through something:

- **They push it out.** A material that becomes superconducting forces magnetic fields out of itself: the Meissner effect.
- **They hold it in place.** Many superconductors let thin threads of field through and lock them there: flux pinning. That is how a magnet
  can hover over a superconductor as if it were stuck in mid-air.

A superconductor controls flux, and FluxDesigner is where you design it. Flux also means constant change, which suits visuals that never stop
moving with the music.

Superconductors have **zero electrical resistance**, too. So should the path from an idea to a visual. (Any resistance you do meet is a bug.)

## Under the hood

For how it works inside, and how to make another effect fully adjustable, see [graphics-engine.md](graphics-engine.md#connections-and-looks).
