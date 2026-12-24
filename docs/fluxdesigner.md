# FluxDesigner

FluxDesigner is the editor of SuperConductor's [graphics engine](/docs/graphics-engine.md). It's where you decide what the music does to a visual,
without writing code. Tell **Fluxbot** what you want to see and it changes the visual while the music plays. You can see and adjust everything it
does, and save the result as a **look**, or as a new effect.

![FluxDesigner, with object ink](/docs/images/fluxdesigner_overview.jpg)

| | |
|---|---|
| **Fluxbot**, on the right | Say what you want to see. It's Claude, and it changes the sliders and connections, or the code of a copy. [Set it up once](#set-up-fluxbot) |
| **Picture**, in the middle | The visual, live, with the song below it |
| **What the music does**, at the bottom | The connections, one sentence each |
| **Music**, top left | What the page hears. *Moments* happen at one instant, such as a kick. *Levels* are always there, more or less, such as energy |
| **What the effect can do**, below that | Sliders for what can be more or less, and in some effects things that happen at a moment |
| **Looks**, at the top | Choose, name and save a look |

## Start

You need Node.js and Google Chrome. In the `superconductor_graphics` folder:

```bash
make flux
```

It opens in Chrome with **singing sand** and plays the test song. Ctrl+C in the terminal stops it.

FluxDesigner and the viewer are the same page, so what you make is exactly what the audience sees. Press **w** to switch between them at any time,
and **9** to choose another effect. Plain `make` starts in the viewer. Fluxbot needs [a token](#set-up-fluxbot) the first time.

Only **singing sand** can be changed completely so far. In other effects you can connect the sliders, but the reactions written in
their code can't be muted or changed yet. FluxDesigner says so when that is the case.

## Design with Fluxbot

Fluxbot is always there, on the right. Say what you want to see, as you would to a designer. It has two modes, with a switch above the chat:

| | Tune | Create |
|---|---|---|
| **Changes** | Sliders and connections | The code itself: new shapes, colours, motion, sliders and triggers |
| **Works on** | The look | A draft, which is a copy. The original is never touched |
| **For** | "A bit less", "only in the loud parts" | "Make it molten lava", "a ring runs out on every snare" |

| | |
|---|---|
| **Enter** | Send, in every mode |
| **Shift+Enter** | New line |
| **Escape** | From insert to normal mode; once more leaves the box, so the page's shortcuts work again |
| **Vim keys** | The box starts in insert mode. The current mode is in its corner |
| **Model** | Haiku, Sonnet or Opus. You can switch at any time, and the conversation goes on |
| **New chat** | Fluxbot forgets the conversation. What it made stays |

### Several agents

Each tab is an agent of its own, with its own effect, conversation, model and mode. They can work at the same time: a blue dot means that one answered while
you were in another tab. **+** opens another one for the same effect. If you choose another effect (**9**) while a tab is in use, that effect gets a tab of its own.
Tabs, drafts and conversations come back after a reload.

### Create mode

- **Every answer is a version.** The numbers above the chat go back to any of them, each with its own sliders. Undo also goes back one.
- **New code is tried out unseen first.** If it doesn't run, Fluxbot gets the error and up to three tries to fix it. The picture carries on meanwhile.
- **Nothing is held back to save GPU time.** The time of a frame is only shown, in amber above the table's 6 ms, so a heavy draft may stutter.
- **Optimize** makes a cheaper version when you want one. Compare it with the one before, and go back if it lost something.
- **Keep** (type a name at the top first) saves the version as an effect of its own in `created/NAME.json`, which you can commit and share. It appears in the collection
  *created*, under **9**. Above 6 ms it is marked "not optimized yet": outside Create mode the engine lowers its quality to fit.
- **Discard** throws the draft away, with all its versions.

What it can't do yet: turn one kind of effect into another, such as particles into water, or look at the picture. It works from the code and your words.

The circle fills up with the account's 5-hour limit. It turns amber when the 5-hour or weekly limit reaches 75%, and red at 90%. Click it for both:

![The usage panel](/docs/images/fluxdesigner_usage.jpg)

The numbers are for the whole account and as old as the last answer.

## Connect the music to the picture

Everything Fluxbot does in Tune mode, you can also do by hand. Drag a signal from **Music** onto something in the list below it. It becomes a sentence:

![Connections as sentences](/docs/images/fluxdesigner_connections.jpg)

Every part of a sentence can be changed. In the first one:

- **energy goes from 0.5 to 0.9**: below 0.5 nothing happens yet, at 0.9 it has its full effect. The graph beside it shows where the music is,
  with that range shaded.
- **width goes from 6 to 18**: 6 is where the slider rests, 18 is how far the music takes it.
- **in 4 s, and back in 4 s**: how slowly it follows. Use 0 to follow at once.
- **always**: or only when something else is high or low, such as "only when energy is above 0.6".

Several connections can move the same thing. They add up, within the range of the slider.

**To find out what does what:**

- **Solo** silences everything else. **End solo** brings it back.
- **Mute** silences one connection.
- **Try it** sets off a leap, a crack or a glint by hand.
- Point at a signal, a control or a sentence to light up what belongs to it.

![One connection on solo](/docs/images/fluxdesigner_solo.jpg)

## Repeat a part of the song

Click in the song to jump there. Drag across it to repeat that part; it snaps to whole bars. **Repeat 8 bars** does that from where you are, and
**Whole song** ends it. This works for the test songs and for any audio file you drop on the page, not for live music.

## Save a look

Type a name at the top and press **Save**. The look is saved as `looks/EFFECT/NAME.json`, which you can commit and share. **original** in the list is the
effect as it was made, and `slow-burn` is an example.

- Unsaved changes stay in your browser, also after a reload.
- **Cmd+Z** (Ctrl+Z on Windows) undoes a change.
- You can edit the file while FluxDesigner is open: the picture follows when you save it, and a mistake is explained at the top.

## Set up Fluxbot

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
mkdir -p ~/.config/superconductor && (umask 077; pbpaste | tr -d '[:space:]' > ~/.config/superconductor/ai-music-lab-claude-token)
```

On another system, put the token in a file at that path: `.config/superconductor/ai-music-lab-claude-token` in your home folder.

**4. Try it.** Open FluxDesigner and ask Fluxbot something. There is no need to restart the page.

Good to know:

- **Treat the token like a password.** Anyone who has it can use your plan. The file is outside the project so that it can't end up in git. Don't copy it
  into the project, a chat or a message.
- **Use your own account,** or one you are allowed to use. Don't let visitors use Fluxbot: a plan is for its own users.
- **Your normal `claude` login isn't touched or used.** You can be signed in there with another account, or not at all.
- **The token lasts a year.** After that, repeat steps 2 and 3.
- **To remove it,** delete the file.

## If something doesn't work

| You see | Do |
|---|---|
| "There is no Claude token in ..." | Do step 3 above |
| "The claude command is not installed here" | Do step 1, then start it again in a new terminal |
| A message about authentication or an invalid token | Make a new token: steps 2 and 3 |
| "This only works while the page is run with make" | Start it with `make flux` |
| No sound, and still graphs | Click the page once; the browser waits for that. Press **space** if it is paused |
| "To repeat a part, play a song" | Press **a** for a test song, or drop an audio file on the page |

Superconductors have zero electrical resistance. So should the path from an idea to a visual.

For how it works inside, and how to make another effect fully adjustable, see [graphics-engine.md](/docs/graphics-engine.md#connections-and-looks).
