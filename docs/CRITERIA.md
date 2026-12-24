# How SuperConductor Composer picks chords

You're on a chord. The map answers two questions: **what usually comes next, and where does
it lead?**

1. **How often?** Each option's percentage is counted in real music.
2. **Where to?** Each option comes with the likeliest path from it to a cadence.
3. **Which notes?** Four voices are led through the path by the rules of voice leading.

Each step uses only the ones before it. The notes never influence which chord is suggested.

## 1. Evidence (`server/harmony/evidence.py`)

`evidence.json` counts every three neighbouring chords in 710 analysed pieces: 60,120 chord
changes by Bach, Haydn, Mozart, Beethoven, Schubert, the Schumanns, Brahms and others. The
analyses are people's, from the [When in Rome](https://github.com/MarkGotham/When-in-Rome)
corpus (Gotham et al., CC BY-SA 4.0). `tools/build_evidence.py` makes the file. It leaves out
collections released for non-commercial use only, and music from before major-minor harmony.

The chance of a chord is its share of what followed the same **two** chords. Where that pair is
rare, it is eased towards the share after the last chord alone. A move seen fewer than 3 times,
or a chord used fewer than 40, is not suggested.

After I in C major: V⁷ 12%, I⁶ 11%, V 10%, IV 9%, vi 7%, ...

## 2. Plans (`server/harmony/planner.py`)

A path on the map is a phrase that arrives:

- it ends in an authentic, half, plagal or deceptive cadence;
- it has at least four chords, counted from the last full close;
- there is a pre-dominant before its dominant (plagal cadences aside).

Going back from the first chord, a path begins on the tonic instead.

The planner works back from the goal, so it finds the likeliest path of each kind and length
exactly. Paths of different lengths are compared by average surprise per chord. Every option
gets its best path; the remaining paths go to the next best ways to another kind of close.

## 3. Voices (`server/harmony/voices.py`, `server/theory/voice_leading.py`)

The whole path is voiced at once, so an early chord isn't put where the next has nowhere to
go. `findings` names the rules at work in a change. The same findings score it and explain it
(the dot on each edge), so what you read is what was scored. These scores are set by hand, in
the order textbooks rank the faults. They only choose between voicings of the same chord.

## Is it better than what it replaced?

Both engines were asked for the next chord at places in 71 pieces that were left out of the
counts, and compared with what the composer wrote:

| | places | its first suggestion | among its 8 |
|---|---|---|---|
| Atlas (hand-set costs, beam search) | 400 | 21.5% | 66.8% |
| Composer (this) | 1,500 | 40.3% | 83.3% |

Places where Atlas didn't know the chord it stood on were skipped, which favours Atlas.

## Where it lives

| File | What it answers |
|---|---|
| `server/theory/vocab.py`, `pitch.py`, `transpose.py` | what a chord is, in a key |
| `server/theory/grammar.py`, `cadence.py` | what a move or a close is called |
| `server/theory/voicing.py`, `voice_leading.py` | how a chord can be sung, and led to the next |
| `server/harmony/evidence.py` | how often one chord follows another |
| `server/harmony/planner.py` | which chords lead to a cadence |
| `server/harmony/voices.py` | which notes |
| `server/harmony/tree.py` | the map: plans and typed chords as nodes |
| `server/progression.py` | the kept chords, and editing them |
| `server/composer.py` | the session, and one function per endpoint |

## Limits

- The corpus is Western classical music, mostly 1700 to 1900, and more than half of the pieces
  are Bach chorales. Pop, jazz and modal habits are not in it.
- It has no add9, add11 or added-sixth chords. With those switched on, each is assumed to stand
  in for its plain triad 15% of the time.
- "Usual" is not "good". The map shows the well-trodden ways; type a chord to leave them.
