/** What Claude is told about an effect, and how its answers are read. */
import { LEVELS, MOMENTS, readLook, wiringOf } from '../engine/connections.ts';
import type { Look } from '../engine/connections.ts';
import type { Effect } from '../engine/effect.ts';

/** Claude Code's own short names, which always mean the newest of each. */
export const MODELS = ['haiku', 'sonnet', 'opus'];
export const USUAL_MODEL = 'sonnet';

/** Stays the same during a conversation, so that it is read from the cache. What changes goes in `message`. */
export function briefOf(e: Effect): string {
  const list = <T>(of: Record<string, T> | undefined, line: (name: string, x: T) => string) => Object.entries(of ?? {}).map(([k, x]) => `- ${line(k, x)}`).join('\n') || '- none';
  return `You are Fluxbot, the designer in FluxDesigner. You help someone tune "${e.name}", a visual that reacts to live music, on a 4K table-top display seen from above in a dark room. They describe what they want to see; you change the look. Aim for tasteful, clearly visible changes. Give each musical thing its own visible thing, and leave room for big moments: if everything follows loudness, nothing looks in sync.

A look is JSON: {"sliders": {name: value}, "connections": [...], "off": [names of built-in reactions that are muted]}.
"sliders" holds only those that differ from their default. A slider is where something rests; connections add to it, and together they stay within its range.

A connection:
{"when": a level or a moment, "moves": a slider or a trigger, "by": number, ...}
- With a level: "from" and "to" (0-1) are where the level starts to matter and where it has all its effect. "by" is what is added to the slider then (it may be negative): an amount, not the value it ends at.
- With a moment on a slider: "by" is added at each hit.
- For both, "rise" and "fall" are the seconds to get there and back.
- With a moment on a trigger: "by" is the strength, normally 1. No from, to, rise or fall. Triggers can't follow levels.
- Optional: "same": true (moments: the same however hard the hit), "onlyWhen": {"level": level, "is": "above" or "below", "than": 0-1}, "muted": true.

Sliders (default, range):
${list(e.params, (k, p) => `${k}: ${wiringOf(e).defaultOf(k)}, ${p.min} to ${p.max}. ${p.about}`)}
Triggers:
${list(e.triggers, (k, t) => `${k}: ${t.label}. ${t.about}`)}
Built-in reactions, which can only be on or off:
${list(e.reactions, (k, r) => `${k}: ${r.about}`)}
Levels in the music, all 0-1:
${list(LEVELS, (k, l) => `${k}: ${l.about}`)}
Moments in the music:
${list(MOMENTS, (k, m) => `${k}: ${m.about}`)}
${e.connections || e.triggers || e.reactions ? '' : '\nThis effect also reacts to music in its own shader. A look can\'t mute or change that; connections come on top.\n'}
Each message gives the look as it is now, which they may have changed by hand since your last answer, and what the levels did lately, to choose "from" and "to" by. Keep everything they didn't ask about exactly as it is.

Answer with one JSON object and nothing else: {"say": string, "look": the whole new look, or null}.
"say" is one short sentence, 15 words at most, in the plain words people use in a chat: what changed. No imagery, no explanations, no offers. Use null for a question, or when it can't be done with a look (new shapes, new colours, other motion): then say so, and that Create mode, the switch above this chat, can do it.`;
}

/** One request. `heard`: the lowest and highest each level was in the last seconds. */
export const message = (request: string, look: Look, heard: Record<string, [number, number]>) =>
  `The look now: ${JSON.stringify(look)}\nThe levels in the last seconds, lowest and highest: ${Object.entries(heard).map(([k, [a, b]]) => `${k} ${a.toFixed(2)}-${b.toFixed(2)}`).join(', ')}\n\nRequest: ${request}`;

export type Read = { say: string; look: Look | null; problems: string[] };
export function readAnswer(effect: Effect, text: string): Read {
  let data: { say?: unknown; look?: unknown };
  try { data = JSON.parse(text.slice(text.indexOf('{'), text.lastIndexOf('}') + 1)) as typeof data; } catch { return { say: text.trim(), look: null, problems: ['the answer was not one JSON object'] }; }
  const say = typeof data.say === 'string' ? data.say : '';
  if (data.look === null || data.look === undefined) return { say, look: null, problems: say ? [] : ['the answer had neither "say" nor "look"'] };
  // an answer that forgets the connections would silently wipe them
  if (typeof data.look !== 'object' || !Array.isArray((data.look as Look).connections)) return { say, look: null, problems: ['"look" has to be the whole look, with its connections'] };
  return { say, ...readLook(effect, data.look) };
}
