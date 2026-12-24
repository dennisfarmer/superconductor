/** Create mode: what Claude is told to rewrite an effect's code, how its answers are read, and the versions of a draft.
 *  Claude only ever sends text back. The page makes a new effect of it, tries it out unseen and puts it on if it runs. */
import { LEVELS, MOMENTS, readLook } from '../engine/connections.ts';
import type { Look } from '../engine/connections.ts';
import { applyChange, dataOf, effectOf, partsOf } from '../engine/draft.ts';
import type { Change, EffectData } from '../engine/draft.ts';
import type { Effect } from '../engine/effect.ts';
import { FORCES_WGSL } from '../engine/forces.wgsl.ts';
import { SHAPES_WGSL } from '../engine/shapes.wgsl.ts';
import { WORLD_WGSL } from '../engine/world.wgsl.ts';

const KINDS: Record<Effect['kind'], string> = {
  particles: `A "particles" effect: up to millions of points of light with momentum, which leave trails that fade. Its one part, "wgsl", must have
  fn force(p: vec2f, v: vec2f, i: u32) -> vec2f   acceleration of particle i, in TV pixels per second squared
  fn color(p: vec2f, v: vec2f, i: u32) -> vec3f   light it adds, 0-1. With very many particles this is about 0.03 each
rand(i) gives each particle something of its own. Settings: count.`,
  scene: `A "scene" effect: a background, some simulated things, and layers of shapes over it. Parts:
  "state"       fn step(i: u32) -> State   the next state of thing i. before[i] holds the last one. struct State { a: vec4f, b: vec4f }; COUNT is how many
                there are, which can't change, and neither can how they start. step() here hides WGSL's own step(): use select
  "common"      helpers for the background and all layers. state[i] holds the current state (not in "state")
  "background"  fn background(p: vec2f) -> vec3f   light at a TV pixel
  "layer NAME"  fn vert(v: u32, i: u32) -> Corner and fn frag(c: Corner) -> vec4f, drawn in order as one triangle strip per instance.
                struct Corner { pos: vec2f, uv: vec2f, data: vec4f, id: u32 }, pos in TV pixels. The colour is already multiplied by alpha; alpha 0 adds light
  "dust"        optional particles between the background and the layers: fn force and fn color as (p: vec2f, v: vec2f, i: u32), returning vec2f and vec3f.
                They can read state[i]. An empty text removes it
If the effect has glyphs: glyph(k: u32, q: vec2f) -> f32 is the distance to the edge of symbol k, above 0 inside, q 0-1 across it, and GLYPHS their number.
Settings: glow, saturation, dustCount. The list "layers" adds, removes or reorders layers.
${SHAPES_WGSL}`,
  fluid: `A "fluid" effect: moving water that carries colour. Part "wgsl" must have
  fn stir(p: vec2f, v: vec2f) -> vec2f   acceleration, TV pixels per second squared. A push that is the same all round does nothing: add water in drip
  fn drip(p: vec2f) -> vec4f             rgb: colour added per second. a: water added per second, which pushes outward (negative: a drain)
  fn look(p: vec2f, dye: vec4f, slope: vec2f, v: vec2f) -> vec3f   light at a TV pixel. dye.a is the thickness, slope its gradient
  dyeAt(p) reads the colour anywhere, in stir and look.
Optional part "keep": fn keep(p: vec2f, dye: vec4f, moved: vec2f) -> vec4f, the new values at p; the dye then holds four numbers of your own instead of
colour. F.dt is the seconds since the last frame. An empty text removes it. Settings: glow, saturation, solid (whether objects block the water).
The params fade and curl have to stay.`,
  trails: `A "trails" effect: agents walk, leave a trail, sense the trail ahead and steer to it. Its one part, "wgsl", must have
  fn born(a: Agent, i: u32, r: u32) -> vec4f   where it may start again (xy), as what kind (z), and the chance of it per second (w). r: random
  fn walk(a: Agent, i: u32) -> Walk
  fn sense(p: vec2f, trail: vec4f, a: Agent, i: u32) -> f32   how attractive a place is
  fn deposit(a: Agent, i: u32) -> vec4f        trail it leaves, per second
  fn fade(p: vec2f, trail: vec4f) -> vec4f     how fast the trail goes, per second
  fn resist(p: vec2f, trail: vec4f) -> f32     0 where paths start, else how many pixels one pixel counts for
  fn look(p: vec2f, trail: vec4f, slope: vec2f, path: f32) -> vec3f   light at a TV pixel
  struct Agent { pos: vec2f, way: f32, kind: u32 }, struct Walk { speed: f32, turn: f32, reach: f32, angle: f32, stray: f32 }. trailAt(p) and pathAt(p) read anywhere.
Settings: count, glow, saturation. The param spread has to stay.`,
};

/** The same for a whole conversation, whichever version is on. */
export function createBrief(kind: Effect['kind']): string {
  return `You are Fluxbot, the designer in FluxDesigner, in Create mode. You rewrite the code of a visual that reacts to live music, on a 4K table-top display seen from above in a dark room. You work on a draft, so be bold: make what they ask for clearly visible, with new shapes, colours and motion where that helps. Do exactly what they ask, and keep the rest as it is.

Never hold back or simplify to save GPU time, and don't mention it, unless the request is to optimize. Only never write a loop that may not end.

The code is WGSL. The world is always 3840 x 2160, one unit per TV pixel, y down. Bright, thin, moving shapes on near black look best. Dark values are brightened a lot: for black use below 0.003. from, final, target, move, throw and many other ordinary words are reserved.

${KINDS[kind]}

Always there:
${WORLD_WGSL}
@group(0) @binding(0) var<uniform> W: World;      // the music, the objects on the table and the time
${FORCES_WGSL}
P holds the effect's own values, all f32: P.name for each param (a slider, with the music's part already in it), P.name and P.nameAge for each trigger (how strong the last one was, and the seconds since), and P.name for each reaction (1, or 0 when it is switched off).
W.objects are things people put on the table. Always let them do something visible.

How music gets in: prefer connections over reading W.kick, W.level and so on, because people can then change them. A look is JSON: {"sliders": {name: value}, "connections": [...], "off": [names of reactions that are switched off]}. "sliders" holds only what differs from the param's own value, and wins from it.
A connection: {"when": a level or a moment, "moves": a param or a trigger, "by": number, ...}
- Level on a param: "by" is what is added at most (it may be negative), "from" and "to" (0-1) where the level starts to matter and where it has all its effect, "rise" and "fall" the seconds to get there and back.
- Moment on a param: "by" is added at each hit, with "rise" and "fall".
- Moment on a trigger: "by" is the strength, normally 1, and nothing else. Triggers can't follow levels.
- Optional: "same": true (the same however hard the hit), "onlyWhen": {"level": level, "is": "above" or "below", "than": 0-1}, "muted": true.
Levels: ${Object.entries(LEVELS).map(([k, l]) => `${k} (${l.about})`).join('; ')}.
Moments: ${Object.entries(MOMENTS).map(([k, m]) => `${k} (${m.about})`).join('; ')}.
A new trigger does nothing until the look has a connection to it.

Answer with one JSON object and nothing else: {"say": string, "look": the whole new look or null to keep it, "effect": the change to the effect, or null}.
"effect" holds only what changes:
{"edits": [{"part": name, "find": text that is there exactly once, "replace": text}],   small changes
 "parts": {part name: its whole new text},                                              big ones; done before the edits
 "params": {name: {"value", "min", "max", "from": what drives it, "about": what moving it changes, in plain words} or null to remove it},
 "triggers": {name: {"label": completes "on every kick, ...", "about"} or null}, "reactions": {name: {"from", "about"} or null},
 "layers": [{"name", "instances", "vertices", "wgsl"}],                                 only for a scene: all layers, back to front; leave out what stays the same
 "settings": {name: value}}
Give what is worth adjusting a param. Remove params that the code no longer uses.
"say" is one short sentence, 15 words at most, in the plain words people use in a chat: what changed. No imagery, no explanations, no offers. For a question, answer it and use null for both.`;
}

const source = (effect: Effect) => {
  const d = dataOf(effect), parts = partsOf(d), rest = structuredClone(d) as Partial<EffectData> & Record<string, unknown>;
  for (const k of ['wgsl', 'keep', 'common', 'background', 'connections', 'gpuMs']) delete rest[k];
  if (d.kind === 'scene') {
    rest.state = { count: d.state.count } as never; if (d.dust) rest.dust = { count: d.dust.count } as never;
    rest.layers = d.layers.map(({ wgsl: _, ...l }) => l) as never;
  }
  return `${JSON.stringify(rest)}\n${Object.entries(parts).map(([name, code]) => `----- part "${name}"\n${code.trim()}`).join('\n')}\n-----`;
};

/** `known`: Claude has this version's code already. */
export const createMessage = (request: string, effect: Effect, look: Look, known: boolean, heard: Record<string, [number, number]>) =>
  `${known ? 'The effect is as in your last change.' : `The effect as it is now, whatever was said before:\n${source(effect)}`}
The look now: ${JSON.stringify(look)}
The levels in the last seconds, lowest and highest: ${Object.entries(heard).map(([k, [a, b]]) => `${k} ${a.toFixed(2)}-${b.toFixed(2)}`).join(', ')}

Request: ${request}`;
export const repairMessage = (problems: string[]) => `That doesn't work, so nothing was changed: the effect and the look are still as they were before this request.\n${problems.map(p => `- ${p}`).join('\n')}\nAnswer the same request again, complete, with these mistakes put right.`;
export const optimizeRequest = (gpuMs: number | null) => `Optimize: ${gpuMs === null ? '' : `a frame takes ${gpuMs.toFixed(1)} ms of GPU time now. `}Bring it under 6 ms, and keep it looking as much the same as you can. Memory traffic costs more than maths: fewer particles, agents or dust first, each brighter, then less work per pixel and per loop.`;

export type Created = { say: string; look: Look | null; /** null: the code stays as it is. */ effect: Effect | null; data: EffectData | null; problems: string[] };
/** `effect` and `look`: what the answer builds on. `base`: the effect the draft came from. `name`: for the new one. */
export function readCreated(text: string, effect: Effect, look: Look, base: Effect, name: string): Created {
  const none = (say: string, ...problems: string[]): Created => ({ say, look: null, effect: null, data: null, problems });
  let a: { say?: unknown; look?: unknown; effect?: unknown };
  try { a = JSON.parse(text.slice(text.indexOf('{'), text.lastIndexOf('}') + 1)) as typeof a; } catch (e) { return none('', `the answer was not one JSON object (${e instanceof Error ? e.message : e})`); }
  const say = typeof a.say === 'string' ? a.say : '';
  if (a.look && !Array.isArray((a.look as Look).connections)) return none(say, '"look" has to be the whole look, with its connections');
  if (!a.effect && !a.look) return say ? none(say) : none('', 'the answer had no "say", "look" or "effect"');
  let next = effect, data: EffectData | null = null;
  if (a.effect) {
    let problems: string[];
    try { ({ data, problems } = applyChange(dataOf(effect), a.effect as Change)); } catch (e) { return none(say, `"effect" can't be read: ${e instanceof Error ? e.message : e}`); }
    if (problems.length) return none(say, ...problems);
    data.name = name; delete data.gpuMs;
    next = effectOf(data, base);
  }
  const read = readLook(next, a.look ?? look);
  if (a.look && read.problems.length) return none(say, ...read.problems);
  return { say, look: read.look, effect: data && next, data, problems: [] };      // without a new look, what no longer fits is left out
}

/** `data` null: the effect the draft came from, untouched. */
export type Version = { data: EffectData | null; look: Look; request: string; gpuMs: number | null };
export type SavedDraft = { versions: Version[]; at: number };
export class Draft {
  readonly base: Effect;
  versions: Version[];
  at: number;
  private effects = new Map<Version, Effect>();

  constructor(base: Effect, saved: SavedDraft) {
    this.base = base; this.at = saved.at;
    this.versions = saved.versions;
    for (const v of this.versions) this.effectOf(v);        // so that one that can't be read shows here
    if (!this.versions[this.at]) this.at = 0;
  }
  static of(base: Effect, look: Look) { return new Draft(base, { versions: [{ data: null, look, request: 'the original', gpuMs: null }], at: 0 }); }

  get version() { return this.versions[this.at]; }
  get effect() { return this.effectOf(this.version); }
  get saved(): SavedDraft { return { versions: this.versions, at: this.at }; }
  private effectOf(v: Version): Effect {
    if (!v.data) return this.base;
    let e = this.effects.get(v);
    if (!e) this.effects.set(v, e = effectOf(v.data, this.base));
    return e;
  }
  add(v: Version, effect: Effect | null) {
    if (effect && v.data) this.effects.set(v, effect);
    this.versions.push(v); this.at = this.versions.length - 1;
  }
}
