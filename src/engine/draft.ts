/** An effect as plain data, so that Fluxbot can rewrite a copy of one (FluxDesigner's Create mode) and a file can hold it
 *  (created/). The effects in src/effects are never changed: a changed effect is always a new object. */
import { fieldsOf, readLook, wiringOf } from './connections.ts';
import type { Look } from './connections.ts';
import type { Effect, Layer, Param, SceneEffect } from './effect.ts';

/** An effect without functions. `state.start` holds a scene's starting values; in a draft it is left out, as they are its base's. */
export type EffectData = Exclude<Effect, SceneEffect> | (Omit<SceneEffect, 'state'> & { state: { count: number; wgsl: string; start?: number[][] } });

/** What Fluxbot may ask for. Names set to null are removed. */
export type Change = {
  edits?: { part: string; find: string; replace: string }[];
  parts?: Record<string, string>;
  params?: Record<string, Param | null>;
  triggers?: Record<string, { label: string; about: string } | null>;
  reactions?: Record<string, { from: string; about: string } | null>;
  /** All layers of a scene, back to front. One that exists may leave out what stays the same. */
  layers?: (Partial<Layer> & { name: string })[];
  settings?: { count?: number; dustCount?: number; glow?: number; saturation?: number; solid?: boolean };
};

const MOST = 4_000_000;         // particles or agents: what one dispatch and one buffer can surely hold
const MOST_FIELDS = 64;         // graphics-engine.ts, PARAM_BYTES
const clone = <T>(x: T) => structuredClone(x);
const isNumber = (x: unknown): x is number => typeof x === 'number' && Number.isFinite(x);
const isObject = (x: unknown): x is Record<string, unknown> => !!x && typeof x === 'object' && !Array.isArray(x);
const whole = (x: unknown, most: number) => isNumber(x) && Number.isInteger(x) && x >= 1 && x <= most;

export function dataOf(effect: Effect): EffectData {
  const { params, ...rest } = effect, w = wiringOf(effect);
  const plain = rest.kind === 'scene' ? { ...rest, state: { count: rest.state.count, wgsl: rest.state.wgsl } } : rest;
  // sliders may have been moved: a look holds that, not the effect
  return clone({ ...plain, params: Object.fromEntries(Object.entries<Param>(params).map(([k, p]) => [k, { ...p, value: w.defaultOf(k) }])) }) as EffectData;
}

/** `base`: where a scene without starting values takes them from. */
export function effectOf(data: EffectData, base?: Effect): Effect {
  const d = clone(data);
  let effect = d as Effect;
  if (d.kind === 'scene') {
    const { start, count, wgsl } = d.state, init = start ? (i: number) => start[i] : base?.kind === 'scene' ? base.state.init : null;
    if (!init) throw new Error(`${d.name} has no starting values`);
    effect = { ...d, state: { count, wgsl, init } };
  }
  if (effect.connections) effect.connections = readLook(effect, { connections: effect.connections }).look.connections;      // some may move what is gone
  effect.made = true;
  wiringOf(effect);
  return effect;
}

const MOST_ROUNDS = 20_000;     // of all loops together, each time a shader runs for one pixel or particle
/** Ends every loop after a while. An endless one jams the GPU, and the whole screen with it, for as long as it likes: on macOS
 *  neither Chrome nor the system stopped it within 25 s. */
export function endLoops(code: string): string {
  const plain = code.replace(/\/\/[^\n]*|\/\*[\s\S]*?\*\//g, c => ' '.repeat(c.length)), at: number[] = [];
  for (const m of plain.matchAll(/\b(for|while|loop)\b/g)) {
    let i = m.index + m[0].length, deep = 0;
    for (; i < plain.length && (deep || plain[i] !== '{'); i++) deep += plain[i] === '(' ? 1 : plain[i] === ')' ? -1 : 0;
    if (i < plain.length) at.push(i + 1);
  }
  return at.reverse().reduce((c, i) => `${c.slice(0, i)} rounds_ += 1u; if (rounds_ > ${MOST_ROUNDS}u) { break; }${c.slice(i)}`, code);
}
/** The effect as the engine runs it. */
export function guarded(effect: Effect): Effect {
  if (!effect.made) return effect;
  const first = (code: string) => `var<private> rounds_: u32 = 0u;\n${endLoops(code)}`;      // in what every shader has once
  if (effect.kind !== 'scene') return { ...effect, wgsl: first(effect.wgsl), ...(effect.kind === 'fluid' && effect.keep ? { keep: endLoops(effect.keep) } : {}) } as Effect;
  return { ...effect, state: { ...effect.state, wgsl: first(effect.state.wgsl) }, common: first(effect.common), background: endLoops(effect.background),
    layers: effect.layers.map(l => ({ ...l, wgsl: endLoops(l.wgsl) })), ...(effect.dust ? { dust: { ...effect.dust, wgsl: first(effect.dust.wgsl) } } : {}) };
}

/** The effect with a look made its own, complete enough for a file. */
export function keepable(effect: Effect, look: Look, name: string, gpuMs: number | null): EffectData {
  const d = dataOf(effect);
  d.name = name;
  for (const [k, v] of Object.entries(look.sliders)) (d.params as Record<string, Param>)[k].value = v;
  if (look.connections.length || d.connections || d.triggers || d.reactions) d.connections = clone(look.connections);
  if (look.off.length) d.off = [...look.off]; else delete d.off;
  if (gpuMs === null) delete d.gpuMs; else d.gpuMs = +gpuMs.toFixed(1);
  if (d.kind === 'scene' && effect.kind === 'scene') d.state.start = Array.from({ length: d.state.count }, (_, i) => effect.state.init(i).map(x => +x.toPrecision(7)));
  return d;
}

/** The pieces of code, by the name an edit uses. */
export function partsOf(d: EffectData): Record<string, string> {
  if (d.kind === 'scene') return { state: d.state.wgsl, ...(d.dust ? { dust: d.dust.wgsl } : {}), common: d.common, background: d.background, ...Object.fromEntries(d.layers.map(l => [`layer ${l.name}`, l.wgsl])) };
  return { wgsl: d.wgsl, ...(d.kind === 'fluid' && d.keep ? { keep: d.keep } : {}) };
}
function setPart(d: EffectData, part: string, code: string): boolean {
  if (d.kind !== 'scene') {
    if (part === 'wgsl') d.wgsl = code; else if (part === 'keep' && d.kind === 'fluid') { if (code.trim()) d.keep = code; else delete d.keep; } else return false;
    return true;
  }
  const layer = d.layers.find(l => `layer ${l.name}` === part);
  if (layer) layer.wgsl = code;
  else if (part === 'state') d.state.wgsl = code;
  else if (part === 'common' || part === 'background') d[part] = code;
  else if (part === 'dust') { if (code.trim()) d.dust = { count: d.dust?.count ?? 50_000, wgsl: code }; else delete d.dust; }
  else return false;
  return true;
}

/** What is wrong with an effect that a program or a person wrote, apart from its shaders, which only the GPU can judge. */
export function problemsIn(data: unknown): string[] {
  if (!isObject(data) || !['particles', 'scene', 'fluid', 'trails'].includes(data.kind as string) || typeof data.name !== 'string' || !data.name || !isObject(data.params)) return ['it is not an effect'];
  const problems: string[] = [], d = data as unknown as EffectData;
  if (!Array.isArray(d.roles) || !d.roles.length || !d.roles.every(r => typeof r === 'string')) problems.push('"roles" has to be a list of names');
  const texts = (kind: string, all: unknown, keys: string[]) => {
    if (all === undefined) return;
    if (!isObject(all)) { problems.push(`"${kind}s" is not a list of names with their description`); return; }
    for (const [k, x] of Object.entries(all)) {
      if (!/^[a-z][A-Za-z0-9_]*$/.test(k)) problems.push(`"${k}" can't be a name: letters, digits and _ only, starting with a small letter`);
      if (!isObject(x) || !keys.every(key => typeof x[key] === 'string' && x[key])) problems.push(`${kind} "${k}" needs ${keys.map(k => `"${k}"`).join(' and ')}`);
    }
  };
  texts('param', d.params, ['from', 'about']); texts('trigger', d.triggers, ['label', 'about']); texts('reaction', d.reactions, ['from', 'about']);
  if (problems.length) return problems;
  for (const [k, p] of Object.entries<Param>(d.params)) if (!isNumber(p.min) || !isNumber(p.max) || !isNumber(p.value) || p.min >= p.max || p.value < p.min || p.value > p.max) problems.push(`param "${k}" needs numbers: min below max, and value between them`);
  for (const k of d.kind === 'fluid' ? ['fade', 'curl'] : d.kind === 'trails' ? ['spread'] : []) if (!Object.hasOwn(d.params, k)) problems.push(`param "${k}" can't be removed: the engine uses it`);
  const names = fieldsOf(d as Effect);
  if (names.length > MOST_FIELDS) problems.push(`there are ${names.length} values; at most ${MOST_FIELDS} fit (a trigger takes two)`);
  if (new Set(names).size < names.length) problems.push(`these names are used twice: ${[...new Set(names.filter((n, i) => names.indexOf(n) !== i))].join(', ')} (a trigger x also takes xAge)`);
  if (d.kind !== 'particles' && (!isNumber(d.look?.glow) || !isNumber(d.look.saturation))) problems.push('glow and saturation need numbers');
  if ((d.kind === 'particles' || d.kind === 'trails') && !whole(d.count, MOST)) problems.push(`count has to be a whole number, up to ${MOST}`);
  if (d.kind !== 'scene') { if (typeof d.wgsl !== 'string') problems.push('the code is missing'); return problems; }
  if (!isObject(d.state) || !whole(d.state.count, 65_536)) return [...problems, 'state is missing'];
  if (d.state.start && (d.state.start.length !== d.state.count || !d.state.start.every(s => Array.isArray(s) && s.length <= 8 && s.every(isNumber)))) problems.push('state.start needs up to 8 numbers for each state');
  if (d.dust && !whole(d.dust.count, MOST)) problems.push(`dustCount has to be a whole number, up to ${MOST}`);
  if (!Array.isArray(d.layers)) return [...problems, 'layers are missing'];
  if (new Set(d.layers.map(l => l.name)).size < d.layers.length) problems.push('two layers have the same name');
  for (const l of d.layers) {
    if (!l.name || typeof l.name !== 'string' || typeof l.wgsl !== 'string') problems.push(`layer "${l.name}" needs a name and wgsl`);
    if (!whole(l.vertices, 65_536) || !whole(l.instances, MOST) || l.vertices * l.instances > 20_000_000) problems.push(`layer "${l.name}" needs whole numbers for instances and vertices, at most 20 million together`);
  }
  if (!Object.values(partsOf(d)).every(c => typeof c === 'string')) problems.push('some code is missing');
  return problems;
}

/** A copy with the change made, or what is wrong with it. `data` itself stays as it is. */
export function applyChange(data: EffectData, change: Change): { data: EffectData; problems: string[] } {
  const d = clone(data), problems: string[] = [];
  const done = () => ({ data: d, problems: problems.length ? problems : problemsIn(d) });
  if (!isObject(change)) { problems.push('"effect" is not an object'); return done(); }
  const unknown = Object.keys(change).filter(k => !['edits', 'parts', 'params', 'triggers', 'reactions', 'layers', 'settings'].includes(k));
  if (unknown.length) problems.push(`"effect" can't hold ${unknown.map(k => `"${k}"`).join(', ')}`);

  if (change.layers !== undefined) {
    if (d.kind !== 'scene' || !Array.isArray(change.layers) || !change.layers.every(isObject)) problems.push('only a scene has layers, as a list');
    else d.layers = change.layers.map(l => ({ ...d.layers.find(o => o.name === l.name), ...clone(l) }) as Layer);
  }
  for (const [part, code] of Object.entries(change.parts ?? {})) {
    if (typeof code !== 'string') problems.push(`part "${part}" has to be text`);
    else if (!setPart(d, part, code)) problems.push(`there is no part "${part}"; there are ${Object.keys(partsOf(d)).join(', ')}`);
  }
  if (change.edits !== undefined && !Array.isArray(change.edits)) problems.push('"edits" has to be a list');
  else (change.edits ?? []).forEach((e, i) => {
    const code = isObject(e) ? partsOf(d)[e.part] : undefined, say = (text: string) => problems.push(`edit ${i + 1}: ${text}`);
    if (code === undefined) return say(`there is no part "${e?.part}"; there are ${Object.keys(partsOf(d)).join(', ')}`);
    if (typeof e.find !== 'string' || !e.find || typeof e.replace !== 'string') return say('needs "find" and "replace"');
    const times = code.split(e.find).length - 1;
    if (times !== 1) return say(`"find" is in ${e.part} ${times} times; it has to be there exactly once: ${JSON.stringify(e.find.slice(0, 80))}`);
    setPart(d, e.part, code.replace(e.find, () => e.replace));      // a function, as $ means something in a text
  });
  for (const kind of ['params', 'triggers', 'reactions'] as const) {
    const wanted = change[kind];
    if (wanted === undefined) continue;
    if (!isObject(wanted)) { problems.push(`"${kind}" has to be an object`); continue; }
    const all = { ...d[kind] } as Record<string, unknown>;
    for (const [k, x] of Object.entries(wanted)) if (x === null) delete all[k]; else all[k] = clone(x);
    if (kind !== 'params' && !Object.keys(all).length) delete d[kind]; else (d as Record<string, unknown>)[kind] = all;
  }
  const s = change.settings;
  if (s !== undefined && !isObject(s)) problems.push('"settings" has to be an object');
  else for (const [k, x] of Object.entries(s ?? {})) {
    if (k === 'count' && (d.kind === 'particles' || d.kind === 'trails')) d.count = x as number;
    else if (k === 'dustCount' && d.kind === 'scene' && d.dust) d.dust.count = x as number;
    else if ((k === 'glow' || k === 'saturation') && d.kind !== 'particles') d.look[k] = x as number;
    else if (k === 'solid' && d.kind === 'fluid') d.solid = !!x;
    else problems.push(`this effect has no setting "${k}"`);
  }
  return done();
}
