/** What music does to an effect, as data instead of shader code. A connection reads as a sentence: "on every kick,
 *  the sand leaps", or "when energy goes from 0.4 to 0.9, width goes from 6 to 18, in 4 s". FluxDesigner (key w)
 *  edits them, a look (looks/) saves them, and the engine works them out once a frame. No drawing, no page. */
import type { Effect } from './effect.ts';
import type { Signals } from '../music/signals.ts';

type Level = { label: string; about: string; color: string; read: (s: Signals) => number; /** Where it usually moves. */ low: number; high: number };
type Moment = { label: string; about: string; color: string; age?: (s: Signals) => number; strength?: (s: Signals) => number; /** 0-1, and it happens when this starts over. */ phase?: (s: Signals) => number };

const mean = (a: Float32Array, from: number, to: number) => { let s = 0; for (let i = from; i < to; i++) s += a[i]; return s / (to - from); };

/** Things in the music that are always there, more or less of them. */
export const LEVELS: Record<string, Level> = {
  loudness: { label: 'loudness', about: 'How loud it is right now', color: '#f2efe6', low: 0, high: 1, read: s => s.level },
  energy: { label: 'energy', about: 'Loudness over the last few seconds. A quiet passage of a normal song is still about 0.65', color: '#ffb648', low: 0.5, high: 0.9, read: s => s.energy },
  build: { label: 'build-up', about: 'Getting louder than it has been: above 0 while the music builds', color: '#ff7ab8', low: 0, high: 0.6, read: s => Math.max(0, s.build) },
  calm: { label: 'calming down', about: 'Getting quieter than it has been: above 0 while the music settles', color: '#8fa8ff', low: 0, high: 0.6, read: s => Math.max(0, -s.build) },
  bass: { label: 'bass', about: 'Low sounds, 40 to 180 Hz', color: '#ff6b5e', low: 0, high: 1, read: s => s.bass },
  mids: { label: 'middle', about: 'Voices and most instruments, 180 Hz to 2.5 kHz', color: '#74d68a', low: 0, high: 1, read: s => mean(s.bands, 4, 11) },
  treble: { label: 'treble', about: 'High sounds, above 2.5 kHz', color: '#6fd3ff', low: 0, high: 1, read: s => s.treble },
  brightness: { label: 'brightness', about: 'Whether the sound is dull or bright, however loud it is', color: '#ffe36e', low: 0, high: 1, read: s => s.brightness },
  notes: { label: 'notes sounding', about: 'How many notes sound at once. 1 is six or more', color: '#b995ff', low: 0, high: 1, read: s => { let n = 0; for (const x of s.notes) n += x > 0.3 ? 1 : 0; return Math.min(1, n / 6); } },
  throughBar: { label: 'through the bar', about: 'Climbs from 0 to 1 in every bar, then starts over', color: '#a8b0bd', low: 0, high: 1, read: s => s.bar },
};

/** Things in the music that happen at one moment. */
export const MOMENTS: Record<string, Moment> = {
  kick: { label: 'kick', about: 'Every kick drum', color: '#ff6b5e', age: s => s.kickAge, strength: s => s.kick },
  snare: { label: 'snare', about: 'Every snare drum', color: '#6aa0ff', age: s => s.snareAge, strength: s => s.snare },
  hat: { label: 'hi-hat', about: 'Every hi-hat', color: '#ffe36e', age: s => s.hatAge, strength: s => s.hat },
  hit: { label: 'kick or snare', about: 'Either of the two big drums', color: '#ff9f6e', age: s => s.hitAge, strength: s => s.hit },
  beat: { label: 'beat', about: 'Every beat, also where no drum plays', color: '#d5dae2', phase: s => s.beat },
  bar: { label: 'bar', about: 'The first beat of every bar', color: '#a8b0bd', phase: s => s.bar },
};
export const sourceOf = (name: string) => LEVELS[name] ?? MOMENTS[name];

export type Gate = { level: string; is: 'above' | 'below'; than: number };
export type Connection = {
  /** A name from LEVELS or MOMENTS. */
  when: string;
  /** For a level: where it has no effect yet, and where it has all of it. */
  from?: number; to?: number;
  /** A slider of the effect, or one of its triggers (which only moments can set off). */
  moves: string;
  /** Added to the slider at the most; for a trigger, its strength. */
  by: number;
  /** Seconds to get there, and to get back. Sliders only. */
  rise?: number; fall?: number;
  /** For a moment: the same every time, however hard the hit is. */
  same?: boolean;
  onlyWhen?: Gate;
  muted?: boolean;
};

/** An effect as someone tuned it. Saved as a file in looks/. */
export type Look = {
  /** Only the sliders that differ from the effect's own. */
  sliders: Record<string, number>;
  connections: Connection[];
  /** Built-in reactions that are switched off. */
  off: string[];
};

const LONG_AGO = 9;
const ease = (now: number, to: number, seconds: number, dt: number) => seconds <= 0 ? to : now + (to - now) * (1 - Math.exp(-dt * 3 / seconds));     // 95% there after `seconds`
const clamp = (x: number, a: number, b: number) => Math.min(b, Math.max(a, x));

type Running = { now: number; gain: number; peak: number; rising: boolean };

/** One effect's connections at work. `values` is what its shaders see as `P`: sliders, then the strength and age
 *  of each trigger, then its built-in reactions. */
export class Wiring {
  connections: Connection[] = [];
  readonly off = new Set<string>();
  /** While anything is in here, everything else is silent. Connections, or names of built-in reactions. Never saved. */
  readonly solo = new Set<Connection | string>();
  readonly values: Float32Array;
  readonly original: Look;
  private effect: Effect;
  private defaults: Record<string, number>;
  private running = new Map<Connection, Running>();
  private triggers: Record<string, { strength: number; age: number }>;
  private reactions: Record<string, number>;
  private before: Record<string, number> = {};
  private since: Record<string, number> = {};

  constructor(effect: Effect) {
    this.effect = effect;
    this.defaults = Object.fromEntries(Object.entries(effect.params).map(([k, p]) => [k, p.value]));
    this.triggers = Object.fromEntries(Object.keys(effect.triggers ?? {}).map(k => [k, { strength: 0, age: LONG_AGO }]));
    this.reactions = Object.fromEntries(Object.keys(effect.reactions ?? {}).map(k => [k, 1]));
    this.values = new Float32Array(fieldsOf(effect).length);
    this.original = { sliders: {}, connections: structuredClone(effect.connections ?? []), off: [...effect.off ?? []] };
    this.connections = structuredClone(this.original.connections);
    for (const k of this.original.off) this.off.add(k);
  }

  /** A slider as the effect defines it. */
  defaultOf(name: string) { return this.defaults[name]; }
  /** What each connection adds right now, 0-1 of its full amount. */
  amount(c: Connection) { const r = this.running.get(c); return r ? r.now * r.gain : 0; }
  /** A slider's value with the music's part in it. */
  value(name: string) { return this.values[Object.keys(this.effect.params).indexOf(name)]; }
  trigger(name: string) { return this.triggers[name]; }
  /** Sets off a trigger by hand, to see what it does. */
  fire(name: string, strength = 1) { Object.assign(this.triggers[name], { strength, age: 0 }); }
  heard(what: Connection | string) { return this.solo.size ? this.solo.has(what) : typeof what === 'string' ? !this.off.has(what) : !what.muted; }

  look(): Look {
    const sliders = Object.fromEntries(Object.entries(this.effect.params).filter(([k, p]) => p.value !== this.defaults[k]).map(([k, p]) => [k, p.value]));
    return { sliders, connections: structuredClone(this.connections), off: [...this.off] };
  }

  wear(look: Look) {
    for (const [k, p] of Object.entries(this.effect.params)) p.value = look.sliders[k] ?? this.defaults[k];
    this.connections = structuredClone(look.connections);
    this.off.clear(); for (const k of look.off) this.off.add(k);
    this.solo.clear(); this.running.clear();
  }

  /** Once a frame. */
  update(s: Signals, dt: number) {
    const fresh = this.listen(s, dt), extra: Record<string, number> = {};
    for (const t of Object.values(this.triggers)) t.age += dt;
    for (const c of this.connections) {
      const open = !c.onlyWhen || (LEVELS[c.onlyWhen.level].read(s) > c.onlyWhen.than) === (c.onlyWhen.is === 'above');
      const r = this.running.get(c) ?? { now: 0, gain: this.heard(c) ? 1 : 0, peak: 0, rising: false };
      this.running.set(c, r);
      r.gain = ease(r.gain, this.heard(c) ? 1 : 0, 0.15, dt);
      const hit = open && fresh[c.when] !== undefined ? c.same ? 1 : fresh[c.when] : 0;
      if (this.triggers[c.moves]) {
        if (hit && this.heard(c)) { this.fire(c.moves, hit * c.by); r.now = hit; } else r.now = ease(r.now, 0, 0.5, dt);
        continue;
      }
      const rise = c.rise ?? 0, fall = c.fall ?? 0.3;
      if (MOMENTS[c.when]) {
        if (hit) { r.peak = Math.max(hit, r.now); r.rising = true; }
        // aims a little past the peak, as an eased value never quite arrives
        if (r.rising) { r.now = Math.min(r.peak, ease(r.now, r.peak * 1.05, rise, dt)); r.rising = r.now < r.peak; }
        else r.now = ease(r.now, 0, fall, dt);
      } else {
        const { low, high } = LEVELS[c.when], a = c.from ?? low, b = c.to ?? high, x = a === b ? 0 : clamp((LEVELS[c.when].read(s) - a) / (b - a), 0, 1), to = open ? x : 0;
        r.now = ease(r.now, to, to > r.now ? rise : fall, dt);
      }
      extra[c.moves] = (extra[c.moves] ?? 0) + r.now * r.gain * c.by;
    }
    for (const c of this.running.keys()) if (!this.connections.includes(c)) this.running.delete(c);

    let i = 0;
    for (const [k, p] of Object.entries(this.effect.params)) this.values[i++] = extra[k] ? clamp(p.value + extra[k], p.min, p.max) : p.value;
    for (const t of Object.values(this.triggers)) { this.values[i++] = t.strength; this.values[i++] = t.age; }
    for (const k of Object.keys(this.reactions)) this.values[i++] = this.reactions[k] = ease(this.reactions[k], this.heard(k) ? 1 : 0, 0.3, dt);
    return this.values;
  }

  /** The moments that came with this frame, and how strong they are. */
  private listen(s: Signals, dt: number) {
    const fresh: Record<string, number> = {};
    for (const [name, m] of Object.entries(MOMENTS)) {
      const now = m.age ? m.age(s) : m.phase!(s), was = this.before[name];
      this.before[name] = now;
      this.since[name] = (this.since[name] ?? 1) + dt;
      // a live beat is nudged back and forth to follow the server, so it could pass the same place twice
      if (was === undefined || (m.age ? now >= was : was - now < 0.5 || this.since[name] < 0.15)) continue;
      this.since[name] = 0;
      fresh[name] = m.strength ? m.strength(s) : 1;
    }
    return fresh;
  }
}

/** The names in `P`, in order. */
export const fieldsOf = (e: Pick<Effect, 'params' | 'triggers' | 'reactions'>) => [
  ...Object.keys(e.params), ...Object.keys(e.triggers ?? {}).flatMap(k => [k, `${k}Age`]), ...Object.keys(e.reactions ?? {})];

const wirings = new WeakMap<Effect, Wiring>();
/** The first call notes the effect's own slider values, so make it before anything moves them. */
export function wiringOf(effect: Effect): Wiring {
  let w = wirings.get(effect);
  if (!w) wirings.set(effect, w = new Wiring(effect));
  return w;
}

/** A new connection with sensible amounts, or null if the two don't go together. */
export function connect(effect: Effect, when: string, moves: string): Connection | null {
  if (effect.triggers?.[moves]) return MOMENTS[when] ? { when, moves, by: 1 } : null;
  const p = effect.params[moves];
  if (!p || !sourceOf(when)) return null;
  const by = +((p.max - p.value) / 2).toPrecision(2) || -(p.max - p.min) / 2;
  return MOMENTS[when] ? { when, moves, by, rise: 0, fall: 0.4 } : { when, from: LEVELS[when].low, to: LEVELS[when].high, moves, by, rise: 0.3, fall: 1 };
}

/** Reads a look that a person or a program wrote. Leaves out what makes no sense, and says so. */
export function readLook(effect: Effect, data: unknown): { look: Look; problems: string[] } {
  const problems: string[] = [], d = (data && typeof data === 'object' ? data : {}) as Partial<Look>, num = (x: unknown): x is number => typeof x === 'number' && Number.isFinite(x);
  const look: Look = { sliders: {}, connections: [], off: [] };
  for (const [k, v] of Object.entries(d.sliders ?? {})) {
    const p = effect.params[k];
    if (!p) problems.push(`there is no slider "${k}"`);
    else if (!num(v)) problems.push(`slider "${k}" needs a number`);
    else look.sliders[k] = clamp(v, p.min, p.max);
  }
  (Array.isArray(d.connections) ? d.connections : []).forEach((c: Partial<Connection> | null, i) => {
    const say = (text: string) => { problems.push(`connection ${i + 1}: ${text}`); };
    if (!c || typeof c !== 'object') return say('is not a connection');
    if (!c.when || !Object.hasOwn({ ...LEVELS, ...MOMENTS }, c.when)) return say(`the music has no "${c.when}"`);
    if (!c.moves || !Object.hasOwn({ ...effect.params, ...effect.triggers }, c.moves)) return say(`${effect.name} has no "${c.moves}"`);
    if (effect.triggers?.[c.moves] && !MOMENTS[c.when]) return say(`"${c.moves}" needs a moment, such as a kick, not "${c.when}"`);
    if (!num(c.by)) return say('"by" needs a number');
    for (const k of ['from', 'to', 'rise', 'fall'] as const) if (c[k] !== undefined && !num(c[k])) return say(`"${k}" needs a number`);
    const g = c.onlyWhen;
    if (g && (!Object.hasOwn(LEVELS, g.level) || !['above', 'below'].includes(g.is) || !num(g.than))) return say('"onlyWhen" needs a level, above or below, and a number');
    look.connections.push(structuredClone(c) as Connection);
  });
  for (const k of Array.isArray(d.off) ? d.off : []) if (effect.reactions?.[k]) look.off.push(k); else problems.push(`there is no built-in reaction "${k}"`);
  return { look, problems };
}

const spaced = (name: string) => name.replace(/[A-Z]/g, c => ` ${c.toLowerCase()}`);
const short = (x: number) => String(+x.toPrecision(3));
/** A connection in words. */
export function sentence(effect: Effect, c: Connection): string {
  const only = c.onlyWhen ? `, only when ${LEVELS[c.onlyWhen.level].label} is ${c.onlyWhen.is} ${short(c.onlyWhen.than)}` : '', source = sourceOf(c.when).label;
  if (effect.triggers?.[c.moves]) return `On every ${source}, ${effect.triggers[c.moves].label}${c.by === 1 ? '' : `, at ${short(c.by * 100)}% strength`}${c.same ? ', the same every time' : ''}${only}.`;
  const p = effect.params[c.moves], change = `${spaced(c.moves)} goes from ${short(p.value)} to ${short(clamp(p.value + c.by, p.min, p.max))}`, feel = `in ${short(c.rise ?? 0)} s and back in ${short(c.fall ?? 0.3)} s`;
  if (MOMENTS[c.when]) return `On every ${source}, ${change}, ${feel}${only}.`;
  return `When ${source} goes from ${short(c.from ?? LEVELS[c.when].low)} to ${short(c.to ?? LEVELS[c.when].high)}, ${change}, ${feel}${only}.`;
}
