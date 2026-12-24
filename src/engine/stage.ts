/** What is on the screen: a background effect, and round each object, if it has one, an effect of its own.
 *  Only numbers, no drawing: `graphics-engine.ts` runs the effects this asks for and `mixer.ts` mixes their pictures.
 *
 *  Nothing here knows which effects exist or how they look, so any effect can change into any other. Two
 *  rules keep it free of jumps:
 *  - A change of background is a layer that covers the ones below it bit by bit. A change during a change
 *    puts another layer on top, so it carries on from whatever is on the screen.
 *  - Everything else only ever moves from where it is now towards where it should be. */
import type { Param } from './effect.ts';
import type { TrackedObject } from './objects.ts';
import { WORLD } from './world.wgsl.ts';

export const MAX_TAKES = 3;          // backgrounds on top of each other; a further change waits its turn
export const MAX_AREAS = 24;         // more than objects, as areas that fade out count too
/** Different effects round objects. With the background that is one fewer than SLOTS, which leaves
 *  one free to change into, so waiting for a place always ends. */
export const MAX_OWN = 4;
export const SLOTS = 6;              // effects that can run at once
const LONGEST_WAIT = 4;              // seconds for a beat, in case there is none

/** Sliders for all effects together, shown under the effect's own. */
export const STAGE_PARAMS = {
  seconds: { value: 5, min: 0, max: 30,
    from: 'nothing: a fixed setting', about: 'How long the background takes to change into another effect. 0 cuts.' },
  spread: { value: 0.8, min: 0, max: 1,
    from: 'circles', about: 'A new background grows outward from the circles (or the middle, without any). At 0 it appears everywhere at once.' },
  ragged: { value: 0.4, min: 0, max: 1,
    from: 'random, new for each change', about: 'How uneven the front of a new background is. At 1 it comes up in patches all over.' },
  softness: { value: 0.5, min: 0.05, max: 2,
    from: 'nothing: a fixed setting', about: 'How gradually each place changes, as part of the whole change. Low gives a clear front.' },
  patches: { value: 520, min: 80, max: 2000,
    from: 'nothing: a fixed setting', about: 'Size of the unevenness in fronts and outlines, in TV pixels.' },
  onBeat: { value: 1, min: 0, max: 8,
    from: 'beat', about: 'A change of background starts on a beat: 1 any beat, 4 every fourth, 0 at once. It never waits longer than 4 s.' },
  warmUp: { value: 1.2, min: 0, max: 8,
    from: 'nothing: a fixed setting', about: 'Seconds a new effect runs unseen first, so that it has formed when it appears.' },
  areaSize: { value: 3.4, min: 1, max: 12,
    from: 'circles', about: "How far a circle's own effect reaches, in circle sizes." },
  areaEdge: { value: 0.55, min: 0.05, max: 1,
    from: 'nothing: a fixed setting', about: "How softly a circle's own effect blends into the background. At 1 it fades from the middle." },
  areaWobble: { value: 0.35, min: 0, max: 1,
    from: 'slow steady turn', about: "How uneven the outline of a circle's own effect is." },
  divide: { value: 2, min: 1, max: 8,
    from: 'circles near each other', about: 'Where two circles with different effects meet: low blends them, high draws a line between them.' },
  arrive: { value: 1.8, min: 0, max: 10,
    from: 'circles', about: "Seconds for a circle's own effect to open up, or to change into another." },
  leave: { value: 2.5, min: 0, max: 10,
    from: 'circles', about: "Seconds for a circle's own effect to close once the circle is gone." },
  hold: { value: 0.6, min: 0, max: 5,
    from: 'circles', about: 'Seconds to wait before closing, in case the camera only lost the object for a moment.' },
  follow: { value: 0.12, min: 0, max: 1,
    from: 'moving circles', about: 'How far the area lags behind its circle, in seconds. Some lag hides jitter from the camera.' },
  behind: { value: 1, min: 0, max: 1,
    from: 'circles', about: 'How strongly a circle with an effect of its own still acts on the background.' },
  atOnce: { value: 3, min: 1, max: 1 + MAX_OWN,
    from: 'nothing: a fixed setting', about: 'With "every object its own effect": the most effects at once, the background included. Each costs GPU time.' },
} satisfies Record<string, Param>;

/** How a new background comes in. Noted when a change begins, so moving a slider can't disturb it. */
export type How = { seconds: number; spread: number; ragged: number; softness: number; patches: number };
/** One background, over the earlier ones. */
export type Take<E> = { effect: E; done: number; how: How; seed: number; from: { x: number; y: number }[]; reach: number };
export type Area<E> = {
  key: string; x: number; y: number; radius: number; seed: number;
  /** 0-1, linear. `open` is the eased one, for drawing. */
  size: number;
  shares: Map<E, number>;      // always add up to 1, once it is open
  target: E | null;            // what the shares are turning into
  want: E | null;
  mix: { from: Map<E, number>; done: number } | null;
  lost: number;                // seconds without its object
};
/** What the engine says about an effect. `age`: seconds it has been running. */
export type Status = { ready: boolean; age: number; failed: boolean };
export type Rect = { x0: number; y0: number; x1: number; y1: number };      // TV pixels

export const ease = (x: number) => { const t = Math.min(1, Math.max(0, x)); return t * t * (3 - 2 * t); };
const towards = (now: number, to: number, seconds: number, dt: number) => seconds <= 0 ? to : now < to ? Math.min(to, now + dt / seconds) : Math.max(to, now - dt / seconds);
const value = (name: keyof typeof STAGE_PARAMS) => STAGE_PARAMS[name].value;

/** At least the distance from any point of the screen to the nearest of `from`. */
export function reachOf(from: { x: number; y: number }[]) {
  const nx = 32, ny = 18, cell = WORLD.w / nx;
  let most = 0;
  for (let i = 0; i < nx * ny; i++) {
    const x = (i % nx + 0.5) * cell, y = (Math.floor(i / nx) + 0.5) * cell;
    most = Math.max(most, Math.min(...from.map(o => Math.hypot(o.x - x, o.y - y))));
  }
  return most + cell * Math.SQRT1_2;        // no point is further than that from the middle of its cell
}

export class Stage<E> {
  /** Backgrounds, bottom first. Empty: black. */
  takes: Take<E>[] = [];
  readonly areas = new Map<string, Area<E>>();
  /** With this, every object gets one of these effects by itself, unlike its neighbours' if possible. */
  auto: E[] | null = null;
  private next: { effect: E; how: Partial<How>; waited: number; beat: number | null } | null = null;
  private chosen = new Map<string, E>();
  private given = new Map<string, E>();
  private random: () => number;

  constructor(random: () => number = Math.random) { this.random = random; }

  /** The background that is on, or on its way. */
  get background(): E | null { return this.next?.effect ?? this.takes.at(-1)?.effect ?? null; }

  /** Changes the background. `how` overrides sliders for this change only. */
  show(effect: E, how: Partial<How> = {}) {
    if (this.background === effect) return;
    this.next = this.takes.at(-1)?.effect === effect ? null : { effect, how, waited: 0, beat: null };
  }

  /** Gives an object its own effect, or with null none. False if that would be too many different ones. */
  choose(key: string, effect: E | null): boolean {
    if (!effect) { this.chosen.delete(key); this.given.delete(key); return true; }
    const others = new Set([...this.chosen].filter(([k]) => k !== key).map(([, e]) => e));
    if (!others.has(effect) && others.size >= MAX_OWN) return false;
    this.chosen.set(key, effect);
    return true;
  }
  chosenFor(key: string) { return this.chosen.get(key) ?? null; }

  /** What an object shows now, or is about to: its own effect, or null. */
  ownOf(key: string): E | null { return this.areas.get(key)?.want ?? null; }

  /** After the GPU was lost: everything comes back from black. */
  restart() {
    const effect = this.background;
    this.takes = []; this.next = null; this.areas.clear();
    if (effect) this.show(effect);
  }

  /** Every effect that has to run, the most important first. */
  needed(): Set<E> {
    const all = new Set(this.takes.map(t => t.effect).reverse());
    if (this.next) all.add(this.next.effect);
    for (const a of this.areas.values()) for (const [e, share] of a.shares) if (share > 0) all.add(e);
    for (const a of this.areas.values()) if (a.want) all.add(a.want);
    return all;
  }

  step(dt: number, objects: TrackedObject[], beats: number, status: (effect: E) => Status) {
    this.stepBackground(dt, objects, beats, status);
    this.stepAreas(dt, objects, status);
  }

  private stepBackground(dt: number, objects: TrackedObject[], beats: number, status: (effect: E) => Status) {
    for (const t of this.takes) t.done = towards(t.done, 1, t.how.seconds, dt);
    const covering = this.takes.findLastIndex(t => t.done >= 1);
    if (covering > 0) this.takes.splice(0, covering);
    const n = this.next;
    if (!n) return;
    const { ready, age, failed } = status(n.effect), first = !this.takes.length;
    if (failed) { this.next = null; return; }                // whatever is on stays on
    if (!ready || this.takes.length >= MAX_TAKES || (!first && age < value('warmUp'))) return;
    const every = Math.round(value('onBeat')), beat = every ? Math.floor(beats / every) : 0;
    n.waited += dt; n.beat ??= beat;
    if (!first && every && n.beat === beat && n.waited < LONGEST_WAIT) return;
    const from = objects.map(o => ({ x: o.x * WORLD.w, y: o.y * WORLD.h }));
    if (!from.length) from.push({ x: WORLD.w / 2, y: WORLD.h / 2 });
    const how = { seconds: value('seconds'), spread: value('spread'), ragged: value('ragged'), softness: value('softness'), patches: value('patches'), ...n.how };
    this.takes.push({ effect: n.effect, done: how.seconds <= 0 ? 1 : 0, how, seed: this.random(), from, reach: reachOf(from) });
    this.next = null;
  }

  /** The effect each object should have. */
  private wishes(objects: TrackedObject[], status: (effect: E) => Status) {
    const wishes = new Map<string, E>(), used = new Map<E, number>();
    const wish = (key: string, e: E) => { wishes.set(key, e); used.set(e, (used.get(e) ?? 0) + 1); };
    for (const o of objects) { const e = this.chosen.get(o.key); if (e && !status(e).failed) wish(o.key, e); }
    if (!this.auto) return wishes;
    const most = Math.min(MAX_OWN, Math.round(value('atOnce')) - 1), open = this.auto.filter(e => e !== this.background && !status(e).failed);
    for (const o of objects) {
      if (wishes.has(o.key)) continue;
      const had = this.given.get(o.key), room = used.size < most;
      let e: E | undefined = had && open.includes(had) && (used.has(had) || room) ? had : undefined;
      if (!e && most > 0) {
        const fresh = open.filter(x => !used.has(x)), shared = open.filter(x => used.has(x)).sort((a, b) => used.get(a)! - used.get(b)!);
        e = room && fresh.length ? fresh[Math.min(fresh.length - 1, Math.floor(this.random() * fresh.length))] : shared[0];
      }
      if (e) { this.given.set(o.key, e); wish(o.key, e); }
    }
    return wishes;
  }

  /** The camera sometimes loses an object and finds it again under another number: it keeps its area. */
  private adopt(o: TrackedObject, here: Set<string>) {
    const source = (key: string) => key.slice(0, key.indexOf(':'));
    for (const a of this.areas.values()) {
      if (here.has(a.key) || !a.want || source(a.key) !== source(o.key)) continue;
      if (Math.hypot(a.x - o.x * WORLD.w, a.y - o.y * WORLD.h) > 2 * o.radius * WORLD.w) continue;
      this.areas.delete(a.key);
      for (const m of [this.chosen, this.given]) { const e = m.get(a.key); if (e) { m.delete(a.key); m.set(o.key, e); } }
      a.key = o.key;
      this.areas.set(o.key, a);
      return;
    }
  }

  private stepAreas(dt: number, objects: TrackedObject[], status: (effect: E) => Status) {
    const present = objects.filter(o => o.target > 0), here = new Map(present.map(o => [o.key, o])), keys = new Set(here.keys());
    for (const o of present) if (!this.areas.has(o.key) && !this.chosen.has(o.key)) this.adopt(o, keys);
    const wishes = this.wishes(present, status);
    for (const [key, want] of wishes) {
      if (this.areas.has(key) || this.areas.size >= MAX_AREAS) continue;
      const o = here.get(key)!;
      this.areas.set(key, { key, x: o.x * WORLD.w, y: o.y * WORLD.h, radius: o.radius * WORLD.w, seed: this.random(), size: 0, shares: new Map(), target: null, want, mix: null, lost: 0 });
    }
    const k = value('follow') > 0 ? 1 - Math.exp(-dt / value('follow')) : 1;
    for (const [key, a] of this.areas) {
      const o = here.get(key);
      a.lost = o ? 0 : a.lost + dt;
      if (o) {
        a.want = wishes.get(key) ?? null;
        a.x += (o.x * WORLD.w - a.x) * k; a.y += (o.y * WORLD.h - a.y) * k; a.radius += (o.radius * WORLD.w - a.radius) * k;
      } else if (!this.chosen.has(key) && !this.given.has(key)) a.want = null;       // removed on purpose
      const gone = !a.want || a.lost > value('hold');

      const s = a.want ? status(a.want) : null;
      if (a.want && a.want !== a.target && s!.ready && s!.age >= value('warmUp')) {
        if (a.size > 0) a.mix = { from: new Map(a.shares), done: 0 }; else { a.shares = new Map([[a.want, 1]]); a.mix = null; }
        a.target = a.want;
      }
      if (a.mix) {
        a.mix.done = towards(a.mix.done, 1, value('arrive'), dt);
        const t = ease(a.mix.done);
        a.shares = new Map([...a.mix.from].map(([e, share]) => [e, share * (1 - t)]));
        a.shares.set(a.target!, (a.shares.get(a.target!) ?? 0) + t);
        if (a.mix.done >= 1) { a.shares = new Map([[a.target!, 1]]); a.mix = null; }
      }
      if (a.target) a.size = towards(a.size, gone ? 0 : 1, gone ? value('leave') : value('arrive'), dt);
      if (gone && a.size <= 0) { this.areas.delete(key); if (!o) this.given.delete(key); }
    }
  }

  /** How strongly an area shows, and its radius in TV pixels. It opens from a third of its size. */
  open(a: Area<E>) { const strength = ease(a.size); return { strength, radius: a.radius * value('areaSize') * (0.35 + 0.65 * strength) }; }

  /** The effect that is all there is to see, or null while anything is mixed. */
  alone(): E | null {
    const only = this.takes.length === 1 && this.takes[0].done >= 1 ? this.takes[0].effect : null;
    if (only) for (const a of this.areas.values()) if (a.size > 0 && [...a.shares.keys()].some(e => e !== only)) return null;
    return only;
  }

  /** The part of the screen an effect shows in, or null for none. The rest needn't be drawn. */
  extent(effect: E): Rect | null {
    if (this.takes.some(t => t.effect === effect)) return { x0: 0, y0: 0, x1: WORLD.w, y1: WORLD.h };
    let r = null as Rect | null;
    for (const a of this.areas.values()) {
      if (a.size <= 0 || !a.shares.get(effect)) continue;
      const far = this.open(a).radius * (1 + value('areaWobble') / 2) + 8;      // as far as mixer.ts lets the outline go
      const b: Rect = r ?? { x0: Infinity, y0: Infinity, x1: -Infinity, y1: -Infinity };
      r = { x0: Math.min(b.x0, a.x - far), y0: Math.min(b.y0, a.y - far), x1: Math.max(b.x1, a.x + far), y1: Math.max(b.y1, a.y + far) };
    }
    return r;
  }

  /** 0-1: how much of an object an effect should notice. The engine eases it. */
  feels(effect: E, key: string): number {
    const a = this.areas.get(key);
    if (a && (a.want === effect || a.shares.has(effect))) return 1;
    if (this.next?.effect !== effect && !this.takes.some(t => t.effect === effect)) return 0;
    return a?.want ? value('behind') : 1;
  }
}
