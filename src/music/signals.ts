/** What effects know about the music. Every source fills in the same thing. In WGSL these are `W.kick`
 *  and so on, `band(i)`, `note(i)` and `harmony(i)`. */
import { BANDS, NOTES } from './analysis.ts';
import type { Heard } from './analysis.ts';

export type Signals = {
  level: number;       // 0-1 loudness now
  energy: number;      // 0-1 loudness over the last few seconds
  build: number;       // -1 to 1: calming down or building up
  brightness: number;  // 0-1 dull to bright
  bass: number; treble: number;                       // 0-1
  kick: number; snare: number; hat: number;           // jump up on a hit, then fade
  kickAge: number; snareAge: number; hatAge: number;  // seconds since the last one
  hit: number; hitAge: number;                        // the last kick or snare
  beat: number;        // 0-1 through the beat
  bar: number;         // 0-1 through the bar
  beats: number;       // beats so far, with the fraction
  bands: Float32Array;    // 16, low to high
  notes: Float32Array;    // 48 semitones from C2
  harmony: Float32Array;  // 12, C to B, held for a couple of seconds
};

export const silence = (): Signals => ({
  level: 0, energy: 0, build: 0, brightness: 0, bass: 0, treble: 0, kick: 0, snare: 0, hat: 0, kickAge: 9, snareAge: 9, hatAge: 9,
  hit: 0, hitAge: 9, beat: 0, bar: 0, beats: 0, bands: new Float32Array(BANDS), notes: new Float32Array(NOTES), harmony: new Float32Array(12),
});

export interface MusicSource {
  readonly name: string;
  /** One line for the debug text. */
  readonly status: string;
  read(dt: number): Signals;
  pause(): void;
  stop(): void;
}

const mean = (a: Float32Array, from: number, to: number) => { let s = 0; for (let i = from; i < to; i++) s += a[i]; return s / (to - from); };

const QUIET: Heard = { level: 0, bands: new Float32Array(BANDS), notes: new Float32Array(NOTES), kick: 0, snare: 0, hat: 0, brightness: 0 };

/** Shapes raw analysis for drawing: quick to rise, slower to fall. */
export class Shaper {
  readonly out = silence();
  private slower = 0;

  apply(h: Heard, dt: number): Signals {
    const s = this.out, ease = (now: number, to: number, up: number, down: number) => now + (to - now) * (1 - Math.exp(-dt * (to > now ? up : down)));
    s.level = ease(s.level, h.level, 40, 8);
    s.energy = ease(s.energy, h.level, 0.7, 0.5);
    this.slower = ease(this.slower, h.level, 0.12, 0.12);
    s.build = Math.max(-1, Math.min(1, (s.energy - this.slower) * 5));
    s.brightness = ease(s.brightness, h.brightness, 3, 3);
    for (let i = 0; i < BANDS; i++) s.bands[i] = ease(s.bands[i], h.bands[i], 45, 9);
    s.bass = mean(s.bands, 0, 4); s.treble = mean(s.bands, 11, 16);
    const drum = (k: 'kick' | 'snare' | 'hat', fade: number) => {
      s[k] *= Math.exp(-dt * fade); s[`${k}Age`] += dt;
      if (h[k]) { s[k] = Math.max(s[k], h[k]); s[`${k}Age`] = 0; }
    };
    drum('kick', 6); drum('snare', 7); drum('hat', 14);
    s.hit *= Math.exp(-dt * 6); s.hitAge += dt;
    const hit = Math.max(h.kick, h.snare * 0.7);
    if (hit) { s.hit = Math.max(s.hit, hit); s.hitAge = 0; }
    for (let i = 0; i < NOTES; i++) s.notes[i] = ease(s.notes[i], h.notes[i], 40, 5);
    for (let c = 0; c < 12; c++) {
      let now = 0;
      for (let i = c; i < NOTES; i += 12) now = Math.max(now, h.notes[i]);
      s.harmony[c] = ease(s.harmony[c], now, 7, 0.7);
    }
    return s;
  }

  /** While paused: hits and notes die away instead of freezing half way. */
  rest(dt: number): Signals { return this.apply(QUIET, dt); }

  /** `beats` since the start; `perBar` beats in a bar. */
  tempo(beats: number, perBar = 4) {
    const s = this.out;
    s.beats = beats; s.beat = beats - Math.floor(beats); s.bar = (beats / perBar) % 1;
    return s;
  }
}

/** A made-up beat and chords, to work on visuals without any sound. */
export class FakeMusic implements MusicSource {
  readonly name = 'made-up beat';
  readonly status = '100 bpm, silent';
  private shaper = new Shaper();
  private time = 0;
  private eighth = -1;
  private paused = false;
  private heard: Heard = { level: 0, bands: new Float32Array(BANDS), notes: new Float32Array(NOTES), kick: 0, snare: 0, hat: 0, brightness: 0 };

  pause() { this.paused = !this.paused; }
  stop() {}

  read(dt: number): Signals {
    if (this.paused) return this.shaper.rest(dt);
    this.time += dt;
    const beats = this.time * 100 / 60, n = Math.floor(beats * 2), h = this.heard, fresh = n !== this.eighth, swell = 0.5 + 0.5 * Math.sin(this.time * 0.25);
    this.eighth = n;
    h.kick = fresh && (n % 8 === 0 || n % 8 === 5) ? 1 : 0; h.snare = fresh && n % 4 === 2 ? 0.8 : 0; h.hat = fresh ? 0.5 : 0;
    h.level = 0.45 + 0.3 * swell + 0.15 * this.shaper.out.hit; h.brightness = 0.3 + 0.3 * swell;
    for (let b = 0; b < BANDS; b++) h.bands[b] = Math.max(0, 0.55 - b * 0.03 + 0.4 * (b < 4 ? this.shaper.out.kick : b > 10 ? this.shaper.out.hat : this.shaper.out.snare * 0.5) - 0.1 * Math.sin(this.time + b));
    const root = [9, 5, 0, 7][Math.floor(beats / 4) % 4], chord = [0, root === 9 ? 3 : 4, 7, 12, 16, 19, 24, 19];
    if (fresh) { h.notes.fill(0); h.notes[root] = 0.8; h.notes[12 + root + chord[n % 8] % 24] = 1; }
    this.shaper.apply(h, dt);
    return this.shaper.tempo(beats);
  }
}
