import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Analyzer, findBeats, LOWEST_NOTE } from '../src/music/analysis.ts';

const RATE = 44100;
const tone = (out: Float32Array, midi: number, from: number, to: number, a = 0.2) => { const f = 440 * 2 ** ((midi - 69) / 12); for (let i = from * RATE | 0; i < to * RATE; i++) out[i] += a * Math.sin(2 * Math.PI * f * i / RATE); };
let seed = 1;
const noise = () => (seed = seed * 16807 % 2147483647) / 2147483647 * 2 - 1;
const drum = (out: Float32Array, at: number, kind: 'kick' | 'snare' | 'hat') => {
  let old = 0;
  for (let i = 0; i < RATE * 0.15; i++) {
    const t = i / RATE, n = noise(), high = n - old; old = n;
    out[(at * RATE | 0) + i] += kind === 'kick' ? 0.8 * Math.sin(2 * Math.PI * 60 * t) * Math.exp(-t * 18)
      : kind === 'snare' ? (0.3 * n + 0.4 * Math.sin(2 * Math.PI * 220 * t)) * Math.exp(-t * 25) : 0.12 * high * Math.exp(-t * 70);
  }
};

test('a chord lights up its own notes', () => {
  const x = new Float32Array(RATE); for (const n of [48, 52, 55]) tone(x, n, 0, 1);
  const h = new Analyzer(RATE).read(x, 1 / 60);
  const lit = [...h.notes].map((v, i) => [v, i + LOWEST_NOTE]).filter(([v]) => v > 0.4).map(([, n]) => n);
  assert.deepEqual(lit, [48, 52, 55]);
});

test('kick, snare and hi-hat are told apart, and beats are found', () => {
  const x = new Float32Array(RATE * 16), step = 60 / 96;
  tone(x, 57, 0, 16, 0.03);
  for (let b = 0; b * step < 15.5; b++) { drum(x, b * step, b % 2 ? 'snare' : 'kick'); drum(x, (b + 0.5) * step, 'hat'); }
  const a = new Analyzer(RATE), seen: Record<string, number[]> = { kick: [], snare: [], hat: [] };
  for (let f = 60; f < 15 * 60; f++) { const h = a.read(x, 1 / 60, f * RATE / 60 | 0); for (const k of ['kick', 'snare', 'hat'] as const) if (h[k]) seen[k].push(f / 60); }
  const near = (list: number[], every: number, offset: number) => list.filter(t => { const p = ((t - offset) / every) % 1; return Math.min(p, 1 - p) * every < 0.06; }).length;
  assert.ok(near(seen.kick, 2 * step, 0) >= 10 && seen.kick.length <= 14, `kicks ${seen.kick.length}`);
  assert.ok(near(seen.snare, 2 * step, step) >= 10 && seen.snare.length <= 14, `snares ${seen.snare.length}`);
  assert.ok(near(seen.hat, step, step / 2) >= 20, `hats ${seen.hat.length}`);
  const { bpm, beats } = findBeats(x, RATE);
  assert.ok(Math.abs(bpm - 96) < 1.5, `bpm ${bpm}`);
  assert.ok(near(beats, step, 0) > 0.9 * beats.length, 'beats land on the drums');
});
