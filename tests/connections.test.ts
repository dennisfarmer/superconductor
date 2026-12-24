import assert from 'node:assert/strict';
import { test } from 'node:test';
import { connect, fieldsOf, readLook, sentence, Wiring } from '../src/engine/connections.ts';
import type { Connection } from '../src/engine/connections.ts';
import type { Effect } from '../src/engine/effect.ts';
import { EFFECTS } from '../src/effects/index.ts';
import { silence } from '../src/music/signals.ts';
import type { Signals } from '../src/music/signals.ts';

const slider = (value: number, min: number, max: number) => ({ value, min, max, from: 'nothing', about: '' });
const make = (connections: Connection[]) => ({ kind: 'particles', name: 'test', count: 1, wgsl: '', roles: ['one'], connections,
  params: { width: slider(6, 0, 20), shake: slider(100, 0, 4000) }, triggers: { leap: { label: 'it leaps', about: '' } }, reactions: { figure: { from: 'chord', about: '' } } }) as unknown as Effect;
const close = (a: number, b: number, e = 0.02) => assert.ok(Math.abs(a - b) <= e * Math.max(1, Math.abs(b)), `${a} is not ${b}`);
/** Runs for some seconds at a frame rate; `play` changes the music. */
function run(w: Wiring, seconds: number, play: (s: Signals, t: number) => void = () => {}, fps = 60, s = silence()) {
  for (let i = 0; i < seconds * fps; i++) { s.kickAge += 1 / fps; s.snareAge += 1 / fps; play(s, i / fps); w.update(s, 1 / fps); }
  return s;
}
const kickAt = (at: number, strength = 1) => { let done = false; return (s: Signals, t: number) => { if (!done && t >= at) { done = true; s.kick = strength; s.kickAge = 0; } }; };

test('without connections the shaders get the sliders as they are', () => {
  for (const e of EFFECTS.filter(e => !e.connections)) {
    const w = new Wiring(e);
    assert.deepEqual([...w.update(silence(), 1 / 60)], Object.values(e.params).map(p => Math.fround(p.value)), e.name);
  }
});

test('every effect fits the space for its values, and its own connections make sense', () => {
  for (const e of EFFECTS) {
    assert.ok(fieldsOf(e).length <= 64, e.name);
    assert.equal(new Set(fieldsOf(e)).size, fieldsOf(e).length, `${e.name} uses a name twice`);
    assert.deepEqual(readLook(e, { connections: e.connections ?? [] }).problems, [], e.name);
  }
});

test('a level moves a slider within its range, in the time asked for', () => {
  const w = new Wiring(make([{ when: 'energy', from: 0.4, to: 0.8, moves: 'width', by: 12, rise: 4, fall: 1 }]));
  run(w, 1, s => { s.energy = 0.3; }); close(w.value('width'), 6);
  run(w, 1, s => { s.energy = 0.9; }); assert.ok(w.value('width') < 13);
  run(w, 3, s => { s.energy = 0.9; }); close(w.value('width'), 6 + 12 * 0.95);
  run(w, 1, s => { s.energy = 0.3; }); close(w.value('width'), 6 + 12 * 0.05, 0.05);
});

test('several connections add up, and a slider never leaves its range', () => {
  const w = new Wiring(make([{ when: 'bass', moves: 'width', by: 12, rise: 0 }, { when: 'loudness', moves: 'width', by: 12, rise: 0 }]));
  run(w, 0.1, s => { s.bass = 0.5; s.level = 0.25; }); close(w.value('width'), 15);
  run(w, 0.1, s => { s.bass = 1; s.level = 1; }); close(w.value('width'), 20);
});

test('a kick jumps and is gone in time, alike at 30 and 120 frames a second', () => {
  const left = [30, 120].map(fps => {
    const w = new Wiring(make([{ when: 'kick', moves: 'shake', by: 1500, rise: 0, fall: 0.3 }]));
    const s = run(w, 0.1, kickAt(0.05), fps); assert.ok(w.value('shake') > 900);
    run(w, 0.3, undefined, fps, s);
    return w.value('shake');
  });
  assert.ok(left[0] < 180 && left[1] < 180, String(left));
});

test('a trigger gets the strength of the hit and its age', () => {
  const w = new Wiring(make([{ when: 'kick', moves: 'leap', by: 2 }]));
  run(w, 0.5); assert.ok(w.trigger('leap').age > 5);
  run(w, 0.5, kickAt(0.25, 0.4));
  close(w.trigger('leap').strength, 0.8); close(w.trigger('leap').age, 0.25, 0.03);
});

test('"only when" holds back hits, and "the same" evens them out', () => {
  const w = new Wiring(make([{ when: 'kick', moves: 'leap', by: 1, same: true, onlyWhen: { level: 'energy', is: 'above', than: 0.5 } }]));
  run(w, 0.5, (s, t) => { s.energy = 0.2; kickAt(0)(s, t); }); assert.equal(w.trigger('leap').strength, 0);
  const s = silence(); s.energy = 0.9; run(w, 0.5, kickAt(0.1, 0.3), 60, s); assert.equal(w.trigger('leap').strength, 1);
});

test('beats and bars fire once each, also when a live beat is nudged back', () => {
  for (const [when, times] of [['beat', 8], ['bar', 2]] as const) {
    const w = new Wiring(make([{ when, moves: 'leap', by: 1 }]));
    let fired = 0, age = 9;
    run(w, 4.2, (s, t) => { s.beats = 0.5 + t * 2 + 0.02 * Math.sin(t * 90); s.beat = s.beats % 1; s.bar = (s.beats / 4) % 1; if (w.trigger('leap').age < age) fired++; age = w.trigger('leap').age; });
    assert.equal(fired, times, when);
  }
});

test('mute silences one, solo everything else, built-in reactions too', () => {
  const w = new Wiring(make([{ when: 'bass', moves: 'width', by: 10, rise: 0 }, { when: 'bass', moves: 'shake', by: 1000, rise: 0 }]));
  const loud = (s: Signals) => { s.bass = 1; }, figure = () => w.values.at(-1)!;
  run(w, 1, loud); close(w.value('width'), 16); close(figure(), 1);
  w.connections[0].muted = true; run(w, 1, loud); close(w.value('width'), 6); close(w.value('shake'), 1100);
  w.solo.add(w.connections[0]); run(w, 1, loud); close(w.value('width'), 16); close(w.value('shake'), 100); close(figure(), 0);
  w.solo.clear(); w.off.add('figure'); run(w, 1, loud); close(w.value('width'), 6); close(figure(), 0);
});

test('a look comes back as it was saved, and the original too', () => {
  const e = make([{ when: 'kick', moves: 'leap', by: 1 }]), w = new Wiring(e);
  e.params.width.value = 11; w.connections.push(connect(e, 'energy', 'shake')!); w.off.add('figure');
  const saved = JSON.parse(JSON.stringify(w.look()));
  w.wear(w.original); assert.equal(e.params.width.value, 6); assert.equal(w.connections.length, 1); assert.equal(w.off.size, 0);
  const { look, problems } = readLook(e, saved);
  assert.deepEqual(problems, []); w.wear(look); assert.deepEqual(w.look(), saved);
});

test('a look with mistakes says what is wrong and keeps the rest', () => {
  const { look, problems } = readLook(make([]), { sliders: { width: 99, nope: 1 }, off: ['nope'], connections: [
    { when: 'kick', moves: 'leap', by: 1 }, { when: 'energy', moves: 'leap', by: 1 }, { when: 'cowbell', moves: 'width', by: 1 }, { when: 'bass', moves: 'width' }, null] });
  assert.equal(look.sliders.width, 20); assert.equal(look.connections.length, 1); assert.equal(problems.length, 6);
  assert.deepEqual(readLook(make([]), 'rubbish').look.connections, []);
});

test('a connection reads as a sentence', () => {
  const e = make([]);
  assert.equal(sentence(e, { when: 'energy', from: 0.4, to: 0.9, moves: 'width', by: 12, rise: 4, fall: 2 }), 'When energy goes from 0.4 to 0.9, width goes from 6 to 18, in 4 s and back in 2 s.');
  assert.equal(sentence(e, { when: 'kick', moves: 'leap', by: 1, onlyWhen: { level: 'energy', is: 'above', than: 0.5 } }), 'On every kick, it leaps, only when energy is above 0.5.');
  assert.equal(connect(e, 'energy', 'leap'), null);
});
