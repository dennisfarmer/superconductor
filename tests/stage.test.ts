import assert from 'node:assert/strict';
import { test } from 'node:test';
import { LIMIT_MS, makeRoom } from '../src/engine/budget.ts';
import { MAX_AREAS, MAX_OWN, MAX_TAKES, reachOf, SLOTS, Stage, STAGE_PARAMS } from '../src/engine/stage.ts';
import type { Status } from '../src/engine/stage.ts';
import type { TrackedObject } from '../src/engine/objects.ts';

const DT = 1 / 60, P = STAGE_PARAMS;
const object = (key: string, x = .5, y = .5): TrackedObject => ({ key, x, y, vx: 0, vy: 0, radius: .04, presence: 1, color: [1, 1, 1], role: 0, hue: 0, target: 1, age: 0 });
const seeded = (n: number) => () => { n = (n * 1664525 + 1013904223) >>> 0; return n / 2 ** 32; };
const running: Status = { ready: true, age: 99, failed: false };

/** Runs a stage the way the engine does, with as many slots. */
function rig(random = seeded(1)) {
  const stage = new Stage<string>(random), voices = new Map<string, number>(), failed = new Set<string>();
  let beats = 0;
  const step = (objects: TrackedObject[] = [], seconds = DT) => {
    for (let t = 0; t < seconds - 1e-9; t += DT) {
      beats += DT * 2;
      stage.step(DT, objects, beats, e => ({ ready: (voices.get(e) ?? 0) > .1, age: voices.get(e) ?? 0, failed: failed.has(e) }));
      const needed = stage.needed();
      for (const e of voices.keys()) if (!needed.has(e)) voices.delete(e);
      for (const e of needed) if (!voices.has(e) && voices.size < SLOTS && !failed.has(e)) voices.set(e, 0);
      for (const [e, age] of voices) voices.set(e, age + DT);
    }
  };
  return { stage, voices, failed, step };
}
/** Weight of each background where its layers have come `done` far. */
function weights(stage: Stage<string>) {
  const w = new Map<string, number>();
  for (const t of stage.takes) { for (const [e, x] of w) w.set(e, x * (1 - t.done)); w.set(t.effect, (w.get(t.effect) ?? 0) + t.done); }
  return w;
}

test('a change waits for the effect to warm up and for a beat, then covers the old one', () => {
  const { stage, step, voices } = rig();
  stage.show('a'); step([], P.seconds.value + 1);
  assert.equal(stage.alone(), 'a');
  stage.show('b'); step([], P.warmUp.value * .9);
  assert.equal(stage.alone(), 'a');
  step([], P.warmUp.value * .1 + 1);
  assert.deepEqual(stage.takes.map(t => t.effect), ['a', 'b']);
  assert.equal(stage.alone(), null);
  step([], P.seconds.value);
  assert.equal(stage.alone(), 'b');
  assert.deepEqual([...voices.keys()], ['b']);
});

test('without a beat it starts anyway', () => {
  const stage = new Stage<string>();
  stage.show('a'); stage.step(DT, [], 0, () => running);
  for (let t = 0; t < 8; t += DT) stage.step(DT, [], 0, () => running);
  stage.show('b');
  for (let t = 0; t < 4.1; t += DT) stage.step(DT, [], 0, () => running);
  assert.equal(stage.takes.at(-1)!.effect, 'b');
});

test('an effect that cannot run leaves on what is on', () => {
  const { stage, step, failed } = rig();
  stage.show('a'); step([], 8);
  failed.add('b'); stage.show('b'); stage.choose('test:1', 'b'); step([object('test:1')], 3);
  assert.equal(stage.alone(), 'a'); assert.equal(stage.background, 'a'); assert.equal(stage.areas.size, 0);
});

test('hurried changes never jump, and end at the last one asked for', () => {
  const { stage, step, voices } = rig(), names = ['a', 'b', 'c', 'd', 'e', 'f', 'g'], random = seeded(5);
  stage.show('a'); step([], 8);
  let before = weights(stage), last = 'a';
  for (let f = 0; f < 60 * 60; f++) {
    if (random() < .03) { last = names[Math.floor(random() * names.length)]; stage.show(last); }
    step();
    const now = weights(stage);
    let sum = 0;
    for (const e of new Set([...before.keys(), ...now.keys()])) assert.ok(Math.abs((now.get(e) ?? 0) - (before.get(e) ?? 0)) < 3 * DT / P.seconds.value + 1e-6, `${e} jumped`);
    for (const x of now.values()) sum += x;
    assert.ok(Math.abs(sum - 1) < 1e-9);
    assert.ok(stage.takes.length <= MAX_TAKES && voices.size <= SLOTS);
    before = now;
  }
  step([], 3 * P.seconds.value + 9);
  assert.equal(stage.alone(), last);
});

test('objects that come, go and change effect at random: nothing jumps, nothing gets stuck', () => {
  const { stage, step, voices } = rig(), random = seeded(9), names = ['a', 'b', 'c', 'd', 'e', 'f'], objects = new Map<string, TrackedObject>();
  stage.show('a');
  let old = new Map<object, { strength: number; radius: number; shares: Map<string, number> }>();
  for (let f = 0; f < 60 * 120; f++) {
    if (random() < .03) { const k = `test:${Math.floor(random() * 30)}`; if (objects.has(k)) objects.delete(k); else if (objects.size < 16) objects.set(k, object(k, random(), random())); }
    if (random() < .04) stage.choose(`test:${Math.floor(random() * 30)}`, random() < .3 ? null : names[Math.floor(random() * 6)]);
    if (random() < .003) stage.show(names[Math.floor(random() * 6)]);
    step([...objects.values()]);
    const now: typeof old = new Map();
    for (const a of stage.areas.values()) {       // by area, as one can pass to an object with a new number
      const shares = new Map(a.shares), sum = [...shares.values()].reduce((x, y) => x + y, 0), o = { ...stage.open(a), shares }, was = old.get(a);
      if (a.size > 0) assert.ok(Math.abs(sum - 1) < 1e-9, `shares add up to ${sum}`);
      const most = 2 * DT / Math.min(P.arrive.value, P.leave.value);
      assert.ok(Math.abs(o.strength - (was?.strength ?? 0)) < most, 'strength jumped');
      if (was && was.strength > 0) for (const e of new Set([...shares.keys(), ...was.shares.keys()])) assert.ok(Math.abs((shares.get(e) ?? 0) - (was.shares.get(e) ?? 0)) < most, 'shares jumped');
      now.set(a, o);
    }
    for (const [key, was] of old) if (!now.has(key)) assert.ok(was.strength < .01, 'an area vanished');
    assert.ok(stage.areas.size <= MAX_AREAS && voices.size <= SLOTS);
    old = now;
  }
  step([...objects.values()], 40);
  for (const [key, o] of objects) if (stage.chosenFor(key)) assert.equal(stage.areas.get(key)!.target, stage.chosenFor(key), `${o.key} is stuck`);
});

test('at most four different effects round objects', () => {
  const stage = new Stage<string>();
  for (let i = 0; i < MAX_OWN; i++) assert.ok(stage.choose(`test:${i}`, String(i)));
  assert.equal(stage.choose('test:9', 'x'), false);
  assert.ok(stage.choose('test:9', '0'));
  assert.ok(stage.choose('test:1', 'x'), 'it frees its old one');
});

test('by itself every object gets another effect than its neighbours and the background', () => {
  const { stage, step, voices } = rig(), objects = ['1', '2', '3', '4'].map((k, i) => object(`object:${k}`, .2 + i * .2));
  stage.show('a'); stage.auto = ['a', 'b', 'c', 'd', 'e']; step(objects.slice(0, 2), 12);
  const first = objects.slice(0, 2).map(o => stage.ownOf(o.key));
  assert.equal(new Set(['a', ...first]).size, 3);
  step(objects, 6);
  assert.deepEqual(objects.slice(0, 2).map(o => stage.ownOf(o.key)), first, 'those already there keep theirs');
  assert.ok(objects.every(o => stage.ownOf(o.key)) && voices.size <= P.atOnce.value);
  stage.show(first[0]!); step(objects, 20);
  assert.ok(objects.every(o => stage.ownOf(o.key) !== first[0]), 'none blends into the new background');
  stage.auto = null; step(objects, 6);
  assert.equal(stage.areas.size, 0);
});

test('a lost object keeps its area for a moment, also under a new number', () => {
  const { stage, step } = rig(), o = object('object:1', .3);
  stage.show('a'); stage.auto = ['b', 'c']; step([o], 12);
  const effect = stage.ownOf('object:1');
  step([], P.hold.value * .8);
  assert.equal(stage.areas.get('object:1')!.size, 1);
  step([object('object:7', .31)]);
  assert.deepEqual([...stage.areas.keys()], ['object:7']);
  assert.equal(stage.areas.get('object:7')!.size, 1);
  assert.equal(stage.ownOf('object:7'), effect);
  step([], P.hold.value + P.leave.value + .2);
  assert.equal(stage.areas.size, 0);
});

test('effects notice their own objects; the background notices all', () => {
  const { stage, step } = rig(), objects = [object('test:1', .2), object('test:2', .8)];
  stage.show('a'); stage.choose('test:1', 'b'); step(objects, 12);
  assert.deepEqual(['test:1', 'test:2'].map(k => stage.feels('b', k)), [1, 0]);
  assert.deepEqual(['test:1', 'test:2'].map(k => stage.feels('a', k)), [P.behind.value, 1]);
  const r = stage.extent('b')!, far = .04 * 3840 * P.areaSize.value;
  assert.ok(r.x0 <= .2 * 3840 - far && r.x1 >= .2 * 3840 + far && r.x1 < .5 * 3840);
});

test('reach covers the furthest corner', () => {
  assert.ok(reachOf([{ x: 0, y: 0 }]) >= Math.hypot(3840, 2160));
  assert.ok(reachOf([{ x: 1920, y: 1080 }]) >= Math.hypot(1920, 1080));
});

test('another effect lowers the quality at once, only if it would go over the limit', () => {
  assert.equal(makeRoom(1, 2, 1, 2), 1);
  assert.ok(Math.abs(makeRoom(1, 4, 1, 2) - LIMIT_MS / 8) < 1e-9);
  assert.equal(makeRoom(1, 0, 0, 1), 1);
});
