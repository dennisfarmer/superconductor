import assert from 'node:assert/strict';
import { test } from 'node:test';
import { nextCount } from '../src/engine/budget.ts';
import { apply, IDENTITY, solve } from '../src/engine/mapping.ts';
import { Objects, readOverlay } from '../src/engine/objects.ts';
import { nextPage, PAGE_SIZE, pageOf, thumbnail, withKeys } from '../src/engine/sets.ts';
import type { Overlay } from '../src/engine/objects.ts';

const close = (a: number, b: number, e = 1e-6) => assert.ok(Math.abs(a - b) < e, `${a} is not ${b}`);
const marks = [{ x: .15, y: .15 }, { x: .85, y: .15 }, { x: .85, y: .85 }, { x: .15, y: .85 }];

test('calibration recovers a tilted, mirrored camera', () => {
  const camera = [-0.8, 0.05, 0.9, 0.04, 0.7, 0.1, 0.1, 0.2, 1];    // screen to camera
  const m = solve(marks.map(p => apply(camera, p)), marks)!;
  for (const p of [{ x: .5, y: .5 }, { x: .02, y: .97 }]) { const q = apply(m, apply(camera, p)); close(q.x, p.x); close(q.y, p.y); }
});

test('calibration refuses points in a line', () => {
  assert.equal(solve([0, 1, 2, 3].map(i => ({ x: i / 4, y: i / 4 })), marks), null);
});

test('objects move smoothly between 15 Hz updates', () => {
  const o = new Objects(), speed = 0.3;
  let last = 0, worst = 0;
  for (let f = 0; f < 240; f++) {
    const x = 0.1 + speed * f / 60;
    if (f % 4 === 0) o.update('object', [{ key: '1', x, y: .5, radius: .05, color: [1, 1, 1], seen: true }], 4 / 60);
    o.step(1 / 60);
    const now = o.all.get('object:1')!;
    if (f > 120) { worst = Math.max(worst, Math.abs(now.x - last - speed / 60)); close(now.x, x + speed / 60, 0.01); }
    last = now.x;
  }
  assert.ok(worst < 0.25 * speed / 60, `uneven frame step ${worst}`);
});

test('a lost object stops, fades and goes; a hidden one stays', () => {
  const o = new Objects(), s = { key: '1', x: .5, y: .5, radius: .05, color: [1, 1, 1] as [number, number, number], seen: true };
  for (let i = 0; i < 30; i++) { o.update('object', [s], 1 / 15); o.step(1 / 15); }
  o.update('object', [{ ...s, seen: false }], 1 / 15);
  for (let i = 0; i < 120; i++) o.step(1 / 60);
  close(o.all.get('object:1')!.presence, 0.5, 0.01);
  o.update('object', [], 1 / 15);
  for (let i = 0; i < 120; i++) o.step(1 / 60);
  assert.equal(o.all.size, 0);
});

test('one source does not clear another', () => {
  const o = new Objects();
  o.update('mouse', [{ key: '0', x: .5, y: .5, radius: .05, color: [1, 1, 1], seen: true }], 1 / 60);
  o.update('object', [], 1 / 15);
  assert.equal(o.all.get('mouse:0')!.target, 1);
});

test('overlay boxes become screen positions, and hands keep their keys when their order changes', () => {
  const m: Overlay = { type: 'overlay', width: 960, height: 540, objects: [{ identity: 3, box: [432, 222, 528, 318], color: '#ff0000' }], hands: [[0, 0, 96, 96], [800, 400, 896, 496]] };
  const a = readOverlay(m, IDENTITY);
  close(a.objects[0].x, .5); close(a.objects[0].y, .5); close(a.objects[0].radius, .05, 1e-3);
  assert.deepEqual(a.objects[0].color, [1, 0, 0]);
  const b = readOverlay({ ...m, hands: [m.hands![1], m.hands![0]] }, IDENTITY, a.hands);
  assert.deepEqual(b.hands.map(h => h.key), ['1', '0']);
});

test('the budget cuts above the limit, waits in between, and recovers', () => {
  assert.equal(nextCount(1000, 1000, 5), 1000);
  assert.equal(nextCount(1000, 1000, 8), 850);
  assert.equal(nextCount(210, 1000, 50), 200);
  assert.equal(nextCount(500, 1000, 3), 525);
  assert.equal(nextCount(500, 1000, 0), 500);
});

test('collections of any size become pages of eight, wrap round, and miss none', async () => {
  const { PAGES, EFFECTS } = await import('../src/effects/index.ts');
  const big = withKeys([{ name: 'a', effects: Array.from({ length: 19 }, (_, i) => i) }, { name: 'x', effects: [90], extra: true }, { name: 'b', effects: [50, 51] }, { name: 'c', effects: [60, 61, 62, 63, 64, 65, 66, 67] }]);
  assert.deepEqual(big.map(p => [p.name, p.effects.length]), [['a 1/3', 8], ['a 2/3', 8], ['a 3/3', 3], ['b', 2], ['c', 8]]);
  assert.equal(pageOf([{ name: 'a', effects: Array.from({ length: 19 }, (_, i) => i) }], 17), 2);
  assert.equal(new Set(EFFECTS.map(e => e.name)).size, EFFECTS.length);
  const keyed = withKeys(PAGES), extras = PAGES.filter(p => p.extra).flatMap(p => p.effects);
  assert.equal(nextPage(keyed.length - 1, keyed.length), 0);
  assert.deepEqual(extras.map(e => e.name), ['rhythm_x', 'aquarium bright', 'ranger union']);
  assert.ok(keyed.every(p => p.effects.length <= PAGE_SIZE && !p.effects.some(e => extras.includes(e))));
  assert.equal(keyed.flatMap(p => p.effects).length + extras.length, EFFECTS.length);
  assert.equal(pageOf(PAGES, extras[0], 2), 2);
  assert.equal(pageOf(PAGES, PAGES[1].effects[0]), 1);
  assert.equal(thumbnail('rhythm_x'), '/thumbs/rhythm-x.jpg');
});

test('every object has a hue of its own, which never changes when others come or go', () => {
  const o = new Objects(), one = (key: string) => ({ key, x: .5, y: .5, radius: .05, color: [1, 1, 1] as [number, number, number], seen: true });
  const keys = ['a', 'b', 'c', 'd', 'e', 'f'], hue = (k: string) => o.all.get(`test:${k}`)!.hue;
  for (let n = 1; n <= keys.length; n++) {
    const before = keys.slice(0, n - 1).map(hue);
    o.update('test', keys.slice(0, n).map(one), 1 / 60); o.step(1 / 60);
    assert.deepEqual(keys.slice(0, n - 1).map(hue), before);
  }
  const hues = keys.map(hue).sort((a, b) => a - b);
  hues.forEach((h, i) => assert.ok(((hues[(i + 1) % 6] - h + 1) % 1) > 0.12, `too close: ${hues}`));
  const c = hue('c');
  for (let i = 0; i < 200; i++) { o.update('test', ['a', 'b', 'd'].map(one), 1 / 60); o.step(1 / 60); }
  assert.ok(!o.all.has('test:c'));
  o.update('test', ['a', 'b', 'c', 'd'].map(one), 1 / 60);
  assert.equal(hue('c'), c);
});
