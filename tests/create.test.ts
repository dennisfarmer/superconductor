import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { test } from 'node:test';
import { fieldsOf, wiringOf } from '../src/engine/connections.ts';
import type { Look } from '../src/engine/connections.ts';
import { applyChange, dataOf, effectOf, endLoops, guarded, keepable, partsOf, problemsIn } from '../src/engine/draft.ts';
import type { SceneEffect } from '../src/engine/effect.ts';
import { aquarium } from '../src/effects/aquarium.ts';
import { EFFECTS } from '../src/effects/index.ts';
import { ink } from '../src/effects/ink.ts';
import { mycelium } from '../src/effects/mycelium.ts';
import { singingSand } from '../src/effects/singing-sand.ts';
import { createBrief, createMessage, Draft, readCreated } from '../src/fluxdesigner/create.ts';
import { claude } from '../tools/claude-plugin.ts';
import type { Chat } from '../tools/claude-chat.ts';

const plain: Look = { sliders: {}, connections: [], off: [] };
const slider = { value: 1, min: 0, max: 2, from: 'nothing', about: 'More of it.' };
const sand = () => dataOf(singingSand);

test('every effect survives becoming a file, with its looks and starting values', () => {
  for (const e of EFFECTS) {
    const d = JSON.parse(JSON.stringify(keepable(e, wiringOf(e).look(), `${e.name} 2`, 7.26))), back = effectOf(d);
    assert.deepEqual(problemsIn(d), [], e.name);
    assert.deepEqual(fieldsOf(back), fieldsOf(e)); assert.deepEqual(partsOf(dataOf(back)), partsOf(dataOf(e))); assert.equal(back.gpuMs, 7.3);
    assert.deepEqual(wiringOf(back).look(), wiringOf(e).look(), e.name);
    if (e.kind === 'scene') assert.equal((back as SceneEffect).state.init(0).length, e.state.init(0).length);
  }
});

test('a change makes a new effect and leaves the old one alone', () => {
  const before = JSON.stringify(sand()), change = {
    edits: [{ part: 'wgsl', find: 'const CRACK_TIME = .5;', replace: 'const CRACK_TIME = $& .9;' }],
    params: { smoke: slider, tremble: null }, triggers: { puff: { label: 'smoke rises', about: 'A puff.' } }, settings: { count: 900_000 },
  };
  const { data, problems } = applyChange(sand(), change);
  assert.deepEqual(problems, []); assert.equal(JSON.stringify(sand()), before);
  assert.ok(partsOf(data).wgsl.includes('CRACK_TIME = $& .9;'));
  const e = effectOf(data, singingSand);
  assert.ok(fieldsOf(e).includes('puffAge') && !('tremble' in e.params) && e.kind === 'particles' && e.count === 900_000);
  assert.ok(!e.connections!.some(c => c.moves === 'tremble'));          // what moved it goes too
});

test('mistakes in a change are named', () => {
  const wrong = (change: object, d = sand()) => applyChange(d, change).problems.join('; ');
  assert.match(wrong({ edits: [{ part: 'wgsl', find: 'let ', replace: '' }] }), /exactly once/);
  assert.match(wrong({ edits: [{ part: 'look', find: 'x', replace: '' }] }), /no part "look"/);
  assert.match(wrong({ params: { 'two words': slider } }), /can't be a name/);
  assert.match(wrong({ params: { x: { ...slider, value: 3 } } }), /value between/);
  assert.match(wrong({ params: { leapAge: slider } }), /used twice/);
  assert.match(wrong({ params: Object.fromEntries(Array.from({ length: 60 }, (_, i) => [`x${i}`, slider])) }), /at most 64/);
  assert.match(wrong({ settings: { count: 1e9 } }), /count/); assert.match(wrong({ settings: { glow: 1 } }), /no setting/); assert.match(wrong({ code: '' }), /can't hold/);
  assert.match(wrong({ params: { fade: null } }, dataOf(ink)), /engine uses it/);
  assert.match(wrong({ layers: [] }), /only a scene/);
});

test('every loop in a draft ends, and the effects of the engine run as written', () => {
  const guard = ' rounds_ += 1u; if (rounds_ > 20000u) { break; }';
  assert.equal(endLoops('for (var i = f(1); i < 9; i++) { a(); } // for (x) {\nloop { while (x) { b(); } }'), `for (var i = f(1); i < 9; i++) {${guard} a(); } // for (x) {\nloop {${guard} while (x) {${guard} b(); } }`);
  assert.equal(guarded(ink), ink);
  const made = effectOf(sand(), singingSand); assert.ok(partsOf(dataOf(guarded(made))).wgsl.includes('rounds_') && !partsOf(dataOf(made)).wgsl.includes('rounds_'));
});

test('layers of a scene can be added, reordered and removed', () => {
  const d = dataOf(aquarium); assert.equal(d.kind, 'scene'); if (d.kind !== 'scene') return;
  const [first, ...others] = d.layers, { data, problems } = applyChange(d, { layers: [...others.map(l => ({ name: l.name })), { name: 'rain', instances: 10, vertices: 4, wgsl: 'x' }] });
  assert.deepEqual(problems, []); assert.deepEqual(Object.keys(partsOf(data)).slice(-1), ['layer rain']); assert.ok(!(`layer ${first.name}` in partsOf(data)));
  assert.equal(partsOf(data)[`layer ${others[0].name}`], others[0].wgsl);
  assert.match(applyChange(d, { layers: [{ name: 'rain' }] }).problems.join(), /needs a name and wgsl/);
});

test('answers in Create mode: a bad one is explained, and a look has to fit the new effect', () => {
  const read = (a: unknown, look = plain) => readCreated(typeof a === 'string' ? a : JSON.stringify(a), singingSand, look, singingSand, 'sand draft');
  const effect = { triggers: { puff: { label: 'smoke rises', about: 'A puff.' } } }, connections = [{ when: 'snare', moves: 'puff', by: 1 }];
  const good = read({ say: 'Smoke.', effect, look: { ...plain, connections } });
  assert.deepEqual(good.problems, []); assert.equal(good.effect!.name, 'sand draft'); assert.deepEqual(good.look!.connections, connections);
  assert.match(read({ say: 'x', effect: null, look: { ...plain, connections } }).problems[0], /has no "puff"/);
  assert.match(read('{"say":').problems[0], /not one JSON/); assert.equal(read('{}').problems.length, 1);
  assert.match(read({ say: 'x', look: { sliders: {} } }).problems[0], /whole look/);
  assert.deepEqual(read({ say: 'It is sand.', effect: null, look: null }).problems, []);
  // without a new look the old one stays, less what is gone
  assert.deepEqual(read({ say: 'x', effect: { params: { width: null } }, look: null }, { ...plain, sliders: { width: 5, shake: 9 } }).look!.sliders, { shake: 9 });
});

test('Claude gets the code only when it lacks it, and one brief for all versions', () => {
  for (const e of [singingSand, ink, aquarium, mycelium]) for (const part of Object.values(partsOf(dataOf(e)))) assert.ok(createMessage('more', e, plain, false, {}).includes(part.trim()), e.name);
  assert.ok(createMessage('more', singingSand, plain, true, {}).length < 400);
  assert.ok(createBrief('fluid').includes('fn drip') && !createBrief('fluid').includes('fn born'));
});

test('a draft comes back after a reload, on the version that was open', () => {
  const d = Draft.of(aquarium, plain), a = readCreated(JSON.stringify({ say: 'x', effect: { settings: { glow: 0.9 } }, look: null }), aquarium, plain, aquarium, 'aquarium draft');
  assert.equal(d.effect, aquarium);
  d.add({ data: a.data, look: a.look!, request: 'more glow', gpuMs: 9 }, a.effect); assert.equal(d.effect, a.effect);
  const back = new Draft(aquarium, JSON.parse(JSON.stringify(d.saved)));
  assert.equal(back.at, 1); assert.equal((back.effect as SceneEffect).look.glow, 0.9); assert.equal((back.effect as SceneEffect).state.init, aquarium.state.init);
  back.at = 0; assert.equal(back.effect, aquarium);
});

test('agents have conversations of their own, side by side', async () => {
  const made: { brief: string; stopped: number; finish: (() => void)[] }[] = [];
  let handle!: (req: unknown, res: unknown) => void;
  const plugin = claude(brief => {
    const c = { brief, stopped: 0, finish: [] as (() => void)[], limits: null, get busy() { return c.finish.length > 0; }, stop() { c.stopped++; }, ask: (text: string) => new Promise(done => c.finish.push(() => done({ text: `${brief}: ${text}` }))) };
    made.push(c); return c as unknown as Chat;
  });
  (plugin.configureServer as (s: unknown) => void)({ httpServer: new EventEmitter(), middlewares: { use: (_: string, f: typeof handle) => { handle = f; } } });
  const post = (url: string, body: object) => new Promise<{ status: number; text?: string; anew?: boolean }>(done => {
    const res = { statusCode: 0, setHeader() {}, end(s: string) { done({ status: res.statusCode, ...JSON.parse(s) }); } };
    handle({ url, method: 'POST', headers: { host: 'localhost', 'content-type': 'application/json' }, socket: { remoteAddress: '127.0.0.1' }, async *[Symbol.asyncIterator]() { yield JSON.stringify(body); } }, res);
  });
  const ask = (chat: string, brief = chat) => post('/ask', { chat, brief, text: 'hi', model: 'sonnet' }), settle = () => new Promise(done => setTimeout(done, 5));
  const a = ask('a'), b = ask('b'); await settle();
  assert.equal(made.length, 2); made[1].finish.pop()!(); assert.equal((await b).text, 'b: hi'); assert.equal(made[0].stopped, 0);
  made[0].finish.pop()!(); assert.equal((await a).anew, true);
  const again = ask('a'); await settle(); made[0].finish.pop()!(); assert.equal((await again).anew, false);
  await post('/stop', { chat: 'b' }); assert.deepEqual(made.map(c => c.stopped), [0, 1]);
  const other = ask('a', 'another mode'); await settle(); assert.equal(made.length, 3); made[2].finish.pop()!(); assert.equal((await other).anew, true); assert.equal(made[0].stopped, 1);
});
