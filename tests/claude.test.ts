import assert from 'node:assert/strict';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { after, test } from 'node:test';
import { briefOf, message, readAnswer } from '../src/fluxdesigner/brief.ts';
import { singingSand } from '../src/effects/singing-sand.ts';
import { ink } from '../src/effects/ink.ts';
import { until, usedNow } from '../src/fluxdesigner/usage.ts';
import { Chat } from '../tools/claude-chat.ts';

const folder = mkdtempSync(join(tmpdir(), 'fluxdesigner-')), TOKEN = 'sk-ant-oat01-not-a-real-one';
after(() => rmSync(folder, { recursive: true, force: true }));
const chat = (more = {}) => { writeFileSync(join(folder, 'ai-music-lab-claude-token'), `${TOKEN}\n`); return new Chat('the brief', { folder, command: [process.execPath, join(import.meta.dirname, 'fake-claude.mjs')], patience: 5000, idle: 60_000, ...more }); };
const ask = async (c: Chat, text: string, model = 'sonnet') => JSON.parse((await c.ask(text, model)).text) as { pid: number; resumed: string | null; seen: string[]; args: string[]; env: string[]; config: string };

test('messages share one process, and tokens are counted', async () => {
  const c = chat();
  try {
    const a = await ask(c, 'one'), b = await ask(c, 'two');
    assert.equal(a.pid, b.pid); assert.deepEqual(b.seen, ['one', 'two']);
    const { fresh, cached, written } = await c.ask('three', 'sonnet'); assert.deepEqual([fresh, cached, written], [12, 100, 7]);
  } finally { c.stop(); }
});

test('it gets the token, no tools, and nothing of the login or keys here', async () => {
  process.env.ANTHROPIC_API_KEY = 'someone elses'; process.env.ANTHROPIC_AUTH_TOKEN = 'x';
  const c = chat();
  try {
    const { env, args, config } = await ask(c, 'hello');
    assert.deepEqual(env.filter(k => /^(ANTHROPIC|CLAUDE)/.test(k)).sort(), ['CLAUDE_CODE_OAUTH_TOKEN', 'CLAUDE_CONFIG_DIR']);
    assert.equal(config, join(folder, 'claude')); assert.equal(args[args.indexOf('--tools') + 1], ''); assert.ok(!args.join().includes(TOKEN));
  } finally { c.stop(); delete process.env.ANTHROPIC_API_KEY; delete process.env.ANTHROPIC_AUTH_TOKEN; }
});

test('after it stops, hangs or breaks, the next message resumes the conversation', async () => {
  const c = chat({ patience: 700 });
  try {
    const first = await ask(c, 'one');
    c.stop(); const second = await ask(c, 'two'); assert.equal(second.resumed, `s${first.pid}`);
    await assert.rejects(c.ask('hang', 'sonnet'), /too long/); assert.equal((await ask(c, 'three')).resumed, `s${first.pid}`);
    await assert.rejects(c.ask('die', 'sonnet'), e => /stopped \(3\)/.test(String(e)) && !String(e).includes(TOKEN)); assert.equal((await ask(c, 'four')).resumed, `s${first.pid}`);
    await assert.rejects(c.ask('refuse', 'sonnet'), e => /limit reached/.test(String(e)) && !String(e).includes(TOKEN));
    const waiting = c.ask('hang', 'sonnet'); await assert.rejects(c.ask('impatient', 'sonnet'), /still answering/); c.stop(); await assert.rejects(waiting, /Stopped/);
  } finally { c.stop(); }
});

test('the limits come with every answer, also a refusal', async () => {
  const c = chat();
  try {
    assert.equal(c.limits, null); await ask(c, 'one');
    assert.deepEqual([c.limits!.fiveHour, c.limits!.week], [{ used: 0.13, resets: 1798092000 }, { used: 0.05, resets: 1798423200 }]);
    c.limits = { fiveHour: null, week: { used: 0.5, resets: 1 }, at: 0 };
    await assert.rejects(c.ask('refuse', 'sonnet')); assert.equal(c.limits.fiveHour!.used, 0.13); assert.equal(c.limits.week!.used, 0.5);      // one that isn't sent stays
  } finally { c.stop(); }
  assert.equal(usedNow({ used: 0.8, resets: 100 }, 99_000), 0.8); assert.equal(usedNow({ used: 0.8, resets: 100 }, 100_000), 0); assert.equal(usedNow(null, 0), null);
  assert.deepEqual([until(600, 0), until(9000, 0), until(100 * 3600, 0)], ['10 min', '2 h 30 min', '4 days 4 h']);
});

test('another model goes on with the same conversation', async () => {
  const c = chat(), used = (a: { args: string[] }) => a.args[a.args.indexOf('--model') + 1];
  try {
    const a = await ask(c, 'one'), b = await ask(c, 'two', 'opus'), again = await ask(c, 'three', 'opus');
    assert.deepEqual([used(a), used(b)], ['sonnet', 'opus']); assert.equal(b.resumed, `s${a.pid}`); assert.equal(again.pid, b.pid);
  } finally { c.stop(); }
});

test('without a token, or without claude, it says so', async () => {
  const c = chat(); rmSync(join(folder, 'ai-music-lab-claude-token'));
  await assert.rejects(c.ask('hello', 'sonnet'), /setup-token/);
  await assert.rejects(chat({ command: ['no-such-program'] }).ask('hello', 'sonnet'), /not installed/);
});

test('the brief names everything a look can use, and does not change with the sliders', () => {
  const before = briefOf(singingSand);
  const { width } = singingSand.params as Record<string, { value: number }>, was = width.value;
  width.value = 33; assert.equal(briefOf(singingSand), before); width.value = was;
  for (const k of [...Object.keys(singingSand.params), 'leap', 'figure', 'energy', 'snare']) assert.ok(before.includes(`- ${k}: `), k);
  assert.ok(briefOf(ink).includes('its own shader')); assert.ok(!before.includes('its own shader'));
  assert.match(message('more', { sliders: {}, connections: [], off: [] }, { energy: [0.2, 0.71] }), /energy 0\.20-0\.71[\s\S]*Request: more/);
});

test('answers are read, also with something round them, and mistakes are named', () => {
  const look = { sliders: { width: 12 }, connections: [{ when: 'kick', moves: 'leap', by: 1 }], off: [] };
  assert.deepEqual(readAnswer(singingSand, `\`\`\`json\n${JSON.stringify({ say: 'Thicker.', look })}\n\`\`\``), { say: 'Thicker.', look, problems: [] });
  assert.deepEqual(readAnswer(singingSand, '{"say":"It can\'t.","look":null}'), { say: "It can't.", look: null, problems: [] });
  assert.equal(readAnswer(singingSand, 'Sure!').problems.length, 1);
  assert.equal(readAnswer(singingSand, '{"say":"x","look":{"sliders":{"width":3}}}').look, null);
  assert.match(readAnswer(singingSand, '{"say":"x","look":{"connections":[{"when":"energy","moves":"leap","by":1}]}}').problems[0], /needs a moment/);
});
