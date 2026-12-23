// Goes through every effect in headless Chrome, changing from each to the next, and looks at every frame for
// what a viewer would call a glitch. About a minute. The page has to run (macOS):
//   node tools/transitions.mjs [URL] [NAME,NAME,...]
// It reports, for each change: the largest step in brightness (0-255) between two frames, how much of that was a
// jolt, one frame unlike its neighbours; frames darker than both effects; and the longest frame. The music is paused, as a kick is a step too.
// Before that it checks that a picture through the mixer is the same as straight from the effect, and after it
// come ten hurried seconds: moving objects with their own effects, and a new background every 0.7 s.
import { spawn } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';

const [url = 'http://localhost:9110', only = ''] = process.argv.slice(2), profile = mkdtempSync(`${tmpdir()}/shot-`);
const chrome = spawn('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  ['--headless=new', '--no-first-run', '--autoplay-policy=no-user-gesture-required', '--mute-audio', `--user-data-dir=${profile}`, '--remote-debugging-port=0', 'about:blank']);
const clean = async () => {
  const gone = new Promise(done => { chrome.once('exit', done); setTimeout(done, 3000); });
  chrome.kill(); await gone;
  rmSync(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
};
for (const signal of ['SIGINT', 'SIGTERM', 'SIGHUP']) process.on(signal, () => void clean().then(() => process.exit(1)));

/** Runs in the page. */
async function check(only) {
  const { debug } = window, { stage, params, use } = debug, wait = ms => new Promise(done => setTimeout(done, ms));
  const small = Object.assign(document.createElement('canvas'), { width: 48, height: 27 }).getContext('2d', { willReadFrequently: true });
  const view = document.getElementById('view'), frames = [];
  const look = () => { small.drawImage(view, 0, 0, 48, 27); return small.getImageData(0, 0, 48, 27).data; };
  let last = performance.now(), on = true;
  const watch = now => {
    if (!on) return;
    requestAnimationFrame(watch);
    const d = look(); let sum = 0;
    for (let i = 0; i < d.length; i += 4) sum += d[i] + d[i + 1] + d[i + 2];
    frames.push({ n: frames.length, light: sum / (48 * 27 * 3), ms: now - last, mixed: stage.takes.length > 1 }); last = now;
  };
  const until = async (ok, ms = 9000) => { const end = performance.now() + ms; while (!ok() && performance.now() < end) await wait(16); return ok(); };
  // the most a frame differs from the last one: `step`, and `jolt`, how much of that its neighbours don't share.
  // A fade is steep but even; a glitch is one frame on its own. For a late frame, as if it had been on time
  const measure = f => {
    const d = f.slice(1).map((x, i) => x.n === f[i].n + 1 ? Math.abs(x.light - f[i].light) / Math.max(1, x.ms / 16.7) : 0);
    return { step: Math.max(0, ...d), jolt: Math.max(0, ...d.slice(1, -1).map((x, i) => x - Math.max(d[i], d[i + 2]))) };
  };
  const step = f => measure(f).step, jolt = f => +measure(f).jolt.toFixed(2);
  Object.assign(params.seconds, { value: 1.2 }); Object.assign(params.warmUp, { value: 0.35 }); Object.assign(params.onBeat, { value: 0 });
  const names = debug.effects.map(e => e.name).filter(n => !only || only.split(',').includes(n)), rows = [];

  while (!debug.rehearsed()) await wait(50);
  await debug.rehearsed();

  // the same frozen moment, straight and through the mixer
  const press = key => document.body.dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true }));
  press(' ');
  use('ferrofluid'); await until(() => stage.alone()?.name === 'ferrofluid'); await wait(800);
  debug.freeze(); await wait(300);
  const full = async () => { const c = new OffscreenCanvas(view.width, view.height).getContext('2d', { willReadFrequently: true }); await new Promise(done => requestAnimationFrame(() => { c.drawImage(view, 0, 0); done(); })); return c.getImageData(0, 0, view.width, view.height).data; };
  const straight = await full(), alone = stage.alone.bind(stage);
  stage.alone = () => null; await wait(200);
  const mixed = await full();
  delete stage.alone; if (stage.alone() !== alone()) throw new Error('could not undo');
  let differ = 0; for (let i = 0; i < straight.length; i++) differ = Math.max(differ, Math.abs(straight[i] - mixed[i]));
  debug.freeze();

  use(names.at(-1)); await until(() => stage.alone()?.name === names.at(-1)); await wait(500);
  requestAnimationFrame(watch);
  let before = null;
  for (const name of names) {
    const from = stage.background.name, start = frames.length;
    if (name === from) continue;
    use(name);
    const arrived = await until(() => stage.alone()?.name === name);
    const change = frames.slice(start); await wait(300);
    const after = frames.slice(start + change.length);
    const alone = change.filter(f => !f.mixed), during = change.filter(f => f.mixed);
    const calm = Math.max(step(alone), step(after), before ? step(before) : 0);
    const darkest = Math.min(...during.map(f => f.light)), ends = Math.min(...alone.map(f => f.light), ...after.map(f => f.light));
    rows.push({ from, to: name, arrived, step: +step(during).toFixed(2), jolt: jolt(during), alone: +calm.toFixed(2), darkest: +darkest.toFixed(1), ends: +ends.toFixed(1), longest: Math.round(Math.max(...change.slice(1).map(f => f.ms))), frames: during.length });
    before = after;
  }
  // everything at once
  const start = frames.length;
  press('d'); press('o');
  params.arrive.value = params.leave.value = 0.8;
  let most = 0;
  for (let i = 0; i < 14; i++) { use(names[(i * 7 + 3) % names.length]); await wait(700); most = Math.max(most, stage.needed().size); }
  const hurried = frames.slice(start);
  rows.push({ from: 'all at once', to: `${most} effects`, arrived: true, step: +step(hurried).toFixed(2), jolt: jolt(hurried), alone: 0, darkest: +Math.min(...hurried.map(f => f.light)).toFixed(1), ends: Math.min(...rows.map(r => r.ends)), longest: Math.round(Math.max(...hurried.slice(1).map(f => f.ms))), frames: hurried.length });
  on = false;
  return { differ, rows };
}

let errors = 0;
try {
  const port = await new Promise(done => { let s = ''; chrome.stderr.on('data', d => { s += d; const m = s.match(/127\.0\.0\.1:(\d+)\/devtools/); if (m) done(m[1]); }); });
  const page = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find(p => p.type === 'page');
  const ws = new WebSocket(page.webSocketDebuggerUrl), waiting = new Map();
  await new Promise(done => { ws.onopen = done; });
  let id = 0;
  const send = (method, params = {}) => new Promise(done => { waiting.set(++id, done); ws.send(JSON.stringify({ id, method, params })); });
  ws.onmessage = e => {
    const m = JSON.parse(e.data);
    if (m.id) { waiting.get(m.id)?.(m.result); waiting.delete(m.id); return; }
    const bad = m.method === 'Runtime.exceptionThrown' ? m.params.exceptionDetails.exception?.description
      : m.method === 'Runtime.consoleAPICalled' && m.params.type === 'error' ? m.params.args.map(a => a.value ?? a.description).join(' ') : null;
    if (bad && ++errors <= 3) console.error('PAGE ERROR', bad);
  };
  await send('Runtime.enable'); await send('Page.enable');
  await send('Emulation.setDeviceMetricsOverride', { width: 1920, height: 1080, deviceScaleFactor: 1, mobile: false });
  await send('Page.navigate', { url: `${url}/?clean&music=beat&effect=ferrofluid` });
  await new Promise(done => setTimeout(done, 1500));
  const { result, exceptionDetails } = await send('Runtime.evaluate', { expression: `(${check})(${JSON.stringify(only)})`, awaitPromise: true, returnByValue: true });
  if (exceptionDetails) throw new Error(exceptionDetails.exception?.description ?? exceptionDetails.text);
  const { differ, rows } = result.value;
  for (const r of rows) {
    const wrong = [!r.arrived && 'never arrived', r.jolt > 1.5 && 'jump', r.darkest < r.ends * 0.7 - 0.5 && 'dark', r.longest > 60 && 'stall'].filter(Boolean);
    if (wrong.length) errors++;
    r.verdict = wrong.join(', ') || 'ok';
  }
  console.table(rows);
  console.log(`through the mixer or straight: largest difference ${differ} of 255`);
  if (differ > 1) errors++;
  console.log(errors ? `${errors} to look at` : 'no glitches found');
} catch (e) { errors++; console.error(e); } finally { await clean(); }
process.exit(errors ? 1 : 0);
