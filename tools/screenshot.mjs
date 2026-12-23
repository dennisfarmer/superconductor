// Opens a page in headless Chrome at 4K, waits, prints shader and script errors and the debug
// text, and saves a picture. The way to check an effect without the TV (macOS):
//   npm run dev                                  # in another terminal
//   node tools/screenshot.mjs "http://localhost:9110/?effect=aquarium" out.png 8
//   node tools/screenshot.mjs URL out.png SECONDS '[{"x":0.3,"y":0.4,"radius":0.04,"role":1}]'
// It plays the test song, muted. Add &music=beat for the made-up beat, or &music=live for the local server.
// The last argument places test circles (role: place in the effect's `roles`).
import { spawn } from 'node:child_process';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';

const [url, out, seconds = '8', circles] = process.argv.slice(2);
if (!url || !out) { console.error('usage: node tools/screenshot.mjs URL OUT.png [SECONDS] [CIRCLES]'); process.exit(2); }
const profile = mkdtempSync(`${tmpdir()}/shot-`);
const chrome = spawn('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  ['--headless=new', '--no-first-run', '--autoplay-policy=no-user-gesture-required', '--mute-audio', `--user-data-dir=${profile}`, '--remote-debugging-port=0', 'about:blank']);
// each profile is about 40 MB, and a forgotten Chrome keeps the GPU busy: always clean up, also when stopped
const clean = async () => {
  const gone = new Promise(done => { chrome.once('exit', done); setTimeout(done, 3000); });
  chrome.kill(); await gone;
  rmSync(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
};
for (const signal of ['SIGINT', 'SIGTERM', 'SIGHUP']) process.on(signal, () => void clean().then(() => process.exit(1)));
let errors = 0;
try {
  const port = await new Promise(done => { let s = ''; chrome.stderr.on('data', d => { s += d; const m = s.match(/127\.0\.0\.1:(\d+)\/devtools/); if (m) done(m[1]); }); });
  const page = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find(p => p.type === 'page');
  const ws = new WebSocket(page.webSocketDebuggerUrl), waiting = new Map();
  await new Promise(done => { ws.onopen = done; });
  let id = 0;
  const send = (method, params = {}) => new Promise(done => { waiting.set(++id, done); ws.send(JSON.stringify({ id, method, params })); });
  const run = async expression => (await send('Runtime.evaluate', { expression, returnByValue: true })).result.value;
  const wait = ms => new Promise(done => setTimeout(done, ms));
  ws.onmessage = e => {
    const m = JSON.parse(e.data);
    if (m.id) { waiting.get(m.id)?.(m.result); waiting.delete(m.id); return; }
    const bad = m.method === 'Runtime.exceptionThrown' ? m.params.exceptionDetails.exception?.description
      : m.method === 'Runtime.consoleAPICalled' && m.params.type === 'error' ? m.params.args.map(a => a.value ?? a.description).join(' ') : null;
    if (bad && ++errors <= 3) console.error('PAGE ERROR', bad);   // the first is the cause; the rest repeat every frame
  };
  await send('Runtime.enable'); await send('Page.enable');
  await send('Emulation.setDeviceMetricsOverride', { width: 1920, height: 1080, deviceScaleFactor: 2, mobile: false });
  await send('Page.navigate', { url });
  if (circles) { await wait(800); await run(`localStorage.setItem('test points', ${JSON.stringify(circles)})`); await send('Page.navigate', { url }); }
  await wait(+seconds * 1000);
  console.log((await run(`document.getElementById('hud')?.textContent ?? ''`)).split('\n').slice(0, 4).join('\n'));
  writeFileSync(out, Buffer.from((await send('Page.captureScreenshot', { format: 'png' })).data, 'base64'));
} finally { await clean(); }
process.exit(errors ? 1 : 0);
