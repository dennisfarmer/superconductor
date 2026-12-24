// Starts the page and opens it in a browser, on macOS, Windows and Linux. `make` runs this:
//   node tools/start.mjs PORT chrome|safari|"app name" [fluxdesigner]
//   node tools/start.mjs PORT stop
// Chrome gets a profile of its own (var/chrome), as only a Chrome started with the flag below plays sound
// before the first click, and one that is already open ignores flags.
import { execFileSync, spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { connect } from 'node:net';
import { join, resolve } from 'node:path';
import { createServer } from 'vite';

const [port = '9110', what = 'chrome', tool] = process.argv.slice(2), url = `http://localhost:${port}`;
// FluxDesigner opens with the one effect that it can change completely
const start = tool === 'fluxdesigner' ? `${url}/?fluxdesigner&effect=singing%20sand` : url;
const mac = process.platform === 'darwin', windows = process.platform === 'win32';

const ours = () => fetch(url).then(r => r.text()).then(t => t.includes('SuperConductor Graphics'), () => false);
const inUse = () => new Promise(done => { const s = connect(+port, 'localhost', () => { s.destroy(); done(true); }); s.on('error', () => done(false)); });
const run = (command, args) => new Promise(done => {
  const p = spawn(command, args, { detached: true, stdio: 'ignore' });
  p.on('error', () => done(false)); p.on('exit', code => done(code === 0));
  p.on('spawn', () => { p.unref(); setTimeout(() => done(true), 1500); });      // on Windows it is the browser itself, which stays
});

function chrome() {
  const places = mac ? ['/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', join(process.env.HOME ?? '', 'Applications/Google Chrome.app/Contents/MacOS/Google Chrome')]
    : windows ? ['ProgramFiles', 'ProgramFiles(x86)', 'LOCALAPPDATA'].flatMap(v => process.env[v] ? [join(process.env[v], 'Google/Chrome/Application/chrome.exe')] : [])
    : ['/usr/bin/google-chrome', '/usr/bin/chromium', '/usr/bin/chromium-browser'];
  return places.find(p => existsSync(p));
}

async function open() {
  const system = () => mac ? run('open', [start]) : windows ? run('explorer.exe', [start]) : run('xdg-open', [start]);
  let ok;
  if (what === 'chrome') {
    const app = chrome();
    if (!app) { console.log('Google Chrome was not found; using the default browser, which may want a click before it plays sound'); ok = await system(); }
    else ok = await run(app, [`--user-data-dir=${resolve('var/chrome')}`, '--autoplay-policy=no-user-gesture-required', '--no-first-run', '--no-default-browser-check', start]);
  } else if (mac) ok = await run('open', ['-a', what === 'safari' ? 'Safari' : what, start]);
  else { console.log(`"${what}" can only be opened by name on macOS`); ok = false; }
  if (!ok) console.log(`open ${start} yourself`);
}

/** Stops the page on this port, wherever it was started, and waits until the port is free. */
async function stop() {
  const out = windows ? execFileSync('netstat', ['-ano', '-p', 'TCP'], { encoding: 'utf8' }) + execFileSync('netstat', ['-ano', '-p', 'TCPv6'], { encoding: 'utf8' })
    : execFileSync('lsof', [`-tiTCP:${port}`, '-sTCP:LISTEN'], { encoding: 'utf8' });
  // a listening line has port 0 at the other end; the word LISTENING itself is translated
  const pids = windows ? out.split('\n').map(l => l.trim().split(/\s+/)).filter(c => c[1]?.endsWith(`:${port}`) && c[2]?.endsWith(':0')).map(c => c.at(-1)) : out.trim().split('\n');
  for (const pid of new Set(pids)) process.kill(+pid);
  for (let i = 0; i < 50 && await inUse(); i++) await new Promise(done => setTimeout(done, 100));
}

const running = await ours();
if (what === 'stop') {
  if (running) await stop();
  console.log(running ? 'stopped' : `not running on port ${port}`);
  process.exit();
}
// one that runs elsewhere is replaced, so that Ctrl+C here always stops the page
if (running) { console.log('already running elsewhere; restarting it here'); await stop(); }
if (await inUse()) { console.error(`port ${port} is used by something else; try make PORT=9200`); process.exit(1); }
const server = await createServer({ server: { port: +port, strictPort: true } });
for (const signal of ['SIGINT', 'SIGTERM', 'SIGHUP']) process.on(signal, () => { console.log('\nstopped'); process.exit(); });
await server.listen(); server.printUrls(); console.log('  Ctrl+C stops it');
await open();
