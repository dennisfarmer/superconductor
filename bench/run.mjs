// node run.mjs: runs bench.html in headless Chrome and prints the results (macOS)
import { spawn } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
const html = readFileSync(new URL('./bench.html', import.meta.url));
const srv = createServer((_, r) => r.setHeader('content-type', 'text/html').end(html)).listen(0, '127.0.0.1');
await new Promise(r => srv.on('listening', r));
const dir = mkdtempSync(tmpdir() + '/scbench-');
const c = spawn('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', ['--headless=new', '--enable-gpu', '--no-first-run', `--user-data-dir=${dir}`, '--remote-debugging-port=0', `http://127.0.0.1:${srv.address().port}/`]);
const port = await new Promise(r => { let s = ''; c.stderr.on('data', d => { s += d; const m = s.match(/127\.0\.0\.1:(\d+)\/devtools/); if (m) r(m[1]); }); });
let ok = false;
try {
  let page; while (!page) { page = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find(p => p.type === 'page'); }
  const ws = new WebSocket(page.webSocketDebuggerUrl); await new Promise(r => ws.onopen = r);
  let id = 0; const ev = x => new Promise(r => { const i = ++id; const f = m => { const d = JSON.parse(m.data); if (d.id === i) { ws.removeEventListener('message', f); r(d.result?.result?.value); } }; ws.addEventListener('message', f); ws.send(JSON.stringify({ id: i, method: 'Runtime.evaluate', params: { expression: x, returnByValue: true } })); });
  ws.addEventListener('message', m => { const d = JSON.parse(m.data); if (d.method === 'Runtime.exceptionThrown') console.error(d.params.exceptionDetails.exception?.description); });
  ws.send(JSON.stringify({ id: ++id, method: 'Runtime.enable' }));
  for (let t = 0; t < 180; t++) { await new Promise(r => setTimeout(r, 500)); const x = await ev('window.result && JSON.stringify(window.result)'); if (x) { const { out, ...info } = JSON.parse(x); console.log(info); for (const r of out) console.log(r.ms === undefined ? r.name : `${r.ms.toFixed(3).padStart(7)}  (${r.min}-${r.max})  ${r.name}`); ok = true; break; } }
  if (!ok) console.error('timed out; page says:', await ev('document.body.innerText'));
} finally {
  const gone = new Promise(r => { c.once('exit', r); setTimeout(r, 3000); });
  c.kill(); srv.close(); await gone;
  rmSync(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
}
process.exit(ok ? 0 : 1);
