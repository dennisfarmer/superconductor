/** Address options: ?effect=name, ?tracking=ws://host:port/path, ?demo (moving stand-in objects), ?clean (no text). */
import { LIMIT_MS, nextCount, TARGET_MS } from './core/budget.ts';
import { Engine } from './core/engine.ts';
import { IDENTITY, solve } from './core/mapping.ts';
import type { Mapping, Point } from './core/mapping.ts';
import { Objects, Tracking } from './core/objects.ts';
import type { Sighting } from './core/objects.ts';
import { closeMenu, openMenu } from './core/menu.ts';
import type { Item } from './core/menu.ts';
import { TestPoints } from './core/points.ts';
import { FakeMusic } from './core/signals.ts';
import { EFFECTS } from './effects/index.ts';

const options = new URLSearchParams(location.search);
const el = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const canvas = el<HTMLCanvasElement>('view'), hud = el('hud'), panel = el('panel'), guide = el('guide');
const stored = (key: string) => localStorage.getItem(key);
const effect = EFFECTS.find(e => e.name === (options.get('effect') ?? stored('effect'))) ?? EFFECTS[0];
const music = new FakeMusic(), objects = new Objects();
const tracking = new Tracking(objects, options.get('tracking') ?? 'ws://localhost:9100/ws/tracking');
let demo = options.has('demo');

// ---- camera to screen: put an object on each of four marks
const MARKS: Point[] = [{ x: 0.15, y: 0.15 }, { x: 0.85, y: 0.15 }, { x: 0.85, y: 0.85 }, { x: 0.15, y: 0.85 }];
let captured: Point[] | null = null;
let note = '';
try { tracking.mapping = JSON.parse(localStorage.getItem('mapping') ?? '') as Mapping; } catch { /* not calibrated yet */ }

function calibrate(key: string) {
  if (key === 'c') { captured = captured ? null : []; note = ''; }
  else if (key === 'x' && captured) { captured = null; tracking.mapping = IDENTITY; localStorage.removeItem('mapping'); }
  else if (key === ' ' && captured) {
    if (tracking.raw.length !== 1) { note = `the camera must see exactly one object (it sees ${tracking.raw.length})`; return; }
    captured.push({ x: tracking.raw[0].x, y: tracking.raw[0].y });
    note = '';
    if (captured.length === 4) {
      const m = solve(captured, MARKS);
      if (m) { tracking.mapping = m; localStorage.setItem('mapping', JSON.stringify(m)); captured = null; }
      else { captured = []; note = 'those four positions are in a line; start again'; }
    }
  }
}

function drawGuide() {
  guide.hidden = !captured;
  if (!captured) return;
  const m = MARKS[captured.length];
  guide.innerHTML = `<div style="position:fixed;left:${m.x * 100}%;top:${m.y * 100}%;width:120px;height:120px;margin:-62px;border:2px solid #fff;border-radius:50%"></div>`;
  const text = document.createElement('div');
  text.textContent = `Put one object in the circle, then press space (${captured.length + 1} of 4)\nc: cancel   x: forget the calibration\n${note}`;
  guide.append(text);
}

// ---- sliders
for (const [name, p] of Object.entries(effect.params)) {
  const row = document.createElement('label'), slider = document.createElement('input'), value = document.createElement('span');
  Object.assign(slider, { type: 'range', min: p.min, max: p.max, step: (p.max - p.min) / 200, value: p.value });
  value.textContent = String(p.value);
  slider.oninput = () => { p.value = +slider.value; value.textContent = String(+p.value.toPrecision(3)); };
  row.append(name, slider, value);
  panel.append(row);
}

// ---- what is on show; right-click or the keys change it, and it is remembered
const shown = { text: !options.has('clean') && stored('hide text') === null, circles: !options.has('clean') && stored('hide circles') === null };
function show(what: 'text' | 'circles', on: boolean) {
  shown[what] = on;
  if (on) localStorage.removeItem(`hide ${what}`); else localStorage.setItem(`hide ${what}`, '1');
  applyShown();
}
function applyShown() { hud.hidden = !shown.text; el('points').classList.toggle('bare', !shown.circles); }
applyShown();

function use(name: string) {
  localStorage.setItem('effect', name);
  const url = new URL(location.href);
  url.searchParams.delete('effect');
  history.replaceState(null, '', url);
  location.reload();
}
const setDemo = (on: boolean) => { demo = on; if (!on) objects.update('demo', [], 1); };
const fullScreen = () => void (document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen());

const backgroundMenu = (): Item[] => [
  { heading: 'effect' },
  ...EFFECTS.map((e, i) => ({ label: e.name, keys: String(i + 1), checked: e === effect, run: () => use(e.name) })),
  { heading: 'show' },
  { label: 'debug text', keys: 'H', checked: shown.text, run: () => show('text', !shown.text) },
  { label: 'circles', keys: 'R', checked: shown.circles, run: () => show('circles', !shown.circles) },
  { label: 'sliders', keys: 'P', checked: !panel.hidden, run: () => { panel.hidden = !panel.hidden; } },
  { label: 'demo objects', keys: 'D', checked: demo, run: () => setDemo(!demo) },
  { label: 'full screen', keys: 'F', checked: !!document.fullscreenElement, run: fullScreen },
  { heading: 'circles' },
  { label: 'add', keys: 'click' },
  { label: 'move', keys: 'drag' },
  { label: 'resize', keys: 'scroll' },
  { label: 'remove, or change role', keys: 'right-click it' },
  { label: 'remove all', keys: 'backspace', run: () => points.clear() },
  { heading: 'more' },
  { label: 'match camera to screen', keys: 'C', run: () => calibrate('c') },
  { label: 'this menu', keys: 'M, right-click' },
];
const points = new TestPoints(el('points'), effect.roles, backgroundMenu);

addEventListener('keydown', e => {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.key === 'Escape') closeMenu();
  else if (e.key === 'm') { if (!closeMenu()) openMenu(innerWidth / 2 - 130, innerHeight / 4, backgroundMenu()); }
  else if (e.key === 'p') panel.hidden = !panel.hidden;
  else if (e.key === 'h') show('text', !shown.text);
  else if (e.key === 'r') show('circles', !shown.circles);
  else if (e.key === 'd') setDemo(!demo);
  else if (e.key === 'f') fullScreen();
  else if (e.key === 'Backspace') points.clear();
  else if (EFFECTS[+e.key - 1]) use(EFFECTS[+e.key - 1].name);
  else calibrate(e.key);
});

function demoObjects(t: number): Sighting[] {
  return [
    { key: 'a', x: 0.5 + 0.3 * Math.sin(t * 0.5), y: 0.5 + 0.25 * Math.sin(t * 0.83), radius: 0.045, color: [1, 0.55, 0.2], seen: true },
    { key: 'b', x: 0.5 + 0.33 * Math.cos(t * 0.37 + 2), y: 0.5 + 0.28 * Math.sin(t * 0.61 + 1), radius: 0.035, color: [0.2, 1, 0.75], seen: true },
  ];
}

async function start() {
  const engine = await Engine.create(canvas, effect);
  let size = '', last = performance.now(), fps = 60, checked = 0;
  let running = true;
  void engine.lost.then(info => { running = false; console.warn('GPU connection lost, starting again:', info.message); setTimeout(() => void start().catch(fail), 1000); });
  const frame = (now: number) => {
    if (!running) return;
    requestAnimationFrame(frame);
    const dt = Math.min(0.1, (now - last) / 1000), t = now / 1000;
    last = now;
    if (dt > 0) fps += (1 / dt - fps) * 0.05;
    const w = Math.round(innerWidth * devicePixelRatio), h = Math.round(innerHeight * devicePixelRatio);
    if (size !== `${w}x${h}`) { size = `${w}x${h}`; canvas.width = w; canvas.height = h; engine.resize(w, h); }
    if (demo) objects.update('demo', demoObjects(t), dt);
    points.send(objects, dt);
    objects.step(dt);
    if (now - checked > 500) {
      checked = now;
      engine.setQuality(nextCount(engine.quality, 1, engine.gpuMs));
      drawGuide();
      hud.textContent = `${effect.name}  ${size}  ${fps.toFixed(0)} fps
GPU ${engine.gpuMs ? engine.gpuMs.toFixed(1) : '?'} ms (aim ${TARGET_MS}, limit ${LIMIT_MS})  quality ${(engine.quality * 100).toFixed(0)}%
${music.name}  tracking ${tracking.connected ? `${tracking.rate.toFixed(0)}/s, ${tracking.raw.length} objects` : 'not connected'}${demo ? '  demo objects' : ''}

click         add a circle        r  circles on/off
drag          move it             h  this text on/off
scroll        resize it           p  sliders
right-click   remove it, or       d  demo objects
              change its role     c  match camera to screen
right-click   menu (or m)         f  full screen
 elsewhere                        backspace  remove all circles
${EFFECTS.map((e, i) => `${i + 1}  ${e.name}`).join('     ')}`;
    }
    engine.render(t, dt, music.read(t, dt), objects.visible());
  };
  requestAnimationFrame(frame);
}
const fail = (e: unknown) => { console.error(e); hud.hidden = false; hud.textContent = String(e); };
start().catch(fail);
