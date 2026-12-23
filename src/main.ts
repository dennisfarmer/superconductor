/** Address options: ?effect=name, ?tracking=ws://host:port/path, ?demo (moving stand-in objects), ?clean (no text),
 *  ?own (every object its own effect). */
import { LIMIT_MS, nextCount, TARGET_MS } from './core/budget.ts';
import { Engine } from './core/engine.ts';
import { IDENTITY, solve } from './core/mapping.ts';
import type { Mapping, Point } from './core/mapping.ts';
import { Objects, Tracking } from './core/objects.ts';
import type { Sighting } from './core/objects.ts';
import { LedPreview } from './core/led-preview.ts';
import { LED_COUNT } from './core/leds.ts';
import { closeMenu, openMenu } from './core/menu.ts';
import type { Item } from './core/menu.ts';
import type { Effect, Param } from './core/effect.ts';
import { Overview } from './core/overview.ts';
import { nextPage, pageOf, withKeys } from './core/sets.ts';
import { TestPoints } from './core/points.ts';
import { MAX_OWN, Stage, STAGE_PARAMS } from './core/stage.ts';
import { AudioFile } from './music/audio-file.ts';
import { MusicPanel } from './music/panel.ts';
import { PlayerBar } from './music/player-bar.ts';
import { FakeMusic } from './music/signals.ts';
import type { MusicSource } from './music/signals.ts';
import { SuperConductor } from './music/superconductor.ts';
import { EFFECTS, PAGES } from './effects/index.ts';

const options = new URLSearchParams(location.search);
const el = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const canvas = el<HTMLCanvasElement>('view'), hud = el('hud'), panel = el('panel'), guide = el('guide');
const stored = (key: string) => localStorage.getItem(key);
let effect = EFFECTS.find(e => e.name === (options.get('effect') ?? stored('effect'))) ?? EFFECTS[0];
const stage = new Stage<Effect>();
stage.show(effect);
const objects = new Objects();
const tracking = new Tracking(objects, options.get('tracking') ?? 'ws://localhost:9100/ws/tracking');
let demo = options.has('demo');

// ---- camera to screen: put an object on each of four marks
const MARKS: Point[] = [{ x: 0.15, y: 0.15 }, { x: 0.85, y: 0.15 }, { x: 0.85, y: 0.85 }, { x: 0.15, y: 0.85 }];
let captured: Point[] | null = null;
let note = '';
try { tracking.mapping = JSON.parse(localStorage.getItem('mapping') ?? '') as Mapping; } catch { /* not calibrated yet */ }

function calibrate(key: string) {
  if (key === 'c') showLeds(false);        // the marks need the whole screen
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

// ---- where the music comes from. Browsers only start sound after a click or a key, so it starts silent.
const TEST_SONG = '/reference/audio/test.m4a';
let music: MusicSource = new FakeMusic();
const playerBar = new PlayerBar(el('player'));
const musicPanel = new MusicPanel(el('music'), () => music instanceof SuperConductor ? music : null);
function listen(make: () => MusicSource) { music.stop(); music = make(); el('music').hidden = !(music instanceof SuperConductor); }
const playMadeUp = () => listen(() => new FakeMusic());
const playFile = () => listen(() => new AudioFile('audio file', fetch(TEST_SONG).then(r => {
  if (!r.ok || r.headers.get('content-type')?.includes('html')) throw new Error(`no ${TEST_SONG}; drop an audio file on the page instead`);
  return r.arrayBuffer();
})));
const playLive = () => { listen(() => new SuperConductor(options.get('server') ?? undefined)); musicPanel.sendAll(); };
addEventListener('dragover', e => e.preventDefault());
addEventListener('drop', e => { e.preventDefault(); const f = e.dataTransfer?.files[0]; if (f) listen(() => new AudioFile(f.name, f.arrayBuffer())); });
if (options.get('music') === 'file') playFile();
if (options.get('music') === 'live') playLive();

// ---- sliders
/** Every slider as the effects define it, noted before anything moves. */
const DEFAULTS = new Map([...EFFECTS.map(e => e.params), STAGE_PARAMS].flatMap(p => Object.values<Param>(p)).map(p => [p, p.value]));
let sections = '';

function drawSliders() {
  // of every effect on the screen, the background first, then those that belong to all
  const own = [...stage.areas.values()].flatMap(a => a.want && a.want !== effect ? [a.want] : []);
  const groups: [string, Record<string, Param>][] = [[effect.name, effect.params], ...[...new Set(own)].map(e => [`${e.name} (circles)`, e.params] as [string, Record<string, Param>]), ['changes and circles with their own effect', STAGE_PARAMS]];
  const params = groups.flatMap(([, p]) => Object.entries(p)), reset = document.createElement('button');
  const changed = () => { reset.disabled = params.every(([, p]) => p.value === DEFAULTS.get(p)); };
  reset.textContent = 'reset to defaults';
  reset.onclick = () => { for (const [, p] of params) p.value = DEFAULTS.get(p)!; drawSliders(); };
  const slider_ = ([name, p]: [string, Param]) => {
    const row = document.createElement('label'), slider = document.createElement('input'), value = document.createElement('span');
    Object.assign(slider, { type: 'range', min: p.min, max: p.max, step: (p.max - p.min) / 200, value: p.value });
    value.textContent = String(+p.value.toPrecision(3));
    slider.oninput = () => { p.value = +slider.value; value.textContent = String(+p.value.toPrecision(3)); changed(); };
    const about = document.createElement('small'), from = document.createElement('i');
    from.textContent = `${/^(nothing|slow random)/.test(p.from) ? '' : '♪ '}${p.from}`.replace(/^♪ (?=.*circles)/, '● ');
    about.append(from, ` ${p.about}`);
    row.append(name.replace(/[A-Z]/g, c => ` ${c.toLowerCase()}`), slider, value, about);
    return row;
  };
  panel.replaceChildren(...groups.flatMap(([name, p]) => { const h = document.createElement('h3'); h.textContent = name; return [h, ...Object.entries(p).map(slider_)]; }), reset);
  changed();
  sections = groups.map(([name]) => name).join();
}
/** Draws them again if other effects are on the screen now. */
function checkSliders() {
  const own = [...new Set([...stage.areas.values()].flatMap(a => a.want && a.want !== effect ? [a.want] : []))];
  if (!panel.hidden && sections !== [effect.name, ...own.map(e => `${e.name} (circles)`), 'changes and circles with their own effect'].join()) drawSliders();
}
drawSliders();

// ---- what is on show; right-click or the keys change it, and it is remembered
const shown = { text: !options.has('clean') && stored('hide text') === null, circles: !options.has('clean') && stored('hide circles') === null };
function show(what: 'text' | 'circles', on: boolean) {
  shown[what] = on;
  if (on) localStorage.removeItem(`hide ${what}`); else localStorage.setItem(`hide ${what}`, '1');
  applyShown();
}
function applyShown() { hud.hidden = !shown.text; el('points').classList.toggle('bare', !shown.circles); }
applyShown();

const KEYED = withKeys(PAGES);
let page = pageOf(PAGES, effect), noticeTimer = 0;
const pageName = () => `${KEYED[page].name} (page ${page + 1} of ${KEYED.length})`;
/** The first press shows the page of the effect that is playing, further ones go through the others. Once
 *  the list has faded it starts over. Shown even with the debug text hidden. */
function turnPage() {
  const notice = el('notice');
  if (!notice.hidden) page = nextPage(page, KEYED.length);
  notice.textContent = `${pageName()}\n\n${KEYED[page].effects.map((e, i) => `${i + 1}  ${e.name}`).join('\n')}\n\n0  next page\n9  view all`;
  notice.hidden = false;
  clearTimeout(noticeTimer);
  noticeTimer = window.setTimeout(() => { hideNotice(); page = pageOf(PAGES, effect, page); }, 3000);
}
function hideNotice() { clearTimeout(noticeTimer); el('notice').hidden = true; }
const overview = new Overview(el('overview'), PAGES, e => use(e.name));
const viewAll = () => { closeMenu(); hideNotice(); overview.toggle(effect); };

// ---- objects with an effect of their own: one chosen for a circle, or with `ownOn` one for each object
let ownOn = options.has('own') || stored('own effects') !== null;
/** From the background's page, so they belong together, and more if that has too few. */
function setOwn(on = ownOn) {
  ownOn = on;
  if (on) localStorage.setItem('own effects', '1'); else localStorage.removeItem('own effects');
  const near = KEYED[pageOf(PAGES, effect, page)].effects;
  stage.auto = on ? near.length > MAX_OWN ? near : [...near, ...KEYED.flatMap(p => p.effects).filter(e => !near.includes(e)).slice(0, MAX_OWN + 1 - near.length)] : null;
}
setOwn();
function say(text: string) {
  const notice = el('notice');
  notice.textContent = text; notice.hidden = false;
  clearTimeout(noticeTimer); noticeTimer = window.setTimeout(hideNotice, 3000);
}

const ledPreview = new LedPreview(el<HTMLCanvasElement>('floor'), el('table'));
let leds = stored('leds') !== null;
function showLeds(on: boolean) {
  leds = on;
  if (on) localStorage.setItem('leds', '1'); else localStorage.removeItem('leds');
  ledPreview.show(on);
}
showLeds(leds);

/** Changes the background, in place, so the music, circles and tracking carry on. */
function use(name: string) {
  hideNotice();
  const next = EFFECTS.find(e => e.name === name);
  if (!next || next === effect) return;
  effect = next;
  page = pageOf(PAGES, effect, page);
  localStorage.setItem('effect', name);
  const url = new URL(location.href);
  url.searchParams.delete('effect');
  history.replaceState(null, '', url);
  stage.show(effect);
  setOwn();
  drawSliders();
  points.refresh();
}
const setDemo = (on: boolean) => { demo = on; if (!on) objects.update('demo', [], 1); };
const fullScreen = () => void (document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen());

const menuAt = { x: 0, y: 0 };    // where the menu is, to open it again in place
const backgroundMenu = (): Item[] => [
  { heading: pageName() },
  ...KEYED[page].effects.map((e, i) => ({ label: e.name, keys: String(i + 1), checked: e === effect, run: () => use(e.name) })),
  { label: 'next page', keys: '0', run: () => { page = nextPage(page, KEYED.length); openMenu(menuAt.x, menuAt.y, backgroundMenu()); } },
  { label: 'view all', keys: '9', run: viewAll },
  { heading: 'music' },
  { label: 'audio file (or drop one here)', keys: 'A', checked: music instanceof AudioFile, run: playFile },
  { label: 'SuperConductor, live', keys: 'S', checked: music instanceof SuperConductor, run: playLive },
  { label: 'made-up beat', keys: 'B', checked: music instanceof FakeMusic, run: playMadeUp },
  { label: 'pause', keys: 'space', run: () => music.pause() },
  ...(music instanceof AudioFile ? [{ label: 'back or forward 5 s', keys: '← →' }] : []),
  { heading: 'show' },
  { label: 'debug text', keys: 'T', checked: shown.text, run: () => show('text', !shown.text) },
  { label: 'circles', keys: 'R', checked: shown.circles, run: () => show('circles', !shown.circles) },
  { label: 'sliders', keys: 'P', checked: !panel.hidden, run: () => { panel.hidden = !panel.hidden; } },
  { label: 'LED preview', keys: 'L', checked: leds, run: () => showLeds(!leds) },
  { label: 'every object its own effect', keys: 'O', checked: ownOn, run: () => setOwn(!ownOn) },
  { label: 'demo objects', keys: 'D', checked: demo, run: () => setDemo(!demo) },
  { label: 'full screen', keys: 'F', checked: !!document.fullscreenElement, run: fullScreen },
  { heading: 'circles' },
  { label: 'add', keys: 'click' },
  { label: 'move', keys: 'drag' },
  { label: 'resize', keys: 'scroll' },
  { label: 'remove, role, own effect', keys: 'right-click it' },
  { label: 'remove all', keys: 'backspace', run: () => points.clear() },
  { heading: 'more' },
  { label: 'match camera to screen', keys: 'C', run: () => calibrate('c') },
  { label: 'this menu', keys: 'M, right-click' },
];
const named = (name: string | null) => EFFECTS.find(e => e.name === name) ?? null;
const points = new TestPoints(el('points'), {
  roles: own => (named(own) ?? effect).roles,
  items: (own, set) => [
    { heading: 'shows' },
    { label: 'the background', checked: !own, run: () => set(null) },
    { label: own ?? 'an effect of its own...', checked: !!own, run: () => { closeMenu(); hideNotice(); overview.toggle(named(own) ?? effect, true, e => set(e.name)); } },
  ],
  give(key, own) {
    const e = named(own);
    if (own && !e) return false;                              // saved before an effect was renamed
    const possible = stage.choose(key, e);
    if (!possible) say(`At most ${MAX_OWN} different effects round circles at once`);
    return possible;
  },
}, (x, y) => { Object.assign(menuAt, { x, y }); return backgroundMenu(); });

addEventListener('keydown', e => {
  if (e.metaKey || e.ctrlKey || e.altKey || (e.target as HTMLElement).matches('input:not([type=range])')) return;
  const key = e.key.length === 1 ? e.key.toLowerCase() : e.key;      // caps lock doesn't matter
  if (key === 'Escape') { closeMenu(); overview.toggle(effect, false); }
  else if (key === '9') viewAll();
  else if (key === 'm') { if (!closeMenu()) { Object.assign(menuAt, { x: innerWidth / 2 - 130, y: innerHeight / 8 }); openMenu(menuAt.x, menuAt.y, backgroundMenu()); } }
  else if (key === 'a') playFile();
  else if (key === 's') playLive();
  else if (key === 'b') playMadeUp();
  else if (key === ' ' && !captured) { e.preventDefault(); music.pause(); }
  else if ((key === 'ArrowLeft' || key === 'ArrowRight') && music instanceof AudioFile) { e.preventDefault(); music.seek(music.position + (key === 'ArrowLeft' ? -5 : 5)); }
  else if (key === 'p') panel.hidden = !panel.hidden;
  else if (key === 't') show('text', !shown.text);
  else if (key === 'l') showLeds(!leds);
  else if (key === 'r') show('circles', !shown.circles);
  else if (key === 'd') setDemo(!demo);
  else if (key === 'o') setOwn(!ownOn);
  else if (key === 'f') fullScreen();
  else if (key === 'Backspace') points.clear();
  else if (key === '0') turnPage();
  else if (/^[1-8]$/.test(key)) { const chosen = KEYED[page].effects[+key - 1]; if (chosen) { overview.toggle(effect, false); use(chosen.name); } }   // a number with no effect does nothing
  else calibrate(key);
});

function demoObjects(t: number): Sighting[] {
  return [
    { key: 'a', x: 0.5 + 0.3 * Math.sin(t * 0.5), y: 0.5 + 0.25 * Math.sin(t * 0.83), radius: 0.045, color: [1, 0.55, 0.2], seen: true },
    { key: 'b', x: 0.5 + 0.33 * Math.cos(t * 0.37 + 2), y: 0.5 + 0.28 * Math.sin(t * 0.61 + 1), radius: 0.035, color: [0.2, 1, 0.75], seen: true },
  ];
}

let current: Engine | null = null, rehearsed: Promise<void> | null = null;
/** For comparing pictures in tests: `debug.freeze()` holds one moment still. */
let frozen = 0;
if (import.meta.env.DEV) Object.assign(window, { debug: { freeze: () => { frozen = frozen ? 0 : performance.now(); }, engine: () => current, rehearsed: () => rehearsed, stage, params: STAGE_PARAMS, use, effects: EFFECTS } });
async function start() {
  const engine = await Engine.create(canvas, stage);
  current = engine;
  rehearsed = engine.rehearse(EFFECTS);
  let size = '', last = performance.now(), fps = 60, checked = 0;
  void engine.lost.then(info => {
    console.warn('GPU connection lost, starting again:', info.message);
    current = null;
    stage.restart();
    setTimeout(() => void start().catch(fail), 1000);
  });
  const frame = (now: number) => {
    if (current !== engine) return;
    requestAnimationFrame(frame);
    if (frozen) { now = frozen; last = now; }
    const dt = Math.min(0.1, (now - last) / 1000), t = now / 1000;
    last = now;
    if (dt > 0) fps += (1 / dt - fps) * 0.05;
    const w = Math.round(innerWidth * devicePixelRatio), h = Math.round(innerHeight * devicePixelRatio);
    if (size !== `${w}x${h}`) { size = `${w}x${h}`; canvas.width = w; canvas.height = h; engine.resize(w, h); }
    if (demo) objects.update('demo', demoObjects(t), dt);
    points.send(objects, dt);
    playerBar.update(music instanceof AudioFile ? music : null, shown.text);
    objects.step(dt);
    if (now - checked > 500) {
      checked = now;
      engine.setQuality(nextCount(engine.quality, 1, engine.gpuMs));
      drawGuide();
      checkSliders();
      hud.textContent = `${effect.name}${[...new Set([...stage.areas.values()].flatMap(a => a.want ? [a.want.name] : []))].map(n => ` + ${n}`).join('')}  ${size}  ${fps.toFixed(0)} fps
GPU ${engine.gpuMs ? engine.gpuMs.toFixed(1) : '?'} ms (aim ${TARGET_MS}, limit ${LIMIT_MS})  quality ${(engine.quality * 100).toFixed(0)}%
${music.name}: ${music.status}
tracking ${tracking.connected ? `${tracking.rate.toFixed(0)}/s, ${tracking.raw.length} objects` : 'not connected'}${demo ? '  demo objects' : ''}

click         add a circle        r  circles on/off
drag          move it             t  this text on/off
scroll        resize it           p  sliders
right-click   remove it, role,    d  demo objects
              its own effect      c  match camera to screen
right-click   menu (or m)         f  full screen
 elsewhere                        backspace  remove all circles
o  every object its own effect${ownOn ? ' (on)' : ''}
a  audio file    s  SuperConductor, live    b  made-up beat    space  pause    ←→  5 s
l  preview of the LED lights round the table (${LED_COUNT})
${pageName()}:  ${KEYED[page].effects.map((e, i) => `${i + 1} ${e.name}`).join('   ')}   0 next page   9 view all`;
    }
    engine.ledsOn = leds;
    if (leds) ledPreview.draw(engine.leds.colors);
    engine.render(t, dt, music.read(dt), objects.visible());
  };
  requestAnimationFrame(frame);
}
const fail = (e: unknown) => { console.error(e); hud.hidden = false; hud.textContent = String(e); };
start().catch(fail);
