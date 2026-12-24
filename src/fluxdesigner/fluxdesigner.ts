/** Where a look is made. On the right you design with Fluxbot (Claude), in words. On the left are the music and what the effect can do, and
 *  below the sentences that connect them (engine/connections.ts), which Fluxbot and you both change. Looks are saved as files in looks/. Opens with w.
 *  In Create mode Fluxbot works on a draft of the effect (create.ts); then the look belongs to its version, and Keep saves both as a new effect. */
import './fluxdesigner.css';
import { connect, LEVELS, MOMENTS, readLook, sentence, sourceOf, wiringOf } from '../engine/connections.ts';
import type { Connection, Look, Wiring } from '../engine/connections.ts';
import { LIMIT_MS } from '../engine/budget.ts';
import { keepable } from '../engine/draft.ts';
import type { EffectData } from '../engine/draft.ts';
import type { Effect, Param } from '../engine/effect.ts';
import { slug } from '../engine/sets.ts';
import { AudioFile } from '../music/audio-file.ts';
import type { MusicSource, Signals } from '../music/signals.ts';
import { Agents } from './chat.ts';
import { choose, h, niceStep, number, setText, short, words } from './dom.ts';
import { History } from './graphs.ts';
import { Timeline } from './timeline.ts';

const LEFT = 300, RIGHT = 400, TOP = 46, SONG = 58;
const NOTE_NAMES = ['C', 'C♯', 'D', 'D♯', 'E', 'F', 'F♯', 'G', 'G♯', 'A', 'A♯', 'B'];
const bottomOf = (height: number) => Math.round(Math.min(330, height * 0.38));

type File = { name: string; text: string; look: Look; problems: string[] };
/** What is remembered about an effect between visits. `file`: the text of the file it came from. */
type Kept = { name: string; saved: string; file: string; look: Look };
/** What FluxDesigner needs from the page round it. */
export type Page = {
  close(): void;
  /** Puts an effect on the screen: one of the engine's, or a version of a draft. */
  show(effect: Effect): void;
  /** What is wrong with an effect, tried out unseen. */
  tryOut(effect: Effect): Promise<string[]>;
  /** The effect is all there is to see, so its GPU time can be told. */
  alone(effect: Effect): boolean;
  find(name: string): Effect | null;
  /** Whether a new effect may have this name: 'taken' by one of the engine's, or 'mine', made here before. */
  nameFor(name: string): 'free' | 'mine' | 'taken';
  /** Adds an effect to the ones that can be chosen. */
  add(data: EffectData): void;
};
type Part = { root: HTMLElement; update(): void };

export class FluxDesigner {
  isOpen = false;
  private root: HTMLElement;
  private table: HTMLElement;
  private effect: Effect;
  private wiring: Wiring;
  private name = '';                       // of the look, or '' for the effect's own
  private saved = '';                      // the look as it was loaded or saved, to tell what changed
  private fileText = '';
  private files: File[] = [];
  private past: string[] = [];             // for undo
  private last = '';
  private history = new History();
  private timeline = new Timeline();
  private checked = 0;
  private pageTitle = document.title;
  private page: Page;
  private agents: Agents;
  private steady = 0;                      // seconds that the effect has been alone on the screen
  private parts: Part[] = [];              // everything that moves with the music
  private lit: { e: HTMLElement; when?: string; moves?: string }[] = [];
  private music = h('section', { className: 'music' });
  private controls = h('section', { className: 'controls' });
  private links = h('section', { className: 'links' });
  private bar = h('header');
  private title = h('strong');
  private pick = h('span');
  private naming = h('input', { placeholder: 'name this look', spellcheck: false, title: 'A new name makes a new look' });
  private save = h('button', { textContent: 'Save' });
  private undo = h('button', { textContent: 'Undo', title: '⌘Z' });
  private state = h('span', { className: 'state' });
  private cost = h('span', { className: 'cost', title: 'GPU time a frame, now. The aim on the Mac mini is 4 ms, the limit 6' });
  private replacing = '';
  private signals: Signals | null = null;

  constructor(root: HTMLElement, table: HTMLElement, effect: Effect, page: Page) {
    this.page = page; this.root = root; this.table = table; this.effect = effect; this.wiring = wiringOf(effect);
    this.agents = new Agents({
      look: () => this.wiring.look(), heard: () => this.history.range(),
      wear: look => { this.check(); this.wiring.wear(look); this.check(); this.draw(); },      // one step for undo
      settle: () => this.check(),
      display: effect => { this.take(effect); page.show(effect); },
      tryOut: effect => page.tryOut(effect), find: name => page.find(name),
    }, effect);
    const close = h('button', { textContent: 'Close', title: 'w' });
    close.onclick = () => { close.blur(); page.close(); };
    this.bar.append(h('span', { className: 'brand' }, h('img', { src: '/fluxdesigner.svg', alt: '', width: 28, height: 28 }), 'FluxDesigner'), this.title, this.pick, this.naming, this.save, this.undo, this.state, this.cost, close);
    this.save.onclick = () => void this.store();
    this.undo.onclick = () => { this.undo.blur(); this.back(); };
    this.naming.oninput = () => this.showState();
    this.naming.onkeydown = e => { if (e.key === 'Enter') void this.store(); };
    root.append(this.bar, this.music, this.timeline.root, this.controls, this.links, this.agents.root);
    // typing here must not reach the page's shortcuts
    root.addEventListener('keydown', e => { if ((e.target as HTMLElement).closest('.vim')) e.stopPropagation(); else if (e.key !== 'Escape' && (e.target as HTMLElement).matches('input, select, button') && !e.metaKey && !e.ctrlKey) e.stopPropagation(); });
    // a slider keeps the keyboard after it is let go, which would swallow the shortcuts
    root.addEventListener('pointerup', e => { const t = e.target as HTMLElement; if (t.matches('input[type=range], button')) t.blur(); });
    addEventListener('keydown', e => {
      if (!this.isOpen || !(e.metaKey || e.ctrlKey) || e.shiftKey || e.key.toLowerCase() !== 'z' || (e.target as HTMLElement).closest('input:not([type=range]), .vim')) return;
      e.preventDefault(); this.back();
    });
    addEventListener('resize', () => this.layout());
    this.drawMusic();
    this.recall();
    import.meta.hot?.on('looks', (d: { effect: string }) => { if (d.effect === slug(this.effect.name)) void this.list(); });
  }

  /** Create mode is open: nothing is left out to save GPU time. */
  get creating() { return this.isOpen && this.agents.active.mode === 'create'; }

  /** Another effect was chosen, outside FluxDesigner. */
  use(effect: Effect) {
    this.check();                          // keeps what was done just now
    this.agents.picked(effect);
    this.take(effect);
  }
  /** What is on the screen lost the GPU. */
  crashed() { this.agents.crashed(); }

  private take(effect: Effect) {
    this.wiring.solo.clear();
    this.effect = effect; this.wiring = wiringOf(effect); this.steady = 0;
    this.recall();
  }

  show(on: boolean) {
    this.isOpen = on; this.root.hidden = !on;
    document.body.classList.toggle('fluxdesigner', on);
    document.title = on ? 'FluxDesigner' : this.pageTitle;
    if (!on) { this.check(); this.wiring.solo.clear(); this.agents.close(); } else this.agents.open();
    this.layout(); this.draw();
  }

  /** Puts on a look by name, once the files are read. */
  async wearNamed(name: string) {
    await this.list();
    const file = this.files.find(f => f.name === slug(name));
    if (file) this.wear(file); else console.error(`${this.effect.name} has no look called "${name}"`);
  }

  /** The picture keeps the TV's shape, between the panels. */
  private layout() {
    const s = this.table.style;
    if (!this.isOpen) { s.cssText = ''; return; }
    const bottom = bottomOf(innerHeight), w = Math.max(160, innerWidth - LEFT - RIGHT), hgt = Math.max(90, innerHeight - TOP - bottom - SONG), wide = Math.min(w, hgt * 16 / 9), tall = wide * 9 / 16;
    s.inset = 'auto'; s.left = `${LEFT + (w - wide) / 2}px`; s.top = `${TOP + (hgt - tall) / 2}px`; s.width = `${wide}px`; s.height = `${tall}px`;
    this.root.style.cssText = `--left:${LEFT}px;--right:${RIGHT}px;--top:${TOP}px;--bottom:${bottom}px;--song:${SONG}px`;
  }

  // ---- looks: remembered in the browser as they are, and saved as files on request

  private get kept() { return `look ${this.effect.name}`; }
  private recall() {
    this.name = ''; this.fileText = ''; this.files = []; this.replacing = '';
    clearTimeout(this.telling); this.telling = 0;       // a message about the last effect
    this.past = [];
    const version = this.agents.draft?.version;
    if (version) {
      this.wiring.wear(version.look); this.last = this.saved = this.text(); this.naming.value = '';
      this.draw();
      return;
    }
    let changed: Look | null = null;
    try {
      const k = JSON.parse(localStorage.getItem(this.kept) ?? 'null') as Kept | null;
      if (k) { this.name = k.name; this.saved = k.saved; this.fileText = k.file; changed = readLook(this.effect, k.look).look; }
    } catch { /* start with the effect's own */ }
    // also without one of its own: a draft may have worn another on the same effect
    this.wiring.wear(changed ?? this.wiring.original); if (!changed) this.saved = this.text();
    this.last = this.text(); this.naming.value = this.name;
    this.draw();
    void this.list();
  }
  private text() { return JSON.stringify(this.wiring.look()); }
  private get dirty() { return this.last !== this.saved; }

  private remember() {
    if (this.agents.keepLook(JSON.parse(this.last) as Look)) return;
    if (!this.name && !this.dirty) localStorage.removeItem(this.kept);
    else localStorage.setItem(this.kept, JSON.stringify({ name: this.name, saved: this.saved, file: this.fileText, look: JSON.parse(this.last) as Look } satisfies Kept));
  }

  /** Notices changes, wherever they were made, a few times a second: one step for undo each time. */
  private check() {
    const now = this.text();
    if (now === this.last) return;
    this.past.push(this.last); if (this.past.length > 200) this.past.shift();
    this.last = now;
    this.remember(); this.showState();
  }

  private back() {
    this.check();
    const before = this.past.pop();
    if (before === undefined) { this.agents.stepBack(); return; }      // a draft goes back a version
    this.wiring.wear(JSON.parse(before) as Look);
    this.last = before; this.remember(); this.draw();
  }

  private wear(file: File | null) {
    this.check();
    this.past.push(this.last);             // so that undo brings back what was on
    this.wiring.wear(file?.look ?? this.wiring.original);
    this.name = file?.name ?? ''; this.fileText = file?.text ?? '';
    this.saved = this.last = this.text(); this.naming.value = this.name;
    this.remember(); this.draw();
    if (file?.problems.length) this.tell(`${file.name}: ${file.problems.join('; ')}`, true);
  }

  private async list() {
    const effect = this.effect;
    if (this.agents.draft) return;         // a draft has no files yet
    let found: { name: string; data?: unknown; error?: string }[];
    try {
      const r = await fetch(`/looks/${slug(effect.name)}`);
      if (!r.ok || !r.headers.get('content-type')?.includes('json')) throw new Error();
      found = await r.json() as typeof found;
    } catch { return; }                    // not run by `make`: looks stay in this browser
    if (effect !== this.effect || this.agents.draft) return;
    this.files = found.map(f => ({ name: f.name, text: JSON.stringify(f.data ?? null), ...(f.error ? { ...readLook(effect, {}), problems: [`can't read the file: ${f.error}`] } : readLook(effect, f.data)) }));
    const mine = this.files.find(f => f.name === this.name);
    if (mine && mine.text !== this.fileText) {       // someone edited the file
      this.check();
      if (mine.problems.some(p => p.startsWith("can't read"))) this.tell(`${mine.name}: ${mine.problems[0]}`, true);
      else if (this.dirty) { this.fileText = mine.text; this.tell(`The file of "${mine.name}" changed. Choose it again to load it, or save to replace it`, true); }
      else { this.wear(mine); if (!mine.problems.length) this.tell(`Loaded the new version of "${mine.name}"`); }
    }
    this.drawPick();
  }

  /** Saves the draft's version as an effect of its own, in created/. */
  private async keep() {
    const name = this.naming.value.trim().replace(/\s+/g, ' '), file = slug(name).replace(/^-+|-+$/g, '');
    if (!file) { this.naming.focus(); this.tell('Give the effect a name first', true); return; }
    const free = this.page.nameFor(name);
    if (free === 'taken') { this.tell(`"${name}" is one of the engine's own effects. Choose another name`, true); return; }
    if (free === 'mine' && this.replacing !== name) { this.replacing = name; this.save.textContent = `Replace ${name}?`; return; }
    this.check();
    const data = keepable(this.effect, this.wiring.look(), name, this.agents.draft?.version.gpuMs ?? null);
    try {
      const r = await fetch(`/created/${file}`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) });
      if (!r.headers.get('content-type')?.includes('json')) throw new Error('this only works while the page is run with make');
      if (!r.ok) throw new Error(((await r.json()) as { error: string }).error);
    } catch (e) { this.tell(`Not kept: ${e instanceof Error ? e.message : e}`, true); return; }
    this.page.add(data); this.replacing = ''; this.naming.blur();
    this.tell(`Kept as "${name}", in the collection "created"${(data.gpuMs ?? 0) > LIMIT_MS ? '. Not optimized yet' : ''}`);
  }

  private async store() {
    if (this.agents.draft) return this.keep();
    const name = slug(this.naming.value.trim()).replace(/^-+|-+$/g, '');
    if (!name) { this.naming.focus(); this.tell('Give the look a name first', true); return; }
    if (name !== this.name && this.files.some(f => f.name === name) && this.replacing !== name) { this.replacing = name; this.save.textContent = `Replace ${name}?`; return; }
    this.check();
    const effect = this.effect, text = this.last;
    try {
      const r = await fetch(`/looks/${slug(effect.name)}/${name}`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: text });
      if (!r.ok) throw new Error(((await r.json()) as { error: string }).error);
    } catch (e) { this.tell(`Not saved: ${e instanceof Error ? e.message : e}`, true); return; }
    if (effect !== this.effect) return;
    this.name = name; this.saved = this.fileText = text; this.naming.value = name; this.naming.blur();
    this.remember(); this.showState();
    this.tell(`Saved in looks/${slug(effect.name)}/${name}.json`);
    void this.list();
  }

  private telling = 0;
  private tell(text: string, warn = false) {
    clearTimeout(this.telling);
    this.state.textContent = text; this.state.classList.toggle('warn', warn);
    this.telling = window.setTimeout(() => { this.telling = 0; this.showState(); }, warn ? 8000 : 3000);
  }
  private showState() {
    this.undo.disabled = !this.past.length && !this.agents.draft?.at;
    const draft = !!this.agents.draft, typed = this.naming.value.trim();
    if (this.replacing && (draft ? typed.replace(/\s+/g, ' ') : slug(typed)) !== this.replacing) this.replacing = '';
    if (!this.replacing) this.save.textContent = draft ? 'Keep' : 'Save';
    this.save.title = draft ? 'Saves this version as an effect of its own' : '';
    this.naming.placeholder = draft ? 'name this effect' : 'name this look'; this.pick.hidden = draft;
    if (!this.telling) { this.state.textContent = this.dirty && !draft ? 'Unsaved changes' : ''; this.state.classList.remove('warn'); }
  }

  // ---- drawing the page. Only when something is added, removed or chosen; numbers move in `update`

  private draw() {
    this.title.textContent = this.effect.name;
    this.drawPick(); this.showState();
    if (!this.isOpen) return;
    this.parts = this.parts.filter(p => this.music.contains(p.root));
    this.lit = this.lit.filter(l => this.music.contains(l.e));
    this.drawControls(); this.drawLinks();
  }

  private drawPick() {
    const names = this.files.map(f => ({ value: f.name, label: f.name }));
    if (this.name && !names.some(n => n.value === this.name)) names.push({ value: this.name, label: `${this.name} (file is gone)` });
    this.pick.replaceChildren(choose([{ value: '', label: 'original' }, ...names], this.name, v => { const f = this.files.find(f => f.name === v); if (f || !v) this.wear(f ?? null); }, 'Looks of this effect'));
    // choosing the one that is on again loads it afresh
    const s = this.pick.firstChild as HTMLSelectElement;
    if (this.dirty) s.append(h('option', { value: '\u0001', textContent: `undo all changes to ${this.name || 'original'}` }));
    const chosen = s.onchange;
    s.onchange = e => { if (s.value === '\u0001') { s.blur(); this.wear(this.files.find(f => f.name === this.name) ?? null); } else chosen?.call(s, e); };
    s.onpointerdown = () => { this.check(); };
  }

  /** Marks what belongs together: a signal, the sentences that use it and what they move. */
  private light(e: HTMLElement, when?: string, moves?: string) {
    this.lit.push({ e, when, moves });
    e.onpointerenter = () => {
      const links = this.wiring.connections.filter(c => (!when || c.when === when) && (!moves || c.moves === moves));
      for (const l of this.lit) l.e.classList.toggle('lit', l.e === e || links.some(c => (!l.when || l.when === c.when) && (!l.moves || l.moves === c.moves)));
    };
    e.onpointerleave = () => { for (const l of this.lit) l.e.classList.remove('lit'); };
  }

  private drawMusic() {
    const row = (name: string) => {
      const s = sourceOf(name), canvas = h('canvas'), value = h('span', { className: 'value' }), root = h('div', { className: 'signal', draggable: true, title: `${s.about}. Drag it onto something the effect can do` }, h('b', { textContent: s.label, css: `color:${s.color}` }), value, canvas);
      root.ondragstart = e => { e.dataTransfer!.setData('text/plain', `signal:${name}`); e.dataTransfer!.effectAllowed = 'link'; this.root.classList.add(MOMENTS[name] ? 'dragging-moment' : 'dragging-level'); };
      root.ondragend = () => this.root.classList.remove('dragging-moment', 'dragging-level');
      this.light(root, name);
      this.parts.push({ root, update: () => { this.history.draw(canvas, name); setText(value, LEVELS[name] ? this.history.now[name].toFixed(2) : ''); if (MOMENTS[name]) root.style.setProperty('--flash', this.history.now[name].toFixed(2)); } });
      return root;
    };
    const keys = NOTE_NAMES.map((n, i) => h('i', { textContent: n, css: `--hue:${i * 30}` })), chord = h('div', { className: 'chord', title: 'The notes of the last two seconds, in any octave' }, ...keys);
    this.parts.push({ root: chord, update: () => keys.forEach((k, i) => k.style.setProperty('--on', (this.signals?.harmony[i] ?? 0).toFixed(2))) });
    this.music.append(h('h2', { textContent: 'Moments' }), ...Object.keys(MOMENTS).map(row), h('h2', { textContent: 'Levels' }), ...Object.keys(LEVELS).map(row), h('h2', { textContent: 'Chord' }), chord);
  }

  /** Lets signals be dropped on something the effect can do. */
  private target(e: HTMLElement, moves: string) {
    const fits = (d: DragEvent) => d.dataTransfer?.types.includes('text/plain') && !(this.effect.triggers?.[moves] && this.root.classList.contains('dragging-level'));
    e.ondragover = d => { if (fits(d)) { d.preventDefault(); d.dataTransfer!.dropEffect = 'link'; e.classList.add('over'); } };
    e.ondragleave = d => { if (!e.contains(d.relatedTarget as Node | null)) e.classList.remove('over'); };
    e.ondrop = d => {
      e.classList.remove('over');
      const [kind, when] = d.dataTransfer!.getData('text/plain').split(':');
      if (kind !== 'signal') return;
      d.preventDefault(); this.add(connect(this.effect, when, moves));
    };
  }
  private add(c: Connection | null) {
    if (!c) return;
    this.wiring.connections.push(c);
    this.draw();
    const rows = this.links.querySelectorAll<HTMLElement>('.link'), row = rows[this.wiring.connections.length - 1];
    row?.scrollIntoView({ block: 'nearest' }); row?.classList.add('new');
  }

  private chips(moves: string) {
    return h('span', { className: 'chips' }, ...this.wiring.connections.filter(c => c.moves === moves).map(c => {
      const chip = h('i', { textContent: sourceOf(c.when).label, title: sentence(this.effect, c), css: `--color:${sourceOf(c.when).color}` });
      this.parts.push({ root: chip, update: () => { chip.classList.toggle('silent', !this.wiring.heard(c)); chip.style.setProperty('--on', Math.min(1, this.wiring.amount(c)).toFixed(2)); } });
      return chip;
    }));
  }

  private drawControls() {
    const { effect, wiring } = this, at = this.controls.scrollTop;
    const triggers = Object.entries(effect.triggers ?? {}).map(([name, t]) => {
      const go = h('button', { textContent: 'Try it', title: 'Sets it off once' }), root = h('div', { className: 'control trigger' }, h('b', { textContent: t.label }), this.chips(name), go, h('small', { textContent: t.about.replace(/`/g, '') }));
      go.onclick = () => wiring.fire(name);
      this.target(root, name); this.light(root, undefined, name);
      this.parts.push({ root, update: () => { const { strength, age } = wiring.trigger(name); root.style.setProperty('--flash', Math.min(1, strength * Math.exp(-age * 5)).toFixed(2)); } });
      return root;
    });
    const sliders = Object.entries(effect.params as Record<string, Param>).map(([name, p]) => {
      const slider = h('input', { type: 'range', min: String(p.min), max: String(p.max), step: String((p.max - p.min) / 200) }), value = h('span', { className: 'value' }), live = h('u'), track = h('div', { className: 'track' }, slider, live);
      const root = h('div', { className: 'control' }, h('b', { textContent: words(name) }), value, this.chips(name), track, h('small', { textContent: p.about }));
      slider.value = String(p.value);
      slider.oninput = () => { p.value = +slider.value; };
      slider.ondblclick = () => { p.value = wiring.defaultOf(name); };
      slider.title = 'Where it rests without music. Double-click for the original';
      this.target(root, name); this.light(root, undefined, name);
      this.parts.push({ root, update: () => {
        if (+slider.value !== p.value && document.activeElement !== slider) slider.value = String(p.value);
        const now = wiring.value(name), moved = Math.abs(now - p.value) > (p.max - p.min) * 0.002, f = (x: number) => (x - p.min) / (p.max - p.min);
        setText(value, moved ? `${short(p.value)} → ${short(now)}` : short(p.value));
        live.style.setProperty('--a', String(Math.min(f(p.value), f(now)))); live.style.setProperty('--b', String(Math.max(f(p.value), f(now))));
        live.hidden = !moved;
      } });
      return root;
    });
    this.controls.replaceChildren(...(triggers.length ? [h('h2', { textContent: 'What it can do at a moment' }), ...triggers] : []), h('h2', { textContent: 'What can be more or less' }), ...sliders);
    this.controls.scrollTop = at;
  }

  private drawLinks() {
    const { effect, wiring } = this, at = this.links.scrollTop, plus = h('button', { textContent: 'Add a connection' }), clear = h('button', { textContent: 'End solo' });
    plus.onclick = () => this.add(connect(effect, 'energy', Object.keys(effect.params)[0]));
    clear.onclick = () => wiring.solo.clear();
    const head = h('div', { className: 'head' }, h('h2', { textContent: 'What the music does' }), plus, clear);
    this.parts.push({ root: head, update: () => { clear.hidden = !wiring.solo.size; } });
    const converted = effect.connections || effect.triggers || effect.reactions;
    this.links.replaceChildren(head,
      ...(converted ? [] : [h('p', { textContent: `${effect.name} also reacts to the music inside its own code. Mute and solo don't reach that yet; connections you add here come on top.` })]),
      ...wiring.connections.map(c => this.link(c)),
      ...Object.entries(effect.reactions ?? {}).map(([name, r]) => this.builtIn(name, r)));
    this.links.scrollTop = at;
  }

  /** The mute and solo buttons of a row. */
  private hearing(root: HTMLElement, what: Connection | string) {
    const { wiring } = this, mute = h('button', { textContent: 'Mute' }), solo = h('button', { textContent: 'Solo', title: 'Silences everything else. Not saved' });
    mute.onclick = () => { if (typeof what !== 'string') what.muted = what.muted ? undefined : true; else if (!wiring.off.delete(what)) wiring.off.add(what); };
    solo.onclick = () => { if (!wiring.solo.delete(what)) wiring.solo.add(what); };
    this.parts.push({ root, update: () => {
      const muted = typeof what === 'string' ? wiring.off.has(what) : !!what.muted;
      mute.classList.toggle('on', muted); solo.classList.toggle('on', wiring.solo.has(what)); root.classList.toggle('silent', !wiring.heard(what));
      mute.ariaPressed = String(muted); solo.ariaPressed = String(wiring.solo.has(what));
    } });
    return [mute, solo];
  }

  private builtIn(name: string, r: { from: string; about: string }) {
    const root = h('div', { className: 'link built-in' });
    root.append(h('span', { className: 'scope' }), h('span', { className: 'words' }, `${r.about} `, h('em', { textContent: 'Part of the form, so it can only be on or off.' })), ...this.hearing(root, name), h('span'));
    return root;
  }

  private link(c: Connection) {
    const { effect, wiring } = this, level = LEVELS[c.when], trigger = effect.triggers?.[c.moves], p = effect.params[c.moves as keyof typeof effect.params] as Param | undefined;
    const put = (next: Connection | null) => {
      if (!next) return;
      const solo = wiring.solo.delete(c);
      wiring.connections[wiring.connections.indexOf(c)] = next;
      if (solo) wiring.solo.add(next);
      this.draw();
    };
    /** Another signal or target, keeping what still makes sense. */
    const change = (when: string, moves: string) => {
      const next = connect(effect, when, moves);
      if (!next) return;
      const alike = !!MOMENTS[when] === !!MOMENTS[c.when];
      put({ ...next, ...(moves === c.moves ? { by: c.by } : {}), ...(alike && !effect.triggers?.[moves] && !trigger ? { rise: c.rise ?? next.rise, fall: c.fall ?? next.fall } : {}),
        ...(c.same && MOMENTS[when] ? { same: true } : {}), ...(c.onlyWhen ? { onlyWhen: c.onlyWhen } : {}), ...(c.muted ? { muted: true } : {}) });
    };
    const moments = Object.entries(MOMENTS).map(([value, s]) => ({ value, label: s.label, group: 'moments' })), levels = Object.entries(LEVELS).map(([value, s]) => ({ value, label: s.label, group: 'levels' }));
    const when = choose(trigger ? moments : [...moments, ...levels], c.when, v => change(v, c.moves), sourceOf(c.when).about);
    when.style.color = sourceOf(c.when).color;
    const moves = choose([...(level ? [] : Object.entries(effect.triggers ?? {}).map(([value, t]) => ({ value, label: t.label, group: 'at a moment' }))), ...Object.keys(effect.params).map(value => ({ value, label: words(value), group: 'more or less' }))], c.moves, v => change(c.when, v));
    const seconds = (key: 'rise' | 'fall', otherwise: number) => number(c[key] ?? otherwise, v => { c[key] = v; }, { min: 0, max: 60, step: 0.1, title: 'Seconds' });
    const say = h('span', { className: 'words' }), canvas = h('canvas'), meter = h('u'), root = h('div', { className: 'link' });
    if (level) say.append('When ', when, ' goes from ', number(c.from ?? level.low, v => { c.from = v; }, { min: 0, max: 1, step: 0.05 }), ' to ', number(c.to ?? level.high, v => { c.to = v; }, { min: 0, max: 1, step: 0.05 }), ', ', moves);
    else say.append('On every ', when, ', ', moves);
    if (p) {
      const rest = h('span', { title: 'Where the slider rests' }), step = niceStep(p.max - p.min), top = () => Math.min(p.max, Math.max(p.min, p.value + c.by));
      const typed = number(top(), v => { c.by = v - p.value; slide.value = String(v); }, { min: p.min, max: p.max, step }), slide = h('input', { type: 'range', min: String(p.min), max: String(p.max), step: String((p.max - p.min) / 200), title: 'How far the music takes it' });
      slide.value = String(top());
      slide.oninput = () => { c.by = +slide.value - p.value; typed.value = short(+slide.value); };
      say.append(' goes from ', rest, ' to ', typed, slide, ' in ', seconds('rise', 0), ' s, and back in ', seconds('fall', 0.3), ' s');
      this.parts.push({ root: rest, update: () => {
        setText(rest, short(p.value));
        if (document.activeElement !== typed && document.activeElement !== slide && typed.value !== short(top())) { typed.value = short(top()); slide.value = String(top()); }
      } });
    } else say.append(', at ', number(c.by * 100, v => { c.by = v / 100; }, { min: 0, max: 300, step: 5 }), ' % strength');
    if (MOMENTS[c.when]?.strength) say.append(', ', choose([{ value: '', label: 'as hard as the hit' }, { value: 'same', label: 'the same every time' }], c.same ? 'same' : '', v => { c.same = v ? true : undefined; }));
    say.append(', ', choose([{ value: '', label: 'always' }, ...Object.entries(LEVELS).map(([value, s]) => ({ value, label: `only when ${s.label}` }))], c.onlyWhen?.level ?? '', v => { c.onlyWhen = v ? { level: v, is: c.onlyWhen?.is ?? 'above', than: c.onlyWhen?.than ?? +((LEVELS[v].low + LEVELS[v].high) / 2).toFixed(2) } : undefined; this.draw(); }));
    const gate = c.onlyWhen;
    if (gate) say.append(' is ', choose([{ value: 'above', label: 'above' }, { value: 'below', label: 'below' }], gate.is, v => { gate.is = v as 'above' | 'below'; }), ' ', number(gate.than, v => { gate.than = v; }, { min: 0, max: 1, step: 0.05 }));
    say.append('.');
    const remove = h('button', { textContent: 'Remove' });
    remove.onclick = () => { wiring.solo.delete(c); wiring.connections.splice(wiring.connections.indexOf(c), 1); this.draw(); };
    root.append(h('span', { className: 'scope' }, canvas, meter), say, ...this.hearing(root, c), remove);
    root.style.setProperty('--color', sourceOf(c.when).color);
    this.light(root, c.when, c.moves);
    this.parts.push({ root, update: () => {
      this.history.draw(canvas, c.when, level ? [c.from ?? level.low, c.to ?? level.high] : undefined);
      meter.style.setProperty('--on', Math.min(1, wiring.amount(c)).toFixed(3));
    } });
    return root;
  }

  /** Called every frame, after the engine worked out the connections. */
  update(signals: Signals, dt: number, source: MusicSource, gpuMs: number, quality: number) {
    if (!this.isOpen) return;
    this.signals = signals;
    this.history.add(signals, dt);
    this.steady = this.creating && this.page.alone(this.effect) ? this.steady + dt : 0;
    this.checked += dt;
    if (this.checked > 0.4) {
      this.checked = 0; this.check();
      setText(this.cost, !gpuMs ? '' : this.creating ? `GPU ${gpuMs.toFixed(1)} ms, table limit ${LIMIT_MS}` : `GPU ${gpuMs.toFixed(1)} ms, quality ${(quality * 100).toFixed(0)}%`);
      this.cost.classList.toggle('over', this.creating && gpuMs > LIMIT_MS);
      if (gpuMs && this.steady > 3) this.agents.active.measured(gpuMs);       // the time is an average that takes a moment to follow
    }
    for (const p of this.parts) p.update();
    this.timeline.update(source instanceof AudioFile ? source : null, `${source.name}. To repeat a part, play a song: press a, or drop a file`);
  }
}
