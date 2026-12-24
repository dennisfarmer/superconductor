/** Fluxbot, the main part of FluxDesigner, is Claude: say in words what you want to see. It works as several agents, each a tab with
 *  its own effect, conversation, model and mode. In Tune an agent answers with a new look (brief.ts); in Create it rewrites the code
 *  of a draft (create.ts), and every answer becomes a version. The server side is tools/claude-plugin.ts. */
import type { Look } from '../engine/connections.ts';
import type { Effect } from '../engine/effect.ts';
import { LIMIT_MS } from '../engine/budget.ts';
import { briefOf, message, MODELS, readAnswer, USUAL_MODEL } from './brief.ts';
import { createBrief, createMessage, Draft, optimizeRequest, readCreated, repairMessage } from './create.ts';
import type { SavedDraft, Version } from './create.ts';
import { choose, h, setText, twice } from './dom.ts';
import { Usage } from './usage.ts';
import type { Limits } from './usage.ts';
import { VimBox } from './vim-box.ts';

export type Mode = 'tune' | 'create';
type Reply = { text: string; fresh: number; cached: number; written: number; ms: number; limits?: Limits | null; /** It remembers nothing from before this message. */ anew?: boolean };
type Kind = 'mine' | 'claude' | 'note' | 'warn';
type Entry = { kind: Kind; text: string };
type Saved = { chat: string; base: string; mode: Mode; model: string; log: Entry[]; draft: SavedDraft | null };
type Hooks = {
  look(): Look; heard(): Record<string, [number, number]>;
  /** Puts a look on, as one step for undo. */
  wear(look: Look): void;
  /** Notes what was changed by hand just now, before something else comes on. */
  settle(): void;
  /** What the open tab works on has to come on the screen. */
  display(effect: Effect): void;
  tryOut(effect: Effect): Promise<string[]>;
  find(name: string): Effect | null;
};
const REPAIRS = 3;
const LIST = 'fluxbot agents', keyOf = (id: string) => `fluxbot agent ${id}`;

/** One tab. */
class Agent {
  readonly id: string;
  readonly root = h('div', { className: 'agent' });
  readonly tab = h('span', { className: 'tab' });
  base: Effect;
  draft: Draft | null = null;
  mode: Mode;
  model: string;
  busy = false;
  /** It answered while another tab was open. */
  unseen = false;
  /** A look to put on when its tab is opened. */
  waiting: (() => void) | null = null;
  private all: Agents;
  private chat: string = crypto.randomUUID();
  private entries: Entry[] = [];
  private known: Version | null = null;     // the version whose code Claude has
  private asked = 0;                        // counts, so an answer that comes too late is recognised
  private log = h('div', { className: 'log' });
  private strip = h('div', { className: 'draft' });
  private modes = h('span', { className: 'modes', role: 'group', ariaLabel: 'Mode' });
  private text = new VimBox('Describe what you want to see', 'Describe what you want to see', () => { if (!this.busy) void this.ask(); });
  private send = h('button', { textContent: 'Send' });
  private numbers = h('span', { className: 'about' });

  constructor(all: Agents, base: Effect, mode: Mode, model: string, id: string = crypto.randomUUID(), saved?: Saved) {
    this.all = all; this.base = base; this.mode = mode; this.model = model; this.id = id;
    this.send.onclick = () => { if (this.busy) this.stop(); else void this.ask(); };
    if (saved) {
      this.chat = saved.chat;
      for (const { kind, text } of saved.log) this.say(text, kind);
      if (saved.draft) try { this.draft = new Draft(base, saved.draft); } catch (e) { this.say(`The draft can't be read: ${e instanceof Error ? e.message : e}`, 'warn'); }
    }
    const model_ = choose(MODELS.map(value => ({ value, label: value[0].toUpperCase() + value.slice(1) })), this.model, v => { this.model = v; localStorage.setItem('fluxdesigner model', v); all.save(this); }, 'The model that answers from the next message on. The conversation goes on');
    model_.ariaLabel = 'Model';
    const again = h('button', { textContent: 'New chat', title: 'This agent forgets the conversation. What it made stays' });
    again.onclick = () => this.restart();
    this.root.append(h('div', { className: 'tools' }, this.modes, model_, again), this.strip, this.log, h('div', { className: 'ask' }, this.text.root, this.send));
    this.log.ariaLive = 'polite';
    this.draw();
  }

  get active() { return this.all.active === this; }
  get saved(): Saved { return { chat: this.chat, base: this.base.name, mode: this.mode, model: this.model, log: this.entries.slice(-60), draft: this.draft?.saved ?? null }; }
  /** What would be lost with it. */
  get made() { return (this.draft?.versions.length ?? 1) - 1; }
  get inUse() { return this.busy || this.made > 0 || this.entries.length > 0; }

  restart() {
    if (this.busy) this.stop();
    void this.post('stop', { forget: true }).catch(() => { /* it is gone anyway */ });
    this.chat = crypto.randomUUID(); this.known = null; this.waiting = null; this.entries = []; this.log.replaceChildren();
    this.all.save(this);
  }
  /** Works on another effect from now on. */
  move(base: Effect) { this.base = base; this.draft = null; this.restart(); this.draw(); }
  end() { if (this.busy) this.stop(); void this.post('stop', { forget: true }).catch(() => { /* it is gone anyway */ }); }

  stop() {
    this.asked++; this.known = null; this.working(false); this.say('Stopped.', 'note');
    void this.post('stop', {}).catch(() => { /* nothing left to stop */ });
  }
  private working(on: boolean) { this.busy = on; this.send.textContent = on ? 'Stop' : 'Send'; this.root.classList.toggle('busy', on); this.draw(); this.all.drawTabs(); }
  say(text: string, kind: Kind, ...more: Node[]) {
    const p = h('p', { className: kind }, text, ...more);
    this.entries.push({ kind, text }); this.log.append(p); p.scrollIntoView({ block: 'nearest' });
    this.all.save(this);
    return p;
  }
  private async post(what: string, body: object): Promise<Reply> {
    const r = await fetch(`/claude/${what}`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ chat: this.chat, ...body }) });
    if (!r.headers.get('content-type')?.includes('json')) throw new Error('This only works while the page is run with make');
    const data = await r.json() as Reply & { error?: string };
    if (!r.ok) this.all.usage.show(data.limits);
    if (!r.ok) throw new Error(data.error ?? `error ${r.status}`);
    return data;
  }

  /** `request`: from a button, instead of the text box. */
  private async ask(request = this.text.text.trim(), shown = request) {
    if (!request || this.busy || !this.active) return;
    const mine = ++this.asked, typed = shown === request, earlier = this.entries.some(e => e.kind === 'claude');
    this.all.hooks.settle();
    if (typed) this.text.text = '';
    this.say(shown, 'mine'); this.working(true);
    let first = true;
    const put = async (brief: string, text: string, long: boolean) => {
      const r = await this.post('ask', { brief, text, model: this.model, long });
      this.all.usage.show(r.limits, mine === this.asked ? r : undefined);
      if (first && r.anew && earlier && mine === this.asked) this.say("It no longer remembers the messages above, only the effect as it is.", 'note');
      first = false;
      return r.text;
    };
    try {
      if (this.mode === 'create') await this.create(request, shown, () => mine === this.asked, put); else await this.tune(request, () => mine === this.asked, put);
    } catch (e) {
      if (mine !== this.asked) return;
      this.known = null;
      this.say(e instanceof Error ? e.message : String(e), 'warn');
      if (typed && !this.text.text) this.text.text = request;
    } finally {
      if (mine === this.asked) { if (!this.active) this.unseen = true; this.working(false); }
    }
  }

  private async tune(request: string, current: () => boolean, put: (brief: string, text: string, long: boolean) => Promise<string>) {
    const { hooks } = this.all, effect = this.all.effect, brief = briefOf(effect), before = hooks.look();
    let a = readAnswer(effect, await put(brief, message(request, before, hooks.heard()), false));
    // one chance to put a mistake right
    if (a.problems.length && current()) a = readAnswer(effect, await put(brief, `That can't be used: ${a.problems.join('; ')}. Answer the same request again, with one JSON object as described.`, false));
    if (!current()) return;
    const { look, say, problems } = a, was = JSON.stringify(before);
    if (problems.length) { this.say(`Fluxbot's answer couldn't be used, so nothing changed: ${problems.join('; ')}`, 'warn'); return; }
    this.say(say, 'claude');
    if (!look || JSON.stringify(look) === was) return;
    const on = () => {
      if (this.all.effect === effect && JSON.stringify(hooks.look()) === was) { hooks.wear(look); return; }
      // changed by hand in the meantime, which the answer knows nothing about
      const use = h('button', { textContent: 'Use it anyway' });
      use.onclick = () => { if (this.active && this.all.effect === effect) { use.remove(); hooks.wear(look); } };
      this.say("Something changed while Fluxbot was answering, so this isn't on yet. ", 'note', use);
    };
    if (this.active) on(); else this.waiting = on;
  }

  private async create(request: string, shown: string, current: () => boolean, put: (brief: string, text: string, long: boolean) => Promise<string>) {
    const { hooks } = this.all, effect = this.all.effect, look = hooks.look(), { base } = this, from = this.draft?.version ?? null;
    const brief = createBrief(base.kind), name = `${base.name} draft`;
    let text = await put(brief, createMessage(request, effect, look, !!from && this.known === from, hooks.heard()), true);
    this.known = null;
    for (let repairs = 0; current(); repairs++) {
      // sliders moved by hand meanwhile are kept, if the answer leaves the look alone
      const now = this.active && this.all.effect === effect ? hooks.look() : look, a = readCreated(text, effect, now, base, name);
      const problems = a.problems.length || !a.effect ? a.problems : await hooks.tryOut(a.effect);
      if (!current()) return;
      if (!problems.length) {
        if (a.look) {
          if (this.active) hooks.settle();
          this.draft ??= Draft.of(base, look);
          const version: Version = { data: a.data ?? from?.data ?? null, look: a.look, request: shown, gpuMs: a.effect ? null : from?.gpuMs ?? null };
          this.draft.add(version, a.effect ?? effect);
          this.known = version;
          if (this.active) this.all.display();
        } else this.known = from;
        this.say(a.say || 'Done.', 'claude'); this.draw();
        return;
      }
      if (repairs === REPAIRS) { this.say(`Fluxbot couldn't get this to work, so nothing changed: ${problems[0]}`, 'warn'); return; }
      this.say(`${a.problems.length ? "That answer couldn't be used" : "The new code doesn't run"}. Fluxbot is fixing it (${repairs + 1} of ${REPAIRS})`, 'note');
      text = await put(brief, repairMessage(problems), true);
    }
  }

  setMode(mode: Mode) { if (this.busy || mode === this.mode) return; this.mode = mode; this.known = null; this.draw(); this.all.drawTabs(); this.all.save(this); }
  goTo(at: number) { if (!this.draft || !this.active) return; this.all.hooks.settle(); this.draft.at = at; this.all.display(); this.draw(); this.all.save(this); }
  private discard() {
    this.all.hooks.settle(); this.draft = null; this.known = null;
    this.say(`The draft is gone. This is ${this.base.name} again.`, 'note'); this.all.display(); this.draw();
  }

  /** The time a frame of the version on the screen takes, once it has settled. */
  measured(gpuMs: number) {
    const v = this.draft?.version;
    if (!v || (v.gpuMs !== null && Math.abs(v.gpuMs - gpuMs) < 0.3)) return;
    v.gpuMs = gpuMs; this.drawNumbers(); this.all.save(this);
  }
  private drawNumbers() {
    const v = this.draft?.version;
    setText(this.numbers, !v ? 'Fluxbot rewrites a copy. The original stays as it is.' : `${v.gpuMs === null ? '' : `${v.gpuMs.toFixed(1)} ms${v.gpuMs > LIMIT_MS ? ', not optimized yet' : ''}: `}${v.request}`);
    this.numbers.title = v?.request ?? '';
  }

  draw() {
    const mode = (m: Mode, textContent: string, title: string) => {
      const b = h('button', { textContent, title, className: this.mode === m ? 'on' : '', ariaPressed: String(this.mode === m), disabled: this.busy });
      b.onclick = () => this.setMode(m);
      return b;
    };
    this.modes.replaceChildren(mode('tune', 'Tune', 'Changes sliders and connections'), mode('create', 'Create', 'Rewrites the code of a copy: anything goes, whatever it costs'));
    this.strip.hidden = this.mode === 'tune' && !this.draft;
    if (this.strip.hidden) return;
    const { draft } = this, chips = (draft?.versions ?? []).map((v, i) => {
      const b = h('button', { textContent: i ? String(i) : 'Original', title: v.request, className: i === draft!.at ? 'on' : '' });
      b.onclick = () => this.goTo(i);
      return b;
    });
    const optimize = h('button', { textContent: 'Optimize', title: `Makes a cheaper version, under ${LIMIT_MS} ms, that looks as much the same as possible`, disabled: this.busy });
    optimize.onclick = () => void this.ask(optimizeRequest(draft?.version.gpuMs ?? null), 'Optimize');
    const discard = twice(h('button', { textContent: 'Discard', title: 'Throws the draft away and goes back to the original', disabled: this.busy }), 'Discard all versions?', () => this.discard());
    this.drawNumbers();
    this.strip.replaceChildren(...(chips.length ? [h('div', { className: 'versions', role: 'group', ariaLabel: 'Versions' }, ...chips)] : []), this.numbers,
      h('div', { className: 'row' }, this.mode === 'create' && optimize, draft && discard, this.mode === 'create' && h('small', { textContent: 'Experimental: may stutter' })));
    this.strip.querySelector('.versions .on')?.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  }
}

export class Agents {
  readonly root: HTMLElement;
  readonly hooks: Hooks;
  readonly usage = new Usage();
  active: Agent;
  /** The open tab's draft is on the screen, and not just the effect it came from. */
  private draftOn = false;
  private list: Agent[] = [];
  private tabs = h('div', { className: 'tabs', role: 'tablist' });
  private body = h('div', { className: 'body' });
  private unsaved = new Set<Agent>();
  private timer = 0;
  private isOpen = false;

  /** `effect`: what is on the screen, which wins from what was open last time. */
  constructor(hooks: Hooks, effect: Effect) {
    this.hooks = hooks;
    let last = '';
    try {
      const { ids, active } = JSON.parse(localStorage.getItem(LIST) ?? '{"ids":[]}') as { ids: string[]; active: string };
      last = active;
      for (const id of ids) {
        const s = JSON.parse(localStorage.getItem(keyOf(id)) ?? 'null') as Saved | null, base = s && hooks.find(s.base);
        if (s && base) this.list.push(new Agent(this, base, s.mode === 'create' ? 'create' : 'tune', MODELS.includes(s.model) ? s.model : USUAL_MODEL, id, s));
      }
    } catch { /* start with a new one */ }
    this.active = this.list.find(a => a.id === last) ?? this.list[0] ?? this.make(effect);
    this.root = h('section', { className: 'chat' }, h('div', { className: 'head' }, h('h2', { textContent: 'Fluxbot' }), this.usage.root), this.tabs, this.body);
    this.picked(effect);
    addEventListener('pagehide', () => this.write());
  }

  private make(base: Effect, mode: Mode = 'tune') {
    const a = new Agent(this, base, mode, MODELS.find(m => m === localStorage.getItem('fluxdesigner model')) ?? USUAL_MODEL);
    this.list.push(a); this.save(a);
    return a;
  }

  /** The effect on the screen: the draft's version, or the effect itself. */
  get effect() { return this.draftOn && this.active.draft ? this.active.draft.effect : this.active.base; }
  get draft() { return this.draftOn ? this.active.draft : null; }
  display() { this.draftOn = !!this.active.draft; this.hooks.display(this.effect); this.active.draw(); }
  /** The version on the screen lost the GPU: back to the original, or it would happen again and again. */
  crashed() { if (!this.draft?.at) return; this.draft.at = 0; this.display(); this.active.say('That version crashed the GPU, so this is the original again.', 'warn'); }
  /** FluxDesigner opens: a draft from last time comes back. */
  open() { this.isOpen = true; if (this.active.draft && !this.draftOn) { this.hooks.settle(); this.display(); } }
  close() { this.isOpen = false; }
  stepBack() { if (this.draft?.at) this.active.goTo(this.draft.at - 1); }
  /** The look of a draft belongs to its version. False if there is none, and it is remembered elsewhere. */
  keepLook(look: Look) { if (!this.draft) return false; this.draft.version.look = look; this.save(this.active); return true; }

  /** Another effect came on the screen, by a key or the menu. A tab with a conversation or a draft isn't taken over. */
  picked(effect: Effect) {
    if (this.active.base !== effect) {
      const there = this.list.find(a => a.base === effect);
      if (there) this.active = there; else if (this.active.inUse) this.active = this.make(effect); else this.active.move(effect);
    }
    // the effect itself was asked for: in a draft that is the first version
    this.draftOn = this.isOpen && !!this.active.draft;
    if (this.draftOn) this.active.draft!.at = 0;
    this.active.unseen = false;
    this.draw();
  }

  private openTab(a: Agent) {
    if (a === this.active) return;
    this.hooks.settle(); this.active = a; a.unseen = false;
    this.display(); this.draw(); this.late(a);
  }
  private late(a: Agent) { const { waiting } = a; a.waiting = null; waiting?.(); }
  private remove(a: Agent) {
    const at = this.list.indexOf(a), next = this.list[at + 1] ?? this.list[at - 1];
    if (!next) return;
    if (a === this.active) this.openTab(next);
    a.end(); this.list.splice(this.list.indexOf(a), 1); this.unsaved.delete(a);
    localStorage.removeItem(keyOf(a.id)); this.write(); this.draw();
  }

  private draw() {
    this.body.replaceChildren(this.active.root); this.active.draw(); this.drawTabs(); this.write();
  }
  drawTabs() {
    if (!this.active) return;               // still being made
    const count = new Map<string, number>();
    const tabs = this.list.map(a => {
      const n = (count.get(a.base.name) ?? 0) + 1; count.set(a.base.name, n);
      const open = h('button', { role: 'tab', ariaSelected: String(a === this.active), title: `${a.base.name}, ${a.mode === 'create' ? 'Create' : 'Tune'} mode${a.busy ? ', working' : a.unseen ? ', has answered' : ''}` }, `${a.base.name}${n > 1 ? ` ${n}` : ''}`, a.mode === 'create' && h('i', { textContent: 'create' }));
      open.onclick = () => this.openTab(a);
      const close = h('button', { className: 'close', textContent: '×', title: 'Close this agent' });
      if (a.made) twice(close, 'Discard its draft?', () => this.remove(a)); else close.onclick = () => this.remove(a);
      a.tab.className = `tab${a === this.active ? ' on' : ''}${a.busy ? ' working' : ''}${a.unseen ? ' unseen' : ''}`;
      a.tab.replaceChildren(open, ...(this.list.length > 1 ? [close] : []));
      return a.tab;
    });
    const plus = h('button', { className: 'plus', textContent: '+', title: 'Another agent, for the same effect. Pick an effect to give it something else', ariaLabel: 'New agent' });
    plus.onclick = () => this.openTab(this.make(this.active.base, this.active.mode));
    this.tabs.replaceChildren(...tabs, plus);
  }

  save(a: Agent) { this.unsaved.add(a); this.timer ||= window.setTimeout(() => this.write(), 500); }
  private write() {
    clearTimeout(this.timer); this.timer = 0;
    try {
      for (const a of this.unsaved) if (this.list.includes(a)) localStorage.setItem(keyOf(a.id), JSON.stringify(a.saved));
      localStorage.setItem(LIST, JSON.stringify({ ids: this.list.map(a => a.id), active: this.active.id }));
    } catch (e) { console.warn('Fluxbot has too much to remember after a reload. Keep what you like and discard the rest.', e); }
    this.unsaved.clear();
  }
}
