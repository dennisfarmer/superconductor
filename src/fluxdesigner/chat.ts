/** The text box in FluxDesigner: ask for a change in words. Claude answers with a new look, which is put on as one step that
 *  can be undone. The server side is tools/claude-plugin.ts. */
import type { Look } from '../engine/connections.ts';
import type { Effect } from '../engine/effect.ts';
import { briefOf, message, MODELS, readAnswer, USUAL_MODEL } from './brief.ts';
import { choose, h } from './dom.ts';
import { Usage } from './usage.ts';
import type { Limits } from './usage.ts';
import { VimBox } from './vim-box.ts';

type Reply = { text: string; fresh: number; cached: number; written: number; ms: number; limits?: Limits | null };
type Hooks = { effect(): Effect; look(): Look; heard(): Record<string, [number, number]>; wear(look: Look): void; close(): void };

export class ChatBox {
  readonly root: HTMLElement;
  private hooks: Hooks;
  private log = h('div', { className: 'log' });
  private text = new VimBox('Make the cracks rarer, and the lines thicker when it gets loud', 'What should change?', () => { if (!this.busy) void this.ask(); }, () => this.hooks.close());
  private send = h('button', { textContent: 'Send' });
  private usage = new Usage();
  private id = crypto.randomUUID();
  private asked = 0;                        // counts, so an answer that comes too late is recognised
  private busy = false;
  private model = MODELS.find(m => m === localStorage.getItem('fluxdesigner model')) ?? USUAL_MODEL;

  constructor(hooks: Hooks) {
    this.hooks = hooks;
    const again = h('button', { textContent: 'New chat', title: 'Claude forgets this conversation. The look stays' });
    again.onclick = () => this.restart();
    this.send.onclick = () => { if (this.busy) this.stop(); else void this.ask(); };
    const model = choose(MODELS.map(value => ({ value, label: value[0].toUpperCase() + value.slice(1) })), this.model, v => { this.model = v; localStorage.setItem('fluxdesigner model', v); }, 'The model that answers from the next message on. The conversation goes on');
    model.ariaLabel = 'Model';
    this.root = h('section', { className: 'chat' }, h('div', { className: 'head' }, h('h2', { textContent: 'Ask Claude' }), this.usage.root, model, again), this.log, h('div', { className: 'ask' }, this.text.root, this.send));
    this.log.ariaLive = 'polite';
  }

  focus() { this.text.focus(); }

  /** Also when another effect comes on: Claude was told about the last one. */
  restart() {
    if (this.busy) this.stop();
    this.id = crypto.randomUUID(); this.log.replaceChildren(); this.usage.clear();
  }

  private stop() {
    this.asked++; this.working(false); this.say('Stopped.', 'note');
    void this.post('stop', {}).catch(() => { /* nothing left to stop */ });
  }
  private working(on: boolean) { this.busy = on; this.send.textContent = on ? 'Stop' : 'Send'; this.root.classList.toggle('busy', on); }
  private say(text: string, kind: 'mine' | 'claude' | 'note' | 'warn', ...more: Node[]) {
    const p = h('p', { className: kind }, text, ...more);
    this.log.append(p); p.scrollIntoView({ block: 'nearest' });
    return p;
  }
  private async post(what: string, body: unknown): Promise<Reply> {
    const r = await fetch(`/claude/${what}`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    if (!r.headers.get('content-type')?.includes('json')) throw new Error('This only works while the page is run with make');
    const data = await r.json() as Reply & { error?: string };
    if (!r.ok) this.usage.show(data.limits);
    if (!r.ok) throw new Error(data.error ?? `error ${r.status}`);
    return data;
  }

  private async ask() {
    const request = this.text.text.trim();
    if (!request) return;
    const mine = ++this.asked, { hooks } = this, effect = hooks.effect(), { model } = this, brief = briefOf(effect), before = hooks.look();
    this.text.text = ''; this.say(request, 'mine'); this.working(true);
    const put = async (text: string) => {
      const r = await this.post('ask', { chat: this.id, brief, text, model });
      this.usage.show(r.limits, mine === this.asked ? r : undefined);
      return readAnswer(effect, r.text);
    };
    try {
      let a = await put(message(request, before, hooks.heard()));
      // one chance to put a mistake right
      if (a.problems.length && mine === this.asked) a = await put(`That can't be used: ${a.problems.join('; ')}. Answer the same request again, with one JSON object as described.`);
      if (mine !== this.asked) return;
      if (a.problems.length) this.say(`Claude's answer couldn't be used, so nothing changed: ${a.problems.join('; ')}`, 'warn');
      else if (!a.look || JSON.stringify(a.look) === JSON.stringify(before)) this.say(a.say, 'claude');
      else if (JSON.stringify(hooks.look()) === JSON.stringify(before)) { hooks.wear(a.look); this.say(a.say, 'claude'); }
      else {
        // changed by hand in the meantime, which the answer knows nothing about
        const use = h('button', { textContent: 'Use it anyway' }), look = a.look;
        use.onclick = () => { use.remove(); if (hooks.effect() === effect) hooks.wear(look); };
        this.say(`${a.say} You changed the look while Claude was answering, so this isn't on yet. `, 'claude', use);
      }
    } catch (e) {
      if (mine !== this.asked) return;
      this.say(e instanceof Error ? e.message : String(e), 'warn');
      if (!this.text.text) this.text.text = request;
    } finally { if (mine === this.asked) this.working(false); }
  }
}
