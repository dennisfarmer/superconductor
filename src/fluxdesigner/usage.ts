/** The circle that fills up with the 5-hour limit of the account behind "Ask Claude". A click shows that and the weekly
 *  limit. The numbers come with every answer, so between answers they are as old as the last one. */
import { h, setText } from './dom.ts';

/** `used`: 0-1. `resets`: seconds since 1970. */
export type Limit = { used: number; resets: number };
export type Limits = { fiveHour: Limit | null; week: Limit | null; /** ms since 1970. */ at: number };
export type Reading = { fresh: number; cached: number; written: number; ms: number };

/** What is left of a reading once its period has ended: nothing. */
export const usedNow = (l: Limit | null, now: number) => !l ? null : now >= l.resets * 1000 ? 0 : Math.min(1, Math.max(0, l.used));
export function until(resets: number, now: number): string {
  const m = Math.max(0, Math.ceil((resets * 1000 - now) / 60_000));
  if (m < 60) return `${m} min`;
  if (m < 48 * 60) return `${Math.floor(m / 60)} h ${m % 60} min`;
  return `${Math.floor(m / 1440)} days ${Math.floor(m % 1440 / 60)} h`;
}
const ago = (at: number, now: number) => { const m = Math.floor((now - at) / 60_000); return m < 1 ? 'just now' : m < 60 ? `${m} min ago` : m < 48 * 60 ? `${Math.floor(m / 60)} h ago` : `${Math.floor(m / 1440)} days ago`; };
const SAVED = 'fluxdesigner usage';

export class Usage {
  readonly root: HTMLElement;
  private ring = h('i');
  private button = h('button', { className: 'usage' }, this.ring);
  private card = h('div', { className: 'usage-card', popover: 'auto' });
  private limits: Limits | null = null;
  private last: Reading | null = null;

  constructor() {
    try { this.limits = JSON.parse(localStorage.getItem(SAVED) ?? 'null') as Limits | null; } catch { /* none yet */ }
    this.root = h('span', {}, this.button, this.card);
    this.button.popoverTargetElement = this.card;
    this.card.addEventListener('beforetoggle', e => {
      if ((e as ToggleEvent).newState !== 'open') return;
      const b = this.button.getBoundingClientRect();
      this.card.style.right = `${innerWidth - b.right}px`; this.card.style.bottom = `${innerHeight - b.top + 8}px`;
      this.draw();
    });
    setInterval(() => this.draw(), 30_000);
    this.draw();
  }

  show(limits: Limits | null | undefined, last?: Reading) {
    if (limits) { this.limits = limits; localStorage.setItem(SAVED, JSON.stringify(limits)); }
    if (last) this.last = last;
    this.draw();
  }
  /** A new conversation. The limits stay. */
  clear() { this.last = null; this.draw(); }

  private draw() {
    const now = Date.now(), { limits, last } = this, five = usedNow(limits?.fiveHour ?? null, now), week = usedNow(limits?.week ?? null, now), most = Math.max(five ?? 0, week ?? 0);
    const text = five === null ? 'Usage: known after the first answer' : `5-hour limit: ${Math.round(five * 100)}% used`;
    this.button.title = this.button.ariaLabel = text;
    this.ring.style.setProperty('--used', String(five ?? 0));
    // the colour warns for either limit, as the weekly one can run out first
    this.button.dataset.level = most >= 0.9 ? 'high' : most >= 0.75 ? 'raised' : '';
    const row = (name: string, l: Limit | null | undefined, used: number | null) => {
      const bar = h('u'); bar.style.setProperty('--used', String(used ?? 0)); if ((used ?? 0) >= 0.75) bar.dataset.level = used! >= 0.9 ? 'high' : 'raised';
      return h('div', {}, h('b', { textContent: name }), h('span', { textContent: used === null ? 'not known yet' : `${Math.round(used * 100)}% used` }), bar, h('small', { textContent: !l || used === null ? '' : used === 0 && now >= l.resets * 1000 ? 'Started over since the last answer' : `Starts over in ${until(l.resets, now)}` }));
    };
    const read = last ? last.fresh + last.cached : 0;
    this.card.replaceChildren(row('5-hour limit', limits?.fiveHour, five), row('Weekly limit', limits?.week, week),
      h('p', { textContent: limits ? `The whole account behind the token, as of ${ago(limits.at, now)}.` : 'The numbers come with the first answer.' }),
      ...(last ? [h('p', { textContent: `Last answer: read ${read.toLocaleString('en')} tokens, ${Math.round(100 * last.cached / Math.max(1, read))}% from the cache, in ${(last.ms / 1000).toFixed(1)} s.` })] : []));
    setText(this.ring, '');
  }
}
