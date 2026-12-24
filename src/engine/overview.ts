/** All effects at once, each with a picture. They fill the screen exactly, collection after collection. */
import { labelOf, PAGE_SIZE, thumbnail } from './sets.ts';
import type { Page } from './sets.ts';

export class Overview<T extends { name: string; gpuMs?: number }> {
  private root: HTMLElement;
  private pages: Page<T>[];
  private choose: (effect: T) => void;
  private source: (effect: T) => { url: string | null; at?: string };

  constructor(root: HTMLElement, pages: Page<T>[], choose: (effect: T) => void, source: (effect: T) => { url: string | null; at?: string } = () => ({ url: null })) { this.source = source; this.root = root; this.pages = pages; this.choose = choose; addEventListener('resize', () => this.fit()); }

  get open() { return !this.root.hidden; }

  /** `choose`: what to do with the effect clicked this time, if not the usual. */
  toggle(current: T, on = !this.open, choose = this.choose) {
    this.root.hidden = !on;
    if (!on) { this.root.replaceChildren(); return; }
    this.root.replaceChildren(...this.pages.flatMap((page, p) => page.effects.map((effect, i) => {
      const card = document.createElement('button'), picture = document.createElement('img'), name = document.createElement('span'), key = document.createElement('kbd');
      picture.src = thumbnail(effect.name); picture.alt = '';
      picture.onerror = () => { picture.style.visibility = 'hidden'; };       // new effects have no picture yet
      name.textContent = card.title = labelOf(effect); key.textContent = page.extra ? '' : (page.effects.length > PAGE_SIZE ? `${Math.floor(i / PAGE_SIZE) + 1}/` : '') + (i % PAGE_SIZE + 1);      // page/key
      card.className = effect === current ? 'current' : '';
      card.style.setProperty('--hue', `${Math.round(p * 360 / this.pages.length)}`);      // a colour for each collection
      const { url, at } = this.source(effect);
      if (page.extra && url) {      // extras have no key, so there is room for a link to the video they come from
        key.textContent = `▶ ${at ?? ''}`; key.className = 'source'; key.title = 'source (inspiration)';
        key.onclick = e => { e.stopPropagation(); window.open(url, '_blank', 'noopener'); };
      }
      card.append(picture, name, key);
      if (!i) { const heading = document.createElement('h2'); heading.textContent = page.name; card.append(heading); }
      card.onclick = () => { this.toggle(current, false); choose(effect); };
      return card;
    })));
    this.fit();
  }

  /** The number of columns that gives the largest pictures. The rows share the height, so it never scrolls. */
  private fit() {
    if (!this.open) return;
    const { clientWidth: w, clientHeight: h } = this.root, count = this.root.children.length;
    let columns = 1, best = 0;
    for (let c = 1; c <= count; c++) {
      const size = Math.min(w / c, h / Math.ceil(count / c) * 16 / 9);
      if (size > best) { best = size; columns = c; }
    }
    this.root.style.gridTemplateColumns = `repeat(${columns}, minmax(0, 1fr))`;
    this.root.style.setProperty('--text', `${Math.max(8, Math.min(20, best * .055))}px`);
  }
}
