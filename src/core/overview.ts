/** All effects at once, by page, each with a picture. */
import { thumbnail } from './sets.ts';
import type { Page } from './sets.ts';

export class Overview<T extends { name: string }> {
  private root: HTMLElement;
  private pages: Page<T>[];
  private choose: (effect: T) => void;

  constructor(root: HTMLElement, pages: Page<T>[], choose: (effect: T) => void) { this.root = root; this.pages = pages; this.choose = choose; }

  get open() { return !this.root.hidden; }

  toggle(current: T, on = !this.open) {
    this.root.hidden = !on;
    if (!on) { this.root.replaceChildren(); return; }
    this.root.replaceChildren(...this.pages.flatMap(page => {
      const heading = document.createElement('h2'), grid = document.createElement('div');
      heading.textContent = page.name;
      grid.className = 'grid';
      grid.append(...page.effects.map((effect, i) => {
        const card = document.createElement('button'), picture = document.createElement('img'), name = document.createElement('span'), key = document.createElement('kbd');
        picture.src = thumbnail(effect.name); picture.alt = '';
        picture.onerror = () => { picture.style.visibility = 'hidden'; };       // new effects have no picture yet
        name.textContent = effect.name; key.textContent = page.extra ? '' : String(i + 1);
        card.className = effect === current ? 'current' : '';
        card.append(picture, name, key);
        card.onclick = () => { this.toggle(current, false); this.choose(effect); };
        return card;
      }));
      return [heading, grid];
    }));
    this.root.scrollTop = 0;
  }
}
