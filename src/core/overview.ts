/** All effects at once, by page, each with a picture. */
import { PAGE_SIZE, thumbnail } from './sets.ts';
import type { Page } from './sets.ts';

export class Overview<T extends { name: string }> {
  private root: HTMLElement;
  private pages: Page<T>[];
  private choose: (effect: T) => void;

  constructor(root: HTMLElement, pages: Page<T>[], choose: (effect: T) => void) { this.root = root; this.pages = pages; this.choose = choose; addEventListener('resize', () => this.fit()); }

  get open() { return !this.root.hidden; }

  toggle(current: T, on = !this.open) {
    this.root.hidden = !on;
    if (!on) { this.root.replaceChildren(); return; }
    this.root.replaceChildren(...this.pages.map(page => {
      const group = document.createElement('section'), heading = document.createElement('h2'), grid = document.createElement('div');
      heading.textContent = page.name;
      grid.className = 'grid';
      grid.append(...page.effects.map((effect, i) => {
        const card = document.createElement('button'), picture = document.createElement('img'), name = document.createElement('span'), key = document.createElement('kbd');
        picture.src = thumbnail(effect.name); picture.alt = '';
        picture.onerror = () => { picture.style.visibility = 'hidden'; };       // new effects have no picture yet
        name.textContent = effect.name; key.textContent = page.extra ? '' : (page.effects.length > PAGE_SIZE ? `${Math.floor(i / PAGE_SIZE) + 1}/` : '') + (i % PAGE_SIZE + 1);      // page/key
        card.className = effect === current ? 'current' : '';
        card.append(picture, name, key);
        card.onclick = () => { this.toggle(current, false); this.choose(effect); };
        return card;
      }));
      group.append(heading, grid);
      return group;
    }));
    this.fit();
  }

  /** The largest cards with which everything is on the screen at once. */
  private fit() {
    if (!this.open) return;
    for (let wide = 460; wide >= 80; wide -= 4) {
      this.root.style.setProperty('--card', `${wide}px`);
      if (this.root.scrollHeight <= this.root.clientHeight) return;
    }
  }
}
