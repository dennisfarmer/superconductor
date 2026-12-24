/** Test points: stand-ins for tracked objects that you place and drag with the mouse. They go
 *  through the same path as tracking, so an effect can't tell the difference.
 *
 *  Click empty space: add.  Drag: move.  Scroll on a point: resize.  Right-click: menu. */
import { closeMenu, onRightClick, openMenu } from './menu.ts';
import type { Item } from './menu.ts';
import { MAX_OBJECTS } from './objects.ts';
import type { Objects, Sighting } from './objects.ts';

const COLORS: [number, number, number][] = [[1, .5, .2], [.2, 1, .75], [.75, .45, 1], [1, .85, .3], [.35, .65, 1], [1, .35, .55]];
const SAVED = 'test points';
/** What the points need to know about effects. A point can have an effect of its own, by name. */
export type Hooks = {
  roles(own: string | null): string[];
  /** Menu lines to choose a point's own effect; `set` takes the choice. */
  items(own: string | null, set: (own: string | null) => void): Item[];
  /** Called with the key it has in `Objects`. False: not possible. */
  give(key: string, own: string | null): boolean;
};

export class TestPoints {
  private points = new Map<string, { at: Sighting & { role: number }; own: string | null; ring: HTMLElement }>();
  private layer: HTMLElement;
  private hooks: Hooks;
  private next = 0;

  /** `background`: the menu for empty space. */
  constructor(layer: HTMLElement, hooks: Hooks, background: (x: number, y: number) => Item[]) {
    this.layer = layer;
    this.hooks = hooks;
    try { for (const p of JSON.parse(localStorage.getItem(SAVED) ?? '[]')) this.add(p.x, p.y, p.radius, p.role, p.own); } catch { /* start empty */ }
    onRightClick(e => {
      const key = (e.target as HTMLElement).dataset.key;
      openMenu(e.clientX, e.clientY, key === undefined ? background(e.clientX, e.clientY) : this.menu(key));
    });
    layer.addEventListener('pointerdown', e => {
      if (e.button !== 0) return;
      if (closeMenu()) return;                       // this click only closes the menu
      const key = (e.target as HTMLElement).dataset.key ?? this.add(this.at(e).x, this.at(e).y);
      if (key !== null) this.drag(key, e);
    });
  }

  get count() { return this.points.size; }

  /** Puts every circle and its label in place again. They are numbered in the order they were added. */
  refresh() { for (const key of this.points.keys()) this.place(key); }

  clear() { for (const key of [...this.points.keys()]) this.remove(key); }

  /** Called every frame: hands the points to `objects` like any other source. */
  send(objects: Objects, dt: number) { objects.update('test', [...this.points.values()].map(p => p.at), dt); }

  /** Where the mouse is on the picture, 0-1, also while the LED preview shrinks it. */
  private at(e: MouseEvent) { const b = this.layer.getBoundingClientRect(); return { x: (e.clientX - b.left) / b.width, y: (e.clientY - b.top) / b.height }; }

  private menu(key: string): Item[] {
    const p = this.points.get(key)!, roles = this.hooks.roles(p.own);
    return [
      { label: 'remove this circle', run: () => this.remove(key) },
      { heading: 'acts as' },
      ...roles.map((label, role) => ({ label, checked: p.at.role % roles.length === role, run: () => { p.at.role = role; this.place(key); this.save(); } })),
      ...this.hooks.items(p.own, own => { if (this.points.has(key) && this.hooks.give(`test:${key}`, own)) { p.own = own; this.place(key); this.save(); } }),
    ];
  }

  private add(x: number, y: number, radius = 0.04, role = 0, own: string | null = null): string | null {
    if (this.points.size >= MAX_OBJECTS) return null;
    const key = String(this.next++), ring = document.createElement('div');
    const at = { key, x, y, radius, role, color: COLORS[+key % COLORS.length], seen: true };
    ring.className = 'point';
    ring.dataset.key = key;
    ring.style.borderColor = `rgb(${at.color.map(c => c * 255).join()})`;
    ring.addEventListener('wheel', e => {
      e.preventDefault();
      at.radius = Math.min(0.2, Math.max(0.01, at.radius * Math.exp(-e.deltaY * 0.002)));
      this.place(key); this.save();
    }, { passive: false });
    this.layer.append(ring);
    this.points.set(key, { at, ring, own: own && this.hooks.give(`test:${key}`, own) ? own : null });
    this.place(key); this.save();
    return key;
  }

  private drag(key: string, start: PointerEvent) {
    const { at, ring } = this.points.get(key)!;
    const from = this.at(start), dx = at.x - from.x, dy = at.y - from.y;
    ring.setPointerCapture(start.pointerId);
    ring.onpointermove = e => {
      const now = this.at(e);
      at.x = Math.min(1, Math.max(0, now.x + dx));
      at.y = Math.min(1, Math.max(0, now.y + dy));
      this.place(key);
    };
    ring.onpointerup = ring.onpointercancel = () => { ring.onpointermove = null; this.save(); };
  }

  private remove(key: string) { this.hooks.give(`test:${key}`, null); this.points.get(key)?.ring.remove(); this.points.delete(key); this.refresh(); this.save(); }

  private place(key: string) {
    const { at, ring } = this.points.get(key)!;
    ring.style.left = `${at.x * 100}%`; ring.style.top = `${at.y * 100}%`; ring.style.width = `${at.radius * 200}%`;
    ring.dataset.label = `musiccoca${[...this.points.keys()].indexOf(key) + 1}`;
  }

  private save() { localStorage.setItem(SAVED, JSON.stringify([...this.points.values()].map(({ at, own }) => ({ x: at.x, y: at.y, radius: at.radius, role: at.role, ...(own ? { own } : {}) })))); }
}
