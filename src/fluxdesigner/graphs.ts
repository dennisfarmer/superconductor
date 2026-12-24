/** The last seconds of every signal, and drawings of them. */
import { LEVELS, MOMENTS, sourceOf, Wiring } from '../engine/connections.ts';
import type { Effect } from '../engine/effect.ts';
import type { Signals } from '../music/signals.ts';

const KEPT = 360;           // samples
const EVERY = 1 / 60;       // seconds between them, whatever the frame rate

export class History {
  now: Record<string, number> = {};
  private kept: Record<string, Float32Array> = Object.fromEntries([...Object.keys(LEVELS), ...Object.keys(MOMENTS)].map(k => [k, new Float32Array(KEPT)]));
  private at = 0;
  private late = 0;
  private fresh: Record<string, number> = {};
  // an effect with nothing but one trigger per moment, so moments are recognised exactly as connections see them
  private ear = new Wiring({ params: {}, triggers: Object.fromEntries(Object.keys(MOMENTS).map(k => [k, { label: k, about: '' }])),
    connections: Object.keys(MOMENTS).map(k => ({ when: k, moves: k, by: 1 })) } as unknown as Effect);

  add(s: Signals, dt: number) {
    this.ear.update(s, dt);
    for (const k of Object.keys(LEVELS)) this.now[k] = LEVELS[k].read(s);
    for (const k of Object.keys(MOMENTS)) {
      const t = this.ear.trigger(k);
      this.now[k] = t.strength * Math.exp(-t.age * 6);
      if (t.age === 0) this.fresh[k] = Math.max(this.fresh[k] ?? 0, t.strength);
    }
    for (this.late = Math.min(this.late + dt, 0.2); this.late >= EVERY; this.late -= EVERY) {
      this.at = (this.at + 1) % KEPT;
      for (const k in this.kept) this.kept[k][this.at] = LEVELS[k] ? this.now[k] : this.fresh[k] ?? 0;
      this.fresh = {};
    }
  }

  /** The lowest and highest each level was in the seconds that are kept. */
  range(): Record<string, [number, number]> {
    return Object.fromEntries(Object.keys(LEVELS).map(k => [k, [Math.min(...this.kept[k]), Math.max(...this.kept[k])]]));
  }

  /** `band`: the part of a level that a connection uses, shaded. */
  draw(canvas: HTMLCanvasElement, name: string, band?: [number, number]) {
    const w = canvas.clientWidth, hgt = canvas.clientHeight, dpr = devicePixelRatio, g = canvas.getContext('2d')!;
    if (!w || !hgt) return;
    if (canvas.width !== Math.round(w * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(hgt * dpr); }
    g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, hgt);
    const y = (v: number) => hgt - 1.5 - Math.min(1, Math.max(0, v)) * (hgt - 3), data = this.kept[name], n = Math.min(KEPT, Math.round(w * 1.5)), color = sourceOf(name).color;
    if (band) { const a = y(band[0]), b = y(band[1]); g.fillStyle = '#ffffff14'; g.fillRect(0, Math.min(a, b), w, Math.max(1, Math.abs(a - b))); }
    g.strokeStyle = g.fillStyle = color; g.lineWidth = 1.5; g.lineJoin = 'round';
    g.beginPath();
    for (let i = 0; i < n; i++) {
      const v = data[(this.at - n + 1 + i + KEPT) % KEPT], x = i / (n - 1) * w;
      if (MOMENTS[name]) { if (v) { g.moveTo(x, hgt); g.lineTo(x, y(v)); } } else if (i) g.lineTo(x, y(v)); else g.moveTo(x, y(v));
    }
    g.stroke();
  }
}
