/** A look at the table from above with its LED strip on: the picture shrinks a little, and the light
 *  falls on the floor round it. */
import { ACROSS, DOWN, LED_COUNT } from './leds.ts';

export const MARGIN = 0.11;     // how much of each side the floor takes; index.html uses the same number

export class LedPreview {
  private canvas: HTMLCanvasElement;
  private table: HTMLElement;
  private context: CanvasRenderingContext2D;

  constructor(canvas: HTMLCanvasElement, table: HTMLElement) {
    this.canvas = canvas; this.table = table;
    canvas.width = 960; canvas.height = 540;
    this.context = canvas.getContext('2d')!;
  }

  show(on: boolean) { this.canvas.hidden = !on; this.table.classList.toggle('leds', on); }

  draw(colors: Float32Array) {
    const g = this.context, { width: w, height: h } = this.canvas, x0 = w * MARGIN, y0 = h * MARGIN, tw = w - 2 * x0, th = h - 2 * y0;
    g.globalCompositeOperation = 'source-over';
    g.fillStyle = '#060606'; g.fillRect(0, 0, w, h);
    g.globalCompositeOperation = 'lighter';
    const spots: [number, number, string][] = [];
    for (let i = 0; i < LED_COUNT; i++) {
      let x: number, y: number;
      if (i < ACROSS) { x = (i + .5) / ACROSS; y = 0; }
      else if (i < ACROSS + DOWN) { x = 1; y = (i - ACROSS + .5) / DOWN; }
      else if (i < 2 * ACROSS + DOWN) { x = 1 - (i - ACROSS - DOWN + .5) / ACROSS; y = 1; }
      else { x = 0; y = 1 - (i - 2 * ACROSS - DOWN + .5) / DOWN; }
      const px = x0 + x * tw, py = y0 + y * th, rgb = [0, 1, 2].map(c => Math.round(colors[i * 3 + c] * 255)).join();
      const pool = g.createRadialGradient(px, py, 0, px, py, h * 0.15);
      pool.addColorStop(0, `rgba(${rgb},.30)`); pool.addColorStop(.35, `rgba(${rgb},.11)`); pool.addColorStop(1, `rgba(${rgb},0)`);
      g.fillStyle = pool; g.fillRect(px - h * .15, py - h * .15, h * .3, h * .3);
      spots.push([px + (x === 1 ? 4 : x === 0 ? -4 : 0), py + (y === 1 ? 4 : y === 0 ? -4 : 0), rgb]);
    }
    for (const [x, y, rgb] of spots) { g.fillStyle = `rgb(${rgb})`; g.beginPath(); g.arc(x, y, 1.7, 0, 7); g.fill(); }
  }
}
