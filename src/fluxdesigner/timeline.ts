/** The song under the picture: click to jump, drag to repeat a part, which snaps to whole bars. */
import type { AudioFile } from '../music/audio-file.ts';
import { h, setText } from './dom.ts';

const clock = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;

export class Timeline {
  readonly root: HTMLElement;
  private canvas = h('canvas', { title: 'Click to jump there. Drag to repeat a part' });
  private play = h('button', { title: 'Play or pause (space)' });
  private eight = h('button', { textContent: 'Repeat 8 bars', title: 'Repeat the eight bars from here on' });
  private all = h('button', { textContent: 'Whole song' });
  private time = h('span');
  private file: AudioFile | null = null;
  private outline: Float32Array | null = null;
  private dragged: { from: number; to: number } | null = null;

  constructor() {
    this.root = h('div', { className: 'timeline' }, this.play, this.canvas, this.time, this.eight, this.all);
    this.play.onclick = () => { this.file?.pause(); this.play.blur(); };
    this.eight.onclick = () => { const f = this.file; if (f) f.loop = this.bars(f.position, 8); this.eight.blur(); };
    this.all.onclick = () => { if (this.file) this.file.loop = null; this.all.blur(); };
    const at = (e: PointerEvent) => { const b = this.canvas.getBoundingClientRect(); return Math.min(1, Math.max(0, (e.clientX - b.left) / b.width)) * (this.file?.length ?? 0); };
    this.canvas.onpointerdown = e => {
      if (e.button !== 0 || !this.file?.length) return;
      const start = at(e), x = e.clientX;
      this.canvas.setPointerCapture(e.pointerId);
      this.canvas.onpointermove = m => { if (this.dragged || Math.abs(m.clientX - x) > 4) this.dragged = { from: Math.min(start, at(m)), to: Math.max(start, at(m)) }; };
      const end = (use: boolean) => {
        const f = this.file, d = this.dragged;
        this.canvas.onpointermove = this.canvas.onpointerup = this.canvas.onpointercancel = null; this.dragged = null;
        if (!use || !f) return;
        if (d) f.loop = this.snap(d.from, d.to);
        else { if (f.loop && (start < f.loop.from || start >= f.loop.to)) f.loop = null; f.seek(start); }
      };
      this.canvas.onpointerup = () => end(true); this.canvas.onpointercancel = () => end(false);
    };
  }

  /** `count` bars from the one that plays at `at`. */
  private bars(at: number, count: number) {
    const f = this.file!, bars = f.bars;
    if (bars.length < 2) return { from: at, to: Math.min(f.length, at + count * 2) };
    // near the end there may be fewer left, so it starts earlier
    const i = Math.max(0, Math.min(bars.length - 1 - count, bars.findLastIndex(b => b <= at + 0.05)));
    return { from: bars[i], to: bars[Math.min(bars.length - 1, i + count)] };
  }
  private snap(from: number, to: number) {
    const bars = this.file!.bars;
    if (bars.length < 2) return { from, to };
    const near = (t: number) => bars.reduce((best, _, i) => Math.abs(bars[i] - t) < Math.abs(bars[best] - t) ? i : best, 0), a = Math.min(near(from), bars.length - 2);
    return { from: bars[a], to: bars[Math.max(a + 1, near(to))] };
  }

  /** Called every frame. */
  update(file: AudioFile | null, otherwise: string) {
    if (file !== this.file) { this.file = file; this.outline = null; this.dragged = null; }
    const on = !!file?.length;
    for (const b of [this.play, this.eight, this.all]) b.hidden = !on;
    this.canvas.style.visibility = on ? '' : 'hidden';
    if (!file || !on) { setText(this.time, file ? file.status : otherwise); return; }
    setText(this.play, file.playing ? '❚❚' : '▶');
    setText(this.time, `${clock(file.position)} / ${clock(file.length)}`);
    this.all.disabled = !file.loop;
    const c = this.canvas, w = c.clientWidth, hgt = c.clientHeight, dpr = devicePixelRatio, g = c.getContext('2d')!, x = (t: number) => t / file.length * w;
    if (!w) return;
    if (c.width !== Math.round(w * dpr)) { c.width = Math.round(w * dpr); c.height = Math.round(hgt * dpr); this.outline = null; }
    this.outline ??= file.outline(Math.floor(w / 3));
    g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, hgt);
    const part = this.dragged ? this.snap(this.dragged.from, this.dragged.to) : file.loop, now = x(file.position);
    if (part) { g.fillStyle = '#ffb64826'; g.fillRect(x(part.from), 0, x(part.to) - x(part.from), hgt); }
    this.outline.forEach((v, i) => {
      const at = i * 3, inside = !part || (at >= x(part.from) - 1 && at < x(part.to));
      g.fillStyle = !inside ? '#3a3f47' : at < now ? '#c9ced6' : '#767e8a';
      const tall = Math.max(1, v * (hgt - 6)); g.fillRect(at, (hgt - tall) / 2, 2, tall);
    });
    g.fillStyle = '#ffb648'; g.fillRect(now - 1, 0, 2, hgt);
  }
}
