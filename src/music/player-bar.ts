/** Play, pause and seek for an audio file. */
import type { AudioFile } from './audio-file.ts';

const clock = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;

export class PlayerBar {
  private root: HTMLElement;
  private button = document.createElement('button');
  private slider = document.createElement('input');
  private time = document.createElement('span');
  private file: AudioFile | null = null;
  private dragging = false;

  constructor(root: HTMLElement) {
    this.root = root;
    Object.assign(this.slider, { type: 'range', min: 0, max: 1, step: 0.1, value: 0 });
    this.button.onclick = () => { this.file?.pause(); this.button.blur(); };
    // the music jumps when the handle is let go, not at every step on the way
    this.slider.oninput = () => { this.dragging = true; this.label(+this.slider.value); };
    this.slider.onchange = () => { this.dragging = false; this.file?.seek(+this.slider.value); this.slider.blur(); };
    root.append(this.button, this.slider, this.time);
  }

  /** Called every frame. `file` is null when something else is playing; the bar hides then. */
  update(file: AudioFile | null, shown: boolean) {
    if (file !== this.file) { this.file = file; this.dragging = false; }
    this.root.hidden = !file || !shown;
    if (!file || !shown) return;
    const symbol = file.playing ? '❚❚' : '▶';
    if (this.button.textContent !== symbol) this.button.textContent = symbol;
    this.slider.disabled = !file.length;
    if (+this.slider.max !== file.length && file.length) this.slider.max = String(file.length);
    if (!this.dragging) { this.slider.value = String(file.position); this.label(file.position); }
  }

  private label(at: number) {
    const text = this.file?.length ? `${clock(at)} / ${clock(this.file.length)}` : this.file?.status ?? '';
    if (this.time.textContent !== text) this.time.textContent = text;
  }
}
