/** The controls for the live music: prompts, how closely to follow them, and tempo. */
import type { SuperConductor } from './superconductor.ts';

const SAVED = 'music panel';
type State = { prompts: { text: string; amount: number }[]; temperature: number; follow: number; bpm: number };
const START: State = { prompts: [{ text: 'warm lofi hip hop with soft drums', amount: 1 }, { text: 'dreamy electric piano', amount: 0.4 }, { text: 'driving techno', amount: 0 }], temperature: 1.3, follow: 3, bpm: 0 };

export class MusicPanel {
  private state: State = START;
  private root: HTMLElement;
  private live: () => SuperConductor | null;

  constructor(root: HTMLElement, live: () => SuperConductor | null) {
    this.root = root; this.live = live;
    try { this.state = { ...START, ...JSON.parse(localStorage.getItem(SAVED) ?? '{}') }; } catch { /* the defaults */ }
    this.draw();
  }

  /** Sends everything, e.g. when the music starts. */
  sendAll() { this.sendRecipe(); this.live()?.controls({ temperature: this.state.temperature, cfg_scales: { musiccoca: this.state.follow } }); if (this.state.bpm) this.live()?.tempo(this.state.bpm); }

  private sendRecipe() {
    const recipe = Object.fromEntries(this.state.prompts.filter(p => p.text.trim() && p.amount > 0).map(p => [p.text.trim(), p.amount]));
    if (Object.keys(recipe).length) this.live()?.recipe(recipe);
  }
  private save() { localStorage.setItem(SAVED, JSON.stringify(this.state)); }

  private slider(label: HTMLElement | string, value: number, min: number, max: number, step: number, show: (v: number) => string, change: (v: number) => void) {
    const row = document.createElement('label'), input = document.createElement('input'), text = document.createElement('span');
    Object.assign(input, { type: 'range', min, max, step, value });
    text.textContent = show(value);
    input.oninput = () => { text.textContent = show(+input.value); };
    input.onchange = () => { change(+input.value); this.save(); };
    row.append(label, input, text);
    return row;
  }

  private draw() {
    const { state, root } = this;
    const heading = document.createElement('b');
    heading.textContent = 'live music';
    root.replaceChildren(heading, ...state.prompts.map(p => {
      const text = document.createElement('input');
      text.value = p.text; text.placeholder = 'a prompt';
      text.onchange = () => { p.text = text.value; this.save(); this.sendRecipe(); };
      return this.slider(text, p.amount, 0, 1, 0.05, v => v.toFixed(2), v => { p.amount = v; this.sendRecipe(); });
    }));
    const add = document.createElement('button');
    add.textContent = '+ prompt';
    add.onclick = () => { state.prompts.push({ text: '', amount: 0.5 }); this.save(); this.draw(); };
    root.append(add,
      this.slider('temperature', state.temperature, 0.1, 3, 0.1, v => v.toFixed(1), v => { state.temperature = v; this.live()?.controls({ temperature: v }); }),
      this.slider('follow prompts', state.follow, -1, 7, 0.2, v => v.toFixed(1), v => { state.follow = v; this.live()?.controls({ cfg_scales: { musiccoca: v } }); }),
      this.slider('tempo', state.bpm || 59, 59, 180, 1, v => v < 60 ? 'free' : `${v}`, v => { state.bpm = v < 60 ? 0 : v; this.live()?.tempo(state.bpm || null); }));
  }
}
