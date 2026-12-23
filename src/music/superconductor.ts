/** The live music: this page plays what the SuperConductor server generates and can steer it.
 *  Protocol: the top of superconductor_server/mrt2_server.py. The server has one player at a time, so
 *  the Playback app and the Tracking page's sound have to be off. */
import { Analyzer, WINDOW } from './analysis.ts';
import { Shaper } from './signals.ts';
import type { MusicSource, Signals } from './signals.ts';

const RATE = 48000, BLOCKS_AHEAD = 3;

/** Plays blocks in order and says when each is used up. */
const WORKLET = `registerProcessor('blocks', class extends AudioWorkletProcessor {
  constructor() { super(); this.queue = []; this.at = 0; this.port.onmessage = e => { if (e.data) this.queue.push(e.data); else { this.queue = []; this.at = 0; } }; }
  process(_, [[left, right]]) {
    for (let i = 0; i < left.length; i++) {
      const block = this.queue[0];
      if (!block) return true;
      left[i] = block[this.at++]; right[i] = block[this.at++];
      if (this.at >= block.length) { this.queue.shift(); this.at = 0; this.port.postMessage('played'); }
    }
    return true;
  }
});`;

export type Controls = { temperature?: number; top_k?: number; cfg_scales?: { musiccoca?: number } };
type Tempo = { playing?: boolean; heard_bpm?: number | null; beat?: number | null; beat_frac?: number | null; beats_per_bar?: number | null; inputs?: { recipe?: Record<string, number> | null } };

export class SuperConductor implements MusicSource {
  readonly name = 'SuperConductor';
  status = 'connecting';
  private context = new AudioContext({ sampleRate: RATE });
  private analyser = new AnalyserNode(this.context, { fftSize: WINDOW });
  private samples = new Float32Array(WINDOW);
  private analyzer = new Analyzer(RATE);
  private shaper = new Shaper();
  private player: WebSocket | null = null;
  private input: WebSocket | null = null;
  private waiting: string[] = [];
  private closed = false;
  private model = '';
  private speed = 0;
  private problem = '';
  private timer = 0;
  private beats = 0;
  private bpm = 0;
  private perBar = 4;
  private http: string;
  private ws: string;

  /** Call this from a click or a key press. `ws`: the server; `http`: the same through the proxy. */
  constructor(ws = 'ws://localhost:9000', http = '/superconductor') {
    this.ws = ws; this.http = http;
    void this.context.resume();
    void this.start().catch(e => { this.problem = String(e); });
    this.timer = window.setInterval(() => void this.pollTempo(), 200);
  }

  private async start() {
    await this.context.audioWorklet.addModule(URL.createObjectURL(new Blob([WORKLET], { type: 'text/javascript' })));
    if (this.closed) return;
    const node = new AudioWorkletNode(this.context, 'blocks', { numberOfInputs: 0, outputChannelCount: [2] });
    node.connect(this.analyser).connect(this.context.destination);
    node.port.onmessage = () => { if (this.player?.readyState === WebSocket.OPEN) this.player.send('{"type":"ReceivedChunk","body":null}'); };
    this.connect(node);
  }

  private connect(node: AudioWorkletNode) {
    if (this.closed) return;
    const ws = this.player = new WebSocket(`${this.ws}/stream/playback`);
    ws.binaryType = 'arraybuffer';
    ws.onopen = () => { this.problem = ''; node.port.postMessage(null); ws.send(JSON.stringify({ type: 'Credits', body: { credits: BLOCKS_AHEAD } })); };
    ws.onmessage = e => {
      if (typeof e.data !== 'string') { const x = new Float32Array(e.data, 4); node.port.postMessage(x); return; }
      const { type, body } = JSON.parse(e.data);
      if (type === 'Ready') this.model = body.model;
      else if (type === 'Stats') this.speed = body.gen_ms_per_frame;
      else if (type === 'Error') this.problem = body.error;
    };
    ws.onclose = e => {
      this.model = '';
      this.problem = e.reason ? `${e.reason}: something else is playing the server's music` : 'no server on port 9000 (make server in superconductor_server)';
      setTimeout(() => this.connect(node), 2000);
    };
  }

  private async pollTempo() {
    if (!this.model) return;
    try {
      const t = await (await fetch(`${this.http}/tempo/status`)).json() as Tempo;
      this.bpm = t.playing ? t.heard_bpm ?? 0 : 0;
      this.perBar = t.beats_per_bar ?? 4;
      if (!t.inputs?.recipe || !Object.keys(t.inputs.recipe).length) this.problem = 'waiting for a prompt';
      else if (this.problem === 'waiting for a prompt') this.problem = '';
      if (t.beat === null || t.beat === undefined || !this.bpm) return;
      // ease towards the server's beat, by the shorter way round the bar
      const want = t.beat + (t.beat_frac ?? 0), now = this.beats % this.perBar;
      let off = want - now;
      off -= this.perBar * Math.round(off / this.perBar);
      this.beats = Math.max(0, this.beats + (Math.abs(off) > 0.5 ? off : off * 0.3));
    } catch { /* the server went away; the player socket reports it */ }
  }

  private send(type: string, body: unknown) {
    const text = JSON.stringify({ type, body });
    if (this.input?.readyState === WebSocket.OPEN) { this.input.send(text); return; }
    this.waiting.push(text);
    if (this.input?.readyState === WebSocket.CONNECTING) return;
    const ws = this.input = new WebSocket(`${this.ws}/stream/input`);
    ws.onopen = () => { for (const t of this.waiting.splice(0)) ws.send(t); };
    ws.onmessage = e => { const m = JSON.parse(e.data); if (m.type === 'Error') this.problem = m.body.error; };
    ws.onclose = () => { this.waiting.length = 0; };
  }

  /** What to play: prompts and how much of each. */
  recipe(recipe: Record<string, number>) { this.send('UpdateRecipe', { recipe }); }
  controls(controls: Controls) { this.send('UpdateControls', controls); }
  /** A tempo to hold, or null to let the model choose. */
  tempo(bpm: number | null) {
    void fetch(`${this.http}/tempo/${bpm === null ? 'free' : 'target'}`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(bpm === null ? null : { bpm }) })
      .catch(() => { this.problem = 'could not set the tempo'; });
  }

  pause() { void (this.context.state === 'running' ? this.context.suspend() : this.context.resume()); }
  stop() { this.closed = true; clearInterval(this.timer); this.player?.close(); this.input?.close(); void this.context.close(); }

  read(dt: number): Signals {
    this.status = this.problem || (this.context.state !== 'running' ? 'paused (space to play)' : `${this.model || 'connecting'}, ${this.speed.toFixed(0)} ms per 40 ms, ${this.bpm ? `${this.bpm.toFixed(0)} bpm` : 'finding the beat'}`);
    if (this.context.state !== 'running') return this.shaper.rest(dt);
    this.analyser.getFloatTimeDomainData(this.samples);
    this.shaper.apply(this.analyzer.read(this.samples, dt), dt);
    this.beats += dt * this.bpm / 60;
    return this.shaper.tempo(this.beats, this.perBar);
  }
}
