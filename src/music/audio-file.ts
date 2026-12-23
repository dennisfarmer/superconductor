/** Plays an audio file, looped, and listens to it. Needs nothing but the file. */
import { Analyzer, findBeats, WINDOW } from './analysis.ts';
import { Shaper } from './signals.ts';
import type { MusicSource, Signals } from './signals.ts';

export class AudioFile implements MusicSource {
  readonly name: string;
  status = 'loading';
  private context = new AudioContext();
  private samples = new Float32Array(WINDOW);
  private shaper = new Shaper();
  private analyser: AnalyserNode | null = null;
  private analyzer = new Analyzer(this.context.sampleRate);
  private grid: ReturnType<typeof findBeats> = { bpm: 0, beats: [], first: 0 };
  private audio: AudioBuffer | null = null;
  private player: AudioBufferSourceNode | null = null;
  private started = 0;

  /** Call this from a click or a key press: browsers don't start sound otherwise. */
  constructor(name: string, file: Promise<ArrayBuffer>) {
    this.name = name;
    void this.context.resume();
    file.then(data => this.context.decodeAudioData(data)).then(audio => {
      const left = audio.getChannelData(0), right = audio.getChannelData(audio.numberOfChannels - 1);
      this.grid = findBeats(left.map((x, i) => (x + right[i]) / 2), audio.sampleRate);
      this.analyser = new AnalyserNode(this.context, { fftSize: WINDOW });
      this.analyser.connect(this.context.destination);
      this.audio = audio;
      this.seek(0);
    }).catch(e => { this.status = `can't play it: ${e instanceof Error ? e.message : e}`; });
  }

  /** Seconds, or 0 until it has loaded. */
  get length() { return this.audio?.duration ?? 0; }
  get position() { return this.audio ? (this.context.currentTime - this.started) % this.length : 0; }
  get playing() { return this.context.state === 'running'; }

  /** Jumps to a time in seconds; stays paused if it was. */
  seek(to: number) {
    if (!this.audio || !this.analyser) return;
    const at = Math.min(Math.max(0, to), this.length - 0.05);
    this.player?.stop(); this.player?.disconnect();
    this.player = new AudioBufferSourceNode(this.context, { buffer: this.audio, loop: true });
    this.player.connect(this.analyser);
    this.player.start(0, at);
    this.started = this.context.currentTime - at;
  }

  pause() { void (this.context.state === 'running' ? this.context.suspend() : this.context.resume()); }
  stop() { void this.context.close(); }

  read(dt: number): Signals {
    if (!this.analyser) return this.shaper.out;
    if (this.context.state !== 'running') { this.status = 'paused (space to play)'; return this.shaper.rest(dt); }
    this.analyser.getFloatTimeDomainData(this.samples);
    this.shaper.apply(this.analyzer.read(this.samples, dt), dt);
    const t = this.position, { beats, bpm, first } = this.grid;
    this.status = `${bpm.toFixed(0)} bpm, ${t.toFixed(0)} of ${this.length.toFixed(0)} s`;
    let i = beats.findIndex(b => b > t);
    if (i < 0) i = beats.length;
    const from = beats[i - 1] ?? 0, to = beats[i] ?? from + 60 / (bpm || 120);
    return this.shaper.tempo(Math.max(0, i - 1 - first + 4 + (t - from) / (to - from)));
  }
}
