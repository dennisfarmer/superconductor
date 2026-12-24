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
  private started = 0;         // when the audio clock was at second 0 of the song
  private around: { from: number; to: number } | null = null;
  private wanted = true;       // false once it is paused on purpose

  /** Outside a click or a key press the browser may hold the sound back; `unlock` starts it then. */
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
  get position() {
    if (!this.audio) return 0;
    const t = this.context.currentTime - this.started, l = this.around;
    return l ? l.from + Math.max(0, t - l.from) % (l.to - l.from) : t % this.length;
  }
  /** The part that repeats, in seconds, or null for the whole song. */
  get loop() { return this.around; }
  set loop(part: { from: number; to: number } | null) {
    const at = this.position;
    this.around = part && part.to - part.from > 0.2 ? { from: Math.max(0, part.from), to: Math.min(part.to, this.length) } : null;
    this.seek(at);
  }
  /** Where bars start, in seconds. */
  get bars() { return this.grid.beats.filter((_, i) => i >= this.grid.first && (i - this.grid.first) % 4 === 0); }
  /** The loudest sample in each of `count` equal parts, 0-1. */
  outline(count: number): Float32Array {
    const out = new Float32Array(count), x = this.audio?.getChannelData(0);
    if (x) for (let i = 0; i < count; i++) for (let k = Math.floor(i * x.length / count), end = (i + 1) * x.length / count; k < end; k += 16) out[i] = Math.max(out[i], Math.abs(x[k]));
    return out;
  }
  get playing() { return this.context.state === 'running'; }

  /** Jumps to a time in seconds; stays paused if it was. Outside the part that repeats, it goes to its start. */
  seek(to: number) {
    if (!this.audio || !this.analyser) return;
    const l = this.around, at = l && (to < l.from || to >= l.to) ? l.from : Math.min(Math.max(0, to), this.length - 0.05);
    this.player?.stop(); this.player?.disconnect();
    this.player = new AudioBufferSourceNode(this.context, { buffer: this.audio, loop: true, loopStart: l?.from ?? 0, loopEnd: l?.to ?? 0 });
    this.player.connect(this.analyser);
    this.player.start(0, at);
    this.started = this.context.currentTime - at;
  }

  pause() {
    this.wanted = !this.playing;
    void (this.wanted ? this.context.resume() : this.context.suspend());
  }
  /** Loaded, but the browser wants a click or a key press before it plays sound. */
  get blocked() { return this.wanted && !!this.audio && !this.playing; }
  /** Call this from a click or a key press. Does nothing if it plays, or was paused on purpose. */
  unlock() { if (this.wanted && !this.playing) void this.context.resume(); }
  stop() { void this.context.close(); }

  read(dt: number): Signals {
    if (!this.analyser) return this.shaper.out;
    if (this.context.state !== 'running') { this.status = this.wanted ? 'click or press a key for sound' : 'paused (space to play)'; return this.shaper.rest(dt); }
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
