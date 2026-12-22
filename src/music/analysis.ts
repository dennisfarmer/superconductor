/** Turns sound into what effects react to. Plain arithmetic on samples, so tests can run it on a
 *  file. The bands and loudness follow the Playback plugin's Features.cpp. */

export const BANDS = 16;
export const NOTES = 48;                  // semitones
export const LOWEST_NOTE = 36;            // MIDI: C2, 65 Hz, up to B5

/** In-place complex FFT; the length is a power of two. */
function fft(re: Float32Array, im: Float32Array) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const half = len >> 1, a = -2 * Math.PI / len, wr = Math.cos(a), wi = Math.sin(a);
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let k = i; k < i + half; k++) {
        const m = k + half, tr = re[m] * cr - im[m] * ci, ti = re[m] * ci + im[m] * cr;
        re[m] = re[k] - tr; im[m] = im[k] - ti; re[k] += tr; im[k] += ti;
        const next = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = next;
      }
    }
  }
}

class Spectrum {
  readonly size: number;
  readonly magnitude: Float32Array;
  private window: Float32Array;
  private re: Float32Array;
  private im: Float32Array;

  constructor(size: number) {
    this.size = size;
    this.magnitude = new Float32Array(size / 2);
    this.window = Float32Array.from({ length: size }, (_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / (size - 1)));
    this.re = new Float32Array(size); this.im = new Float32Array(size);
  }

  /** Reads `size` samples ending at `end`. A full-scale sine comes out near 0.5. */
  read(samples: Float32Array, end: number) {
    const { size, re, im } = this, from = end - size;
    for (let i = 0; i < size; i++) { re[i] = (samples[from + i] ?? 0) * this.window[i]; im[i] = 0; }
    fft(re, im);
    for (let k = 0; k < size / 2; k++) this.magnitude[k] = Math.hypot(re[k], im[k]) * 2 / size;
    return this.magnitude;
  }
}

/** Finds sudden growth in one part of the spectrum. The threshold follows the music, so it works on
 *  quiet and loud passages alike. */
class Hits {
  strength = 0;                // of a hit on this update, otherwise 0
  private recent = new Float32Array(40);
  private at = 0;
  private last = 0;
  private since = 1;
  private loudest = 0.02;
  private gap: number;
  private share: number;
  /** `gap`: shortest time between two. `share`: how big one must be next to the biggest lately. */
  constructor(gap: number, share: number) { this.gap = gap; this.share = share; }

  read(flux: number, dt: number) {
    let mean = 0;
    for (const x of this.recent) mean += x / this.recent.length;
    this.loudest = Math.max(flux, this.loudest * Math.exp(-dt / 6), 0.02);
    this.since += dt;
    const hit = flux > mean * 1.6 + this.share * this.loudest && flux > this.last && this.since > this.gap;
    this.strength = hit ? Math.min(1, 0.25 + 0.75 * flux / this.loudest) : 0;
    if (hit) this.since = 0;
    this.recent[this.at++ % this.recent.length] = flux; this.last = flux;
  }
}

export type Heard = {
  level: number;               // 0-1 loudness
  bands: Float32Array;         // 0-1, low to high, 40 Hz to 16 kHz
  notes: Float32Array;         // 0-1, one per semitone from LOWEST_NOTE
  kick: number; snare: number; hat: number;   // strength when one starts, otherwise 0
  brightness: number;          // 0-1, dull to bright
};

export const WINDOW = 8192;    // samples `Analyzer.read` looks back over

export class Analyzer {
  private rate: number;
  private fast = new Spectrum(1024);
  private mid = new Spectrum(2048);
  private slow = new Spectrum(WINDOW);
  private before = new Float32Array(512);
  private beforePlain = new Float32Array(512);
  private hits = { kick: new Hits(0.16, 0.25), snare: new Hits(0.16, 0.2), hat: new Hits(0.07, 0.15) };
  private edges: number[] = [];
  private loudestNote = 0.01;
  private heard: Heard = { level: 0, bands: new Float32Array(BANDS), notes: new Float32Array(NOTES), kick: 0, snare: 0, hat: 0, brightness: 0 };

  constructor(rate: number) {
    this.rate = rate;
    for (let b = 0; b <= BANDS; b++) {
      const bin = Math.round(40 * (Math.min(16000, rate / 2) / 40) ** (b / BANDS) / rate * 2048);
      this.edges.push(Math.min(1023, Math.max(bin, (this.edges.at(-1) ?? 0) + 1)));
    }
  }

  /** The newest samples up to `end`; `dt` is the time since the last call. The result is reused. */
  read(samples: Float32Array, dt: number, end = samples.length): Heard {
    const h = this.heard, db = (x: number) => Math.min(1, Math.max(0, 1 + 20 * Math.log10(x + 1e-9) / 60));
    let sum = 0;
    for (let i = end - 1024; i < end; i++) sum += (samples[i] ?? 0) ** 2;
    h.level = db(Math.sqrt(sum / 1024));

    const mid = this.mid.read(samples, end);
    let weight = 0, total = 0;
    for (let b = 0; b < BANDS; b++) {
      let e = 0;
      for (let k = this.edges[b]; k < this.edges[b + 1]; k++) e += mid[k] ** 2;
      h.bands[b] = db(Math.sqrt(e) * (1 + b * 0.25));     // music has less energy high up
      weight += h.bands[b] * b; total += h.bands[b];
    }
    h.brightness = total ? weight / total / (BANDS - 1) : 0;

    // drums: how much each range just grew. A snare is a thump and a hiss together.
    const fast = this.fast.read(samples, end), hz = this.rate / 1024;
    const grew = (from: number, to: number) => {
      let g = 0, n = 0;
      for (let k = Math.max(1, Math.round(from / hz)); k <= Math.min(511, Math.round(to / hz)); k++, n++) g += Math.max(0, Math.log1p(100 * fast[k]) - this.before[k]);
      return g / Math.max(1, n);
    };
    // plain size for the kick: on a log scale the faint low end of a snare looks as big
    let thump = 0;
    for (let k = 1; k <= Math.ceil(130 / hz); k++) thump += Math.max(0, fast[k] - this.beforePlain[k]);
    this.beforePlain.set(fast);
    const body = grew(170, 450), hiss = grew(1800, 6000), air = grew(7000, 14000);
    this.hits.kick.read(thump * 4, dt);
    this.hits.snare.read(Math.sqrt(body * hiss), dt);
    this.hits.hat.read(air, dt);
    for (let k = 1; k < 512; k++) this.before[k] = Math.log1p(100 * fast[k]);
    h.kick = this.hits.kick.strength; h.snare = this.hits.snare.strength; h.hat = this.hits.hat.strength;

    // notes: peaks of a long window, so neighbours a semitone apart separate
    const slow = this.slow.read(samples, end), step = this.rate / WINDOW;
    let loudest = 0;
    h.notes.fill(0);
    for (let k = 9; k * step < 1100; k++) {
      const a = slow[k - 1], b = slow[k], c = slow[k + 1];
      if (b < a || b <= c) continue;
      // the true top of the peak lies between bins; give it to the nearest semitone only
      const f = (k + 0.5 * (a - c) / (a - 2 * b + c || 1)) * step, n = Math.round(69 + 12 * Math.log2(f / 440)) - LOWEST_NOTE;
      if (n < 0 || n >= NOTES) continue;
      h.notes[n] = Math.max(h.notes[n], b * Math.sqrt(f / 200));
      loudest = Math.max(loudest, h.notes[n]);
    }
    this.loudestNote = Math.max(loudest, this.loudestNote * Math.exp(-dt / 5), 0.002);
    for (let n = 0; n < NOTES; n++) h.notes[n] = Math.min(1, (h.notes[n] / this.loudestNote) ** 1.3);
    return h;
  }
}

/** The beats of a whole recording, in seconds, and which of the first four starts a bar. Live music
 *  gets its beat from the server instead. (Dynamic programming after Ellis 2007.) */
export function findBeats(samples: Float32Array, rate: number): { bpm: number; beats: number[]; first: number } {
  const hop = 512, fps = rate / hop, frames = Math.floor(samples.length / hop), spectrum = new Spectrum(1024);
  const growth = new Float32Array(frames), low = new Float32Array(frames), before = new Float32Array(512);
  const lowTop = Math.ceil(140 / (rate / 1024));
  for (let f = 2; f < frames; f++) {
    const m = spectrum.read(samples, f * hop);
    for (let k = 1; k < 372; k++) {
      const now = Math.log1p(100 * m[k]), d = Math.max(0, now - before[k]);
      growth[f] += d; if (k <= lowTop) low[f] += d;
      before[k] = now;
    }
  }
  // even out loud and quiet passages
  const flat = new Float32Array(frames), reach = Math.round(fps * 1.5);
  let sum = 0;
  for (let f = 0; f < frames + reach; f++) {
    if (f < frames) sum += growth[f];
    if (f >= 2 * reach) sum -= growth[f - 2 * reach];
    const c = f - reach;
    if (c >= 0) flat[c] = Math.max(0, growth[c] - sum / Math.min(f + 1, 2 * reach));
  }
  let mean = 0;
  for (const x of flat) mean += x / frames;
  for (let f = 0; f < frames; f++) flat[f] /= mean || 1;

  let period = fps / 2, best = -1;
  for (let lag = Math.floor(fps * 60 / 180); lag <= Math.ceil(fps * 60 / 60); lag++) {
    const at = (l: number) => { let s = 0; for (let f = l; f < frames; f++) s += flat[f] * flat[f - l]; return s / (frames - l); };
    const score = (at(lag) + 0.5 * at(2 * lag) + 0.25 * at(4 * lag)) * Math.exp(-0.5 * (Math.log2(60 * fps / lag / 110) / 0.7) ** 2);
    if (score > best) { best = score; period = lag; }
  }
  const total = new Float32Array(frames), back = new Int32Array(frames).fill(-1);
  for (let f = 0; f < frames; f++) {
    let top = 0;
    for (let p = f - 2 * period; p <= f - Math.round(period / 2); p++) {
      if (p < 0) continue;
      const s = total[p] - 100 * Math.log((f - p) / period) ** 2;
      if (s > top) { top = s; back[f] = p; }
    }
    total[f] = flat[f] + top;
  }
  let f = frames - 1;
  for (let k = Math.max(0, frames - period); k < frames; k++) if (total[k] > total[f]) f = k;
  const frame: number[] = [];
  for (; f >= 0; f = back[f]) frame.unshift(f);
  // the beat with the most bass starts the bar
  const bass = [0, 0, 0, 0];
  frame.forEach((b, i) => { bass[i % 4] += Math.max(low[b - 1] ?? 0, low[b], low[b + 1] ?? 0); });
  const beats = frame.map(b => (b * hop - 256) / rate), n = beats.length - 1;
  return { bpm: n > 0 ? 60 * n / (beats[n] - beats[0]) : 0, beats, first: bass.indexOf(Math.max(...bass)) };
}
