/** What effects know about the music, all smoothed for drawing. The names follow the Playback
 *  plugin's OSC messages (superconductor_playback docs/osc.md). */
export type Signals = {
  level: number;     // 0-1 loudness
  bass: number;      // 0-1 lowest bands
  treble: number;    // 0-1 highest bands
  hit: number;       // jumps to the hit's strength, then decays
  hitAge: number;    // seconds since the last hit
  beat: number;      // 0-1 through the beat
  bar: number;       // 0-1 through the bar
};

export interface SignalSource { readonly name: string; read(time: number, dt: number): Signals }

/** A made-up 100 bpm beat, to work on visuals without the music server. */
export class FakeMusic implements SignalSource {
  readonly name = 'fake music';
  private hit = 0;
  private hitAge = 9;
  private lastBeat = -1;

  read(time: number, dt: number): Signals {
    const beats = time * 100 / 60, beat = beats % 1, n = Math.floor(beats);
    this.hit *= Math.exp(-dt * 6);
    this.hitAge += dt;
    if (n !== this.lastBeat) {
      this.lastBeat = n;
      if (n % 4 !== 3) { this.hit = n % 4 === 0 ? 1 : 0.55; this.hitAge = 0; }
    }
    const swell = 0.5 + 0.5 * Math.sin(time * 0.35);
    return { level: 0.35 + 0.35 * swell + 0.2 * this.hit, bass: 0.25 + 0.7 * Math.exp(-beat * 4), treble: 0.2 + 0.4 * swell, hit: this.hit, hitAge: this.hitAge, beat, bar: (beats / 4) % 1 };
  }
}
