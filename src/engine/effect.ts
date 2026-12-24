/** An effect is one file: what it simulates, how music and objects move it, how it looks.
 *  README, "Adding an effect". All WGSL can use `W` (world.wgsl.ts), `P` (its sliders, by name)
 *  and the helpers in forces.wgsl.ts. */
import type { Connection } from './connections.ts';
import type { Glyphs } from './glyphs.ts';

export type Param = {
  value: number; min: number; max: number;
  /** What drives this part of the picture: 'kick', 'notes', 'circles', 'slow random drift', or
   *  'nothing: a fixed setting'. Say so when it is random. */
  from: string;
  /** What moving the slider changes, for someone who hasn't read the code. */
  about: string;
};

type Common = {
  name: string;
  /** Live sliders. */
  params: Record<string, Param>;
  /** Things the effect can do at one moment, such as throwing up sand. In WGSL `P.name` is how strong the last one was
   *  and `P.nameAge` the seconds since. `label` completes "on every kick, ...". */
  triggers?: Record<string, { label: string; about: string }>;
  /** Reactions that are part of the form itself, so they can only be switched off: `P.name` goes from 1 to 0. */
  reactions?: Record<string, { from: string; about: string }>;
  /** What the music does to the sliders and triggers, until someone changes it in FluxDesigner (connections.ts). */
  connections?: Connection[];
  /** What an object can act as. An object's `role` in WGSL is its place in this list; the first
   *  is the default. */
  roles: string[];
  /** Fills the inside of objects with the picture round them, in the final step only, so nothing moves
   *  differently. The radius it fills: `times` the object's own, plus `add` TV pixels. */
  inside?: { times: number; add: number };
  /** Reactions that are switched off at first. */
  off?: string[];
  /** Made in FluxDesigner's Create mode, so nobody checked its loops: the engine ends them (`guarded` in draft.ts). */
  made?: boolean;
  /** For those: the GPU time of a frame when it was kept, on the computer it was kept on. */
  gpuMs?: number;
};

/** Up to millions of points of light with momentum, leaving trails. */
export type ParticleEffect = Common & {
  kind: 'particles';
  count: number;
  /**  fn force(p: vec2f, v: vec2f, i: u32) -> vec2f   acceleration, TV pixels per second squared
   *   fn color(p: vec2f, v: vec2f, i: u32) -> vec3f   light the particle adds, 0-1 */
  wgsl: string;
};

/** A painted scene: a background, some simulated things (`state`), and layers of shapes. */
export type SceneEffect = Common & {
  kind: 'scene';
  /** Strength of the glow, and colour put back after bright light is rolled off (1: none). */
  look: { glow: number; saturation: number };
  state: {
    count: number;
    /** Starting values: a.xyzw then b.xyzw. */
    init: (i: number) => number[];
    /**  fn step(i: u32) -> State   the next state; `before[i]` holds the previous one */
    wgsl: string;
  };
  /** Points of light between the background and the layers, like a particle effect's. Its WGSL can
   *  read `state[i]`, so things can stir it. Cost grows with count times the states it loops over. */
  dust?: { count: number; wgsl: string };
  /** Letters and symbols. The background and layers can then use `glyph(k, q)` (glyphs.ts). */
  glyphs?: Glyphs;
  /** Helpers for the background and all layers. `state[i]` holds the current state. */
  common: string;
  /**  fn background(p: vec2f) -> vec3f   light at a TV pixel */
  background: string;
  /** Drawn in order, back to front. */
  layers: Layer[];
};

/** Water (or smoke, fire, lava) seen from above, carrying colour. Objects are solid and drag it along. */
export type FluidEffect = Common & {
  kind: 'fluid';
  /** `fade`: how fast the colour goes, per second. `curl`: how strongly small whirls keep turning. */
  params: { fade: Param; curl: Param };
  /** Strength of the glow, and colour put back after bright light is rolled off (1: none). */
  look: { glow: number; saturation: number };
  /**  fn stir(p: vec2f, v: vec2f) -> vec2f   acceleration, TV pixels per second squared
   *   fn drip(p: vec2f) -> vec4f             rgb: colour added per second. a: water added per second,
   *                                          which pushes everything outward (negative: a drain)
   *   fn look(p: vec2f, dye: vec4f, slope: vec2f, v: vec2f) -> vec3f   light at a TV pixel.
   *       dye.a is the thickness, slope its gradient per TV pixel
   *  A push that is the same all round does nothing in `stir`, as the water can't be squeezed: add
   *  water in `drip`. `stir` and `look` can read the colour anywhere with `dyeAt(p)`. */
  wgsl: string;
  /** Optional: the dye holds four numbers of your own (any sign, up to 60000) instead of colour. This then
   *  replaces the fading and the colour from `drip`; water from `drip().a` still pushes.
   *   fn keep(p: vec2f, dye: vec4f, moved: vec2f) -> vec4f   the new values at p. `dye` is what the water
   *       brought here, `moved` where that was minus p, `F.dt` the seconds since the last frame */
  keep?: string;
  /** false: objects only drag the water softly and it runs on under them. Otherwise they are solid. */
  solid?: boolean;
};

/** A living network: agents walk, leave a trail, sense the trail ahead at three points and steer to
 *  it. The trail spreads and fades. Objects are solid. Everything is in TV pixels and seconds. */
export type TrailsEffect = Common & {
  kind: 'trails';
  /** `spread`: how much of the trail moves to its neighbours, 0-1 per frame at 60 fps. */
  params: { spread: Param };
  /** Agents. */
  count: number;
  /** Strength of the glow, and colour put back after bright light is rolled off (1: none). */
  look: { glow: number; saturation: number };
  /**  struct Agent { pos: vec2f, way: f32, kind: u32 }                 `way`: its heading
   *   struct Walk { speed: f32, turn: f32, reach: f32, angle: f32, stray: f32 }
   *       pixels per second, radians per second, how far ahead and how far aside it senses, and how
   *       much it wanders at random (radians per second)
   *   A trail is four numbers: three species or colours (rgb), and one for anything else (a).
   *
   *   fn born(a: Agent, i: u32, r: u32) -> vec4f   where it may start again (xy), as what kind (z)
   *                                                and the chance of it per second (w). r: random
   *   fn walk(a: Agent, i: u32) -> Walk
   *   fn sense(p: vec2f, trail: vec4f, a: Agent, i: u32) -> f32   how attractive a place is
   *   fn deposit(a: Agent, i: u32) -> vec4f        trail it leaves, per second
   *   fn fade(p: vec2f, trail: vec4f) -> vec4f     how fast the trail goes, per second (1: to 37%)
   *   fn resist(p: vec2f, trail: vec4f) -> f32     for `path`: 0 where paths start, else how many
   *                                                pixels one pixel counts for (1 on a thread)
   *   fn look(p: vec2f, trail: vec4f, slope: vec2f, path: f32) -> vec3f   light at a TV pixel.
   *       slope: gradient of r+g+b per TV pixel. path: distance to the nearest start along the
   *       threads, so light can run along them: `fract(W.beats - path / 700.)`
   *  All of them can read `trailAt(p)` and `pathAt(p)`. */
  wgsl: string;
};

export type Layer = {
  name: string;
  instances: number;
  /** Vertices of one triangle strip. */
  vertices: number;
  /**  fn vert(v: u32, i: u32) -> Corner
   *   fn frag(c: Corner) -> vec4f   colour already multiplied by alpha; alpha 0 adds light */
  wgsl: string;
};

export type Effect = ParticleEffect | SceneEffect | FluidEffect | TrailsEffect;
