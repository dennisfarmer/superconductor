/** An effect is one file: what it simulates, how music and objects move it, how it looks.
 *  README, "Adding an effect". All WGSL can use `W` (world.wgsl.ts), `P` (its sliders, by name)
 *  and the helpers in forces.wgsl.ts. */
export type Param = { value: number; min: number; max: number };

type Common = {
  name: string;
  /** Live sliders. */
  params: Record<string, Param>;
  /** What an object can act as. An object's `role` in WGSL is its place in this list; the first
   *  is the default. */
  roles: string[];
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

export type Effect = ParticleEffect | SceneEffect | FluidEffect;
