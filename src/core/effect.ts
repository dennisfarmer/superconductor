/** An effect is one file: what it simulates, how music and objects move it, how it looks. */
export type Param = { value: number; min: number; max: number };

export type ParticleEffect = {
  name: string;
  count: number;
  /** Live sliders. WGSL reads them as `P.name`. */
  params: Record<string, Param>;
  /** WGSL. Available: `W` (world.wgsl.ts), `P`, and the helpers in forces.wgsl.ts.
   *    fn force(p: vec2f, v: vec2f, i: u32) -> vec2f   acceleration, TV pixels per second squared
   *    fn color(p: vec2f, v: vec2f, i: u32) -> vec3f   light the particle adds, 0-1 */
  wgsl: string;
};
