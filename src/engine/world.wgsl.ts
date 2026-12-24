/** Shared by every shader. The world is always 3840 x 2160, one unit per TV pixel, whatever
 *  resolution is drawn. */
export const WORLD = { w: 3840, h: 2160 };

export const WORLD_WGSL = /* wgsl */ `
struct Object { pos: vec2f, vel: vec2f, radius: f32, presence: f32, role: u32, hue: f32, color: vec4f }
struct World {
  size: vec2f, dt: f32, time: f32,
  level: f32, bass: f32, treble: f32, hit: f32,
  hitAge: f32, beat: f32, bar: f32, step: u32,
  objectCount: u32, particleCount: u32, gridW: u32, gridH: u32,
  kick: f32, snare: f32, hat: f32, energy: f32,
  kickAge: f32, snareAge: f32, hatAge: f32, build: f32,
  brightness: f32, beats: f32, grain: f32, pad: f32,   // grain: light of one particle, so that fewer or coarser ones add up to the same
  bands: array<vec4f, 4>, notes: array<vec4f, 12>, harmony: array<vec4f, 3>,
  objects: array<Object, 16>,
}
fn hash(n: u32) -> u32 { var x = n * 747796405u + 2891336453u; x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u; return (x >> 22u) ^ x; }
fn rand(n: u32) -> f32 { return f32(hash(n)) / 4294967295.; }
`;
/** Where the arrays start, in 4-byte numbers. */
export const AT = { music: 16, bands: 28, notes: 44, harmony: 92, objects: 104 };
export const WORLD_BYTES = (AT.objects + 16 * 12) * 4;
