/** Small helpers the matrix and neon effects share. */
export const NEON = /* wgsl */ `
fn dir(a: f32) -> vec2f { return vec2f(cos(a), sin(a)); }
fn turned(p: vec2f, a: f32) -> vec2f { let c = cos(a); let s = sin(a); return vec2f(p.x * c - p.y * s, p.x * s + p.y * c); }
// a strong colour: 0 red, .33 green, .5 cyan, .67 blue, .83 magenta
fn neon(h: f32) -> vec3f { let c = clamp(abs(fract(h + vec3f(0., .6667, .3333)) * 6. - 3.) - 1., vec3f(0.), vec3f(1.)); return c * c * .94 + .03; }
// a colour for each of the twelve pitch classes; fifths are neighbours
fn pitchHue(n: u32) -> f32 { return f32((n * 7u) % 12u) / 12.; }
// a thin line: x is the distance from its middle in TV pixels
fn line(x: f32, wide: f32) -> f32 { return exp(-x * x / (wide * wide)); }
`;
