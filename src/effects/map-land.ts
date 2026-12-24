/** The ground under all the map tables. Objects raise land out of a sea: it comes up slowly, each object has a coast
 *  of its own, land that meets grows together, moving an object drags it along, and it sinks when the object has gone.
 *
 *  As in `marbled silk`, the fluid's dye holds no colour. rg: whose land it is (a direction on the colour wheel, longer
 *  where it is surer), b: free for each map (`mark`), a: how far the ground is raised. Everything finer is drawn on top. */
import type { FluidEffect, Param } from '../engine/effect.ts';
import { NEON } from './neon.wgsl.ts';

/** A pixel font, 3 x 5: rows from the top, three bits each. */
const FONT: Record<string, string> = {
  0: '75557', 1: '26227', 2: '71747', 3: '71717', 4: '55711', 5: '74717', 6: '74757', 7: '71222', 8: '75757', 9: '75717', A: '25755', B: '65656', C: '34443', D: '65556',
  E: '74647', F: '74644', G: '34553', H: '55755', I: '72227', J: '11152', K: '55655', L: '44447', M: '57755', N: '75555', O: '25552', P: '65644', Q: '25563', R: '65655', S: '34216',
  T: '72222', U: '55557', V: '55552', W: '55775', X: '55255', Y: '55222', Z: '71247', ' ': '00000', '.': '00002', ':': '02020', '-': '00700', '/': '11244', '+': '02720',
};
const CHARACTERS = Object.keys(FONT).sort((a, b) => a.charCodeAt(0) - b.charCodeAt(0)).sort((a, b) => +/\d/.test(b) - +/\d/.test(a));
/** WGSL for some words: `say(NAME, q)` is 1 on their pixels. q: in font pixels from the top left. */
export const words = (list: Record<string, string>) => {
  let at = 0; const codes: number[] = [];
  const names = Object.entries(list).map(([name, text]) => { codes.push(...[...text].map(c => CHARACTERS.indexOf(c))); at += text.length; return `const ${name} = vec2u(${at - text.length}u, ${text.length}u);`; });
  return /* wgsl */ `
const FONT = array<u32, ${CHARACTERS.length}>(${CHARACTERS.map(c => `${parseInt(FONT[c], 8)}u`).join(', ')});
const TEXT = array<u32, ${codes.length}>(${codes.map(c => `${c}u`).join(', ')});
${names.join('\n')}
fn letter(code: u32, q: vec2f) -> f32 {
  if (any(q < vec2f(0.)) || q.x >= 3. || q.y >= 5.) { return 0.; }
  return f32((FONT[code] >> (14u - u32(q.y) * 3u - u32(q.x))) & 1u);
}
fn say(text: vec2u, q: vec2f) -> f32 {
  let n = i32(floor(q.x / 4.)); if (n < 0 || n >= i32(text.y)) { return 0.; }
  return letter(TEXT[text.x + u32(n)], vec2f(q.x - f32(n) * 4., q.y));
}
// a whole number with leading zeros
fn number(value: f32, digits: u32, q: vec2f) -> f32 {
  let n = i32(floor(q.x / 4.)); if (n < 0 || n >= i32(digits)) { return 0.; }
  var x = u32(max(value, 0.)); for (var k = n + 1; k < i32(digits); k++) { x /= 10u; }
  return letter(x % 10u, vec2f(q.x - f32(n) * 4., q.y));
}
`;
};

export const LAND = 0, TRENCH = 1, ATOLL = 2;
const GROUND = /* wgsl */ `${NEON}
const LAND = 0u; const TRENCH = 1u; const ATOLL = 2u;
// smooth random hills, -1 to 1, with their slope. One hash gives the slopes of all four corners, as this runs a lot
fn corner(c: vec2u) -> vec2f { var n = (c.x * 1597334673u) ^ (c.y * 3812015801u); n = (n ^ (n >> 15u)) * 2246822519u; n ^= n >> 13u; return vec2f(f32(n & 0xffffu), f32(n >> 16u)) / 32768. - 1.; }
fn hills(p: vec2f) -> vec3f {
  let c = floor(p); let f = p - c; let u = f * f * (3. - 2. * f); let du = 6. * f * (1. - f); let i = vec2u(vec2i(c) + 20000);
  let g0 = corner(i); let g1 = corner(i + vec2u(1u, 0u)); let g2 = corner(i + vec2u(0u, 1u)); let g3 = corner(i + 1u);
  let a = dot(g0, f); let b = dot(g1, f - vec2f(1., 0.)); let d = dot(g2, f - vec2f(0., 1.)); let e = dot(g3, f - 1.);
  let m = a - b - d + e;
  return vec3f(a + u.x * (b - a) + u.y * (d - a) + u.x * u.y * m, g0 + u.x * (g1 - g0) + u.y * (g2 - g0) + u.x * u.y * (g0 - g1 - g2 + g3) + du * (u.yx * m + vec2f(b, d) - a)) * 1.7;
}
struct Ground { h: f32, grad: vec2f, owner: f32, sure: f32, mark: f32 }
// height at a place: above 0 is land, about 1 a summit. grad: its slope per TV pixel. owner: a hue
fn ground(p: vec2f) -> Ground {
  let d = dyeAt(p); let e = 9.;
  let slope = vec2f(dyeAt(p + vec2f(e, 0.)).a, dyeAt(p + vec2f(0., e)).a) / e - d.a / e;
  var r = vec3f(0.); var size = .0017; var part = 1.;
  for (var k = 0; k < 3; k++) { let n = hills(p * size + f32(k) * 17.3 + 5.); r += vec3f(n.x, n.yz * size) * part; size *= 2.35; part *= .44; }
  let rough = (.15 + .17 * clamp(d.a, 0., 1.)) * P.rugged;
  let tide = P.tide * .05 * W.bass;
  return Ground(d.a * .98 - .30 + .16 * (P.islands - .5) + r.x * rough - tide, slope * .98 + r.yz * rough, fract(atan2(d.g, d.r) / 6.28318 + 1.), min(length(d.rg), 1.), d.b);
}
// lines of equal height, thinned out where they would run together
fn heights(g: Ground, every: f32, wide: f32) -> f32 {
  let slope = max(length(g.grad), 2e-5); let d = abs(fract(g.h / every + .5) - .5) * every / slope;
  return smoothstep(wide * .5 + .9, wide * .5 - .7, d) * smoothstep(5., 15., every / slope);
}
fn shore(g: Ground) -> f32 { return g.h / max(length(g.grad), 2e-5); }        // TV pixels to the coast, below 0 at sea
// how far one object raises the ground, 0-1
fn raised(o: Object, p: vec2f) -> f32 {
  let d = p - o.pos; let size = (o.radius * 2.7 + 230.) * P.land; let seed = o.hue * 91.;
  let r = length(d); if (r > size * 1.75) { return 0.; }
  let x = (r + (hills(d / size * 1.25 + seed).x * .46 + hills(d / size * 3.1 + seed * 2.).x * .15) * size) / size;
  if (o.role == ATOLL) { return .85 * exp(-pow((x - .85) / .24, 2.)); }
  return 1. - smoothstep(-.05, 1.3, x);
}
// how strongly a pixel lies on a line from a to b
fn stroke(p: vec2f, a: vec2f, b: vec2f, wide: f32) -> f32 {
  let d = b - a; let t = clamp(dot(p - a, d) / max(dot(d, d), 1.), 0., 1.); return smoothstep(wide * .5 + .9, wide * .5 - .7, length(p - a - d * t));
}
`;

const PARAMS = {
  fade: { value: 0.09, min: 0.01, max: 1,
    from: 'circles', about: 'How fast land sinks again after an object has moved on or gone. Low leaves long trails of land.' },
  curl: { value: 0, min: 0, max: 3,
    from: 'circles', about: 'How much land twists into whirls when a moving object drags it.' },
  land: { value: 1, min: 0.3, max: 2.5,
    from: 'circles', about: 'Size of the land an object raises.' },
  rise: { value: 1, min: 0.1, max: 5,
    from: 'circles', about: 'How fast land comes up round an object.' },
  rugged: { value: 1, min: 0, max: 2.5,
    from: 'nothing: random', about: 'How ragged the coasts and hills are.' },
  islands: { value: 0.5, min: 0, max: 2,
    from: 'nothing: random', about: 'How much small land there is without any objects. At 0 almost none.' },
  tide: { value: 1, min: 0, max: 4,
    from: 'bass', about: 'How far bass floods the coasts.' },
} satisfies Record<string, Param>;

type MapEffect = {
  name: string;
  look: FluidEffect['look'];
  params: Record<string, Param>;
  /** Other starting values for the shared sliders. */
  start?: Partial<Record<keyof typeof PARAMS, number>>;
  /**  fn picture(p: vec2f) -> vec3f   light at a TV pixel. It can use `ground(p)` and everything above */
  wgsl: string;
  /**  fn mark(p: vec2f, was: f32) -> f32   the free number at p. was: what the water brought here */
  mark?: string;
  /**  fn wind(p: vec2f) -> vec2f   pushes the water, which carries `mark`. The land then stays where it is */
  wind?: string;
};

export function makeMap(map: MapEffect): FluidEffect {
  const params = structuredClone(PARAMS);
  for (const [name, value] of Object.entries(map.start ?? {})) params[name as keyof typeof PARAMS].value = value;
  return {
    kind: 'fluid', solid: false, name: map.name, look: map.look, roles: ['land', 'trench', 'atoll'],
    params: { ...params, ...map.params },
    wgsl: /* wgsl */ `${GROUND}
${map.wind ?? ''}
fn stir(p: vec2f, v: vec2f) -> vec2f { return ${map.wind ? 'wind(p) - v * .7' : '-v * 5.'}; }
fn drip(p: vec2f) -> vec4f { return vec4f(0.); }
${map.wgsl}
fn look(p: vec2f, dye: vec4f, slope: vec2f, v: vec2f) -> vec3f { return picture(p); }`,
    keep: /* wgsl */ `
${map.mark ?? 'fn mark(p: vec2f, was: f32) -> f32 { return 0.; }'}
fn keep(p: vec2f, carried: vec4f, moved: vec2f) -> vec4f {
  var was = ${map.wind ? 'dyeAt(p)' : 'carried'}; var goal = 0.; var dug = 0.; var whose = vec3f(0.); var most = 0.;
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; let own = raised(o, p) * o.presence; if (own < .002) { continue; }
    if (o.role == TRENCH) { dug = max(dug, own); } else { goal = 1. - (1. - goal) * (1. - own); }
    whose += vec3f(dir(o.hue * 6.28318), 1.) * own * own; most = max(most, own);
  }
  // 16-bit numbers are too coarse for land that sinks this slowly and would turn grainy, so neighbours even it out
  let e = W.size.x / f32(textureDimensions(dye).x);
  was.a = mix(was.a, (dyeAt(p + vec2f(e, 0.)).a + dyeAt(p - vec2f(e, 0.)).a + dyeAt(p + vec2f(0., e)).a + dyeAt(p - vec2f(0., e)).a) * .25, .3);
  let to = goal * (1. - dug) - dug * .9;
  let rate = select(P.fade, 1.7 * P.rise, abs(to) > abs(was.a) || dug > .02);
  let height = was.a + (to - was.a) * min(1., rate * F.dt);
  let hue = was.rg + (whose.xy / max(whose.z, 1e-3) - was.rg) * min(1., smoothstep(.0, .35, most) * 3.5 * F.dt);
  return vec4f(hue, mark(p, carried.b), height);
}`,
  };
}
