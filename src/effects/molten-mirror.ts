/** Marbled paint that is also a mirror: "reflections" and "marbled silk" as one surface.
 *
 *  The paint is carried by the water: the dye holds how far it has been moved (rg), so its contour lines are
 *  worked out anew each frame and stay sharp. Waves on top bend where each pixel looks. Where they bend it far
 *  the lookup folds back on itself, and the stretched, curled lines close into rings, lenses and packs of fine
 *  lines. All slopes are exact and carried along with the lookup, which keeps the thin lines clean.
 *
 *  dye.b is light from notes: amber above 0, sky blue below. The top few rows of the dye are not picture: they
 *  hold the numbers that must be remembered between frames (`slot`). */
import type { FluidEffect } from '../engine/effect.ts';

/** One wave for each pair of bands. Turn: 0 runs sideways, 0.5 up. Size: TV pixels from crest to crest.
 *  Reach: how far it bends the picture in calm water. Own: how much its bands add. */
const WAVE: [turn: number, size: number, reach: number, own: number][] = [
  [0.14, 980, 120, 150], [0.44, 520, 80, 100], [0.72, 350, 58, 72], [0.29, 255, 40, 54],
  [0.60, 190, 25, 40], [0.38, 145, 15, 30], [0.81, 112, 8, 22], [0.53, 88, 4, 16],
];
const WAVES = WAVE.length, FLAT = 0.5;     // as if seen from low down: lenses come out wider than tall
const KICKS = 3, SNARES = 2;
const FIRST = 3, KICK = FIRST + WAVES, SNARE = KICK + KICKS, SLOTS = SNARE + SNARES;

const f = (x: number) => x.toFixed(6);
const waves = WAVE.map(([turn, size, reach, own]) => {
  const x = Math.cos(turn * Math.PI), y = Math.sin(turn * Math.PI), k = 2 * Math.PI / size;
  return { way: `vec4f(${f(x)}, ${f(y)}, ${f(x * FLAT * k)}, ${f(y * k)})`, size: `vec3f(${f(reach)}, ${f(own)}, ${f(0.62 * Math.sqrt(Math.hypot(x * FLAT, y) * k * 220))})` };
});
/** A colour as it should look on the screen, 0-255, before the final picture rolls off bright light. */
const rgb = (...c: number[]) => `vec3f(${c.map(v => f(-Math.log(1 - Math.min(0.985, (v / 255) ** 2.2)))).join(', ')})`;

export const moltenMirror: FluidEffect = {
  kind: 'fluid',
  solid: false,
  name: 'molten mirror',
  roles: ['drag', 'calm', 'lift', 'twist'],
  look: { glow: 0.05, saturation: 1.05 },
  params: {
    night: { value: 0.65, min: 0, max: 1,
      from: 'nothing: a fixed setting', about: 'From full colour (0) to glowing lines on dark water (1).' },
    mirror: { value: 1, min: 0, max: 2,
      from: 'nothing: a fixed setting', about: 'How much the waves bend the paint into rings and lenses. 0 leaves flat marbling.' },
    bands: { value: 1, min: 0, max: 2,
      from: '16 bands', about: 'How much the music adds to the waves. Low sounds make long swells, high sounds fine ripples.' },
    flow: { value: 1, min: 0, max: 3,
      from: 'bass and loudness', about: 'How strongly the paint flows. The direction drifts slowly at random.' },
    curl: { value: 0.5, min: 0, max: 3,
      from: 'nothing: a fixed setting', about: 'How strongly the paint curls into small whirls.' },
    fade: { value: 0.16, min: 0.03, max: 0.5,
      from: 'nothing: a fixed setting', about: 'How quickly the paint drifts back to where it started. Higher is faster and tidier.' },
    goldGlow: { value: 1, min: 0, max: 3,
      from: 'kick', about: 'How much every second band of gold lights up on a kick.' },
    violetGlow: { value: 1, min: 0, max: 3,
      from: 'snare', about: 'How much some bands light up blue-violet on a snare.' },
    pulse: { value: 0, min: 0, max: 2.5,
      from: 'kick', about: 'Strength of a ring that runs out from a drag circle, or from a slowly wandering place if there is none. Off by default.' },
    shiver: { value: 0, min: 0, max: 2.5,
      from: 'snare', about: 'Strength of the small patch of tight ripples a snare makes. Its place is random. Off by default.' },
    glints: { value: 1, min: 0, max: 3,
      from: 'hi-hat', about: 'How brightly the silver flashes. Which parts flash is random.' },
    notes: { value: 1, min: 0, max: 3,
      from: 'notes', about: 'How brightly notes light up the paint. Low notes are on the left, high ones on the right.' },
    harmony: { value: 1, min: 0, max: 2,
      from: 'chord', about: 'How much the chord colours some of the bands: gold, rose or violet.' },
    swell: { value: 1, min: 0, max: 2.5,
      from: 'build-up and slow random drift', about: 'Height of the slow, silky swell that stretches the pattern and catches the light.' },
    circles: { value: 1, min: 0, max: 2,
      from: 'circles', about: 'How strongly circles drag, calm, lift or twist what is around them.' },
    silver: { value: 1, min: 0, max: 2,
      from: 'nothing: a fixed setting', about: 'Width of the liquid silver ribbons.' },
    sky: { value: 1, min: 0, max: 2,
      from: 'nothing: a fixed setting', about: 'Size of the small sky-blue and cream patches.' },
    lines: { value: 7, min: 3, max: 16,
      from: 'nothing: a fixed setting', about: 'How many contour lines the marbling has.' },
    thickness: { value: 3.4, min: 1.5, max: 10,
      from: 'nothing: a fixed setting', about: 'Thickness of the dark contour lines.' },
    brightness: { value: 1, min: 0.3, max: 2,
      from: 'nothing: a fixed setting', about: 'Overall brightness.' },
  },
  wgsl: /* wgsl */ `
const DRAG = 0u; const CALM = 1u; const LIFT = 2u; const TWIST = 3u;
const TOP = 18.;                      // the picture's own dye starts here, below the slots
const WAY = array(${waves.map(w => w.way).join(', ')});      // direction, wave numbers
const SIZE = array(${waves.map(w => w.size).join(', ')});    // calm reach, what its bands add, radians per second
const SCALE = vec2f(.00125, .0025);   // paint units per TV pixel

// 0: loudness, bass, swell, last kickAge.  1: colour of the chord, last snareAge.  2: size of the dye's grid
// waves: reach from the music, its speed, phase in two parts (16-bit numbers are too coarse for one)
// kicks and snares: place, strength, seconds between this one and the newest
fn slot(i: u32) -> vec4f { return dyeAt(vec2f(f32(i) * 60. + 30., 3.)); }

fn corner(g: vec2i) -> vec4f {
  var h = (bitcast<u32>(g.x) * 1597334677u) ^ (bitcast<u32>(g.y) * 3812015801u);
  h = (h ^ (h >> 15u)) * 2246822519u; h ^= h >> 13u;
  return unpack4x8snorm(h);
}
// two smooth noises at once, about -0.8 to 0.8, with their slopes
struct Noise { v: vec2f, gx: vec2f, gy: vec2f }
fn noise(p: vec2f) -> Noise {
  let c = floor(p); let f = p - c; let g = vec2i(c);
  let u = f * f * f * (f * (f * 6. - 15.) + 10.); let du = 30. * f * f * (f * (f - 2.) + 1.);
  let A = corner(g) * 1.15; let B = corner(g + vec2i(1, 0)) * 1.15; let C = corner(g + vec2i(0, 1)) * 1.15; let D = corner(g + 1) * 1.15;
  let fb = f - vec2f(1., 0.); let fc = f - vec2f(0., 1.); let fd = f - 1.;
  let a = vec2f(dot(A.xy, f), dot(A.zw, f)); let b = vec2f(dot(B.xy, fb), dot(B.zw, fb));
  let e = vec2f(dot(C.xy, fc), dot(C.zw, fc)); let d = vec2f(dot(D.xy, fd), dot(D.zw, fd));
  let k = a - b - e + d;
  let s = mix(mix(A, B, u.x), mix(C, D, u.x), u.y);
  let tx = du.x * (b - a + u.y * k); let ty = du.y * (e - a + u.x * k);
  return Noise(a + u.x * (b - a) + u.y * (e - a) + u.x * u.y * k, s.xy + vec2f(tx.x, ty.x), s.zw + vec2f(tx.y, ty.y));
}

// how strongly an object acts here: most in its middle, fading out well beyond its edge, with no step anywhere
fn wide(o: Object) -> f32 { return o.radius * 1.5 + 190.; }
fn reach(o: Object, p: vec2f) -> f32 { let d = (p - o.pos) / wide(o); return exp(-dot(d, d)) * o.presence * P.circles; }
fn wander(t: f32) -> vec2f { return W.size * vec2f(.5 + .27 * sin(t * .31) + .1 * sin(t * .83), .5 + .25 * sin(t * .43 + 2.)); }

fn stir(p: vec2f, v: vec2f) -> vec2f {
  let bass = W.bass * (.3 + W.bass); let loud = smoothstep(.55, .85, W.energy);
  var f = (flow(p, W.time * 2.5) + .8 * flow(p.yx * 1.9 + 700., W.time * 2.).yx * vec2f(1., -1.)) * P.flow * (10. + (170. + 330. * loud) * bass)
    - v * mix(3., 1.2, smoothstep(.1, .5, W.level));
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; let near = reach(o, p);
    if (near < .002) { continue; }
    let d = (p - o.pos) / wide(o);
    if (o.role == TWIST) { f += vec2f(-d.y, d.x) * near * (150. + 450. * W.level); }
    if (o.role == CALM) { f -= v * min(near, 1.) * 5.; }
    if (o.role == DRAG) { let a = W.time * .7 + f32(k) * 2.; f += vec2f(cos(a), sin(a)) * near * (200. + W.hit * 1900.); }
  }
  return f;
}

// a kick also pushes the paint itself outward, from where its ring starts
fn drip(p: vec2f) -> vec4f {
  if (W.kick < .02) { return vec4f(0.); }
  let d = (p - wander(W.time)) / 420.; var push = exp(-dot(d, d)); var drags = false;
  for (var k = 0u; k < W.objectCount; k++) {
    if (W.objects[k].role != DRAG) { continue; }
    if (!drags) { push = 0.; drags = true; }
    push = max(push, reach(W.objects[k], p));
  }
  return vec4f(0., 0., 0., 1.3 * P.pulse * W.kick * push);
}

// smooth enlarging (cubic B-spline in 4 reads), so the dye's grid doesn't show
fn paintAt(p: vec2f) -> vec4f {
  let size = max(slot(2u).xy, vec2f(960., 540.)); let at = vec2f(p.x, max(p.y, TOP)) / W.size * size;
  let c = floor(at - .5) + .5; let f = at - c; let e = 1. - f;
  let w0 = e * e * e / 6.; let w3 = f * f * f / 6.;
  let w1 = 2. / 3. - .5 * f * f * (2. - f); let w2 = 1. - w0 - w1 - w3;
  let a = w0 + w1; let b = w2 + w3; let lo = (c - 1. + w1 / a) * W.size / size; let hi = (c + 1. + w3 / b) * W.size / size;
  return a.y * (a.x * dyeAt(lo) + b.x * dyeAt(vec2f(hi.x, lo.y))) + b.y * (a.x * dyeAt(vec2f(lo.x, hi.y)) + b.x * dyeAt(hi));
}

// where a pixel looks: how far it is shifted, with the slopes of both parts
var<private> d: vec2f; var<private> dx: vec2f; var<private> dy: vec2f;
// a round ripple. x: rings out from its front
fn ring(p: vec2f, middle: vec2f, front: f32, width: f32, high: f32, soft: f32) {
  let e = p - middle; let R = sqrt(dot(e, e) + soft * soft); let x = (R - front) / width;
  if (abs(x) > 3.6) { return; }
  let g = high * exp(-x * x * .5); let s = sin(x * 2.4); let c = cos(x * 2.4);
  let F = g * s / R; let slope = (g * (2.4 * c - x * s) / width - F) / (R * R);
  d += e * F; dx += vec2f(F, 0.) + e.x * e * slope; dy += vec2f(0., F) + e.y * e * slope;
}

// how much of a pixel is inside, when x is the distance in TV pixels (inside is above 0)
fn in_(x: f32, px: f32) -> f32 { return clamp(x / px + .5, 0., 1.); }

const AMBER = ${rgb(246, 158, 44)}; const HONEY = ${rgb(252, 196, 112)}; const ORANGE = ${rgb(228, 104, 14)}; const RUST = ${rgb(164, 62, 16)};
const PLUM = ${rgb(74, 22, 66)}; const VIOLET = ${rgb(118, 52, 190)}; const LINE = ${rgb(40, 11, 20)};
const CREAM = ${rgb(248, 230, 192)}; const SILVER = ${rgb(214, 220, 234)}; const STEEL = ${rgb(92, 96, 128)}; const WHITE = ${rgb(251, 251, 252)}; const SKY = ${rgb(112, 164, 232)};

// the shade of one band between two contour lines
fn shadeOf(n: f32, region: f32, chord: vec3f) -> vec3f {
  let k = i32(n) + 450; let r = rand(u32(k));
  var c = mix(mix(ORANGE, AMBER, smoothstep(.1, .6, r)), HONEY, smoothstep(.65, 1., r));
  if (k % 5 == 3) { c = mix(RUST, PLUM, smoothstep(-.12, .06, region)); }
  if (k % 9 == 2) { c = mix(c, chord, min(.8 * P.harmony, 1.)); }
  return mix(c, PLUM, .9 * smoothstep(.20, .34, region) * step(.25, r));     // a broad dark river, like the one down the cover
}

fn look(p: vec2f, dye_: vec4f, slope_: vec2f, v: vec2f) -> vec3f {
  let px = W.size.x / f32(W.gridW);
  let all = slot(0u); let chord = slot(1u).rgb; let loud = all.x;
  let edge = 1. - smoothstep(.02, .14, min(min(p.x, W.size.x - p.x) / W.size.x, min(p.y, W.size.y - p.y) / W.size.y));

  // 1. circles, and the silky swell
  d = vec2f(0.); dx = vec2f(1., 0.); dy = vec2f(0., 1.);
  var still = 1.; var dstill = vec2f(0.); var relief = vec2f(0.);
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; let near = reach(o, p);
    if (near < .0008) { continue; }
    let e = p - o.pos; let R = wide(o); let dn = -2. * e / (R * R) * near;
    if (o.role == CALM) { let m = .9 * min(near, 1.); dstill = dstill * (1. - m) - still * .9 * dn; still *= 1. - m; }
    if (o.role == LIFT) {
      let a = .5 + .12 * all.y;
      d -= e * near * a; dx -= a * (vec2f(near, 0.) + e.x * dn); dy -= a * (vec2f(0., near) + e.y * dn);
      relief += e / R * near * 1.5;
    }
    if (o.role == TWIST) {
      let a = -near * 2.1; let c = cos(a); let s = sin(a); let t = vec2f(e.x * c - e.y * s, e.x * s + e.y * c);
      d += t - e; dx += vec2f(c - 1., -s) + t.y * 2.1 * dn; dy += vec2f(s, c - 1.) - t.x * 2.1 * dn;
    }
  }
  let drift = W.time * .016;
  let sw = noise(p * vec2f(.00062, .00085) + vec2f(drift, 40. - drift * .7)); let high = 330. * all.z;
  d += sw.v * high; dx += sw.gx * vec2f(.00062, .00085) * high; dy += sw.gy * vec2f(.00062, .00085) * high;
  relief += sw.v * all.z * 1.5;
  let under = d;

  // 2. waves, each bent by the larger ones under it
  // first a slow bend, so no front runs straight
  let by = p.yx * vec2f(.0023, .0019) + vec2f(1., 4.) + W.time * vec2f(.05, -.04);
  let at = p + sin(by) * 170.; let bend = cos(by) * 170. * vec2f(.0023, .0019);
  let gust = .55 + .6 * sw.v.y * 1.4 + .3 * sin(p.x * .0021 + 1.7 * sin(p.y * .0027 + drift * 9.));
  var w = vec2f(0.); var wx = vec2f(0.); var wy = vec2f(0.);
  for (var k = 0u; k < ${WAVES}u; k++) {
    let s = slot(k + ${FIRST}u); let way = WAY[k]; let size = SIZE[k];
    let a = max(size.x * mix(1.05, .8, loud) + s.x, 0.) * P.mirror * mix(1., max(gust, .15) * 1.6, smoothstep(1., 4., f32(k)));
    let ph = dot(way.zw, at + w * .5) + s.z + s.w;
    let dph = way.zw + way.wz * bend.yx + .5 * (way.z * wx + way.w * wy);
    let c = a * cos(ph); let g = -a * sin(ph) * dph;
    w += way.xy * vec2f(.8, 1.) * c; wx += way.x * .8 * g; wy += way.y * g;
  }
  d += w * still; dx += wx * still + w.x * dstill; dy += wy * still + w.y * dstill;

  // 3. a ring for each of the last kicks, tight ripples for the last snares
  for (var k = ${KICK}u; k < ${SNARE}u; k++) {
    let s = slot(k); let age = W.kickAge + s.w;
    if (age < 2.6) { ring(p, s.xy, age * 1150., 135., P.pulse * s.z * 105. * (1. - exp(-age * 14.)) * exp(-age * 1.1) * still, 90.); }
  }
  for (var k = ${SNARE}u; k < ${SLOTS}u; k++) {
    let s = slot(k); let age = W.snareAge + s.w;
    if (age < 1.) { ring(p, s.xy, 90. + age * 620., 60., P.shiver * s.z * 62. * (1. - exp(-age * 25.)) * smoothstep(1., .1, age) * still, 40.); }
  }
  relief += (d - under) / 210.;

  // 4. the paint there, wherever the water has carried it
  let q = p + d; let e = 6.; let below = max(q.y, TOP + e);
  let ink = paintAt(q);
  let ex = (dyeAt(vec2f(q.x + e, below)).rg - dyeAt(vec2f(q.x - e, below)).rg) / (2. * e);
  let ey = (dyeAt(vec2f(q.x, below + e)).rg - dyeAt(vec2f(q.x, below - e)).rg) / (2. * e);
  let Q = (q + ink.rg) * SCALE; let t = W.time * .01;

  // 5. the marbling: noise bent by noise. Slopes are worked out backwards, from the height to the pixel
  let A = noise(Q + vec2f(3.3, t));
  let b = Q * 1.7 + A.v * 2.3; let B = noise(b + vec2f(7.1, 5. + t * 1.3));
  let c = b + B.v * 1.1; let C = noise(c + 20.); let D = noise(c * 2.1 + 9.);
  let h = C.v.x + .42 * D.v.x;
  let gc = C.gx + .42 * 2.1 * D.gx;
  let gb = gc + 1.1 * (gc.x * B.gx + gc.y * B.gy);
  let gq = (1.7 * gb + 2.3 * (gb.x * A.gx + gb.y * A.gy)) * SCALE;
  let g = gq + vec2f(dot(ex, gq), dot(ey, gq));
  let gp = dx * g.x + dy * g.y;
  // height per TV pixel, and never below what it changes by within this pixel: at a fold the slope passes through 0
  let turning = length(fwidth(gp)); let steep = max(length(gp) + .6 * turning, 1e-6);
  let vq = A.gx * SCALE; let vg = vq + vec2f(dot(ex, vq), dot(ey, vq));
  let vp = dx * vg.x + dy * vg.y; let veinSteep = max(length(vp) + .6 * length(fwidth(vp)), 1e-6);

  // 6. bands and contour lines. Where lines get too close to draw, every fourth goes on alone
  let u = h * P.lines; let grad = steep * P.lines;
  let crowded = smoothstep(.16, .42, grad * P.thickness * .75);
  var color = vec3f(0.); var line = 0.;
  let river = A.v.y - .5 * edge;
  for (var k = 0; k < 2; k++) {
    let part = select(1. - crowded, crowded, k == 1);
    if (part <= 0.) { continue; }
    let U = select(u, u * .25 + 60., k == 1); let G = select(grad, grad * .25, k == 1);
    let blur = smoothstep(.05, .20, G * px);        // even those: their average
    let n = floor(U); let f = U - n; let near = min(f, 1. - f) / G;
    let thick = clamp(.09 / G * (.5 + rand(u32(i32(round(U)) + 900))), P.thickness, 15.) * .5;
    let c0 = shadeOf(n, river, chord); let c1 = shadeOf(select(n + 1., n - 1., f < .5), river, chord);
    var one = mix(c0, c1, .5 * clamp(1. - near / px, 0., 1.));
    // lighter on one side of each band; by night only a glow beside the line is left
    let in_px = max(f / G - thick, 0.);
    one *= mix(mix(1.15, mix(.8, .3, P.night), f), 1.35 * exp(-in_px / 8.) + .015, smoothstep(.25, 1., P.night));
    // some bands are packs of fine lines, like the shutters on the cover
    if (k == 0 && (i32(n) + 450) % 6 == 1) {
      let s = u * 5.; let fs = abs(fract(s) - .5); let gs = grad * 5.; let fine = smoothstep(.45, .2, gs * px);
      one = mix(one, mix(LINE, CREAM * mix(1., .5, P.night), in_((fs - .22) / gs, px)), fine * smoothstep(.02, .09, gs) * .9);
    }
    color += mix(one, ORANGE * mix(.62, .2, P.night), blur) * part;
    line += mix(in_(thick - near, px + .015 / G), .12, blur) * part;
  }

  // light from notes fills whole bands
  let lit = clamp(ink.b, -1.6, 1.6); let every2 = select(.3, 1., (i32(floor(u)) + 450) % 2 == 0);
  // hits only light bands up; nothing moves unless pulse or shiver are turned on
  color += vec3f(1.5, .42, .05) * select(0., 1., (i32(floor(u)) + 450) % 2 == 0) * (1. - crowded) * W.kick * P.goldGlow * .30;
  color += vec3f(.42, .20, 1.5) * select(0., 1., (i32(floor(u)) + 450) % 5 == 2) * (1. - crowded) * W.snare * P.violetGlow * .45;
  color += select(SKY * vec3f(.5, .8, 1.5), ${rgb(255, 190, 70)}, lit > 0.) * abs(lit) * P.notes * .8 * mix(every2, .4, crowded);

  let fold = smoothstep(.02, .12, turning * P.lines * px);

  // the highest and lowest places: cream and sky, each with a dark rim
  let size = .11 * (P.sky - 1.) - select(0., 1., P.sky < .02);
  let up = (h - .50 + size) / steep; let down = (-h - .50 + size - .2 * edge) / steep;
  let eye = max(up, down); let glow = 1. + 1.5 * abs(lit) * P.notes;
  line = max(line * in_(-eye, px), in_(eye + min(7., .035 / steep), px) - in_(eye, px));
  color = mix(color, select(SKY, CREAM, up > down) * glow * mix(1., .45 + 1.2 * exp(-max(eye, 0.) / 26.), P.night), in_(eye, px) * (1. - .7 * fold));
  color = mix(color, LINE * mix(1., .35, P.night), line * .94);

  // 7. liquid silver: ribbons with a dark edge and a white core
  let half = .029 * P.silver * smoothstep(-.10, .16, C.v.y + .25 * A.v.y) + 1e-5;
  let s = A.v.x / veinSteep; let room = half / veinSteep;
  let ribbon = in_(room - abs(s), px) * smoothstep(1., 4., room);
  let rim = in_(room + 5. - abs(s), px) * smoothstep(1., 4., room);
  let across = clamp(A.v.x / half, -1., 1.);
  let gleam = .5 + .5 * sin(dot(relief, vec2f(-1.5, -3.6)) + across * 1.9 + 1.);     // it mirrors light and dark in turn
  var metal = mix(STEEL * mix(1., .4, P.night), SILVER, smoothstep(.2, .75, gleam));
  metal = mix(metal, WHITE, smoothstep(.6, .98, gleam) * (1. - across * across));
  // hats: some of the silver flashes, elsewhere each time
  let turn = u32(max(W.time - W.hatAge, 0.) * 7.); let cell = vec2i(floor(q / 210.));
  let flash = smoothstep(.55, .75, rand(u32(cell.x * 57 + cell.y * 1009 + 90000) + turn * 7919u)) * W.hat * P.glints;
  let inCell = fract(q / 210.) * (1. - fract(q / 210.)) * 4.;
  metal += WHITE * flash * inCell.x * inCell.y * 2.2;
  color = mix(mix(color, LINE * .6, rim * .9), metal, ribbon * (1. - .7 * fold));

  // 8. light from the upper left on waves and swell. The shaded side goes to plum rather than grey
  let sun = dot(relief, vec2f(-.42, -.72));
  let bright = exp(clamp(sun * mix(.55, .95, P.night), -1.5, .7));
  color *= mix(vec3f(bright), vec3f(pow(bright, .8), bright, pow(bright, .7)), .7);
  let shine = pow(max(1. - abs(sun - .95) * 1.4, 0.), 3.);
  color += vec3f(.55, .36, .22) * shine * (1. - line) * .35;

  // folds are finer than a pixel: there each pixel takes the mean of its block of four
  let odd = vec2f(1.) - 2. * vec2f(vec2u(p / px) & vec2u(1u));
  var mean = color + dpdxFine(color) * .5 * odd.x; mean += dpdyFine(mean) * .5 * odd.y;
  color = mix(color, mean, fold);

  // the edge keeps some amber for the lights under the table
  color += vec3f(.05, .015, .003) * edge * P.night;
  return color * mix(1.05, .75, P.night) * P.brightness;
}`,
  keep: /* wgsl */ `
fn remember(i: u32) -> vec4f {
  let me = slot(i); let dt = F.dt; let kicked = W.kickAge < slot(0u).w * .8; let snared = W.snareAge < slot(1u).w * .8;
  if (i == 0u) {
    let loud = smoothstep(.05, .5, max(W.level * .8, W.energy)) * (.3 + .7 * smoothstep(.60, .82, W.energy));
    let goal = vec3f(loud, W.bass, P.swell * (.45 + .25 * loud + .9 * max(W.build, 0.)));
    return vec4f(me.xyz + (goal - me.xyz) * min(vec3f(1.), dt * vec3f(1.5, 6., 1.2)), min(W.kickAge, 60.));
  }
  if (i == 1u) {    // gold, rose or violet: where the chord leans, by the circle of fifths
    var c = ${rgb(250, 170, 60)} * .1; var sum = .1;
    for (var k = 0u; k < 12u; k++) {
      let w = harmony(k) * harmony(k); let g = (k * 7u) % 12u; sum += w;
      c += w * select(select(${rgb(104, 40, 170)}, ${rgb(204, 66, 40)}, g < 8u), ${rgb(255, 204, 60)}, g < 4u);
    }
    return vec4f(me.rgb + (c / sum - me.rgb) * min(1., dt * 1.5), min(W.snareAge, 60.));
  }
  if (i == 2u) { return vec4f(vec2f(textureDimensions(dye)), 0., 0.); }
  if (i >= ${FIRST}u && i < ${KICK}u) {
    // a spring for each wave, so the water swells and settles and never jumps
    let n = i - ${FIRST}u; let x = f32(n) / ${WAVES - 1}.; let size = SIZE[n];
    let heard = max(band(n * 2u), band(n * 2u + 1u));
    let goal = pow(heard, 1.6) * size.y * (.35 + .65 * slot(0u).x) * P.bands;
    let stiff = mix(5., 11., x);
    let speed = me.y + ((goal - me.x) * stiff * stiff - me.y * stiff * 1.7) * dt;
    let turned = (me.z + me.w + size.z * (.75 + .5 * slot(0u).x) * dt) % 6.28318530718; let coarse = floor(turned * 32.) / 32.;
    return vec4f(me.x + speed * dt, speed, coarse, turned - coarse);
  }
  if (i >= ${KICK}u && i < ${SNARE}u) {
    if (!kicked) { return me; }
    if (i > ${KICK}u) { let last = slot(i - 1u); return vec4f(last.xyz, min(last.w + slot(0u).w, 60.)); }
    var place = wander(W.time); var count = 0.;      // one of the drag circles, at random
    for (var k = 0u; k < W.objectCount; k++) {
      if (W.objects[k].role != DRAG) { continue; }
      count += 1.; if (rand(W.step + k * 77u) < 1. / count) { place = W.objects[k].pos; }
    }
    return vec4f(place, W.kick, 0.);
  }
  if (i >= ${SNARE}u && i < ${SLOTS}u) {
    if (!snared) { return me; }
    if (i > ${SNARE}u) { let last = slot(i - 1u); return vec4f(last.xyz, min(last.w + slot(1u).w, 60.)); }
    return vec4f(W.size * (vec2f(.15) + .7 * vec2f(rand(W.step), rand(W.step + 5u))), W.snare, 0.);
  }
  return vec4f(0.);
}

fn keep(p: vec2f, carried: vec4f, moved: vec2f) -> vec4f {
  if (p.y < 9.) { return remember(u32(p.x / 60.)); }
  // evened out a little with its neighbours, or small errors would add up and fray the lines
  let e = W.size.x / f32(textureDimensions(dye).x); let from_ = vec2f(p.x + moved.x, max(p.y + moved.y, TOP + e));
  let near = (dyeAt(from_ + vec2f(e, 0.)) + dyeAt(from_ - vec2f(e, 0.)) + dyeAt(from_ + vec2f(0., e)) + dyeAt(from_ - vec2f(0., e))) * .25;
  let c = select(carried, near, p.y + moved.y < TOP + e);
  let back = (mix(c.rg, near.rg, .3) + moved) * exp(-P.fade * F.dt);
  // each note has its place: low on the left, scattered up and down
  var light = c.b * exp(-1.7 * F.dt);
  let middle = p.x / W.size.x * 40. - 2.;
  for (var k = -3; k <= 4; k++) {
    let i = floor(middle) + f32(k);
    if (i < 0. || i >= 36.) { continue; }
    let at = vec2f((i + 2.5) / 40., .16 + .68 * fract(i * .618 + .1)) * W.size; let d = (p - at) / vec2f(150., 140.);
    light += select(-1., 1., fract(i * .4142) < .55) * smoothstep(.08, .5, note(u32(12. + i))) * exp(-dot(d, d)) * 7. * F.dt;
  }
  return vec4f(back, clamp(light, -2., 2.), 0.);
}`,
};
