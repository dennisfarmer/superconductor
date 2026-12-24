/** Marbled fabric that fills the picture: orange and violet paint on water, printed on silk that lies in
 *  slow folds. The cloth itself has no edge and nothing lies on it.
 *
 *  As in `rhythm_x`, the dye holds no colour. rg: how far the paint here has been carried, b: light from
 *  notes (amber above 0, violet below), a: height of the cloth. */
import type { FluidEffect } from '../engine/effect.ts';
import { MARBLE, MARKS, REACH, rhythmX } from './rhythm-x.ts';

const { flutter: _, silk: __, kick: ___, snare: ____, ...shared } = structuredClone(rhythmX.params);

/** The second colour of the shifting kind: always on the move between green, blue, violet and pink, a little
 *  different from place to place. It never comes near gold, so the two stay apart. */
const SHIFTING = /* wgsl */ `
fn shifting(p: vec2f, film: f32) -> vec3f {
  let slow = W.time * .022 * P.colorSpeed + dot(p, vec2f(.00011, .00016)) * P.colorRange + .05 * sin(film * 2.2 + W.time * .3 * P.colorSpeed) * P.colorRange;
  var chord = vec2f(1e-4, 0.);
  for (var k = 0u; k < 12u; k++) { let a = f32((k * 7u) % 12u) * .5236; chord += harmony(k) * vec2f(cos(a), sin(a)); }
  let way = fract(slow + .06 * chord.y / (1. + length(chord)));
  let h = .30 + .62 * (.5 - .5 * cos(way * 6.2832));       // there and back, never through orange and yellow
  let c = clamp(abs(fract(h - vec3f(0., .333, .667)) * 6. - 3.) - 1., vec3f(0.), vec3f(1.));
  return (c * c * vec3f(1.15, .62, 1.3) + vec3f(.03, .05, .06)) * 1.05;
}
`;

/** Everything but `keep`, with violet or a shifting colour beside the gold. */
export const silkWgsl = (second: 'violet' | 'shifting') => /* wgsl */ `
const DRAG = 0u; const LIFT = 1u; const SPIN = 2u;
const LOW = 12.; const NOTES = 36.;   // C3 to B5

${MARBLE}${REACH}
// a place that is new for every hit: the hit's own moment decides it
fn spot(when: f32) -> vec2f { let n = u32(max(when, 0.) * 7.); return (vec2f(rand(n * 3u + 1u), rand(n * 3u + 2u)) * .7 + .15) * W.size; }
// where the last kick lifts the cloth: a soft uneven swell, 0-1
fn swellAt(p: vec2f) -> f32 {
  let d = (p - spot(W.time - W.kickAge)) / vec2f(760., 560.); let a = atan2(d.y, d.x);
  let r = length(d) * (1. + .16 * sin(a * 2. + W.time * .3) + .09 * sin(a * 5.));
  return exp(-r * r * 1.4);
}

fn stir(p: vec2f, v: vec2f) -> vec2f {
  let bass = W.bass * (.35 + W.bass);
  var f = (flow(p, W.time * 2.5) + .8 * flow(p.yx * 1.9 + 700., W.time * 2.).yx * vec2f(1., -1.)) * P.flow * (14. + 480. * bass) - v * mix(3., 1.2, smoothstep(.1, .5, W.level));
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; let near = reach(o, p);
    if (near < .002) { continue; }
    let d = (p - o.pos) / (o.radius * 1.5 + 170.);
    if (o.role == SPIN) { f += vec2f(-d.y, d.x) * near * (120. + 420. * W.level); }
    if (o.role == DRAG) { f += dir(floor((W.time - W.hitAge) * 7.) * 2.4 + f32(k)) * near * W.hit * 1500.; }
  }
  return f;
}
fn drip(p: vec2f) -> vec4f { return vec4f(0., 0., 0., .9 * P.swell * W.kick * swellAt(p)); }

${MARKS}
${second === 'violet' ? '' : SHIFTING}fn look(p: vec2f, dye: vec4f, slope: vec2f, v: vec2f) -> vec3f {
  let px = W.size.x / f32(W.gridW);
  // objects shift, twist and tint the pattern
  var shift = vec2f(0.); var petals = 0.; var tint = 0.;
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; let near = reach(o, p);
    if (near < .0005) { continue; }
    let d = p - o.pos; let r = length(d) / (o.radius * 1.5 + 170.);
    if (o.role == SPIN) {
      shift += turned(d, -near * (1.5 + .4 * sin(W.time * .4))) - d;
      petals += near * .5 * cos(5. * (atan2(d.y, d.x) - W.time * .15) + 3. * r) * smoothstep(0., .9, r);
    } else if (o.role == LIFT) { shift -= d * near * .14; } else { shift += d * near * .12; tint = max(tint, near); }
  }
  // the lie of the cloth, over 28 pixels: its height is stored too coarsely for less
  let i = dyeAt(p + 14.).a; let j = dyeAt(p - 14.).a; let l = dyeAt(p + vec2f(14., -14.)).a; let o_ = dyeAt(p + vec2f(-14., 14.)).a;
  var g = vec2f(i - j + l - o_, i - j - l + o_) / 56.;
  // a snare: a small uneven ripple, round its own place and soon gone
  let turn = floor((W.time - W.snareAge) * 7.) * 2.4;
  let way = p - spot(W.time - W.snareAge + 40.); let spread = max(length(way), 1.); let round_ = atan2(way.y, way.x);
  let wave = (spread * (1. + .16 * sin(round_ * 2. + turn) + .08 * sin(round_ * 5. - turn)) - 40. - W.snareAge * 1300.) / 70.;
  let ripple = P.ripple * exp(-wave * wave * .25) * exp(-spread * spread / 360000.) * smoothstep(.9, .2, W.snareAge) * min(spread / 60., 1.);
  g += way / spread * ripple * .9 * cos(wave * 2.6);

  // the pattern is printed on the cloth, so it bends with the folds
  let at = (p + dye.rg + shift + g * 90.) * vec2f(.0021, .0035);
  let m = marble(at, W.time * .012);
  let u = (m.x + petals) * P.lines;
  let stretch = sqrt(max(dot(dpdx(at), dpdx(at)), dot(dpdy(at), dpdy(at)))) / px;
  let grad = max(length(vec3f(vec2f(dpdx(u), dpdy(u)) / px, P.lines * stretch * .45)), 1e-5);
  let veinGrad = max(length(vec2f(dpdx(m.y), dpdy(m.y))) / px, 1e-6);
  let lean = ${second === 'violet' ? 'accent()' : 'shifting(p + dye.rg, m.x * .9)'}; let crowded = smoothstep(.22, .50, max(grad, P.lines * stretch * 1.1) * P.thickness);
  var all = vec4f(0.);
  if (crowded < 1.) { all = marks(u, grad, px, false, lean) * (1. - crowded); }
  if (crowded > 0.) { all += marks(u * .25 + 60., grad * .25, px, false, lean) * crowded; }
  var color = all.rgb; let line = all.a;
  // broad regions of violet, and veins of it between
  let region = smoothstep(.10, .42, noise(at * .55 + vec2f(3., W.time * .01)) * (.7 + .3 * P.violet) + .06 * P.violet) * min(P.violet, 1.);
  let bright = dot(color, vec3f(.3, .5, .2));
  color = mix(color, mix(${second === 'violet' ? 'vec3f(.50, .07, 1.35)' : 'lean'}, lean, .22) * (bright * 1.9 + .012), region * .85);
  let vein = exp(-pow(m.y / veinGrad / (3. + 14. * smoothstep(.1, .5, m.z)), 2.)) * smoothstep(.04, .2, m.z) * min(P.violet, 1.5);
  color = mix(color, vec3f(.026, .004, .014), line);
  color = mix(color, mix(${second === 'violet' ? 'vec3f(.24, .022, .85)' : 'lean * .7'}, lean, .25), min(vein * .8, 1.) * (1. - line * .5));

  let every2 = select(.12, 1., i32(floor(u) + 400.) % 2 == 0) * (1. - line);
  let pitch = clamp(dye.b, -1.6, 1.6);
  let noteLight = select(${second === 'violet' ? 'vec3f(.36, .05, 1.25)' : 'lean'}, vec3f(2.4, .60, .05), pitch > 0.) * abs(pitch) * P.notes * mix(every2, .3 * (1. - line), crowded) * exp(-fract(u) * 4. * P.night * P.night);

  // a kick lights every second band of gold, a snare the second colour. Only light: the cloth doesn't move
  color += vec3f(2.2, .56, .045) * every2 * W.kick * P.goldGlow * .30 * (1. - region * .9);
  color += lean * (.10 * region * (1. - line) + .55 * min(vein, 1.)) * W.snare * P.veinGlow;

  // light from the upper left; the shaded side of a fold goes to plum, its crest shines like silk
  let normal = normalize(vec3f(-g * 1.3, 1.)); let sun = normalize(vec3f(-.52, -.60, .62));
  let lit = max(dot(normal, sun), 0.) / sun.z;
  let shade = (.17 + .83 * lit * mix(1., lit, .5)) * mix(vec3f(1., .60, 1.1), vec3f(1.), smoothstep(.1, .9, lit));
  let shine = pow(max(dot(normal, normalize(sun + vec3f(0., 0., 1.))), 0.), 22.);
  color = color * shade + vec3f(1.2, .50, .26) * max(shine - .16, 0.) * P.sheen * (.30 + .7 * W.hat + ripple) * (1. - .6 * line) + noteLight;
  color *= mix(vec3f(1.), vec3f(.62, .50, .85), .55 * min(tint, 1.));
  return color * P.brightness;
}`;

export const marbledSilk: FluidEffect = {
  kind: 'fluid',
  solid: false,
  name: 'marbled silk',
  roles: ['drag', 'lift', 'spin'],
  look: { glow: 0.08, saturation: 1.05 },
  params: {
    ...shared,
    goldGlow: { value: 1, min: 0, max: 3,
      from: 'kick', about: 'How much every second band of gold lights up on a kick.' },
    veinGlow: { value: 1, min: 0, max: 3,
      from: 'snare', about: 'How much the second colour and its veins light up on a snare.' },
    swell: { value: 0, min: 0, max: 2,
      from: 'kick', about: 'How much a kick lifts the cloth in a round swell, at a random place. Off by default.' },
    ripple: { value: 0, min: 0, max: 2.5,
      from: 'snare', about: 'Strength of the ring a snare sends through the cloth, from a random place. Off by default.' },
    folds: { value: 1, min: 0, max: 2.5,
      from: 'loudness over time', about: 'Depth of the folds. They wander slowly at random and rise a little with the music.' },
    sheen: { value: 1, min: 0, max: 3,
      from: 'hi-hat', about: 'Shine along the folds. It flickers on hi-hats.' },
    violet: { value: 1, min: 0, max: 3,
      from: 'chord', about: 'How much violet runs through the orange. The chord leans it towards copper or violet.' },
  },
  wgsl: silkWgsl('violet'),
  keep: /* wgsl */ `
// how high the cloth wants to lie: long soft folds that wander, and swells where it is lifted
fn lie(p: vec2f) -> f32 {
  let t = W.time * .02;
  let q = turned(p, .42 + .15 * sin(W.time * .031)) / vec2f(1500., 430.);
  let bent = q + .8 * vec2f(noise(q * .9 + t), noise(q * .9 + vec2f(17., -t)));
  let long = noise(bent + vec2f(0., t * 2.)); let small = noise(bent * vec2f(1.6, 2.7) + 40.);
  var h = P.folds * (.75 + .5 * W.energy) * (210. * long + 60. * (1. - sqrt(small * small + .003) * 2.4));
  h += (150. + 90. * max(W.build, 0.)) * P.swell * W.kick * (1. - exp(-W.kickAge * 30.)) * swellAt(p);
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; if (o.role == LIFT) { h += reach(o, p) * (150. + 60. * W.bass); }
  }
  return h;
}
fn keep(p: vec2f, carried: vec4f, moved: vec2f) -> vec4f {
  let from_ = p + moved; let e = W.size.x / f32(textureDimensions(dye).x);
  let near = (dyeAt(from_ + vec2f(e, 0.)) + dyeAt(from_ - vec2f(e, 0.)) + dyeAt(from_ + vec2f(0., e)) + dyeAt(from_ - vec2f(0., e))).rg * .25;
  let back = (mix(carried.rg, near, .2) + moved) * exp(-P.fade * F.dt);
  var light = carried.b * exp(-1.7 * F.dt);
  let middle = p.x / W.size.x * (NOTES + 4.) - 2.;
  for (var k = -5; k <= 5; k++) {
    let i = floor(middle) + f32(k);
    if (i < 0. || i >= NOTES) { continue; }
    let place = vec2f((i + 2.5) / (NOTES + 4.), .16 + .68 * fract(i * .618 + .1)) * W.size;
    let d = (p - place) / vec2f(190., 170.);
    light += select(-1., 1., fract(i * .4142) < .55) * smoothstep(.08, .5, note(u32(LOW + i))) * exp(-dot(d, d)) * 7. * F.dt;
  }
  let was = dyeAt(p).a; let goal = lie(p);
  return vec4f(back, clamp(light, -2., 2.), was + (goal - was) * min(1., select(2.5, 14., goal > was) * F.dt));
}`,
};
