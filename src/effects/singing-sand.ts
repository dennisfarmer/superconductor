/** Sand on a vibrating plate (a Chladni plate), from above. It gathers on the lines where the plate
 *  stands still. Every pitch class has its own vibration, so a chord draws a figure and the next
 *  chord redraws it. Kicks throw the sand up, snares crack the plate, hats glint.
 *
 *  What the music does is in `connections`, not in the shader, so FluxDesigner (key w) can change all of it. */
import type { ParticleEffect } from '../engine/effect.ts';

export const singingSand: ParticleEffect = {
  kind: 'particles',
  name: 'singing sand',
  roles: ['finger', 'shaker', 'magnet'],
  count: 700_000,
  params: {
    settle: { value: 7, min: 1, max: 25,
      from: 'nothing: a fixed setting', about: 'How quickly sand moves to the still lines after the notes change.' },
    width: { value: 9, min: 2, max: 40,
      from: 'nothing: a fixed setting', about: 'Width of the lines of sand, in TV pixels.' },
    detail: { value: 1, min: 0.5, max: 2,
      from: 'chord', about: 'How many lines a figure has. The chord decides which figure it is.' },
    purity: { value: 3, min: 1, max: 8,
      from: 'chord', about: 'How much the strongest notes decide the figure. High: only they count. Low: all of them mix.' },
    creep: { value: 420, min: 0, max: 1500,
      from: 'nothing: random', about: 'How fast grains wander along the lines, each at its own random pace.' },
    shake: { value: 36, min: 0, max: 4000,
      from: 'loudness', about: 'How much the sand trembles where the plate moves. Loudness adds to this.' },
    toss: { value: 130, min: 0, max: 400,
      from: 'kick', about: 'How far grains are thrown up, in TV pixels.' },
    crack: { value: 1, min: 0, max: 3,
      from: 'snare', about: 'Strength of the jagged white crack. It starts somewhere new, at random, each time.' },
    sparkle: { value: 1, min: 0, max: 4,
      from: 'hi-hat', about: 'Brightness of the single grains that glint. Which ones is random.' },
    shimmer: { value: 0, min: 0, max: 2,
      from: 'nothing: a fixed setting', about: 'Grains that glint all the time, without a hi-hat.' },
    gleam: { value: 0.45, min: 0, max: 1.5,
      from: 'brightness of the sound', about: 'How pale and bright the lit side of each line is.' },
    brightness: { value: 0.03, min: 0.005, max: 0.15,
      from: 'nothing: a fixed setting', about: 'Brightness of the sand.' },
    bank: { value: 0, min: 0, max: 2,
      from: 'bass', about: 'Circles that act as a shaker: how far out the bank of sand round them stands.' },
    tremble: { value: 200, min: 0, max: 3000,
      from: 'loudness', about: 'Circles that act as a shaker: how much the sand round them trembles.' },
  },
  triggers: {
    leap: { label: 'the sand leaps', about: 'Some of the grains are thrown up and fall back. `toss` is how far.' },
    split: { label: 'the plate cracks', about: 'A jagged white crack runs out from a new place. `crack` is how strong it looks.' },
    glint: { label: 'grains glint', about: 'Single grains flash. `sparkle` is how bright.' },
  },
  reactions: {
    figure: { from: 'chord', about: 'The chord draws the figure. Without it the plate keeps to one plain figure.' },
  },
  connections: [
    { when: 'kick', moves: 'leap', by: 1 },
    { when: 'snare', moves: 'split', by: 1, same: true },
    { when: 'hat', moves: 'glint', by: 1 },
    // loudness, bass and brightness are already smooth, so these follow them at once
    { when: 'loudness', from: 0, to: 1, moves: 'shake', by: 600, rise: 0, fall: 0 },
    { when: 'brightness', from: 0, to: 1, moves: 'gleam', by: 0.55, rise: 0, fall: 0 },
    { when: 'bass', from: 0, to: 1, moves: 'bank', by: 1, rise: 0, fall: 0 },
    { when: 'loudness', from: 0, to: 1, moves: 'tremble', by: 900, rise: 0, fall: 0 },
  ],
  wgsl: /* wgsl */ `
const PI = 3.14159265;
const MIDDLE = vec2f(1920., 1080.);
const CRACK_TIME = .5;

// one vibration per pitch class, C to B: waves across and down, for two waves that ring together.
// all are even, as on a plate shaken at its centre, so every sum of them is symmetric
const MODES = array<vec4f, 12>(
  vec4f(4., 1., 2., 2.), vec4f(5., 1., 0., 3.), vec4f(4., 2., 1., 3.), vec4f(6., 1., 3., 3.),
  vec4f(5., 2., 2., 3.), vec4f(6., 2., 0., 4.), vec4f(7., 1., 2., 4.), vec4f(7., 2., 4., 4.),
  vec4f(8., 1., 6., 3.), vec4f(8., 2., 1., 5.), vec4f(9., 1., 5., 4.), vec4f(9., 2., 4., 5.));

fn turn(a: f32) -> vec2f { return vec2f(cos(a), sin(a)); }

// how far the plate moves here (x) and its slope per TV pixel (yz)
fn plate(p: vec2f) -> vec3f {
  let unit = PI * P.detail / MIDDLE;
  let q = (p - MIDDLE) * unit;
  var top = 0.;
  for (var i = 0u; i < 12u; i++) { top = max(top, harmony(i) * P.figure); }
  let silent = 1. - smoothstep(.02, .15, top);
  var sum = vec3f(0.);
  var power = 0.;
  for (var i = 0u; i < 12u; i++) {
    var w = max(0., pow(harmony(i) * P.figure / max(top, .02), P.purity) - .03) * (1. - silent);
    if (i == 8u) { w += silent; }      // something to show when nothing sounds
    if (w <= 0.) { continue; }
    let m = MODES[i];
    let c = cos(m * q.xyxy);
    let s = sin(m * q.xyxy) * m;
    let sign = select(-1., 1., (i & 1u) == 0u);
    sum += w * vec3f(c.x * c.y + sign * c.z * c.w,
                     -(s.x * c.y + sign * s.z * c.w) * unit.x,
                     -(c.x * s.y + sign * c.z * s.w) * unit.y);
    power += w * w;
  }
  sum /= sqrt(max(power, 1e-4));

  // a finger holds the plate still: a line runs round it and the others bend to it
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k];
    if (o.role != 0u) { continue; }
    let d = p - o.pos;
    let r = max(length(d), 1.);
    let reach = o.radius * 1.6 + 120.;
    let x = max(r - o.radius * 1.15, 0.) / reach;
    let hold = o.presence * exp(-x * x);
    let wave = PI / 110.;
    let a = (r - o.radius * 1.15) * wave;
    let slope = d / r * (hold * cos(a) * wave - (sin(a) - sum.x) * hold * 2. * x / reach);
    sum = vec3f(mix(sum.x, sin(a), hold), sum.yz * (1. - hold) + slope);
  }
  return sum;
}

// where each grain lies across its line: most near the middle
fn place(i: u32) -> f32 { return (rand(i * 3u + 1u) + rand(i * 3u + 2u) + rand(i * 3u + 3u) - 1.5) * P.width; }

// a thrown grain: how high it is, 0-1, and how fast it rises
fn hop(i: u32) -> vec2f {
  if (rand(i + 77u) > .06) { return vec2f(0.); }
  let time = .2 + .28 * rand(i + 5u);
  let x = P.leapAge / time;
  if (x >= 1.) { return vec2f(0.); }
  return P.leap * vec2f(4. * x * (1. - x), 4. * (1. - 2. * x) / time);
}

// a jagged crack that runs out from one point, somewhere else for each snare.
// xy: the way across it, z: distance to it, w: strength
fn crack(p: vec2f) -> vec4f {
  var best = vec4f(0., 0., 1e4, 0.);
  if (P.splitAge > CRACK_TIME) { return best; }
  let n = u32(max(0., floor(W.beats - P.splitAge * 2. + .25)));   // stays the same while it runs
  let start = MIDDLE + (vec2f(rand(n * 9u + 1u), rand(n * 9u + 2u)) - .5) * vec2f(1900., 900.);
  let d = p - start;
  let fade = P.split * (1. - P.splitAge / CRACK_TIME);
  for (var k = 0u; k < 3u; k++) {
    let along = turn((f32(k) + .7 * rand(n * 9u + 3u + k)) * 2.1 + rand(n * 9u + 7u) * 6.3);
    let across = vec2f(-along.y, along.x);
    let s = dot(d, along);
    if (s < 0. || s > P.splitAge * 9000.) { continue; }
    let j = s / 130.;
    let seed = n * 97u + k * 1013u + u32(j);
    let ends = (vec2f(rand(seed), rand(seed + 1u)) - .5) * 130. * min(1., j);
    let x = dot(d, across) - mix(ends.x, ends.y, fract(j));
    if (abs(x) < abs(best.z)) { best = vec4f(across, x, fade); }
  }
  return best;
}

fn force(p: vec2f, v: vec2f, i: u32) -> vec2f {
  let u = plate(p);
  let slope = max(length(u.yz), .0012);
  let side = u.yz / slope;
  let off = u.x / slope - place(i);
  let pace = P.settle * (.5 + rand(i + 11u));
  var go = -side * clamp(off * pace, -1100., 1100.);
  // grains also creep along their line, which keeps it evenly covered
  go += vec2f(-side.y, side.x) * (rand(i + 13u) - .5) * P.creep;

  // the plate shakes grains that are off the lines, more when it is loud
  let any = turn(rand(i * 13u + W.step * 6007u) * 6.2832);
  var jitter = P.shake * (min(abs(u.x), 1.) + .06);

  let cut = crack(p);
  let near = cut.w * exp(-abs(cut.z) / 110.) * P.crack;
  let edge = sign(cut.z) * (10. + 16. * rand(i + 19u)) - cut.z;
  go = mix(go, cut.xy * edge * 22., min(near * 1.6, 1.));

  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k];
    let d = p - o.pos;
    let r = max(length(d), 1.);
    let n = d / r;
    let edge = r / max(o.radius, 1.);
    let touch = o.presence * (1. - smoothstep(.85, 1.2, edge));
    if (o.role == 1u) {
      // sand is shaken out to a trembling, scalloped bank, which jumps with the bass
      let shaken = o.presence * (1. - smoothstep(2.6, 3.4, edge));
      let scallop = cos(atan2(d.y, d.x) * 11.) * sin(W.time * 2.5);
      let want = o.radius * (1.7 + .3 * pow(rand(i + 23u), 3.) + (.5 + .35 * scallop) * P.bank);
      go = mix(go, n * clamp((want - r) * 8., -500., 1100.), shaken);
      jitter = mix(jitter, P.tremble, shaken);
    } else if (o.role == 2u) {
      // grains line up in spokes, like iron filings
      let pull = o.presence * (1. - smoothstep(3., 5.5, edge));
      let spokes = 32.;
      let a = atan2(d.y, d.x) * spokes;
      let spoke = u32(round(a / (2. * PI)) + spokes) % u32(spokes);
      let want = o.radius * (1.12 + (.6 + 2.2 * rand(spoke + 5u)) * pow(rand(i + 23u), 1.8));
      go = mix(go, n * clamp((want - r) * 5., -900., 900.) - vec2f(-n.y, n.x) * sin(a) * r / spokes * 7., pull);
      jitter *= 1. - .8 * pull;
    } else {
      go += n * 700. * touch;
    }
    go += o.vel * .8 * touch;
  }

  // thrown up, towards the people looking down: grains spread from the middle and fall back
  let h = hop(i);
  var out = turn(rand(i + 31u) * 6.2832) * rand(i + 37u);
  let rim = min(min(p.x, W.size.x - p.x), min(p.y, W.size.y - p.y));
  out += (p - MIDDLE) / 1920. * smoothstep(0., 300., rim);
  go = go * (1. - min(h.x * 1.5, .9)) + out * P.toss * h.y;
  return (go + any * jitter - v) * 60.;
}

fn color(p: vec2f, v: vec2f, i: u32) -> vec3f {
  let u = plate(p);
  let slope = max(length(u.yz), .0012);
  // each line is a small ridge, lit from the top left
  let lit = dot(u.yz / slope, normalize(vec2f(-.5, -.85))) * clamp(u.x / slope / P.width * 1.6, -1., 1.);
  var c = mix(vec3f(.62, .20, .045), vec3f(1., .60, .21), smoothstep(-.8, .3, lit));
  c = mix(c, vec3f(1., .88, .68), smoothstep(.1, 1., lit) * P.gleam);
  c *= .5 + rand(i + 41u);
  // grains on their way are dim copper, so the lines stand out
  let stray = smoothstep(1., 5., abs(u.x) / slope / P.width);
  c = mix(c, vec3f(.42, .13, .035), stray);
  c = mix(c, vec3f(1., .62, .26) * 6., min(hop(i).x, 1.));

  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k];
    if (o.role != 1u) { continue; }
    let bank = o.presence * (1. - smoothstep(2.6, 3.4, distance(p, o.pos) / max(o.radius, 1.)));
    c = mix(c, vec3f(1., .52, .18) * (.3 + 1.1 * rand(i + 41u)), bank);
  }

  let cut = crack(p);
  c = mix(c, vec3f(.72, .87, 1.) * 4., min(1., cut.w * exp(-abs(cut.z) / 18.) * P.crack));

  // hats: a few grains at a time catch the light
  if ((hash(i * 7u + u32(W.time * 20.) * 7919u) & 255u) == 0u) { c += vec3f(1., .97, .9) * 60. * (P.glint * exp(-14. * P.glintAge) * P.sparkle + P.shimmer); }
  // with fewer grains running, each is brighter
  return c * P.brightness * min(700000. / f32(W.particleCount), 3.);
}`,
};
