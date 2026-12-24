/** A living network of glowing threads that grows between the objects. Every beat runs outward along
 *  the threads as light, kicks make them swell and branch, snares cut them, hats glint at the tips,
 *  and notes are fruiting bodies in the colour of their pitch. Energy sets how dense it all is. */
import type { TrailsEffect } from '../engine/effect.ts';

export const mycelium: TrailsEffect = {
  kind: 'trails',
  name: 'mycelium',
  roles: ['food', 'light', 'spore'],
  count: 400_000,
  look: { glow: 0.22, saturation: 1.3 },
  params: {
    density: { value: 1, min: 0.2, max: 2,
      from: 'loudness over time', about: 'How much thread is laid down. Quiet music leaves only a few long threads.' },
    speed: { value: 210, min: 40, max: 600,
      from: 'loudness over time and kick', about: 'How fast the threads grow, in TV pixels a second.' },
    reach: { value: 46, min: 12, max: 140,
      from: 'loudness over time', about: 'How far growing tips feel ahead, in TV pixels. Higher gives a wider mesh.' },
    spread: { value: 0.16, min: 0.02, max: 0.6,
      from: 'nothing: a fixed setting', about: 'How much threads blur into their surroundings. Higher is softer and thicker.' },
    fade: { value: 1.7, min: 0.4, max: 6,
      from: 'nothing: a fixed setting', about: 'How quickly unused threads die away. Higher is faster.' },
    pull: { value: 0.2, min: 0, max: 1,
      from: 'food circles', about: 'How strongly threads head for food. With no food circles, a few unseen ones wander at random.' },
    pulse: { value: 1, min: 0, max: 3,
      from: 'beat', about: 'Brightness of the light that runs along the threads.' },
    wave: { value: 900, min: 300, max: 2400,
      from: 'beat', about: 'Distance that light travels in one beat, in TV pixels.' },
    swell: { value: 1, min: 0, max: 3,
      from: 'kick', about: 'How much a kick thickens the threads and starts new branches.' },
    cuts: { value: 1, min: 0, max: 2,
      from: 'snare', about: 'How much thread a snare cuts. The places are random, and it heals.' },
    fruit: { value: 1, min: 0, max: 2.5,
      from: 'notes', about: 'Size of the round caps, and how strongly threads grow to them. The note sets their place and colour.' },
    brightness: { value: 1, min: 0.2, max: 3,
      from: 'nothing: a fixed setting', about: 'Brightness of the network.' },
  },
  wgsl: /* wgsl */ `
const FOOD = 0u; const LIGHT = 1u; const SPORE = 2u;
const HIDDEN = 5u;   // unseen food that keeps the network alive

fn dir(a: f32) -> vec2f { return vec2f(cos(a), sin(a)); }
fn bump(x: f32) -> f32 { return exp(-x * x); }
fn hue(h: f32) -> vec3f { return .5 + .5 * cos(6.2832 * (h - vec3f(0., .333, .667))); }
fn total(t: vec4f) -> f32 { return t.r + t.g + t.b; }

// ---- places
// unseen food: one in the middle and one in each quarter, wandering slowly enough for threads to follow
fn hidden(k: u32) -> vec2f {
  let f = f32(k); let t = W.time * (.021 + .004 * f) + f * 2.4;
  let home = select(vec2f(f32(k & 1u), f32((k >> 1u) & 1u)) * .54 + .23, vec2f(.5), k == 4u);
  return (home + vec2f(.17, .17) * vec2f(sin(t * 1.9), cos(t * 2.6 + f))) * W.size;
}
// each agent is on its way to one food, and picks another every few seconds
fn goal(i: u32) -> vec2f {
  let r = hash(i * 13u + u32(W.time / 11. + rand(i)) * 101u);
  if (W.objectCount > 0u && (r & 7u) != 0u) {
    for (var k = 0u; k < W.objectCount; k++) {
      let o = W.objects[(r / 8u + k) % W.objectCount];
      if (o.role == FOOD) { return o.pos; }
    }
  }
  return hidden((r / 8u) % HIDDEN);
}
// a slow map of good and dry ground, so the network keeps moving house and leaves dark space
fn ground(p: vec2f) -> f32 {
  let q = p * .0017; let t = W.time * .035;
  return .5 + .25 * (sin(q.x * 1.1 + t + 1.7 * sin(q.y * .9 - t * .7)) + sin(q.y * 1.6 - t * 1.2 + 1.4 * sin(q.x * .8 + t * .5)));
}
fn country(p: vec2f) -> f32 {
  let q = p * .0011; let t = W.time * .023;
  return .5 + .25 * (sin(q.x * 1.3 - t + 1.5 * sin(q.y * 1.4 + t)) + cos(q.y * 1.7 + t * .8 + 1.3 * sin(q.x * .9 - t * .6)));
}
fn kindAt(p: vec2f) -> u32 { return select(0u, 1u, country(p) > .56); }
// 0-1: how strongly lights keep the threads away
fn glare(p: vec2f) -> f32 {
  var g = 0.;
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k];
    if (o.role == LIGHT) { g = max(g, o.presence * (1. - smoothstep(o.radius + 130., o.radius + 300., distance(p, o.pos)))); }
  }
  return g;
}

// ---- fruiting bodies: 12 pitch classes across, 4 octaves up, moved about so no grid shows
struct Fruit { pos: vec2f, loud: f32, pitch: u32 }
fn fruit(p: vec2f) -> Fruit {
  let g = min(vec2u(max(p, vec2f(0.)) / W.size * vec2f(12., 4.)), vec2u(11u, 3u));
  let n = (3u - g.y) * 12u + g.x;
  let off = vec2f(rand(n * 7u + 3u), rand(n * 7u + 4u)) - .5;
  return Fruit((vec2f(g) + .5 + off * vec2f(.42, .56)) * W.size / vec2f(12., 4.), smoothstep(.05, .5, note(n)), g.x);
}

// ---- snares: a few short cuts, somewhere new each time
fn cut(p: vec2f) -> f32 {
  if (W.snareAge > .5) { return 0.; }
  let hit = W.time - W.snareAge;
  var c = 0.;
  for (var k = 0u; k < 4u; k++) {
    let f = f32(k);
    let at = vec2f(fract(hit * .3719 + f * .618), fract(hit * .2371 + f * .377 + .2)) * W.size;
    let d = p - at; let u = dir(hit * 1.9 + f * 2.2);
    let along = dot(d, u); let across = dot(d, vec2f(-u.y, u.x)) + along * along * .0012;
    c = max(c, (1. - smoothstep(16., 24., abs(across))) * (1. - smoothstep(190., 220., abs(along))));
  }
  return c * P.cuts * min(1., W.snare * exp(7. * W.snareAge) * 1.4);
}

// ---- the agents
// quiet music leaves few of them laying threads; the others still follow, ready to join in
// (mastered songs stay between .65 and .9, so most of the range is spent there)
fn busy() -> f32 { return .15 * smoothstep(.1, .6, W.energy) + .85 * smoothstep(.62, .88, W.energy); }
fn awake(i: u32) -> f32 { return smoothstep(0., .05, mix(.10, 1.05, busy()) - rand(i * 3u + 1u) * .95); }
fn traveller(i: u32) -> bool { return rand(i * 3u + 1u) < .22; }   // the first to wake: they lay the long cords

fn spores() -> u32 {
  var n = 0u;
  for (var k = 0u; k < W.objectCount; k++) { n += select(0u, 1u, W.objects[k].role == SPORE && W.objects[k].presence > .3); }
  return n;
}

fn born(a: Agent, i: u32, r: u32) -> vec4f {
  let n = spores();
  if (n > 0u && rand(i * 5u + 2u) < .38) {   // a share of all agents moves to the spores and becomes the third kind
    var left = (r >> 4u) % n;
    for (var k = 0u; k < W.objectCount; k++) {
      let o = W.objects[k];
      if (o.role != SPORE || o.presence <= .3) { continue; }
      if (left == 0u) { return vec4f(o.pos + dir(rand(r + 9u) * 6.2832) * (o.radius + 4.), 2., select(.06, .6, a.kind != 2u)); }
      left--;
    }
  }
    var at = vec2f(rand(r + 7u), rand(r + 8u)) * W.size;
  if ((r & 3u) == 0u) { at = goal(i) + dir(rand(r + 9u) * 6.2832) * 90.; }
  // two kinds, each with its own slowly drifting country. In the wrong one an agent changes over
  let here = kindAt(a.pos);
  if (a.kind != here) { return vec4f(a.pos, f32(here), .5); }
  return vec4f(at, f32(kindAt(at)), .07);
}

fn walk(a: Agent, i: u32) -> Walk {
  let own = .7 + .6 * rand(i * 3u + 2u);
  let kick = W.kick * P.swell;
  // after a kick one agent in nine leaves its thread for a moment, which starts new branches
  let astray = select(0., 60., fract(rand(i) + (W.time - W.kickAge) * 7.3) < .11 && W.kickAge < .09);
  return Walk(P.speed * own * (.55 + .7 * busy() + .9 * kick), 26., P.reach * own * select(.58, 1.3, traveller(i)) * mix(1.6, .6, busy()), .5 + .5 * min(kick, 1.), 2. + astray * P.swell);
}

fn sense(p: vec2f, trail: vec4f, a: Agent, i: u32) -> f32 {
  let own = trail[a.kind];
  let others = total(trail) - own;
  // more trail is better up to a point: crowded cords push some agents off to make others
  var s = own / (own + 1.) - .12 * max(own - 3., 0.) - 1.1 * others / (others + .5);
  s += .22 * ground(p);
  if (traveller(i)) { s -= max(distance(p, goal(i)), 260.) / P.reach * P.pull; }
  let f = fruit(p);
  if (f.loud > 0.) { let d = distance(p, f.pos); s += f.loud * P.fruit * (1.6 * exp(-d / 90.) - 2. * bump(d / 22.)); }
  return s - 6. * glare(p) - 4. * cut(p);
}

fn deposit(a: Agent, i: u32) -> vec4f {
  var c = vec4f(0.);
  c[a.kind] = 1.6 * P.density * awake(i) * (1. + .5 * W.kick * P.swell);
  // tips: agents with thread behind them and none ahead. A few of them glint at each hat
  if (W.hatAge < .05 && fract(rand(i * 11u) + (W.time - W.hatAge) * 3.7) < .3) {
    let back = total(trailAt(a.pos - dir(a.way) * 14.));
    var front = 0.;   // the most thread anywhere ahead, from side to side
    for (var k = -2; k <= 2; k++) { front = max(front, total(trailAt(a.pos + dir(a.way + f32(k) * .785) * 28.))); }
    c.a = 550. * W.hat * rand(i * 17u) * smoothstep(.12, .3, back) * (1. - smoothstep(.02, .08, front));
  }
  return c;
}

fn fade(p: vec2f, trail: vec4f) -> vec4f {
  let all = total(trail);
  let base = P.fade * mix(.8, 1., busy()) * (1.5 - .8 * ground(p)) + 9. * glare(p) + 30. * cut(p);
  // where kinds meet, the weaker one goes faster, so each keeps its own ground
  return vec4f(base + 2.5 * (all - trail.rgb) / (all + .2), 9.);
}

fn resist(p: vec2f, trail: vec4f) -> f32 {
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k];
    if (o.role != LIGHT && distance(p, o.pos) < o.radius + 14.) { return 0.; }
  }
  if (W.objectCount == 0u) {
    for (var k = 0u; k < HIDDEN; k++) { if (distance(p, hidden(k)) < 24.) { return 0.; } }
  }
  return 1. + 4. * (1. - smoothstep(.05, .3, total(trail)));
}

fn look(p: vec2f, trail: vec4f, slope: vec2f, path: f32) -> vec3f {
  let t = total(trail);
  // the harmony tints the kinds: a slow average round the circle of fifths
  var h = vec2f(0.);
  for (var k = 0u; k < 12u; k++) { h += harmony(k) * dir(f32((k * 7u) % 12u) * .5236); }
  h /= 1. + length(h);
  let one = vec3f(.03, .62, .50) + vec3f(.10, -.12, .22) * h.x + vec3f(.0, .12, -.16) * h.y;
  let two = vec3f(.38, .13, .95) + vec3f(.22, -.02, -.20) * h.x + vec3f(-.12, .14, .0) * h.y;
  let three = vec3f(1., .34, .06) + vec3f(.0, -.16, .16) * h.x;
  let mass = trail.rgb * trail.rgb + 1e-6;
  let c = (one * mass.r + two * mass.g + three * mass.b) / (mass.r + mass.g + mass.b);

  // a thread is brightest along its crest, where the slope is 0
  let swell = 1. + .9 * W.kick * P.swell;
  let there = smoothstep(.10, .45, t * swell);
  let crest = t / (t + length(slope) * 9. / swell + .02);
  let core = there * pow(crest, 5.);
  let cord = smoothstep(1., 5., t);
  var light = c * (core * (.34 + 1.9 * cord) + there * crest * (.014 + .12 * cord));

  // the beat: light that left the objects on each beat and runs outward along the threads
  let since = W.beats - path / P.wave;
  let phase = fract(since);
  let first = select(.55, 1., u32(floor(since) + 4000.) % 4u == 0u);   // the first beat of a bar is stronger
  let run = exp(-phase * 7.) * smoothstep(0., .03, phase) * first * exp(-path / 2600.) * smoothstep(.02, .2, W.level);
  light += mix(c, vec3f(.7, .95, 1.), .25) * (core + there * crest * .09) * run * 6.5 * P.pulse;

  // broken ends flash
  light += vec3f(1., .5, .62) * cut(p) * there * bump(W.snareAge / .09) * 1.6;
  // spores
  light += vec3f(1., .93, .72) * smoothstep(.05, .8, trail.a) * 2.2;

  // fruiting bodies, seen from above: a cap with gills and a bright rim
  var f = fruit(p);
  if (f.loud > 0.) {   // none in the dark round a light, or on top of an object
    f.loud *= 1. - glare(f.pos);
    for (var k = 0u; k < W.objectCount; k++) { let o = W.objects[k]; f.loud *= 1. - o.presence * (1. - smoothstep(o.radius - 4., o.radius, distance(p, o.pos))); }
  }
  if (f.loud > 0.) {
    let d = p - f.pos; let a = atan2(d.y, d.x); let n = f32(f.pitch);
    let r = length(d) * (1. + .05 * sin(a * 2. + n * 2. + W.time * .3) + .025 * sin(a * 3. - n * 3.));   // none is quite round
    let size = 12. + 44. * f.loud * P.fruit;
    let tint = pow(max(hue(f32(f.pitch) / 12.), vec3f(0.)), vec3f(1.6)) + .03;
    let gills = .5 + .5 * cos(a * 26. + 2.5 * sin(r / size * 3. + n) + sin(a * 4. + n));
    let inside = 1. - smoothstep(size - 3., size, r);
    light = mix(light, tint * (.03 + .55 * gills * gills * smoothstep(.25, .95, r / size) + .7 * bump(r / size * 4.5)), inside * f.loud);
    let q = fract(p / W.size * vec2f(12., 4.)); let m = min(q, 1. - q) * W.size / vec2f(12., 4.);   // to the end of its cell
    light += tint * f.loud * (1.8 * bump((r - size) / 3.) + .07 * exp(-max(r - size, 0.) / 24.)) * smoothstep(0., 40., min(m.x, m.y));
  }
  return light * P.brightness + vec3f(.0003, .0004, .0008);
}`,
};
