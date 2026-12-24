/** Deep space from above. Every star belongs to a note. A note lights one of its stars, and lines draw
 *  themselves between stars that sound together or one after another: a chord is a constellation, a
 *  melody a path, and the lines of the last bars fade slowly. Points and thin lines on black, because
 *  the display case's glass gives those the most depth (README, Visual reference: depth). */
import type { SceneEffect } from '../engine/effect.ts';

const STARS = 288, METEORS = 3;       // six stars for each of the 48 notes

/** `state`: the stars, then the shooting stars, then one entry that counts drum hits. */
const SKY = /* wgsl */ `
const STARS = ${STARS}u; const METEORS = ${METEORS}u; const COUNTER = ${STARS + METEORS}u;
const GRAVITY = 0u; const SUN = 1u; const VOID = 2u;
// a colour for each of the twelve pitch classes, C first. A fifth apart is close in colour, so keys and
// chords that belong together look it
fn tone(pitch: u32) -> vec3f {
  let k = (pitch * 7u) % 12u;
  return array(vec3f(1., .60, .22), vec3f(1., .78, .42), vec3f(.95, .92, .70), vec3f(.55, 1., .72), vec3f(.22, .95, .85), vec3f(.20, .78, 1.),
    vec3f(.25, .55, 1.), vec3f(.38, .40, 1.), vec3f(.62, .38, 1.), vec3f(.90, .38, .95), vec3f(1., .36, .62), vec3f(1., .42, .34))[k];
}
// the ring that runs outward after a kick, from the objects, or from the middle if there are none;
// age: seconds since it set off
fn ripple(p: vec2f, age: f32) -> vec2f {
  var f = vec2f(0.);
  for (var k = 0u; k < max(W.objectCount, 1u); k++) {
    var at = W.size * .5; var edge = 0.; var show = 1.;
    if (W.objectCount > 0u) { let o = W.objects[k]; at = o.pos; edge = o.radius; show = o.presence; }
    let d = p - at; let r = max(length(d), 1.); let x = (r - edge - age * 1900.) / 110.;
    f += d / r * exp(-x * x - max(age, 0.) * 1.3) * show;
  }
  return f * P.ripple;
}
`;

export const constellations: SceneEffect = {
  kind: 'scene',
  name: 'constellations',
  look: { glow: 0.22, saturation: 1.15 },
  roles: ['gravity', 'sun', 'void'],
  params: {
    trace: { value: 3, min: 0.5, max: 15,
      from: 'nothing: a fixed setting', about: 'How long the lines between stars last, in seconds. Lower it if busy music looks crowded.' },
    fade: { value: 3, min: 0.3, max: 8,
      from: 'nothing: a fixed setting', about: 'How long a star glows after its note, in seconds.' },
    spacing: { value: 430, min: 150, max: 900,
      from: 'notes', about: 'How far apart stars light up when notes follow each other, in TV pixels.' },
    stars: { value: 1, min: 0.2, max: 3,
      from: 'notes', about: 'Brightness of the stars. A star flares when its note starts.' },
    lines: { value: 1, min: 0, max: 3,
      from: 'notes', about: 'Brightness of the lines that join notes heard together or in turn.' },
    spikes: { value: 1, min: 0, max: 3,
      from: 'notes', about: 'Length and brightness of the rays on the brightest stars.' },
    dust: { value: 0.05, min: 0, max: 0.12,
      from: 'loudness over time and chord', about: 'Brightness of the galaxy. The chord tints it.' },
    turn: { value: 1, min: 0, max: 4,
      from: 'bar', about: 'How far the arms of the galaxy turn with every bar.' },
    drift: { value: 1, min: 0, max: 4,
      from: 'slow random drift', about: 'How fast stars wander, and how fast things orbit gravity and void circles.' },
    ripple: { value: 1, min: 0, max: 3,
      from: 'kick', about: 'Strength of the ripple that pushes stars and dust outward.' },
    gather: { value: 1, min: 0, max: 2,
      from: 'build-up', about: 'How far stars are drawn to the middle while the music builds.' },
  },
  state: {
    count: STARS + METEORS + 1,
    // star: a: position, velocity.  b: glow, last note level, the stars it connects to, seconds since it lit
    // shooting star: a: start, velocity.  b: -, last W.snareAge, -, seconds since it started
    // counter: a: hats, last W.hatAge, snares, last W.snareAge
    init: i => i < STARS ? [Math.random() * 3840, Math.random() * 2160, 0, 0, 0, 0, 0, 99] : [0, 0, 0, 0, 0, 0, 0, 99],
    wgsl: /* wgsl */ `${SKY}
// where a star belongs: spread evenly, drifting a little, drawn inward by a build-up
fn home(i: u32) -> vec2f {
  let even = fract(f32(i) * vec2f(.7548777, .5698403) + .37);
  let loose = (vec2f(rand(i + 11u), rand(i + 23u)) - .5) * 190.;
  let t = W.time * .06 * P.drift + rand(i) * 6.283;
  let p = mix(vec2f(150.), W.size - 150., even) + loose + vec2f(cos(t), sin(t * .8)) * 55.;
  return mix(p, W.size * .5, clamp(W.build * .30 * P.gather, -.06, .6));
}
fn covered(p: vec2f) -> f32 {
  var c = 0.;
  for (var k = 0u; k < W.objectCount; k++) { let o = W.objects[k]; c = max(c, o.presence * select(0., 1., distance(p, o.pos) < o.radius * 1.5)); }
  return c;
}
fn star(i: u32) -> State {
  let me = before[i]; let p = me.a.xy; let v = me.a.zw;
  let level = note(i % 48u); var last = me.b.y; var links = me.b.z; var age = min(me.b.w + W.dt, 99.);

  // ---- does this note start now, and which of its stars takes it? They all work out the same answer
  var youngest = 99.; for (var j = i % 48u; j < STARS; j += 48u) { youngest = min(youngest, before[j].b.w); }
  let starts = level > .28 && level - last > .2 && youngest > .16;
  if (starts || youngest < .16) { last = max(last, level); }
  else { last = min(last + (level - last) * min(1., W.dt * 2.), level); }
  var glow = me.b.x * exp(-W.dt / P.fade);
  if (starts) {
    var newest = STARS; var since = 4.;
    for (var j = 0u; j < STARS; j++) { if (before[j].b.w < since) { since = before[j].b.w; newest = j; } }
    let about = W.size * .5 + vec2f(cos(W.beats * .2), sin(W.beats * .2)) * vec2f(980., 480.);   // moves round the sky in 8 bars
    var best = 1e9; var chosen = i;
    for (var j = i % 48u; j < STARS; j += 48u) {
      let q = before[j].a.xy;
      // not one whose lines still show, or they would vanish
      var cost = distance(q, about) * .55 + 1600. * exp(-before[j].b.w / P.trace) + covered(q) * 3000.;
      if (newest < STARS) { cost += abs(distance(q, before[newest].a.xy) - P.spacing); }
      if (cost < best) { best = cost; chosen = j; }
    }
    if (chosen == i) { glow = max(glow, .5 + .5 * level); age = 0.; links = 0.; }
  }
  if (me.b.w == youngest && age < 12.) { glow = max(glow, level * .6 * smoothstep(12., 6., age)); }   // held notes stay lit

  // ---- a moment later, when the rest of a chord has lit up too, connect to what lit before it
  if (me.b.w < .045 && age >= .045) {
    var near = vec2f(1e9); var to = vec2u(0u);
    for (var j = 0u; j < STARS; j++) {
      let gap = before[j].b.w - me.b.w; let d = distance(before[j].a.xy, p);
      if (j == i || gap < 0. || (gap == 0. && j > i) || gap > 2.5 || d > 1500.) { continue; }
      let cost = d + gap * 700.;
      if (cost < near.x) { near = vec2f(cost, near.x); to = vec2u(j + 1u, to.x); }
      else if (cost < near.y) { near.y = cost; to.y = j + 1u; }
    }
    if (to.y > 0u && before[to.y - 1u].b.w - me.b.w > .1) { to.y = 0u; }   // a second line only inside a chord
    links = f32(to.x + to.y * 512u);
  }

  // ---- movement: a spring to its home, unless an object holds it
  var free = 1.; var f = ripple(p, W.kickAge) * 8000.;
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; let d = o.pos - p; let r = max(length(d), 1.); let u = d / r; let gap = r - o.radius;
    if (o.role == SUN) { glow = max(glow, .55 * o.presence * smoothstep(620., 60., gap)); f -= u * 2600. * o.presence * smoothstep(90., 0., gap); continue; }
    let hold = o.presence * smoothstep(select(560., 640., o.role == VOID), 200., gap);
    let orbit = o.radius * select(1.6 + 1.9 * rand(i + 70u), 1.5 + .9 * rand(i + 70u), o.role == VOID);
    let speed = select(190., 330., o.role == VOID) * sqrt(o.radius / max(r, o.radius)) * P.drift;
    f += hold * ((vec2f(u.y, -u.x) * speed + o.vel - v) * 2.5 + u * ((r - orbit) * 5. + speed * speed / max(r, o.radius)));
    free *= 1. - hold;
    if (o.role == GRAVITY) { glow = max(glow, .3 * hold); }
  }
  f += ((home(i) - p) * 4. - v * 2.8) * free;
  let w = v + f * W.dt;
  return State(vec4f(p + w * W.dt, w), vec4f(glow, last, links, age));
}
fn step(i: u32) -> State {
  if (i < STARS) { return star(i); }
  let me = before[i]; let count = before[COUNTER].a;
  if (i == COUNTER) {
    return State(vec4f(count.x + select(0., 1., W.hatAge < count.y), W.hatAge, count.z + select(0., 1., W.snareAge < count.w), W.snareAge), vec4f(0.));
  }
  // each snare sends off the next shooting star
  if (W.snareAge < me.b.y && u32(count.z) % METEORS == i - STARS) {
    let s = hash(u32(count.z) * 97u + W.step); let way = (rand(s) - .5) * 1.1 + select(0., 3.14159, (s & 1u) == 1u);
    let dir = vec2f(cos(way), sin(way)); let at = vec2f(.5 + (rand(s + 1u) - .5) * .7, .15 + .7 * rand(s + 2u)) * W.size;
    return State(vec4f(at - dir * 600., dir * (1900. + 900. * rand(s + 3u))), vec4f(W.snare, W.snareAge, 0., 0.));
  }
  return State(me.a, vec4f(me.b.x, W.snareAge, 0., min(me.b.w + W.dt, 99.)));
}`,
  },
  dust: {
    count: 200_000,
    wgsl: /* wgsl */ `${SKY}
const TILT = vec2f(1., 1.65);        // the galaxy is seen at an angle, which also fits a wide screen
fn force(p: vec2f, v: vec2f, i: u32) -> vec2f {
  let q = (p - W.size * .5) * TILT; let r = max(length(q), 1.);
  let round = (vec2f(-q.y, q.x) * smoothstep(0., 160., r) - q * .5 * exp(-r / 160.)) / r / TILT * 70. * P.drift;
  var f = (round + flow(p, W.time) * 14. - v) * 1.4 - (p - W.size * .5) * .12 * W.build * P.gather;
  // out and back again: a push alone would sweep the middle empty
  f += (ripple(p, W.kickAge) - ripple(p, W.kickAge - .07)) * 4200.;
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; let d = o.pos - p; let s = max(length(d), 1.); let u = d / s; let gap = s - o.radius;
    if (o.role == SUN) { f -= u * 260. * exp(-max(gap, 0.) / 260.) * o.presence; continue; }
    let hold = exp(-max(gap, 0.) / 230.) * o.presence;
    let speed = select(320., 520., o.role == VOID) * sqrt(o.radius / max(s, o.radius));
    let orbit = o.radius * (1.6 + select(1.8, .8, o.role == VOID) * rand(i + 5u));
    f += hold * ((vec2f(u.y, -u.x) * speed - v) * 4. + u * ((s - orbit) * 7. + speed * speed / max(s, o.radius)));
  }
  return f;
}
fn color(p: vec2f, v: vec2f, i: u32) -> vec3f {
  let q = (p - W.size * .5) * TILT; let r = max(length(q), 60.);
  // two arms, moving on with each bar
  let bars = floor(W.beats / 4. + .001) + smoothstep(0., 1., W.bar);
  let arm = pow(.5 + .5 * cos(2. * (atan2(q.y, q.x) + 2.1 * log(r / 300.) - bars * .3927 * P.turn)), 4.);
  let shape = (.04 + arm) * exp(-r / 900.) + 1.3 * exp(-r / 130.);
  // each grain follows one pitch class, so the chord tints the arms
  let pitch = i % 12u; let sung = harmony(pitch);
  let c = mix(mix(vec3f(.20, .42, 1.), vec3f(1., .76, .50), exp(-r / 420.)), tone(pitch), .75 * sung);
  var light = shape * (.15 + 5. * pow(rand(i + 9u), 6.)) * (.6 + 1.2 * sung) * (.25 + 1.8 * W.energy);
  light += length(ripple(p, W.kickAge)) * .5 * rand(i + 9u);
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; let s = distance(p, o.pos) / max(o.radius, 1.);
    if (o.role == VOID) { light = mix(light, light * smoothstep(1.1, 1.9, s) + .5 * rand(i + 9u) * exp(-pow((s - 1.55) / .3, 2.)), o.presence * smoothstep(4., 2., s)); }
    if (o.role == GRAVITY) { light = light * smoothstep(1., 1.3, s) + .9 * pow(rand(i + 9u), 5.) * exp(-max(s - 1.2, 0.) * 1.3) * smoothstep(1., 1.3, s) * o.presence; }
  }
  return c * light * P.dust;
}`,
  },
  common: /* wgsl */ `${SKY}
fn starTone(i: u32) -> vec3f { return tone(i % 12u); }
// light passing a heavy object is bent outward round it
fn bent(p: vec2f) -> vec2f {
  var q = p;
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; if (o.role == SUN) { continue; }
    let d = p - o.pos; let r = max(length(d), 1.); let x = r / max(o.radius, 1.);
    q += d / r * o.radius * o.presence * select(.55, .75, o.role == VOID) * exp(-x * .55) * 1.6;
  }
  return q;
}
// how much light gets away from a spot
fn escapes(p: vec2f) -> f32 {
  var e = 1.;
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; if (o.role != VOID) { continue; }
    e *= 1. - o.presence * smoothstep(2.1, 1.1, distance(p, o.pos) / max(o.radius, 1.));
  }
  return e;
}
const HIDDEN = Corner(vec2f(-9e3), vec2f(0.), vec4f(0.), 0u);
const HALF = 9.;                      // half the width of a line's strip
// vertex v of a line drawn from a towards b as far as \`grown\`.  uv: along 0-1, across in TV pixels.
// data: strength, length, grown
fn line(v: u32, a: vec2f, b: vec2f, grown: f32, strength: f32, id: u32) -> Corner {
  let x = f32(v / 2u) / 24. * grown; let y = (f32(v & 1u) * 2. - 1.) * HALF;
  let at = bent(mix(a, b, x)); let way = bent(mix(a, b, x + .01)) - bent(mix(a, b, x - .01));
  let n = normalize(vec2f(-way.y, way.x) + vec2f(1e-4, 0.));
  return Corner(at + n * y, vec2f(x, y), vec4f(strength, distance(a, b), grown, 0.), id);
}
fn thread(c: Corner) -> f32 {
  let y = abs(c.uv.y); let along = c.uv.x * c.data.y;
  let ends = smoothstep(14., 46., along) * smoothstep(14., 46., c.data.y - along);    // stop short of the stars
  let tip = 2.5 * exp(-(c.data.z * c.data.y - along) / 60.) * smoothstep(1., .85, c.data.z);
  return (exp(-y * y / 2.6) + .10 * exp(-y / 2.6) * smoothstep(HALF, 4., y)) * ends * (1. + tip) * c.data.x * escapes(c.pos);
}`,
  background: /* wgsl */ `
fn background(p: vec2f) -> vec3f {
  let q = (p - W.size * .5) / W.size.y;
  return mix(vec3f(.0008, .0010, .0030), vec3f(.0003, .0003, .0009), smoothstep(.1, 1., length(q))) * .45 * escapes(p);
}`,
  layers: [
    // hundreds of tiny stars that belong to no note; each hat makes a few of them flash
    { name: 'far stars', instances: 800, vertices: 4, wgsl: /* wgsl */ `
fn vert(v: u32, i: u32) -> Corner {
  let uv = vec2f(f32(v & 1u), f32(v >> 1u)) * 2. - 1.;
  let p = vec2f(rand(i * 3u + 5000u), rand(i * 3u + 5001u)) * W.size;
  let picked = select(0., 1., hash(i + u32(state[COUNTER].a.x) * 911u) % 24u == 0u);
  let flash = picked * exp(-W.hatAge * 7.) * smoothstep(0., .3, W.treble + .15);
  let size = 5. + 34. * flash;
  let at = bent(p) + ripple(p, W.kickAge) * 26.;
  return Corner(at + uv * size, uv * size, vec4f((.05 + .30 * pow(rand(i + 77u), 5.)) * escapes(at), flash, 0., 0.), i);
}
fn frag(c: Corner) -> vec4f {
  let r2 = dot(c.uv, c.uv); let a = abs(c.uv);
  let cross = exp(-min(a.x, a.y) * 1.1 - max(a.x, a.y) * .16) * smoothstep(39., 20., max(a.x, a.y));
  let tint = mix(vec3f(.55, .74, 1.), vec3f(1., .88, .80), rand(c.id + 31u));
  return vec4f(tint * (exp(-r2 / 3.) * (c.data.x + 1.6 * c.data.y) + cross * c.data.y * .9), 0.);
}` },
    { name: 'sun rays', instances: STARS, vertices: 50, wgsl: /* wgsl */ `
fn vert(v: u32, i: u32) -> Corner {
  let p = state[i].a.xy; var best = 0.; var sun = 0u;
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; if (o.role != SUN) { continue; }
    let near = o.presence * smoothstep(620., 60., distance(o.pos, p) - o.radius);
    if (near > best) { best = near; sun = k; }
  }
  if (best < .01) { return HIDDEN; }
  let o = W.objects[sun]; let u = normalize(p - o.pos);
  return line(v, o.pos + u * o.radius * 1.06, p, 1., best * (.30 + .5 * state[i].b.x), i);
}
fn frag(c: Corner) -> vec4f {
  let x = (c.uv.x - W.beat * 1.3) * 6.;               // a pulse runs out along the rays on each beat
  return vec4f(mix(vec3f(1., .74, .40), starTone(c.id), c.uv.x) * thread(c) * (.6 + 1.8 * exp(-x * x)) * .55 * P.lines, 0.);
}` },
    // two for each star: to the note before, and inside a chord to one more
    { name: 'lines', instances: STARS * 2, vertices: 50, wgsl: /* wgsl */ `
fn linked(i: u32) -> u32 { let l = u32(state[i / 2u].b.z); return select(l / 512u, l % 512u, (i & 1u) == 0u); }
fn vert(v: u32, i: u32) -> Corner {
  let to = linked(i); let s = state[i / 2u];
  let old = s.b.w - .045; let strength = exp(-old / P.trace) * smoothstep(P.trace * 4., P.trace * 2., old);
  if (to == 0u || old < 0. || strength < .004) { return HIDDEN; }
  let left = 1. - clamp(old / .38, 0., 1.);
  return line(v, state[to - 1u].a.xy, s.a.xy, 1. - left * left * left, strength * (.32 + 1.2 * exp(-old * 1.) + 1.2 * exp(-old * 5.)), i);
}
fn frag(c: Corner) -> vec4f {
  let hue = mix(starTone(linked(c.id) - 1u), starTone(c.id / 2u), smoothstep(.1, .9, c.uv.x));
  return vec4f(mix(hue, vec3f(.75, .85, 1.), .25) * thread(c) * .62 * P.lines, 0.);
}` },
    { name: 'shooting stars', instances: METEORS, vertices: 4, wgsl: /* wgsl */ `
fn vert(v: u32, i: u32) -> Corner {
  let s = state[STARS + i]; let age = s.b.w; if (age > 1.) { return HIDDEN; }
  let uv = vec2f(f32(v & 1u), f32(v >> 1u) * 2. - 1.);        // x: 0 at the head, 1 at the end of the tail
  let dir = normalize(s.a.zw); let long = length(s.a.zw) * min(age, .34);
  let head = s.a.xy + s.a.zw * age;
  return Corner(head + dir * (10. - uv.x * (long + 10.)) + vec2f(-dir.y, dir.x) * uv.y * 10., vec2f(uv.x * (long + 10.) - 10., uv.y * 10.),
    vec4f((.12 + 1.1 * s.b.x) * smoothstep(1., .45, age) * escapes(head), long, 0., 0.), i);
}
fn frag(c: Corner) -> vec4f {
  let x = c.uv.x / max(c.data.y, 1.); let y = abs(c.uv.y);
  let tail = step(0., x) * pow(clamp(1. - x, 0., 1.), 2.2) * exp(-pow(y / mix(2.0, .9, clamp(x, 0., 1.)), 2.));
  let head = exp(-dot(c.uv, c.uv) / 9.);
  return vec4f((mix(vec3f(1.), vec3f(.35, .62, 1.), clamp(x * 2.2, 0., 1.)) * tail * 1.3 + vec3f(2.) * head) * c.data.x, 0.);
}` },
    { name: 'stars', instances: STARS, vertices: 4, wgsl: /* wgsl */ `
fn vert(v: u32, i: u32) -> Corner {
  let s = state[i]; let uv = vec2f(f32(v & 1u), f32(v >> 1u)) * 2. - 1.;
  let flash = exp(-s.b.w * 7.); let deep = 1.25 - .5 * f32(i % 48u) / 47.;    // low notes are larger
  let size = (12. + 210. * s.b.x * s.b.x + 90. * flash) * deep;
  let at = bent(s.a.xy);
  return Corner(at + uv * size, uv * size, vec4f(s.b.x, flash, size, deep), i);
}
fn frag(c: Corner) -> vec4f {
  let r = length(c.uv); let glow = c.data.x; let bright = 1.3 * pow(glow, 1.6) + 1.1 * c.data.y; let hue = starTone(c.id);
  let edge = pow(max(0., 1. - r / c.data.z), 2.);
  let core = exp(-r * r / ((3. + 14. * glow) * c.data.w));
  let halo = (.60 / (1. + r * r / (110. * c.data.w)) + .035 * exp(-r / 26.)) * edge;
  // four fine spikes, all at the same slant, as a telescope draws them
  let q = abs(vec2f(c.uv.x * .966 + c.uv.y * .259, c.uv.y * .966 - c.uv.x * .259));
  let spike = exp(-min(q.x, q.y) * .8 - max(q.x, q.y) / (10. + 30. * bright)) * smoothstep(.35, .9, glow) * edge;
  let light = mix(vec3f(.62, .74, 1.), hue, smoothstep(.02, .25, glow)) * (core * .22 + halo * bright)
    + mix(hue, vec3f(1.), .75) * core * bright * 3. + mix(hue, vec3f(1.), .3) * spike * bright * 1.1 * P.spikes;
  return vec4f(light * P.stars * escapes(c.pos), 0.);
}` },
    { name: 'objects', instances: 16, vertices: 4, wgsl: /* wgsl */ `
fn vert(v: u32, i: u32) -> Corner {
  if (i >= W.objectCount) { return HIDDEN; }
  let uv = (vec2f(f32(v & 1u), f32(v >> 1u)) * 2. - 1.) * 2.6; let o = W.objects[i];
  return Corner(o.pos + uv * o.radius, uv, vec4f(o.color.rgb, o.presence), i);
}
fn frag(c: Corner) -> vec4f {
  let o = W.objects[c.id]; let r = length(c.uv); let a = atan2(c.uv.y, c.uv.x); let px = 1. / max(o.radius, 1.); let tint = c.data.rgb;
  let fall = smoothstep(2.6, 1.6, r);
  var x = vec4f(0.);
  if (o.role == GRAVITY) {                            // two thin arcs of bent light, going round with the bar
    let turn = .5 + .5 * cos(2. * (a - W.bar * 3.14159));
    x = vec4f(mix(tint, vec3f(.8, .9, 1.), .5) * (exp(-abs(r - 1.12) / (2.2 * px)) * (.04 + 1.2 * turn * turn * turn) + .03 * exp(-max(r - 1.12, 0.) * 9.) * step(1.12, r)) * (.6 + W.bass), 0.);
  } else if (o.role == SUN) {                         // a bright rim and fine rays that follow the bands
    let k = (a / 6.28318 + .5) * 2.; let b = abs(fract(k) - .5) * 30.; let heard = mix(band(u32(b)), band(min(u32(b) + 1u, 15u)), fract(b));
    let ray = pow(.5 + .5 * sin(a * 90. + sin(a * 13.) * 2.), 5.) * exp(-(r - 1.06) / (.03 + .34 * heard * heard)) * step(1.06, r);
    x = vec4f(vec3f(1., .70, .34) * (1.6 * exp(-abs(r - 1.05) / (2.4 * px)) + .8 * ray + .16 * exp(-max(r - 1.05, 0.) * 5.) * step(1.05, r)) * fall * (.6 + .7 * W.level), 0.);
  } else {                                            // a black disc; its ring is brighter on the side coming towards us
    let side = .30 + 1.5 * pow(.5 + .5 * cos(a - W.time * .25), 3.);
    let ring = exp(-abs(r - 1.16) / (2.4 * px)) + .30 * exp(-abs(r - 1.26) / (1.6 * px)) + .10 * exp(-max(r - 1.16, 0.) * 8.) * step(1.16, r);
    x = vec4f(mix(vec3f(1., .72, .45), vec3f(.75, .88, 1.), side * .5) * ring * side * (.7 + 1.3 * W.bass), smoothstep(1.16, 1.13, r));
  }
  return x * c.data.w;
}` },
  ],
};
