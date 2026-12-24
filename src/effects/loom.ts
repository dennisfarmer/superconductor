/** A loom of light: one glowing string for each of the 48 semitones, low notes at the bottom. A note
 *  plucks its string, which swings slowly and rings out. Kicks run along the low strings, snares
 *  shoot a cross-thread through them, hats glint, and a faint shuttle crosses on every beat.
 *  Thin level lines on black are what the display case's glass doubles best. */
import type { SceneEffect } from '../engine/effect.ts';

const STRINGS = 48, WEFTS = 6, KICKS = 4, HATS = 4, GHOSTS = 7, STEPS = 240;

/** `state` holds the strings, then the last few snares, kicks and hats. */
const LOOM = /* wgsl */ `
const STRINGS = ${STRINGS}u; const GAP = 44.;
const WEFT = ${STRINGS}u; const WEFTS = ${WEFTS}u;
const KICK = ${STRINGS + WEFTS}u; const KICKS = ${KICKS}u;
const HAT = ${STRINGS + WEFTS + KICKS}u; const HATS = ${HATS}u;
fn stringY(i: f32) -> f32 { return 2114. - GAP * i; }
// neighbours on the circle of fifths get neighbouring hues, so a chord's colours belong together
fn pitchColor(i: u32) -> vec3f {
  return array(vec3f(1., .50, .08), vec3f(.05, .62, 1.), vec3f(1., .13, .24), vec3f(.06, .95, .55), vec3f(.60, .20, 1.), vec3f(.95, .74, .12),
    vec3f(.13, .42, 1.), vec3f(1., .28, .10), vec3f(.05, .85, .85), vec3f(1., .13, .56), vec3f(.35, .95, .30), vec3f(.32, .28, 1.))[i % 12u];
}
fn reach(o: Object) -> f32 { return o.radius * 1.14 * o.presence + .01; }
fn hug(o: Object, dx: f32) -> f32 { let w = reach(o) * select(1.15, 2.1, o.role == 2u); return exp(-dx * dx / (w * w)); }
// how far to move something at distance d so that it clears a reach of r
fn clear(d: f32, r: f32) -> f32 { return (sqrt(d * d + 4. * r * r) - abs(d)) * .5; }
// moves a point aside for every object; strings stay in order and close up around it. rest is the
// height of its string, which decides the side it passes on
fn bend(at: vec2f, rest: f32) -> vec2f {
  var p = at;
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; let d = p - o.pos; let r = reach(o); let h = hug(o, d.x);
    let side = clamp((rest - o.pos.y) / 3., -1., 1.);
    p.y += side * (clear(d.y, r * sqrt(h)) + max(-d.y * side, 0.) * h);
  }
  return p;
}
`;

/** How the strings move, for everything that can read `state`. */
const SWING = /* wgsl */ `
// 0 where an object holds string y still, 1 away from it
fn free(x: f32, y: f32) -> f32 {
  var f = 1.;
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; let r = reach(o); let dx = (x - o.pos.x) / (r * 1.7);
    f *= 1. - o.presence * exp(-dx * dx) * smoothstep(1.5, .9, abs(y - o.pos.y) / r);
  }
  return f;
}
// low strings swing in 2 parts, high ones in up to 6
fn parts(i: u32) -> f32 { return 2. + floor(f32(i) / 11.); }
fn swing(i: u32, x: f32, late: f32) -> f32 {
  let s = state[i]; let u = x / W.size.x; let n = parts(i); let t = s.a.y - late;
  let near = (u - s.a.z) / .13;
  let wave = .8 * sin(n * 3.14159 * u) * sin(t) + .34 * sin((n + 1.) * 3.14159 * u) * sin(t * 1.27) + .3 * sin(3.14159 * u) * sin(t * .61);
  return s.a.x * P.swing * wave * (1. + .9 * exp(-near * near - s.b.y * 2.));
}
// a kick runs outward from the middle, the lowest string first.  x: light, y: lift
fn kickAt(i: u32, x: f32) -> vec2f {
  var sum = vec2f(0.); let low = exp(-f32(i) * f32(i) / 130.);
  if (low < .01) { return sum; }
  for (var k = 0u; k < KICKS; k++) {
    let s = state[KICK + k]; if (s.a.x > 1.2) { continue; }
    let gone = sqrt((x - W.size.x * .5) * (x - W.size.x * .5) + 22500.) - 150. - s.a.x * 3300. + f32(i) * 42.;
    let wide = select(60., 330., gone < 0.);          // sharp in front, a tail behind
    sum += vec2f(exp(-gone * gone / (wide * wide)), exp(-gone * gone / 19600.)) * s.a.y * low * exp(-s.a.x * 1.6);
  }
  return sum;
}
fn onString(i: u32, x: f32, late: f32) -> vec2f {
  let y = stringY(f32(i));
  return bend(vec2f(x, y + (swing(i, x, late) - kickAt(i, x).y * 30. * P.kick) * free(x, y)), y);
}
`;

export const loom: SceneEffect = {
  kind: 'scene',
  name: 'loom',
  look: { glow: 0.2, saturation: 1.15 },
  roles: ['pluck', 'mute', 'peg'],
  params: {
    swing: { value: 60, min: 0, max: 150,
      from: 'notes', about: 'How far a plucked string swings, in TV pixels. There is one string for each note.' },
    speed: { value: 1, min: 0.2, max: 2,
      from: 'nothing: a fixed setting', about: 'How fast the strings swing. It is slowed down so you can see it, so it is not the real pitch.' },
    ring: { value: 1.6, min: 0.3, max: 6,
      from: 'nothing: a fixed setting', about: 'How long a string keeps ringing after its note, in seconds.' },
    light: { value: 1.3, min: 0.2, max: 3,
      from: 'notes', about: 'Brightness of the strings that sound.' },
    threads: { value: 1, min: 0, max: 4,
      from: 'chord', about: 'Brightness of the strings at rest. Those of the current chord are lightly tinted.' },
    kick: { value: 1, min: 0, max: 3,
      from: 'kick', about: 'Strength of the warm wave that runs along the low strings.' },
    snare: { value: 1, min: 0, max: 3,
      from: 'snare', about: 'Brightness of the white thread that shoots down across the strings.' },
    hats: { value: 1, min: 0, max: 3,
      from: 'hi-hat', about: 'Brightness of the small stars on the strings. Their places are random.' },
    shuttle: { value: 1, min: 0, max: 3,
      from: 'beat', about: 'Brightness of the shuttle that crosses once every beat.' },
    dust: { value: 1, min: 0, max: 4,
      from: 'notes and kick', about: 'Brightness of the dust on the strings. It takes the colour of strings that sound.' },
    throwing: { value: 1, min: 0, max: 3,
      from: 'notes and kick', about: 'How far swinging strings and kicks throw the dust, in random directions.' },
  },
  state: {
    count: STRINGS + WEFTS + KICKS + HATS,
    // a string.  a: swing 0-1, phase, where it was plucked 0-1, last note level.  b: energy, seconds since, light, objects below it
    // a hit.     a: seconds since, strength, age last seen, hits so far.         b: random number
    init: i => i < STRINGS ? [0, 0, 0.5, 0, 0, 9, 0, 0] : [9, 0, 0, 0, 0, 0, 0, 0],
    wgsl: /* wgsl */ `${LOOM}
fn hit(i: u32, first: u32, count: u32, level: f32, age: f32) -> State {
  var s = before[i]; s.a.x += W.dt;
  if (age < s.a.z) {
    s.a.w += 1.;
    if (u32(s.a.w) % count == i - first) { s.a.x = 0.; s.a.y = level; s.b.x = rand(u32(s.a.w) * 7u + first); }
  }
  s.a.z = age;
  return s;
}
fn step(i: u32) -> State {
  if (i >= HAT) { return hit(i, HAT, HATS, W.hat, W.hatAge); }
  if (i >= KICK) { return hit(i, KICK, KICKS, W.kick, W.kickAge); }
  if (i >= WEFT) { return hit(i, WEFT, WEFTS, W.snare, W.snareAge); }
  var s = before[i]; let y = stringY(f32(i)); let level = note(i);
  var strength = 0.; var at = .12 + .76 * rand(i * 13u + W.step); var damp = 0.;
  s.b.y += W.dt;

  // a note starts: its level climbs above the lowest it has been since the last one
  if (level > max(s.a.w + .2, .35) && s.b.y > .14) { strength = level * level; s.a.w = level; }
  if (s.b.y < .14 && s.a.w > .3) { s.b.x = max(s.b.x, level * level); s.a.w = max(s.a.w, level); }   // it is still rising
  else { s.a.w = min(s.a.w, level); }

  var below = 0u; let was = u32(s.b.w);
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; let d = y - o.pos.y; let r = reach(o);
    let bit = 1u << k; if (d < 0.) { below |= bit; }
    if (o.presence < .3 || abs(d) > r * 1.05) { continue; }
    if (o.role == 1u) { damp = max(damp, o.presence); continue; }
    if (strength > 0.) { at = o.pos.x / W.size.x; }       // a note on a string it touches starts there
    // the string slips over the middle of a moving object
    let speed = smoothstep(60., 1500., length(o.vel));
    let slips = ((below ^ was) & bit) != 0u && speed > 0.;
    if (slips) { strength = max(strength, select(.3, .45 + .55 * speed, o.role == 0u) * min(1., speed * 5.)); at = o.pos.x / W.size.x; }
    // moving along it rubs it, like a bow
    if (o.role == 0u) { s.b.x = max(s.b.x, .5 * smoothstep(150., 1800., abs(o.vel.x))); }
  }
  s.b.w = f32(below);

  if (strength > 0.) {
    if (s.a.x < .06) { s.a.y = 0.; s.a.z = at; }          // still ringing: keep its shape, so it doesn't jump
    s.b.x = max(s.b.x, strength); s.b.y = 0.;
  }
  s.a.z += (at - s.a.z) * select(0., min(1., W.dt * 4.), s.b.y < .01);
  s.b.x *= exp(-W.dt * (1. / P.ring + damp * 14.));
  s.a.x += (s.b.x - s.a.x) * min(1., W.dt * 38.);
  s.a.y += W.dt * 6.2832 * (1.5 + 1.7 * f32(i) / f32(STRINGS)) * P.speed;
  let shine = max(pow(s.b.x, 1.3), level * level * .3 * (1. - damp));
  s.b.z += (shine - s.b.z) * min(1., W.dt * select(9., 60., shine > s.b.z));
  return s;
}`,
  },
  dust: {
    count: 200_000,
    wgsl: /* wgsl */ `${LOOM}${SWING}
// the opposite of bend: where a point would be with no objects.  z: 0 in the empty space beside one
fn unbend(at: vec2f) -> vec3f {
  var p = vec3f(at, 1.);
  for (var j = W.objectCount; j > 0u; j--) {
    let o = W.objects[j - 1u]; let d = p.xy - o.pos; let r = reach(o); let m = max(abs(d.y), 1.); let h = hug(o, d.x);
    p.y = o.pos.y + select(-1., 1., d.y > 0.) * max(m - r * r * h / m, 0.);
    p.z *= smoothstep(.8, .97, (m + 8.) / (r * sqrt(h) + 8.));
  }
  return p;
}
fn nearest(y: f32) -> u32 { return u32(clamp(round((2114. - y) / GAP), 0., f32(STRINGS - 1u))); }
fn force(p: vec2f, v: vec2f, i: u32) -> vec2f {
  let q = unbend(p); let n = nearest(q.y); let s = state[n];
  let e = q.y - stringY(f32(n)) - (rand(i) + rand(i + 7u) - 1.) * 5.;
  let speed = length(v);
  // rest on the string; fast grains fly on, slow ones settle
  var f = vec2f(0., -e * 60.) - v * mix(10., 1.6, smoothstep(50., 210., speed));
  f.x += (rand(i + 3u) - .5) * 60.;
  // a swinging string throws them, most where it swings widest
  let loud = s.a.x * s.a.x * exp(-e * e / 260.);
  let kick = kickAt(n, p.x).y * exp(-e * e / 500.);
  if (loud + kick > .003) {
    let way = rand(i * 3u + W.step / 16u); let part = sin(parts(n) * 3.14159 * p.x / W.size.x);
    f += vec2f(rand(i + W.step / 16u) * 2. - 1., select(-1., 1., way > .5) * (.4 + rand(i + 9u))) * loud * (.1 + part * part) * 6500. * P.throwing;
    f.y -= kick * 5000. * rand(i + 11u) * P.throwing;
  }
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; let d = p - o.pos; let r = max(length(d), 1.); let edge = r / max(o.radius, 1.);
    f += o.presence * (d / r * 5000. * (1. - smoothstep(.95, 1.15, edge)) + (o.vel - v) * 6. * smoothstep(1.4, .9, edge));
  }
  return f;
}
fn color(p: vec2f, v: vec2f, i: u32) -> vec3f {
  let q = unbend(p); let n = nearest(q.y); let e = q.y - stringY(f32(n));
  let grain = rand(i + 5u); let speed = length(v);
  let some = q.z * (.15 + 3.4 * grain * grain * grain * grain);
  var c = vec3f(.0017, .0021, .0032) * exp(-e * e / 40.) * P.threads;
  // thrown grains keep the light of the strings near them
  if (speed > 50.) {
    var near = vec3f(0.);
    for (var j = max(n, 4u) - 4u; j < min(n + 5u, STRINGS); j++) {
      let d = (q.y - stringY(f32(j))) / 105.; near += pitchColor(j) * state[j].b.z * exp(-d * d);
    }
    near += vec3f(1., .60, .28) * kickAt(n, p.x).x * .5;
    c += near * smoothstep(50., 260., speed) * .3;
  }
  return c * some * P.dust;
}`,
  },
  common: /* wgsl */ `${LOOM}${SWING}
fn corner(v: u32) -> vec2f { return vec2f(f32(v & 1u), f32(v >> 1u)) * 2. - 1.; }
fn hidden(i: u32) -> Corner { return Corner(vec2f(-9e3), vec2f(0.), vec4f(0.), i); }`,
  background: /* wgsl */ `
fn background(p: vec2f) -> vec3f {
  let q = p / W.size - .5;
  return mix(vec3f(.0006, .0007, .0016), vec3f(.0002, .0002, .0006), smoothstep(.1, .7, length(q)));
}`,
  layers: [
    // every string, then fading copies of the lit ones a little earlier in their swing
    { name: 'strings', instances: STRINGS * GHOSTS, vertices: STEPS * 2 + 2, wgsl: /* wgsl */ `
fn vert(v: u32, n: u32) -> Corner {
  let i = n % STRINGS; let ghost = f32(n / STRINGS); let s = state[i];
  if (ghost > 0. && s.a.x < .02) { return hidden(i); }
  let x = f32(v / 2u) / ${STEPS}. * W.size.x; let side = f32(v & 1u) * 2. - 1.; let late = ghost * .27;
  let at = onString(i, x, late); let ahead = onString(i, x + 4., late);
  let along = normalize(ahead - at);
  let shine = s.b.z * free(x, stringY(f32(i))) + s.b.z * .35;
  // the light starts at the pluck and spreads to both ends
  let far = (x - s.a.z * W.size.x) / (260. + 2600. * s.b.y);
  let lit = shine * (.22 + .78 * exp(-far * far)) * select(1., .42 * (1. - ghost / ${GHOSTS}.) * smoothstep(.02, .15, s.a.x), ghost > 0.);
  let half = select(9., 15., lit > .02);
  return Corner(at + vec2f(-along.y, along.x) * side * half, vec2f(x, side * half), vec4f(lit, select(kickAt(i, x).x, 0., ghost > 0.), ghost, 0.), i);
}
fn frag(c: Corner) -> vec4f {
  let d = abs(c.uv.y); let tint = pitchColor(c.id); let lit = c.data.x * P.light;
  let thin = exp(-d * d / 4.); let wide = exp(-d * d / (6. + 10. * lit));
  var light = tint * lit * (1.5 * wide + .10 * exp(-d / 5.)) + mix(tint, vec3f(1.), .5) * lit * lit * thin * .9;
  if (c.data.z == 0.) {
    let held = harmony(c.id % 12u);                      // the chord shows faintly in every octave
    light += (vec3f(.010, .012, .019) + tint * .075 * held * held) * thin * P.threads;
    light += vec3f(1., .62, .30) * c.data.y * (1.3 * thin + .5 * wide) * P.kick;
  }
  return vec4f(light * smoothstep(15., 11., d), 0.);
}` },
    { name: 'cross-threads', instances: WEFTS * 2, vertices: 402, wgsl: /* wgsl */ `
fn vert(v: u32, n: u32) -> Corner {
  let s = state[WEFT + n / 2u]; let side = f32(v & 1u) * 2. - 1.;
  if (s.a.x > 1.4) { return hidden(n); }
  let x = (.07 + .86 * s.b.x) * W.size.x + f32(n % 2u) * 30.;
  let y = f32(v / 2u) / 200. * W.size.y; var p = vec2f(x, y);
  for (var k = 0u; k < W.objectCount; k++) {             // round objects, like the strings
    let o = W.objects[k]; let d = p - o.pos; let q = d.y / (reach(o) * 1.15);
    p.x += select(-1., 1., d.x > 0.) * clear(d.x, reach(o) * exp(-q * q * .5));
  }
  return Corner(bend(p, y) + vec2f(side * 14., 0.), vec2f(side * 14., y), vec4f(s.a.x, s.a.y, f32(n % 2u), 0.), n);
}
fn frag(c: Corner) -> vec4f {
  let d = c.uv.x; let age = c.data.x;
  let head = age * 11000. - c.uv.y - c.data.z * 260.;
  // over one string, under the next
  let over = smoothstep(-.5, .6, cos((c.uv.y - 2114.) * 3.14159 / GAP + c.data.z * 3.14159));
  let tail = exp(-max(head, 0.) / 700.) * exp(-age * 2.);
  let light = (.10 + .9 * over) * exp(-d * d / 5.) * (exp(-age * 5.) + 1.5 * tail) + .10 * exp(-abs(d) / 4.) * tail;
  return vec4f(vec3f(.72, .90, 1.) * light * step(0., head) * c.data.y * 1.3 * P.snare * smoothstep(14., 9., abs(d)), 0.);
}` },
    { name: 'shuttle', instances: 1, vertices: STEPS * 2 + 2, wgsl: /* wgsl */ `
fn vert(v: u32, i: u32) -> Corner {
  let x = f32(v / 2u) / ${STEPS}. * W.size.x; let side = f32(v & 1u) * 2. - 1.;
  // up the loom and down again, one gap a beat
  let beat = floor(W.beats); let row = 23. - abs(beat % 46. - 23.);
  let way = select(-1., 1., beat % 2. < 1.);
  let go = smoothstep(0., .9, W.beat) * (W.size.x + 500.) - 250.;
  let gone = go - select(W.size.x - x, x, way > 0.);      // behind the shuttle is positive
  return Corner(bend(vec2f(x, stringY(row * 2. + .5)), stringY(row * 2. + .5)) + vec2f(0., side * 12.), vec2f(gone, side * 12.), vec4f(0.), i);
}
fn frag(c: Corner) -> vec4f {
  let q = vec2f(c.uv.x / 105., c.uv.y / 8.); let body = smoothstep(1., .82, abs(q.y) + q.x * q.x);
  let hollow = smoothstep(.75, .5, abs(q.y) * 1.3 + q.x * q.x * 1.7);
  let thread = step(0., c.uv.x) * exp(-c.uv.x / 800.) * exp(-c.uv.y * c.uv.y / 4.);
  return vec4f(vec3f(1., .78, .52) * (.34 * body * (1. - .8 * hollow) + .13 * thread) * P.shuttle, 0.);
}` },
    { name: 'glints', instances: HATS * 14, vertices: 4, wgsl: /* wgsl */ `
fn vert(v: u32, n: u32) -> Corner {
  let s = state[HAT + n / 14u]; let uv = corner(v); let z = n * 17u + u32(s.a.w) * 131u;
  let seed = u32(s.b.x * 1e6) + n * 17u;
  if (s.a.x > .5) { return hidden(n); }
  let i = 10u + u32(rand(seed) * 37.99); let x = rand(seed + 1u) * W.size.x; let big = .5 + .8 * rand(seed + 2u);
  return Corner(onString(i, x, 0.) + uv * vec2f(64., 22.) * big, uv, vec4f(s.a.y * exp(-s.a.x * 11.) * big, 0., 0., 0.), i);
}
fn frag(c: Corner) -> vec4f {
  let q = c.uv; let r = length(q * vec2f(1., .35));
  let star = exp(-abs(q.x) * 5.) * exp(-q.y * q.y * 90.) + exp(-abs(q.y) * 6.) * exp(-q.x * q.x * 700.) + exp(-dot(q * vec2f(3., 1.), q * vec2f(3., 1.)) * 14.);
  return vec4f(mix(pitchColor(c.id), vec3f(.9, .97, 1.), .75) * star * c.data.x * 2.2 * P.hats * smoothstep(1., .7, r) * smoothstep(1., .8, abs(q.x)) * smoothstep(1., .8, abs(q.y)), 0.);
}` },
    { name: 'objects', instances: 16, vertices: 4, wgsl: /* wgsl */ `
fn vert(v: u32, i: u32) -> Corner {
  if (i >= W.objectCount) { return hidden(i); }
  let o = W.objects[i]; let uv = corner(v) * 1.5;
  var near = vec3f(0.);                                   // the light of the strings it touches
  for (var j = 0u; j < STRINGS; j++) { near += pitchColor(j) * state[j].b.z * smoothstep(1.7, .8, abs(stringY(f32(j)) - o.pos.y) / reach(o)); }
  return Corner(o.pos + uv * o.radius, uv, vec4f(min(near, vec3f(1.5)), o.presence), i);
}
fn frag(c: Corner) -> vec4f {
  let o = W.objects[c.id]; let r = length(c.uv); let px = r * o.radius; let edge = px - o.radius;
  let tint = o.color.rgb * .35 + c.data.rgb;
  let body = smoothstep(1.5, -1.5, edge);
  var light = tint * exp(-edge * edge / 9.) * select(.9, .35, o.role == 1u);
  if (o.role == 0u) {                                     // a pick: a tip at either side
    let tip = abs(c.uv.x) * o.radius - o.radius * .86;
    light += tint * exp(-c.uv.y * c.uv.y * o.radius * o.radius / 7.) * smoothstep(0., 6., tip) * body * 1.2;
  } else if (o.role == 1u) {                              // felt: soft short hairs, no shine
    let hair = .5 + .5 * sin(atan2(c.uv.y, c.uv.x) * 90.);
    light += (tint * .25 + .02) * hair * smoothstep(.80, .97, r) * body;
  } else {                                                // a peg with thread wound round it
    let turns = (r - .62) * o.radius / 11.;
    let wound = exp(-pow((fract(turns) - .5) * 11., 2.) / 5.) * step(.62, r);
    light += (tint * .55 + vec3f(.05, .04, .03)) * wound * body;
  }
  return vec4f(light, body) * c.data.w;
}` },
  ],
};
