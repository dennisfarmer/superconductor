/** A night garden seen from above, grown by the music. Every pitch class has a plant: a note sends a new
 *  vine curling out of it, a kick opens a bud in the colour of the harmony, a snare shakes pollen out of
 *  the flowers, hats are fireflies. Everything has a life: plants, vines and flowers wilt, sooner when the
 *  music calms down, and new ones come up elsewhere. Shapes are drawn from each one's age (`state`). */
import type { Layer, SceneEffect } from '../engine/effect.ts';

const VINES = 96, PLANTS = 12, LEAVES = 8, PETALS = 24, ROSETTE = 7, FLIES = 56;
const COUNTER = VINES * 2 + PLANTS;

/** `state`: the vines (eight to a plant), a flower for the end of each, the plants, and a drum counter. */
const GARDEN = /* wgsl */ `
const VINES = ${VINES}u; const EACH = 8u; const FLOWER = ${VINES}u; const PLANT = ${VINES * 2}u; const PLANTS = ${PLANTS}u; const COUNTER = ${COUNTER}u;
const SUN = 0u; const WATER = 1u; const SHEARS = 2u;
fn dir(a: f32) -> vec2f { return vec2f(cos(a), sin(a)); }
// a flower's colour for each pitch class, C first. A fifth apart is close in colour, so chords look related
fn tone(pitch: u32) -> vec3f {
  let k = (pitch * 7u) % 12u;
  return array(vec3f(1., .24, .04), vec3f(1., .42, .07), vec3f(1., .68, .20), vec3f(.48, .64, .84), vec3f(.05, .88, .50), vec3f(.04, .66, .95),
    vec3f(.08, .32, 1.), vec3f(.24, .16, 1.), vec3f(.50, .11, 1.), vec3f(.90, .10, .80), vec3f(1., .08, .34), vec3f(1., .11, .12))[k];
}
// vines keep to moonlit greens and blues, so that the flowers stand out
fn stemTone(pitch: u32) -> vec3f {
  let x = 6.2832 * f32((pitch * 7u) % 12u) / 12.;
  return mix(mix(vec3f(.16, .66, .20), vec3f(.03, .68, .46), smoothstep(-1., .2, cos(x))), vec3f(.07, .42, .85), smoothstep(-.1, 1., sin(x)) * .8);
}
fn seedOf(v: State) -> u32 { return u32(v.a.y); }
fn grown(v: State) -> f32 { return v.a.w * (1. - exp(-v.a.x / 2.2)); }
fn reach(v: State) -> f32 { return min(grown(v), v.a.w * v.b.y); }
fn sizeOf(v: State) -> f32 {
  let r = rand(seedOf(v) + 5u);
  return mix(72., 215., r * r) * (1.18 - .13 * floor(v.b.x)) * P.size;
}
// 0-1: how close the nearest object of a role is
fn close(p: vec2f, role: u32, far: f32) -> f32 {
  var c = 0.;
  for (var k = 0u; k < W.objectCount; k++) { let o = W.objects[k]; if (o.role == role) { c = max(c, o.presence * exp(-max(distance(p, o.pos) - o.radius, 0.) / far)); } }
  return c;
}
// objects are solid: everything moves aside for them. room: half the size of the thing itself
fn around(at: vec2f, room: f32) -> vec2f {
  var p = at;
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; let d = p - o.pos; let r = max(length(d), 1.); let w = (o.radius * 1.16 + room) * o.presence + .01;
    p = o.pos + d / r * sqrt(r * r + w * w * exp(-r * r / (w * w * 4.)));
  }
  return p;
}
`;

/** The shape of a vine. The compute shader calls the array `before`, the others `state`. */
const vine = (all: string) => /* wgsl */ `
// a point s pixels along vine i, and its heading, starting from a place and a heading
fn follow(i: u32, start: vec3f, s: f32) -> vec3f {
  let v = ${all}[i]; let g = grown(v); let seed = seedOf(v); let hand = select(-1., 1., (seed & 1u) == 1u);
  let turn = hand * (.0004 + .0012 * rand(seed + 1u)); let phase = rand(seed + 2u) * 6.283;
  let curl = hand * mix(4.6, 1.3, smoothstep(.3, 5., v.a.x));      // rolled up while it grows, like a fern
  var p = start.xy; var lean = 0.; var h = start.z; var x0 = 0.;
  for (var k = 1u; k <= 22u; k++) {
    let u = f32(22u - k) / 22.; let x1 = s * (1. - u * sqrt(u)); let x = (x0 + x1) * .5; let d = x1 - x0;
    let own = start.z + turn * x + .42 * (sin(x * .0085 + phase) - sin(phase)) + curl * exp((x - g) / 62.) + .035 * sin(W.time * .7 + phase + x * .006) * x / 400.;
    h = own + lean;
    for (var j = 0u; j < W.objectCount; j++) {
      let o = W.objects[j]; if (o.role != SUN) { continue; }
      let to = o.pos - p; let r = max(length(to), 1.);
      lean += dot(vec2f(-sin(h), cos(h)), to / r) * d * .0052 * o.presence * exp(-r / 1000.) * smoothstep(0., 260., r);
    }
    let q = p / W.size - .5; let out = smoothstep(vec2f(.30, .20), vec2f(.46, .43), abs(q)) * -sign(q);     // turn back at the edges
    lean += (dot(vec2f(-sin(h), cos(h)), out) - hand * .8 * min(dot(dir(h), out), 0.)) * d * .017;
    p += dir(h) * d; x0 = x1;
  }
  return vec3f(p, h);
}
// the first three vines of a plant come out of the ground, the others branch off those
fn branchAt(v: State) -> f32 { return .30 + .45 * rand(seedOf(v) + 3u); }
fn along(i: u32, s: f32) -> vec3f {
  let k = i % EACH; let root = ${all}[PLANT + i / EACH].a.xy; let v = ${all}[i];
  if (k < 3u) { return follow(i, vec3f(root, v.a.z), s); }
  let j = i - k + k % 3u; let parent = ${all}[j];
  let from0 = follow(j, vec3f(root, parent.a.z), branchAt(v) * parent.a.w);
  return follow(i, vec3f(from0.xy, from0.z + v.a.z), s);
}
`;

const between = (a: number, b: number) => a + (b - a) * Math.random();
const early = (pitch: number) => (pitch * 7) % 12 < 6;      // the plants that are already there at the start

/** Four kinds of flower, each of 24 petals in layers, the outermost drawn first. Buds are a layer of their
 *  own, so that they stay under the open flowers. */
const petals = (buds: boolean): Layer => ({ name: buds ? 'buds' : 'petals', instances: VINES * PETALS, vertices: 18, wgsl: /* wgsl */ `
const PETALS = ${PETALS}u;
fn kindOf(n: u32) -> u32 { return (seedOf(state[n]) >> 3u) % 4u; }
fn inLayer(kind: u32) -> u32 { return array(8u, 6u, 12u, 6u)[kind]; }
fn vert(v: u32, i: u32) -> Corner {
  let n = i / PETALS; let j = i % PETALS; let s = state[n]; let f = state[FLOWER + n]; let bud = f.b.x < 0.;
  if (s.b.z >= 1. || s.a.x < .8 || bud != ${buds}) { return HIDDEN; }
  let kind = kindOf(n); let many = inLayer(kind); let layer = j / many; let depth = f32(layer) / f32(PETALS / many);
  // every other petal lies under its neighbours
  let m = j % many; let place = select((m - (many + 1u) / 2u) * 2u + 1u, m * 2u, m < (many + 1u) / 2u);
  let seed = seedOf(s) + j * 3u; let size = sizeOf(s);
  let since = f.b.x - depth * .55; let x = clamp(since / 1.1, 0., 1.);
  var open = select(1. - pow(1. - x, 3.) + .10 * sin(x * 3.1416), 0., bud);           // a little too far, then back
  let ready = smoothstep(.8, 4., s.a.x);
  // petals close half way, then let go one after another
  let wilt = f.b.y; let loose = max(wilt - .5 - 1.9 * rand(seed + 1u) * (.4 + .6 * depth), 0.);
  open *= 1. - .45 * smoothstep(0., 1.8, wilt);
  var way = (f32(place) + .5 * f32(layer % 2u) + (rand(seed) - .5) * .18) * 6.2832 / f32(many) + rand(seedOf(s)) * 6.283 + f32(layer) * .3;
  way += (1. - open) * 1.1 + .05 * sin(W.snareAge * 38.) * exp(-W.snareAge * 7.) * W.snare * 3.;       // unwinds as it opens; snares shake it
  let grow = mix(.30 * ready * (1. + .22 * P.swell * exp(-W.beat * 4.)), 1., open);
  var long = size * (1. - .74 * depth) * mix(1., .93 + .14 * rand(seed + 2u), open) * grow * (1. + .06 * P.swell * W.kick * open);
  var wide = long * array(.36, .52, .17, .40)[kind] * mix(.75, 1., open);
  if (kind == 3u && layer >= 2u) { wide *= .30; }
  let up = mix(vec2f(.95, -1.05), vec2f(.80 - .35 * depth, 1.05 - .55 * depth), open);
  var p = f.a.xy; var light = mix(.30, 1., open) * ready * (1. + 1.5 * exp(-max(since, 0.) * 2.6) * open + .30 * W.kick * open) * (1. - .55 * smoothstep(0., 2.2, wilt));
  let go = 1. - exp(-loose * .55);
  p += (dir(way) * (140. + 190. * rand(seed + 5u)) + flow(p + f32(j) * 90., W.time) * 120. + f.a.zw * .6 * rand(seed + 6u)) * go;
  way += go * (rand(seed + 7u) - .5) * 7.; long *= 1. - .35 * go; wide *= 1. - go * (.45 + .35 * sin(loose * 3. + f32(j)));   // they tumble
  light *= exp(-loose * 1.1) * smoothstep(1., .75, s.b.z);
  if (light < .01) { return HIDDEN; }
  return blade(v, p + dir(way) * size * .05 * open * (1. - go), way, long, wide, up, light, i);
}
fn frag(c: Corner) -> vec4f {
  let n = c.id / PETALS; let j = c.id % PETALS; let f = state[FLOWER + n]; let kind = kindOf(n); let depth = f32(j / inLayer(kind)) * f32(inLayer(kind)) / f32(PETALS);
  let d = inside(c, array(vec2f(.70, .62), vec2f(.75, .42), vec2f(.55, .60), vec2f(.60, .80))[kind]);
  let bud = f.b.x < 0.; let t = c.uv.y; let cover = smoothstep(-1., 1., d);
  let own = select(tone(u32(f.b.z)), mix(stemTone(n / EACH), vec3f(.5, .9, .7), .2), bud);
  let hue = mix(own, own.gbr * .5 + own * .5, .30 * depth);                 // the heart is a neighbouring colour
  let rim = exp(-abs(d - 1.8) / 2.) + .13 * exp(-max(d, 0.) / 13.);
  // veins fan out from the base
  let fan = c.uv.x / (.25 + .75 * sqrt(t)) * 4.5; let vein = pow(.5 + .5 * cos(fan * 6.283), 14.) * smoothstep(1., .35, t) * smoothstep(.05, .3, t) * smoothstep(0., 12., d);
  let crest = exp(-pow((c.data.w - 1.45) / .22, 2.));                       // where it bends over, it catches the light
  let body = .004 + .05 * smoothstep(.3, 1., t) * smoothstep(1., .1, abs(c.uv.x)) * crest + .012 * t * t;
  var light = hue * (body + .085 * vein) + mix(hue, vec3f(1.), .07) * rim * (.10 + 1.25 * t * t);
  light *= c.data.z;
  let shade = .72 * exp(min(d, 0.) / 9.) * smoothstep(1.12, 1.02, t) * smoothstep(1.3, 1.12, abs(c.uv.x));
  return vec4f(light * cover * P.light, mix(shade, .97, cover) * min(1., c.data.z * 4.));
}` });

export const garden: SceneEffect = {
  kind: 'scene',
  name: 'garden',
  look: { glow: 0.17, saturation: 1.3 },
  roles: ['sun', 'water', 'shears'],
  params: {
    growth: { value: 1, min: 0.3, max: 3,
      from: 'notes', about: 'How fast vines grow. A new vine starts with a note.' },
    life: { value: 1, min: 0.3, max: 3,
      from: 'loudness over time and build-up', about: 'How long plants and flowers live. Loud music keeps flowers longer, and calming down ages them faster.' },
    flowers: { value: 11, min: 3, max: 30,
      from: 'kick and loudness over time', about: 'How many flowers may be open at once. A kick opens them; louder music allows more.' },
    size: { value: 1, min: 0.5, max: 1.6,
      from: 'nothing: random', about: 'Size of the flowers. Each differs at random.' },
    vines: { value: 1, min: 0.5, max: 1.5,
      from: 'notes', about: 'Length of the vines. Low notes make longer ones.' },
    light: { value: 1, min: 0.2, max: 2.5,
      from: 'nothing: a fixed setting', about: 'Brightness of the plants and flowers.' },
    stems: { value: 1, min: 0, max: 3,
      from: 'notes', about: 'Brightness of the vines and leaves. A note sends light through its plant.' },
    pollen: { value: 1, min: 0, max: 3,
      from: 'snare', about: 'Brightness of the pollen that snares shake loose.' },
    flies: { value: 1, min: 0, max: 3,
      from: 'hi-hat', about: 'Brightness of the fireflies. Which ones light up is random.' },
    swell: { value: 1, min: 0, max: 3,
      from: 'beat and kick', about: 'How much buds swell on the beat and flowers on a kick.' },
  },
  state: {
    count: COUNTER + 1,
    // vine.    a: age, seed, heading, length.          b: octave + loudness, where it is cut 0-1, wilt 0-1 (1: gone), seconds since a note
    // flower.  a: position, velocity once it is loose.  b: seconds since it opened (-1: a bud), seconds since it wilted, colour, -
    // plant.   a: position, age, seconds since a note.  b: the lowest each octave's note has been since it started
    // counter. a: hats, last W.hatAge, snares, last W.snareAge.  b: kicks, last W.kickAge, living vines
    init: i => {
      if (i < VINES) {
        const k = i % 8, here = early(Math.floor(i / 8)) && k < 5;
        return [between(3, 13), Math.floor(Math.random() * 1e6), k < 3 ? k * 2.094 + Math.random() : between(0.6, 1.1) * (k % 2 ? 1 : -1), between(420, 760) * (k < 3 ? 1 : 0.65), Math.floor(Math.random() * 3) + 0.5, 1, here ? 0 : 1, 9];
      }
      if (i < VINES * 2) return [-900, -900, 0, 0, early(Math.floor((i - VINES) / 8)) && i % 4 === 0 ? between(1, 8) : -1, 0, (i * 5) % 12, 0];
      if (i < COUNTER) {
        const n = ((i - VINES * 2) * 7) % 12, x = n % 3, y = Math.floor(n / 3) % 2;      // the early ones take a grid of 3 x 2
        return [760 + x * 1160 + y * 240 - 120 + between(-160, 160), 640 + y * 880 + between(-130, 130), between(0, 45), 9, 0, 0, 0, 0];
      }
      return [0, 0, 0, 0, 0, 0, 0, 0];
    },
    wgsl: /* wgsl */ `${GARDEN}${vine('before')}
// does a note of this pitch class start now?  x: octave + 1, or 0.  y: how loud
fn starts(c: u32) -> vec2f {
  let q = before[PLANT + c]; var best = vec2f(0.);
  if (q.a.w < .12) { return best; }
  for (var o = 0u; o < 4u; o++) { let l = note(c + o * 12u); if (l > max(q.b[o] + .2, .35) && l > best.y) { best = vec2f(f32(o) + 1., l); } }
  return best;
}
fn dead(i: u32) -> bool { return before[i].b.z >= 1.; }
fn bare(c: u32) -> bool { for (var k = 0u; k < EACH; k++) { if (!dead(c * EACH + k)) { return false; } } return true; }
fn old(c: u32) -> bool { return before[PLANT + c].a.z > (62. + 45. * rand(c + 71u)) * P.life; }
fn newSeed(i: u32) -> u32 { return hash(W.step * 977u + i) & 0xfffffu; }
// which of the plant's vines a new note grows. They all work out the same answer; VINES: none is free
fn chosen(c: u32) -> u32 {
  var best = -1.; var pick = VINES;
  if (old(c) && !bare(c)) { return pick; }
  for (var k = 0u; k < EACH; k++) {
    let i = c * EACH + k; if (!dead(i)) { continue; }
    if (k < 3u) { if (!dead(i + 3u) || (k < 2u && !dead(i + 6u))) { continue; } }
    else {
      let p = before[c * EACH + k % 3u];
      if (p.b.z > 0. || grown(p) < p.a.w * .8) { continue; }
    }
    let score = rand(newSeed(i)) + select(0., .5, k < 3u); if (score > best) { best = score; pick = i; }
  }
  return pick;
}
fn fresh(i: u32, n: vec2f) -> State {
  let seed = newSeed(i); let k = i % EACH; let pitch = i / EACH; let octave = n.x - 1.;
  let wet = close(before[PLANT + pitch].a.xy, WATER, 420.);
  var long = (800. - 120. * octave) * (.75 + .5 * rand(seed + 7u)) * P.vines * (1. + .35 * wet);
  var way = f32(k) * 2.094 + rand(pitch + 31u) * 6.283 + (rand(seed + 8u) - .5) * 1.5;
  if (k >= 3u) { long *= .66; way = select(-1., 1., (seed & 2u) == 2u) * (.6 + .6 * rand(seed + 8u)); }
  return State(vec4f(0., f32(seed), way, long), vec4f(octave + min(n.y, .99), 1., 0., 0.));
}
fn stepVine(i: u32) -> State {
  var s = before[i]; let c = i / EACH; let n = starts(c);
  if (n.x > 0.) { if (chosen(c) == i) { return fresh(i, n); } if (s.b.y == 1.) { s.b.w = 0.; } }
  if (s.b.z >= 1.) { return s; }
  let f = before[FLOWER + i]; let k = i % EACH; let calm = max(0., -W.build);
  let wet = max(close(f.a.xy, WATER, 260.), close(before[PLANT + c].a.xy, WATER, 260.));
  let crowded = 1. + 1.4 * smoothstep(34., 72., before[COUNTER].b.z);      // the more there are, the sooner they go
  if (s.a.x < 6.) { s.a.x += W.dt * P.growth * (1. + 2. * wet); } else { s.a.x += W.dt * (1. - .4 * wet + 2. * calm) * crowded; }
  s.a.w += W.dt * 26. * wet * smoothstep(1000., 800., s.a.w);
  s.b.w += W.dt;
  for (var j = 0u; j < W.objectCount; j++) {               // moving shears cut it
    let o = W.objects[j]; if (o.role != SHEARS || o.presence < .3 || length(o.vel) < 320.) { continue; }
    for (var m = 2u; m <= 10u; m++) {
      let x = f32(m) * .1 * reach(s); let q = around(along(i, x).xy, 0.);
      if (distance(q, o.pos) < o.radius * 1.45 + 15.) { s.b.y = min(s.b.y, x / s.a.w); break; }
    }
  }
  var ends = s.a.x > (20. + 22. * rand(seedOf(s) + 9u)) * P.life || old(c) || s.b.y < 1. || f.b.y > 2.5;
  if (k >= 3u) { ends = ends || before[i - k + k % 3u].b.z > .12; }
  if (ends || s.b.z > 0.) { s.b.z = min(1., s.b.z + W.dt / 5.5); }
  return s;
}

// ---- flowers
// the two buds that open on this kick, and the flower that makes room.  VINES: none
fn bloomers() -> vec3u {
  var count = 0.; var oldest = 0.; var leaves = VINES; var best = vec2f(-1.); var pick = vec2u(VINES);
  for (var j = 0u; j < VINES; j++) {
    let f = before[FLOWER + j];
    if (f.b.x >= 0. && f.b.y == 0. && !dead(j)) { count += 1.; if (f.b.x > oldest) { oldest = f.b.x; leaves = j; } }
  }
  if (count < P.flowers * (.35 + W.energy)) { leaves = VINES; }
  for (var j = 0u; j < VINES; j++) {
    let v = before[j]; let f = before[FLOWER + j];
    if (f.b.x >= 0. || v.b.z > 0. || v.a.x < 1.5) { continue; }
    let size = sizeOf(v); var room = true;
    for (var m = 0u; m < VINES; m++) {
      let g = before[FLOWER + m];
      if (g.b.x >= 0. && !dead(m) && distance(g.a.xy, f.a.xy) < (size + sizeOf(before[m])) * .82) { room = false; break; }
    }
    if (!room) { continue; }
    let score = rand(newSeed(j)) + 3. * close(f.a.xy, SUN, 320.) + 1.2 * close(f.a.xy, WATER, 300.) + min(v.a.x * .03, .5) + size * .002;
    if (score > best.x) { best = vec2f(score, best.x); pick = vec2u(j, pick.x); }
    else if (score > best.y) { best.y = score; pick.y = j; }
  }
  if (W.kick < .6 || W.energy < .3) { pick.y = VINES; }
  if (pick.y < VINES && distance(before[FLOWER + pick.x].a.xy, before[FLOWER + pick.y].a.xy) < sizeOf(before[pick.x]) + sizeOf(before[pick.y])) { pick.y = VINES; }
  return vec3u(pick, leaves);
}
fn stepFlower(i: u32) -> State {
  let n = i - FLOWER; let v = before[n]; var s = before[i]; let c = n / EACH;
  let start = starts(c); if (start.x > 0. && chosen(c) == n) { return State(vec4f(s.a.xy, 0., 0.), vec4f(-1., 0., 0., 0.)); }
  if (dead(n)) { return s; }
  let size = sizeOf(v);
  if (v.b.y == 1.) {
    let to = around(along(n, grown(v)).xy, size * select(.25, .7, s.b.x >= 0.));
    s.a = vec4f(mix(to, s.a.xy, select(exp(-W.dt * 14.), 0., s.a.x < -500. || v.a.x < .1)), 0., 0.);
  } else {
    if (s.b.y == 0.) {                                      // just cut: it flies off with the shears
      for (var j = 0u; j < W.objectCount; j++) { let o = W.objects[j]; if (o.role == SHEARS) { s.a = vec4f(s.a.xy, s.a.zw + o.vel * .45 * o.presence * exp(-distance(o.pos, s.a.xy) / 700.)); } }
    }
    s.a = vec4f(s.a.xy + s.a.zw * W.dt, s.a.zw * exp(-W.dt * 1.3));
  }
  let calm = max(0., -W.build); var ends = v.b.z > 0.;
  if (W.kickAge < before[COUNTER].b.y) {
    let b = bloomers();
    if (b.x == n || b.y == n) {
      var best = -1.;
      for (var h = 0u; h < 12u; h++) { let x = harmony(h) * (.55 + .45 * rand(newSeed(n) + h)); if (x > best) { best = x; s.b.z = f32(h); } }
      s.b.x = 0.;
    }
    ends = ends || b.z == n;
  }
  if (s.b.x >= 0.) {
    let tended = max(close(s.a.xy, SUN, 300.), close(s.a.xy, WATER, 300.));
    s.b.x += W.dt * (1. + 3. * calm) * (1. - .5 * tended);
    ends = ends || s.b.x > (9. + 15. * rand(seedOf(v) + 12u)) * P.life * (.6 + .8 * W.energy);
  }
  if (ends || s.b.y > 0.) { s.b.y += W.dt; }
  return s;
}

fn stepPlant(i: u32) -> State {
  var s = before[i]; let c = i - PLANT; let n = starts(c);
  s.a.z += W.dt; s.a.w += W.dt;
  for (var o = 0u; o < 4u; o++) { let l = note(c + o * 12u); s.b[o] = select(min(s.b[o], l), max(s.b[o], l), s.a.w < .12 || n.x > 0.); }
  if (n.x == 0.) { return s; }
  s.a.w = 0.;
  if (bare(c)) {                                           // nothing left of it: it comes up again where there is space
    var best = -1e9; let seed = newSeed(i);
    for (var k = 0u; k < 20u; k++) {
      let p = mix(vec2f(420., 380.), W.size - vec2f(420., 380.), vec2f(rand(seed + k * 2u), rand(seed + k * 2u + 1u)));
      var gap = 1000.;
      for (var j = 0u; j < PLANTS; j++) { if (!bare(j)) { gap = min(gap, distance(p, before[PLANT + j].a.xy)); } }
      for (var j = 0u; j < W.objectCount; j++) { let o = W.objects[j]; gap = min(gap, (distance(p, o.pos) - o.radius) * 2.2); }
      let score = gap + 260. * close(p, WATER, 500.) + 160. * close(p, SUN, 600.);
      if (score > best) { best = score; s.a = vec4f(p, 0., 0.); }
    }
  }
  return s;
}
fn step(i: u32) -> State {
  if (i < FLOWER) { return stepVine(i); }
  if (i < PLANT) { return stepFlower(i); }
  if (i < COUNTER) { return stepPlant(i); }
  let s = before[i]; var living = 0.; for (var j = 0u; j < VINES; j++) { living += select(1., 0., dead(j)); }
  return State(vec4f(s.a.x + select(0., 1., W.hatAge < s.a.y), W.hatAge, s.a.z + select(0., 1., W.snareAge < s.a.w), W.snareAge),
    vec4f(s.b.x + select(0., 1., W.kickAge < s.b.y), W.kickAge, living, 0.));
}`,
  },
  // pollen: each grain belongs to one flower and rests under it until a snare shakes it out
  dust: {
    count: 130_000,
    wgsl: /* wgsl */ `${GARDEN}
fn force(p: vec2f, v: vec2f, i: u32) -> vec2f {
  let n = i % VINES; let s = state[FLOWER + n]; let snares = u32(state[COUNTER].a.z);
  let r = rand(i * 3u + snares); let a = rand(i + snares * 131u) * 6.283;
  var f = (flow(p, W.time) * 40. - v) * 1.5 - (p - s.a.xy) * .32;
  let picked = rand(n * 17u + snares * 29u) < .6;
  if (s.b.x > .4 && picked && W.snareAge < .034 && distance(p, s.a.xy) < sizeOf(state[n])) { f += dir(a) * (3500. + 13500. * r) * (.35 + W.snare); }
  if (s.b.y > 0. && s.b.y < 1.6) { f += dir(a) * 900. * r + s.a.zw * 2.; }          // a wilting flower lets go of it
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; let d = p - o.pos; let m = max(length(d), 1.); let edge = m / max(o.radius, 1.);
    f += o.presence * (d / m * 5000. * (1. - smoothstep(.95, 1.35, edge)) + (o.vel - v) * 5. * exp(-max(edge - 1., 0.) * 1.6));
  }
  return f;
}
fn color(p: vec2f, v: vec2f, i: u32) -> vec3f {
  let n = i % VINES; let s = state[FLOWER + n]; if (s.b.x < 0. || state[n].b.z >= 1.) { return vec3f(0.); }
  let d = p - s.a.xy; let r = max(length(d), 1.); let far = r / sizeOf(state[n]);
  let leaving = smoothstep(-10., 60., dot(v, d) / r);              // not those on their way back
  let light = leaving * smoothstep(10., 200., length(v)) * smoothstep(4.5, 1.5, far) * exp(-W.snareAge * .8 * step(s.b.y, 0.)) * (.10 + 1.5 * pow(rand(i + 9u), 5.));
  return mix(tone(u32(s.b.z)), vec3f(1., .82, .45), .45) * light * .8 * P.pollen;
}`,
  },
  common: /* wgsl */ `${GARDEN}${vine('state')}
const HIDDEN = Corner(vec2f(-9e3), vec2f(0.), vec4f(0.), 0u);
// a petal or leaf: vertex v of 18.  up: how it stands, the angle from upright at its base and how much that
// grows to the tip.  uv: across -1 to 1, along 0 to 1.  data: half width and length as seen, light, angle
fn blade(v: u32, at: vec2f, way: f32, long: f32, wide: f32, up: vec2f, light: f32, id: u32) -> Corner {
  let t = f32(v / 2u) / 8. * 1.12; let x = (f32(v & 1u) * 2. - 1.) * 1.3;
  let a = up.x + up.y * t; let r = (cos(up.x) - cos(a)) / up.y; let high = (sin(a) - sin(up.x)) / up.y;
  let d = dir(way); let near = 1. + .16 * high;             // the nearer to the eye, the larger
  return Corner(at + (d * r * long + vec2f(-d.y, d.x) * x * wide) * near, vec2f(x, t), vec4f(wide, max(long * abs(sin(a)), 6.), light, a), id);
}
// distance inside the edge of a blade in TV pixels. shape: how full it is at the base and at the tip (.5: round)
fn inside(c: Corner, shape: vec2f) -> f32 {
  let t = c.uv.y; if (t >= .999) { return -(t - .999) * c.data.y - abs(c.uv.x) * c.data.x * .7; }
  let q = max(t, .002); let m = shape.x / (shape.x + shape.y);
  let w = pow(q / m, shape.x) * pow((1. - q) / (1. - m), shape.y);
  let slope = w * (shape.x / q - shape.y / (1. - q)) * c.data.x / c.data.y;
  return (w - abs(c.uv.x)) * c.data.x / sqrt(1. + slope * slope);
}`,
  background: /* wgsl */ `
fn background(p: vec2f) -> vec3f {
  let q = (p - W.size * .5) / W.size.y;
  let slow = .5 + .5 * sin(p.x * .0017 + 1.3 * sin(p.y * .0021)) * cos(p.y * .0023 + sin(p.x * .0013));
  return mix(vec3f(.0005, .0014, .0021), vec3f(.0002, .0004, .0010), smoothstep(.1, 1., length(q))) * (.3 + .7 * slow);
}`,
  layers: [
    { name: 'stems', instances: VINES, vertices: 84, wgsl: /* wgsl */ `
fn vert(v: u32, i: u32) -> Corner {
  let s = state[i]; if (s.b.z >= 1.) { return HIDDEN; }
  let x = f32(41u - v / 2u) / 41.; let y = (f32(v & 1u) * 2. - 1.) * 11.; let at = reach(s) * (1. - x * sqrt(x));
  let q = along(i, at);
  let n = vec2f(-sin(q.z), cos(q.z));
  return Corner(around(q.xy, 0.) + n * y, vec2f(at, y), vec4f(reach(s), s.b.z, s.b.w, s.a.x), i);
}
fn frag(c: Corner) -> vec4f {
  let s = state[c.id]; let y = abs(c.uv.y); let k = c.id % EACH; let left = c.data.x - c.uv.x;
  let thick = select(1.6, 2.5, k < 3u) * mix(1.1, .55, c.uv.x / s.a.w) * (1.15 - .1 * floor(s.b.x));
  let line = exp(-y * y / (thick * thick)) + .07 * exp(-y / 3.) * smoothstep(11., 5., y);
  // each note runs outward through its plant as light
  let from0 = select(0., 260., k >= 3u); let run = (c.uv.x + from0 - c.data.z * 1500.) / 130.;
  let pulse = exp(-run * run) * exp(-c.data.z * 1.4) + .5 * exp(-c.data.z * 1.8) * step(run, 0.);
  let tip = exp(-left / 45.) * exp(-c.data.w * .55);
  let fade = smoothstep(0., .35, 1. - c.data.y * 1.35 + .35 * (1. - c.uv.x / s.a.w));
  let hue = stemTone(c.id / EACH);
  return vec4f((hue * (.17 + 1.1 * pulse) + mix(hue, vec3f(1.), .4) * tip * 1.8) * line * fade * P.stems * P.light, 0.);
}` },
    // leaves on the vines, then a ring of them round the foot of each plant
    { name: 'leaves', instances: VINES * LEAVES + PLANTS * ROSETTE, vertices: 18, wgsl: /* wgsl */ `
const LEAVES = ${LEAVES}u; const ROSETTE = ${ROSETTE}u;
fn vert(v: u32, i: u32) -> Corner {
  if (i >= VINES * LEAVES) {
    let n = i - VINES * LEAVES; let c = n / ROSETTE; let k = n % ROSETTE; let q = state[PLANT + c];
    var alive = 0.; for (var j = 0u; j < 3u; j++) { let s = state[c * EACH + j]; alive = max(alive, (1. - s.b.z) * smoothstep(0., 2.5, s.a.x)); }
    if (alive <= 0.) { return HIDDEN; }
    let long = (62. + 40. * rand(n + 3u)) * alive;
    return blade(v, around(q.a.xy, 40.), f32(k) * 2.4 + rand(c) * 6.283, long, long * .27, vec2f(.7, .9), .34 * alive + .9 * exp(-q.a.w * 3.), c + 1000u);
  }
  let n = i / LEAVES; let j = i % LEAVES; let s = state[n]; if (s.b.z >= 1.) { return HIDDEN; }
  let seed = seedOf(s) + j * 5u; let at = (f32(j) + .75 + .4 * rand(seed)) / (f32(LEAVES) + .9) * s.a.w;
  let open = smoothstep(0., 150., grown(s) - at); if (open <= 0.) { return HIDDEN; }
  let q = along(n, at); let side = select(-1., 1., (j & 1u) == 1u);
  var p = around(q.xy, 8.); var way = q.z + side * mix(.15, .95 + .3 * rand(seed + 1u), open); var light = .30 + .75 * exp(-s.b.w * 2.5 - f32(j) * .12);
  var long = mix(46., 88., rand(seed + 2u)) * select(.8, 1., n % EACH < 3u) * open * (1.1 - .3 * at / s.a.w);
  way += .05 * sin(W.time * .9 + f32(i)) + side * .10 * W.kick * P.swell;
  // it lets go: late in the vine's wilting, or at once where it has been cut off
  let loose = max(s.b.z - select(.35 + .4 * rand(seed + 3u), 0., at > s.a.w * s.b.y), 0.) * 5.5;
  p += (dir(way) * 60. + vec2f(30., 18.) + state[FLOWER + n].a.zw * .5) * (1. - exp(-loose * .8)); way += loose * (rand(seed + 4u) - .5) * 3.;
  light *= (1. - s.b.z * .5) * exp(-loose * 1.4);
  if (light < .01) { return HIDDEN; }
  return blade(v, p, way, long, long * mix(.10, .27, open), vec2f(.8, .75), light, n);
}
fn frag(c: Corner) -> vec4f {
  let d = inside(c, vec2f(.62, .85)); let pitch = select(c.id / EACH, c.id - 1000u, c.id >= 1000u);
  let hue = stemTone(pitch); let cover = smoothstep(-1., 1., d);
  let rim = exp(-abs(d - 1.5) / 1.7) + .16 * exp(-max(d, 0.) / 7.);
  let rib = exp(-abs(c.uv.x) * c.data.x / 1.2) * smoothstep(1., .5, c.uv.y);
  let vein = pow(.5 + .5 * cos((c.uv.y - abs(c.uv.x) * .35) * 46.), 12.) * .12;
  let light = hue * (.012 + (rim * (.35 + .65 * c.uv.y) + .45 * rib + vein) * c.data.z);
  let shade = .6 * exp(min(d, 0.) / 6.) * smoothstep(1.12, 1.03, c.uv.y) * smoothstep(1.3, 1.15, abs(c.uv.x));
  return vec4f(light * cover * P.stems * P.light, mix(shade, .95, cover) * min(1., c.data.z * 5.));
}` },
    petals(true),
    petals(false),
    { name: 'hearts', instances: VINES, vertices: 4, wgsl: /* wgsl */ `
fn vert(v: u32, i: u32) -> Corner {
  let s = state[i]; let f = state[FLOWER + i]; let on = smoothstep(.5, 1.5, f.b.x) * smoothstep(1.8, .3, f.b.y);
  if (s.b.z >= 1. || on <= 0.) { return HIDDEN; }
  let uv = (vec2f(f32(v & 1u), f32(v >> 1u)) * 2. - 1.) * 1.2; let size = sizeOf(s) * .17 * (1. + .12 * W.kick * P.swell);
  return Corner(f.a.xy + uv * size, uv, vec4f(size, on, 0., 0.), i);
}
// grains of pollen in the spiral of a sunflower
fn frag(c: Corner) -> vec4f {
  let r = length(c.uv); var near = 9.; var which = 0.;
  for (var k = 1u; k < 20u; k++) {
    let q = sqrt(f32(k) / 20.) * dir(f32(k) * 2.39996); let d = distance(c.uv, q); if (d < near) { near = d; which = f32(k) / 20.; }
  }
  let hue = mix(vec3f(1., .72, .30), tone(u32(state[FLOWER + c.id].b.z)), .35);
  let dot0 = exp(-pow(near * c.data.x / 2.3, 2.)) * smoothstep(.1, .8, which);
  return vec4f(hue * dot0 * (.7 + 1.2 * W.snare) * P.light, .8 * smoothstep(1.15, .7, r)) * c.data.y;
}` },
    // each hat lights a few of them
    { name: 'fireflies', instances: FLIES, vertices: 4, wgsl: /* wgsl */ `
fn vert(v: u32, i: u32) -> Corner {
  let uv = vec2f(f32(v & 1u), f32(v >> 1u)) * 2. - 1.; let t = W.time * (.05 + .05 * rand(i)) + rand(i + 9u) * 60.;
  let p = W.size * (.5 + .27 * vec2f(sin(t * 1.3 + f32(i)), cos(t * 1.1 + f32(i) * 2.)) + .21 * vec2f(sin(t * 2.9 + f32(i) * 1.7), sin(t * 3.7 + f32(i) * .6)));
  let picked = select(0., 1., hash(i * 13u + u32(state[COUNTER].a.x) * 911u) % 6u == 0u);
  let flash = picked * exp(-W.hatAge * 5.) * (.45 + .55 * smoothstep(0., .5, W.hat + W.treble));
  let size = 7. + 32. * flash;
  return Corner(around(p, 20.) + uv * size, uv * size, vec4f(flash, size, 0., 0.), i);
}
fn frag(c: Corner) -> vec4f {
  let r2 = dot(c.uv, c.uv); let edge = max(0., 1. - sqrt(r2) / c.data.y);
  let light = mix(vec3f(.75, 1., .35), vec3f(1., .85, .5), rand(c.id + 3u));
  return vec4f((light * (.10 * exp(-r2 / 5.) + c.data.x * .55 / (1. + r2 / 22.) * edge) + vec3f(1.6) * c.data.x * exp(-r2 / 9.)) * P.flies, 0.);
}` },
    { name: 'objects', instances: 16, vertices: 4, wgsl: /* wgsl */ `
fn vert(v: u32, i: u32) -> Corner {
  if (i >= W.objectCount) { return HIDDEN; }
  let uv = (vec2f(f32(v & 1u), f32(v >> 1u)) * 2. - 1.) * 2.6; let o = W.objects[i];
  return Corner(o.pos + uv * o.radius, uv, vec4f(0.), i);
}
fn frag(c: Corner) -> vec4f {
  let o = W.objects[c.id]; let r = length(c.uv); let a = atan2(c.uv.y, c.uv.x); let px = 1. / max(o.radius, 1.);
  let ring = exp(-abs(r - 1.05) / (2.2 * px)); let out = step(1.05, r); var x = vec3f(0.);
  if (o.role == SUN) {
    let ray = pow(.5 + .5 * cos(a * 24. + W.time * .15), 24.) * exp(-max(r - 1.05, 0.) / (.10 + .30 * W.level)) * smoothstep(1.08, 1.16, r);
    x = vec3f(1., .66, .26) * (1.2 * ring + .55 * ray + .07 * exp(-max(r - 1.05, 0.) * 5.) * out);
  } else if (o.role == WATER) {                             // a ring runs out on every beat
    let at = 1.05 + W.beat * .75; let later = at + .75;
    let wave = exp(-abs(r - at) / (1.8 * px)) * (1. - .55 * W.beat) + exp(-abs(r - later) / (1.8 * px)) * .45 * (1. - W.beat);
    x = vec3f(.16, .62, 1.) * (.8 * ring + .5 * wave * (.6 + .4 * sin(a * 3. + W.time * .4)));
  } else {                                                  // two blades, which open and close as they move
    let speed = length(o.vel); let way = atan2(o.vel.y, o.vel.x + 1e-4) * smoothstep(60., 300., speed);
    let gape = .10 + .22 * (.5 + .5 * sin(W.time * 16.)) * smoothstep(100., 500., speed); var blades = 0.;
    for (var k = 0u; k < 2u; k++) {
      let b = way + select(-gape, gape, k == 1u); let q = vec2f(dot(c.uv, dir(b)), dot(c.uv, vec2f(-sin(b), cos(b))));
      let x = clamp((q.x - 1.) / 1.15, 0., 1.);            // 0 at the handle, 1 at the point
      let y = abs(q.y + select(-.22, .22, k == 1u) * x * (1. - x)) - .11 * sqrt(1. - x);
      blades += (exp(-abs(y) / (1.7 * px)) + .10 * smoothstep(0., -.04, y)) * smoothstep(1.05, 1.08, r) * smoothstep(1., .97, x) * step(0., q.x);
    }
    x = vec3f(.72, .82, 1.) * (.65 * ring + .8 * blades);
  }
  return vec4f(x * smoothstep(2.6, 2., r), .9 * smoothstep(1.06, 1.03, r)) * o.presence;
}` },
  ],
};
