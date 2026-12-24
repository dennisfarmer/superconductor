/** A thunderstorm at night, seen from straight above. The clouds are puffs that ride one slow wind and
 *  stay black until something lights them: kicks glow inside, snares are bolts that crawl over the tops,
 *  notes are small coloured fires. Behind them, in the gaps, are the lights of towns. */
import type { SceneEffect } from '../engine/effect.ts';

const PUFFS = 250, NOTES = 48, GLOWS = 3, BOLTS = 4, SHOWERS = 3, LAMPS = 6;

/** `state`: the puffs, the light notes throw on each puff, the notes, glows inside clouds (kicks), bolts
 *  (snares), showers (hats), what the objects remember, two entries for the storm as a whole, and
 *  lamps along each bolt that light the clouds. */
const SKY = /* wgsl */ `
const PUFFS = ${PUFFS}u; const LIT = ${PUFFS}u; const SUNG = ${2 * PUFFS}u; const GLOW = ${2 * PUFFS + NOTES}u; const GLOWS = ${GLOWS}u;
const BOLT = ${2 * PUFFS + NOTES + GLOWS}u; const BOLTS = ${BOLTS}u; const SHOWER = ${2 * PUFFS + NOTES + GLOWS + BOLTS}u; const SHOWERS = ${SHOWERS}u;
const THING = ${2 * PUFFS + NOTES + GLOWS + BOLTS + SHOWERS}u; const HITS = THING + 16u; const STORM = THING + 17u; const LAMP = THING + 18u; const LAMPS = ${LAMPS}u;
const ROD = 0u; const EYE = 1u; const FRONT = 2u;
const SQUASH = vec2f(1., 1.35);       // the storm is wider than it is high, like the screen
fn dir(a: f32) -> vec2f { return vec2f(cos(a), sin(a)); }
fn turned(p: vec2f, a: f32) -> vec2f { let c = cos(a); let s = sin(a); return vec2f(p.x * c - p.y * s, p.x * s + p.y * c); }
// a colour for each of the twelve pitch classes, C first, a fifth apart close in colour
fn tone(pitch: u32) -> vec3f {
  let k = (pitch * 7u) % 12u;
  return array(vec3f(1., .50, .16), vec3f(1., .72, .28), vec3f(.85, .95, .45), vec3f(.35, 1., .60), vec3f(.12, .95, .80), vec3f(.12, .75, 1.),
    vec3f(.20, .50, 1.), vec3f(.36, .36, 1.), vec3f(.62, .32, 1.), vec3f(.92, .30, .92), vec3f(1., .28, .55), vec3f(1., .34, .28))[k];
}
fn puffSize(i: u32) -> f32 { return mix(340., 135., sqrt((f32(i) + .5) / f32(PUFFS))) * (.88 + .24 * rand(i + 400u)); }
// where a note burns: pitch class goes round the storm, octaves go outward
fn notePlace(n: u32, turn: f32) -> vec2f {
  let a = f32(n % 12u) / 12. * 6.28318 - 1.5708 + turn;
  return W.size * .5 + dir(a) * vec2f(1.62, 1.) * (300. + 205. * f32(n / 12u) + 60. * rand(n + 70u));
}
fn wobble(x: f32, seed: u32) -> f32 {       // -1 to 1, straight between random points, so it has corners
  let c = floor(x); return mix(rand(seed + u32(c) * 7u), rand(seed + u32(c) * 7u + 7u), x - c) * 2. - 1.;
}
// lightning: a point on a jagged line from a to b
fn jag(a: vec2f, b: vec2f, seed: u32, t: f32) -> vec2f {
  let d = b - a; let x = clamp(t, 0., 1.);
  let side = .15 * wobble(x * 3.3, seed) + .075 * wobble(x * 8.1, seed + 1000u) + .040 * wobble(x * 19., seed + 2000u) + .018 * wobble(x * 44., seed + 3000u);
  let along = .05 * wobble(x * 9.7, seed + 4000u) + .016 * wobble(x * 31., seed + 5000u);
  let loose = smoothstep(0., .22, x) * smoothstep(1., .74, x);
  return a + d * (x + along * loose) + vec2f(-d.y, d.x) * side * loose;
}
const REACH = .11;                          // seconds a bolt takes to cross
fn boltLight(age: f32) -> f32 { return smoothstep(0., .05, age) * exp(-max(age - .10, 0.) * 11.) * smoothstep(.5, .3, age); }
`;

export const storm: SceneEffect = {
  kind: 'scene',
  name: 'storm',
  look: { glow: 0.3, saturation: 1.2 },
  roles: ['rod', 'eye', 'front'],
  params: {
    turn: { value: 1, min: 0, max: 4,
      from: 'build-up', about: 'How fast the storm goes round. Faster while the music builds.' },
    clouds: { value: 1, min: 0.3, max: 1.5,
      from: 'loudness over time', about: 'How much of the sky the clouds cover. Quiet music clears it.' },
    swell: { value: 1, min: 0, max: 2.5,
      from: 'bass', about: 'How much the clouds swell and roll.' },
    spiral: { value: 1, min: 0, max: 2,
      from: 'build-up', about: 'How tightly the clouds wind into a spiral. A drop lets them go.' },
    edges: { value: 1, min: 0, max: 4,
      from: 'bass', about: 'Brightness of the blue light on the rims of the clouds.' },
    glow: { value: 1, min: 0, max: 3,
      from: 'kick', about: 'Brightness of the red glow inside a cloud. Which cloud is random.' },
    lightning: { value: 1, min: 0, max: 3,
      from: 'snare', about: 'Brightness of the lightning. Its path is random, unless a rod attracts it.' },
    branches: { value: 1, min: 0, max: 1,
      from: 'nothing: random', about: 'How many side branches the lightning has.' },
    rain: { value: 1, min: 0, max: 3,
      from: 'hi-hat', about: 'Brightness of the rain and its splashes, at random places.' },
    fires: { value: 1, min: 0, max: 3,
      from: 'notes', about: 'Brightness of the coloured sparks. The note sets their place and colour.' },
    towns: { value: 1, min: 0, max: 3,
      from: 'loudness over time', about: 'Brightness of the town lights below. Quiet music uncovers more of them.' },
  },
  state: {
    count: 2 * PUFFS + NOTES + GLOWS + BOLTS + SHOWERS + 18 + BOLTS * LAMPS,
    // puff: a: position, velocity.  b: swelling, roll, spin, how much of it is there
    // light on a puff: a: colour.  b: where it comes from
    // note: a: brightness, seconds since it started
    // glow: a: position, strength, seconds since the kick.  b: its puff
    // bolt: a: start, end.  b: seconds since the snare, seed, strength
    // shower: a: seconds since the hat, seed, strength
    // object: a: the way it last moved, seconds since lightning struck it
    // hits: a: kicks, last W.kickAge, snares, last W.snareAge.  b: hats, last W.hatAge, seconds since a large flash
    // lamp: a: position, how bright
    // storm: a: how tight, how lately it broke, slow bass, turn of the arms.  b: middle, cover
    init: i => {
      if (i < PUFFS) {
        const r = Math.sqrt(Math.random()) * 2200, a = Math.random() * 6.283;
        return [1920 + Math.cos(a) * r, 1080 + Math.sin(a) * r / 1.35, 0, 0, 1, Math.random() * 20, Math.random() * 6.283, 0];
      }
      const bolts = 2 * PUFFS + NOTES + GLOWS, end = 2 * PUFFS + NOTES + GLOWS + BOLTS + SHOWERS + 16;
      if (i === end + 1) return [0, 0, 0.4, 0, 1920, 1080, 0.5, 0];
      if (i === end) return [0, 0, 0, 0, 0, 0, 9, 0];
      return i >= bolts && i < bolts + BOLTS ? [0, 0, 0, 0, 99, 0, 0, 0] : i >= bolts + BOLTS ? [99, 0, 99, 0, 0, 0, 0, 0] : [0, 99, 0, 99, 0, 0, 0, 0];
    },
    wgsl: /* wgsl */ `${SKY}
fn puff(i: u32) -> State {
  let me = before[i]; let p = me.a.xy; let v = me.a.zw; let size = puffSize(i);
  let sky = before[STORM]; let tight = sky.a.x; let mid = sky.b.xy;
  let q = (p - mid) * SQUASH; let r = max(length(q), 1.); let u = q / r; let round = vec2f(-u.y, u.x);
  // the wind: round the middle, and faster near it when the storm is tight
  let pace = .034 * P.turn * (1. + tight * (.6 + 2. * exp(-r / 600.)));
  var f = (round * r * pace / SQUASH + flow(p * .6, W.time * .5) * 12. - v) * 1.3;
  let home = sqrt(fract(f32(i) * .61803 + .2)) * (2250. + length(mid - W.size * .5)) * (1. - .27 * tight);
  f += u * (home - r) * (.18 + .12 * tight) / SQUASH;
  // two arms, and an open eye
  let arm = sin(2. * atan2(q.y, q.x) + 5. * log(r / 300.) - 2. * sky.a.w);
  f -= (u * .93 + round * .37) * arm * tight * 430. * smoothstep(150., 500., r);
  f += u * 900. * tight * smoothstep(size * .6 + 330., size * .6, r);
  f += u * sky.a.y * 1100. * exp(-r / 900.);
  for (var j = 0u; j < PUFFS; j++) {
    if (j == i) { continue; }
    let d = p - before[j].a.xy; let s = max(length(d), 1.);
    f += d / s * 150. * max(0., 1. - s / ((size + puffSize(j)) * .42)) * before[j].b.w;
  }
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; let d = p - o.pos; let s = max(length(d), 1.); let n = d / s; let gap = s - o.radius - size * .75;
    if (o.role == EYE) {
      // a wall of cloud gathers just outside the clear ring
      f += (n * (1500. * smoothstep(60., -110., gap) - 230. * smoothstep(20., 200., gap) * smoothstep(1000., 300., gap)) + (vec2f(-n.y, n.x) * 210. * P.turn + o.vel * .6 - v) * 1.8 * exp(-max(gap, 0.) / 330.)) * o.presence;
    }
    if (o.role == FRONT) {
      let ahead = .35 + .65 * smoothstep(-.3, .6, dot(n, before[THING + k].a.xy));
      f += (n * 2400. * smoothstep(110., -80., gap) + (o.vel - v) * 5. * exp(-max(gap, 0.) / 170.) * smoothstep(20., 200., length(o.vel)) * ahead) * o.presence;
    }
  }
  var w = v + f * W.dt; w *= min(1., 1600. / max(length(w), 1.));
  let low = band(i % 4u);
  let swell = me.b.x + (1. + (.30 * low * low + .10 * W.bass - .06) * P.swell - me.b.x) * min(1., W.dt * 9.);
  let way = select(-1., 1., rand(i + 5u) > .5);
  let there = smoothstep(-.1, .1, sky.b.z * P.clouds - .92 * rand(i + 31u));
  return State(vec4f(p + w * W.dt, w), vec4f(swell, me.b.y + W.dt * (.012 + .30 * low * low * P.swell),
    me.b.z + W.dt * (pace + way * (.015 + .10 * low * low)), me.b.w + (there - me.b.w) * min(1., W.dt * .9)));
}
// how brightly the notes near a puff light it, and from where
fn lit(i: u32) -> State {
  let p = before[i - LIT].a.xy; var c = vec3f(0.); var at = vec3f(0.);
  for (var n = 0u; n < 48u; n++) {
    let on = before[SUNG + n].a.x; if (on < .02) { continue; }
    let q = notePlace(n, before[STORM].a.w * .5); let d = distance(p, q); if (d > 700.) { continue; }
    let l = on * on * exp(-d * d / 50000.); c += tone(n) * l; at += vec3f(q, 1.) * l;
  }
  return State(vec4f(c, 0.), vec4f(at.xy / max(at.z, 1e-5), 0., 0.));
}
fn onScreen(p: vec2f) -> vec2f { return clamp(p, vec2f(330., 270.), W.size - vec2f(330., 270.)); }

fn step(i: u32) -> State {
  if (i >= LAMP) {
    let s = before[BOLT + (i - LAMP) / LAMPS]; let t = (f32((i - LAMP) % LAMPS) + .5) / f32(LAMPS);
    return State(vec4f(jag(s.a.xy, s.a.zw, u32(s.b.y), t), s.b.z * boltLight(s.b.x) * smoothstep(t * REACH - .02, t * REACH + .03, s.b.x), 0.), vec4f(0.));
  }
  if (i < PUFFS) { return puff(i); }
  if (i < SUNG) { return lit(i); }
  let me = before[i]; let hits = before[HITS]; let sky = before[STORM];
  let kicked = W.kickAge < hits.a.y; let snared = W.snareAge < hits.a.w; let ticked = W.hatAge < hits.b.y;
  // large flashes are at least half a second apart, whatever the drums do; hits in between make small ones
  let large = select(.2, 1., hits.b.z > .5);
  if (i < GLOW) {
    let n = i - SUNG; let level = smoothstep(.12, .6, note(n));
    let starts = level > .3 && me.a.x < .25;
    return State(vec4f(me.a.x + (level - me.a.x) * min(1., W.dt * select(3.5, 30., level > me.a.x)), select(min(me.a.y + W.dt, 99.), 0., starts), 0., 0.), vec4f(0.));
  }
  if (i < BOLT) {
    if (kicked && u32(hits.a.x) % GLOWS == i - GLOW) {
      // of a few clouds, the one that is most on screen, most there and furthest from the last glow
      let last = before[GLOW + (i - GLOW + GLOWS - 1u) % GLOWS].a.xy; var best = -1e9; var pick = 0u;
      for (var k = 0u; k < 8u; k++) {
        let j = hash(u32(hits.a.x) * 37u + k * 911u) % PUFFS; let p = before[j].a.xy;
        let score = before[j].b.w * 900. - 4. * distance(p, onScreen(p)) + min(distance(p, last), 1300.);
        if (score > best) { best = score; pick = j; }
      }
      return State(vec4f(onScreen(before[pick].a.xy), W.kick * large, 0.), vec4f(f32(pick), 0., 0., 0.));
    }
    return State(vec4f(me.a.xy + before[u32(me.b.x)].a.zw * W.dt, me.a.z, min(me.a.w + W.dt, 99.)), me.b);
  }
  if (i < SHOWER) {
    let n = u32(hits.a.z);
    if (snared && n % BOLTS == i - BOLT) {
      let s = hash(n * 97u + W.step); let long = mix(520., 1150. + 750. * rand(s + 1u), step_(.5, large));
      var to = mix(vec2f(420., 330.), W.size - vec2f(420., 330.), fract(vec2f(f32(n) * .7548777, f32(n) * .5698403)));
      var a = rand(s + 2u) * 6.28318; var rods = 0u;
      for (var k = 0u; k < W.objectCount; k++) { if (W.objects[k].role == ROD && W.objects[k].presence > .5) { rods++; } }
      if (rods > 0u) {
        var want = n % rods;
        for (var k = 0u; k < W.objectCount; k++) {
          let o = W.objects[k]; if (o.role != ROD || o.presence <= .5) { continue; }
          if (want == 0u) { to = o.pos; a = f32(n) * 2.4 + rand(s + 2u); to += dir(a) * o.radius * 1.12; break; }
          want--;
        }
      } else if (dot(dir(a), W.size * .5 - to) < 0.) { a += 3.14159; }     // comes from the wider side
      return State(vec4f(to + dir(a) * long * vec2f(1.1, .8), to), vec4f(0., f32(s & 0xffffu), W.snare * large, 0.));
    }
    return State(me.a, vec4f(min(me.b.x + W.dt, 99.), me.b.yzw));
  }
  if (i < THING) {
    if (ticked && u32(hits.b.x) % SHOWERS == i - SHOWER) { return State(vec4f(0., f32(hash(u32(hits.b.x) * 53u) & 0xffffu), W.hat, 0.), vec4f(0.)); }
    return State(vec4f(min(me.a.x + W.dt, 99.), me.a.yzw), vec4f(0.));
  }
  if (i < HITS) {
    let k = i - THING; if (k >= W.objectCount) { return State(vec4f(0., -1., 99., 0.), vec4f(0.)); }
    let o = W.objects[k]; let fast = length(o.vel);
    var way = me.a.xy + o.vel / max(fast, 1.) * W.dt * 6. * smoothstep(40., 200., fast); way /= max(length(way), .01);
    var since = me.a.z + W.dt;
    for (var b = BOLT; b < SHOWER; b++) { if (before[b].b.x < .13 && before[b].b.x > .09 && distance(before[b].a.zw, o.pos) < o.radius * 1.3) { since = 0.; } }
    return State(vec4f(way, min(since, 99.), 0.), vec4f(0.));
  }
  if (i == HITS) {
    let flash = hits.b.z > .5 && (kicked || snared);
    return State(vec4f(hits.a.x + select(0., 1., kicked), W.kickAge, hits.a.z + select(0., 1., snared), W.snareAge),
      vec4f(hits.b.x + select(0., 1., ticked), W.hatAge, select(min(hits.b.z + W.dt, 9.), 0., flash), 0.));
  }
  // the storm winds up while the music builds; when the bass comes back in, or the build ends, it lets go
  let broke = sky.a.x > .45 && W.bass - sky.a.z > .24 && sky.a.y < .05;
  let burst = select(sky.a.y * exp(-W.dt * .8), 1., broke);
  let want = smoothstep(.1, .6, W.build) * P.spiral * smoothstep(.5, .1, burst);
  let tight = sky.a.x + (want - sky.a.x) * min(1., W.dt * select(.8 + 1.6 * burst, .4, want > sky.a.x));
  var mid = W.size * .5; var eyes = 0.;
  for (var k = 0u; k < W.objectCount; k++) { let o = W.objects[k]; if (o.role == EYE && eyes == 0.) { mid = mix(mid, o.pos, o.presence); eyes = 1.; } }
  return State(vec4f(tight, burst, sky.a.z + (W.bass - sky.a.z) * min(1., W.dt * .8), sky.a.w + W.dt * .05 * P.turn * (1. + tight)),
    vec4f(sky.b.xy + (mid - sky.b.xy) * min(1., W.dt * 1.5), sky.b.z + (smoothstep(.05, .72, W.energy) - sky.b.z) * min(1., W.dt * .8), 0.));
}
fn step_(edge: f32, x: f32) -> f32 { return select(0., 1., x >= edge); }`,
  },
  common: /* wgsl */ `${SKY}
const HIDDEN = Corner(vec2f(-9e3), vec2f(0.), vec4f(0.), 0u);
fn square(v: u32) -> vec2f { return vec2f(f32(v & 1u), f32(v >> 1u)) * 2. - 1.; }
fn glowLight(age: f32) -> f32 { return smoothstep(0., .09, age) * exp(-max(age - .09, 0.) * 4.6); }`,
  background: /* wgsl */ `
fn background(p: vec2f) -> vec3f {
  let q = (p - W.size * .5) / W.size.y;
  return mix(vec3f(.0005, .0008, .0021), vec3f(.0002, .0003, .0009), smoothstep(.1, 1., length(q)));
}`,
  layers: [
    // towns, and roads between them, far below
    { name: 'towns', instances: 900, vertices: 4, wgsl: /* wgsl */ `
fn town(k: u32) -> vec2f { return (.06 + .88 * fract(vec2f(.7548777, .5698403) * f32(k + 3u))) * W.size; }
fn vert(v: u32, i: u32) -> Corner {
  let k = i % 11u; let a = rand(i + 9000u) * 6.283; var p = town(k); let big = .4 + rand(k + 60u);
  if (i % 5u < 3u) { p += dir(a) * 250. * big * pow(rand(i + 9100u), 1.7) * vec2f(1.2, .8); }
  else {                                         // along a road
    let t = rand(i + 9200u); let to = town((k + 1u + (i / 11u) % 2u) % 11u); let d = to - p;
    p += d * t + vec2f(-d.y, d.x) * .12 * sin(t * 6.283 + f32(k)) + (rand(i + 9300u) - .5) * 5.;
  }
  let size = 2. + 2.6 * pow(rand(i + 9400u), 4.);
  let near = .75 + .25 * sin(W.time * (1. + 2. * rand(i + 9500u)) + f32(i));
  return Corner(p + square(v) * size * 3., square(v) * 3., vec4f((.10 + .55 * pow(rand(i + 9600u), 3.)) * near, rand(i + 9700u), 0., 0.), i);
}
fn frag(c: Corner) -> vec4f {
  let hue = mix(vec3f(1., .55, .18), vec3f(.75, .88, 1.), smoothstep(.80, .84, c.data.y));
  return vec4f(hue * exp(-dot(c.uv, c.uv) * 1.1) * c.data.x * P.towns, 0.);
}` },
    // rings where the rain lands
    { name: 'splashes', instances: SHOWERS * 40, vertices: 4, wgsl: /* wgsl */ `
fn vert(v: u32, i: u32) -> Corner {
  let s = state[SHOWER + i / 40u].a; let age = s.x - .12 - .1 * rand(i); if (age < 0. || age > .4) { return HIDDEN; }
  let seed = u32(s.y) + i * 13u; let size = 7. + 60. * age;
  return Corner(vec2f(rand(seed), rand(seed + 1u)) * W.size + square(v) * size, square(v) * size, vec4f(size - 5., s.z * (1. - age / .4), 0., 0.), i);
}
fn frag(c: Corner) -> vec4f {
  let x = (length(c.uv) - c.data.x) / 1.7;
  return vec4f(vec3f(.35, .65, 1.) * exp(-x * x) * c.data.y * .3 * P.rain, 0.);
}` },
    { name: 'clouds', instances: PUFFS, vertices: 4, wgsl: /* wgsl */ `
fn vert(v: u32, i: u32) -> Corner {
  let s = state[i]; if (s.b.w < .01) { return HIDDEN; }
  let size = puffSize(i) * s.b.x * (.6 + .4 * s.b.w); let q = square(v) * 1.16;
  // most puffs are dark at any moment, and the pixels of those have much less to do
  var lamps = dot(state[LIT + i].a.rgb, vec3f(1.));
  for (var k = GLOW; k < BOLT; k++) { let l = state[k].a; lamps += l.z * glowLight(l.w) * exp(-max(distance(l.xy, s.a.xy) - size, 0.) / 230.); }
  for (var k = LAMP; k < LAMP + BOLTS * LAMPS; k++) { let l = state[k].a; lamps += l.z * exp(-max(distance(l.xy, s.a.xy) - size, 0.) / 170.); }
  return Corner(s.a.xy + q * size, q, vec4f(size, s.b.w, s.b.z, select(0., 1., lamps > .004)), i);
}
// round lumps packed together, soft where they meet: height, and its slope
fn lumps(p: vec2f, seed: u32) -> vec3f {
  let c = floor(p - .5); var sum = .004; var slope = vec2f(0.);
  for (var k = 0u; k < 4u; k++) {
    let g = c + vec2f(f32(k & 1u), f32(k >> 1u)); let h = hash(u32(i32(g.x) + 512) + u32(i32(g.y) + 512) * 1024u + seed);
    let d = p - g - .5 - (vec2f(f32(h & 0xffffu), f32(h >> 16u)) / 65535. - .5) * .5;
    let s = max(0., 1. - dot(d, d) / .5625); let s3 = s * s * s;
    sum += s3 * s; slope -= d * s3;
  }
  let h = sqrt(sqrt(sum));
  return vec3f(h, slope / (.28 * h * h * h + .06));
}
// light from a lamp at l on a slope facing n; near clouds catch most
fn shine(p: vec3f, n: vec3f, l: vec3f, reach: f32) -> f32 {
  let d = l - p; let s = dot(d, d);
  return max(0., .12 + .88 * dot(n, d / sqrt(s + 1.))) * exp(-sqrt(s) / reach);
}
fn frag(c: Corner) -> vec4f {
  let size = c.data.x; let roll = state[c.id].b.y; let turn = dir(c.data.z); let awake = c.data.w > .5;
  let own = vec2f(c.uv.x * turn.x + c.uv.y * turn.y, c.uv.y * turn.x - c.uv.x * turn.y);      // turns with the puff
  let r = length(own * vec2f(1., 1.12 + .5 * rand(c.id + 80u))); if (r > 1.16) { return vec4f(0.); }
  // the pattern lies on a ball that slowly rolls
  let q = own * (1. + .15 * r * r) * size / 112. + vec2f(roll, f32(c.id % 13u));
  let a = lumps(q, c.id * 71u); let b = lumps(turned(q, .6) * 2.3 + a.yz * .10, 7u);
  let edge = 1. - r + .42 * (a.x - .72) + .18 * (b.x - .72);
  let cover = smoothstep(0., .26, edge) * c.data.y; if (cover < .004) { return vec4f(0.); }
  var f = vec3f(.75, 0., 0.); if (awake) { f = lumps(turned(q, 1.3) * 5.6 + b.yz * .08, 19u); }
  let sb = turned(b.yz, -.6); let sf = turned(f.yz, -1.3); var slope = a.yz * .55 + sb * .34 + sf * .15;
  slope = vec2f(slope.x * turn.x - slope.y * turn.y, slope.x * turn.y + slope.y * turn.x);
  let dome = clamp(edge, 0., 1.); let n = normalize(vec3f(-slope + c.uv * 1.1, 1.));
  let high = f32(c.id) / f32(PUFFS);
  let p = vec3f(c.pos, 150. * high + size * .5 * sqrt(dome) + 34. * a.x + 12. * b.x);
  let thin = smoothstep(.34, .02, edge);                       // light gets through at the rim
  let crease = (.35 + .65 * a.x) * (.5 + .5 * b.x) * (.75 + .25 * f.x);
  var light = vec3f(0.);
  if (awake) {
  for (var k = GLOW; k < BOLT; k++) {                        // kicks: a lamp inside
    let s = state[k].a; let on = s.z * glowLight(s.w); if (on < .004) { continue; }
    let l = shine(p, n, vec3f(s.xy, 120.), 230.) + .22 * thin * exp(-distance(p.xy, s.xy) / 300.);
    light += mix(vec3f(.62, .13, .30), vec3f(1., .52, .30), smoothstep(.05, .5, l)) * l * on * 2.3 * P.glow;
  }
  for (var k = 0u; k < BOLTS; k++) {                         // snares: lamps along the bolt, just above
    if (state[BOLT + k].b.x > .5) { continue; }
    var l = 0.;
    for (var j = 0u; j < LAMPS; j++) { let s = state[LAMP + k * LAMPS + j].a; l += shine(p, n, vec3f(s.xy, 330.), 170.) * s.z; }
    light += mix(vec3f(.26, .22, 1.), vec3f(.62, .68, 1.), min(l, 1.)) * l * .85 * P.lightning;
  }
  let sung = state[LIT + c.id];
  light += sung.a.rgb * (shine(p, n, vec3f(sung.b.xy, 245.), 190.) * .6) * P.fires;
  }
  // always a little light from below on the rims, more with the bass
  let facing = dot(c.uv, dir(2. * sin(p.x * .0012 + W.time * .05) + 2. * cos(p.y * .0017 - W.time * .04)));
  let below = thin * smoothstep(.02, .16, edge) * smoothstep(0., .9, facing) * (.2 + .8 * a.x * b.x);
  light += vec3f(.10, .24, .60) * below * (.08 + .75 * W.bass * W.bass) * P.edges;
  light += vec3f(.0018, .0032, .0090) * max(0., dot(n, vec3f(-.62, -.62, .30))) * P.edges;
  return vec4f(light * crease * mix(.55, 1.1, high) + vec3f(.0003, .0004, .0010), 1.) * cover;
}` },
    // St Elmo's fire: a brush of hair-thin flames that flickers while its note sounds
    { name: 'fires', instances: NOTES, vertices: 4, wgsl: /* wgsl */ `
fn vert(v: u32, i: u32) -> Corner {
  let s = state[SUNG + i].a; if (s.x < .03) { return HIDDEN; }
  let size = (150. - 1.3 * f32(i)) * (.5 + .5 * s.x) + 30. * exp(-s.y * 8.);
  return Corner(notePlace(i, state[STORM].a.w * .5) + square(v) * size, square(v) * size, vec4f(s.x, size, exp(-s.y * 7.), 0.), i);
}
fn frag(c: Corner) -> vec4f {
  let r = length(c.uv); let a = atan2(c.uv.y, c.uv.x) / 6.28318 + .5; let on = c.data.x; let n = 13.; let hue = tone(c.id);
  let k = floor(a * n); let seed = c.id * 40u + u32(k);
  let tick = W.time * 9. + rand(seed) * 10.; let alive = mix(rand(seed + u32(tick) * 131u), rand(seed + u32(tick) * 131u + 131u), fract(tick));
  let long = c.data.y * (.25 + .7 * alive);
  let bend = .22 * sin(r * .06 + rand(seed + 3u) * 6. + W.time * 3.) * r / c.data.y;
  let off = (fract(a * n) - .5 + bend) / n * 6.28318 * r;                  // TV pixels from the flame's middle
  let flame = exp(-off * off / 3.2) * smoothstep(long, long * .2, r) * smoothstep(4., 12., r);
  let core = exp(-r * r / 38.) * 2.2 + .30 * exp(-r / 13.) + .05 * exp(-r / 40.) * smoothstep(c.data.y, c.data.y * .5, r);
  return vec4f((mix(hue, vec3f(1.), .7 * exp(-r / 20.)) * flame * 1.5 + mix(hue, vec3f(1.), .45 * exp(-r / 9.)) * core) * on * (.75 + .9 * c.data.z) * P.fires, 0.);
}` },
    // rain falls away from us, blown a little to one side
    { name: 'rain', instances: SHOWERS * 150, vertices: 4, wgsl: /* wgsl */ `
fn vert(v: u32, i: u32) -> Corner {
  let s = state[SHOWER + i / 150u].a; let age = s.x - .08 * rand(i + 40u); let life = age / .30; if (age < 0. || life > 1.) { return HIDDEN; }
  let seed = u32(s.y) + i * 17u; let p = vec2f(rand(seed), rand(seed + 1u)) * W.size;
  let down = W.size * .5 - p + vec2f(420., 700.); let a = p + down * .20 * life; let d = down * .035 * (.6 + .8 * rand(seed + 3u)); let n = normalize(vec2f(-d.y, d.x) + 1e-3);
  let uv = vec2f(f32(v & 1u), f32(v >> 1u) * 2. - 1.);
  return Corner(a + d * uv.x + n * uv.y * 4., uv * vec2f(1., 4.), vec4f(s.z * smoothstep(0., .15, life) * smoothstep(1., .4, life) * (.3 + .7 * rand(seed + 2u)), 0., 0., 0.), i);
}
fn frag(c: Corner) -> vec4f {
  return vec4f(vec3f(.45, .72, 1.) * exp(-c.uv.y * c.uv.y / 1.7) * smoothstep(0., .8, c.uv.x) * smoothstep(1., .9, c.uv.x) * c.data.x * .8 * P.rain, 0.);
}` },
    // each bolt: the main line, 8 branches from it and 12 twigs from those
    { name: 'lightning', instances: BOLTS * 21, vertices: 98, wgsl: /* wgsl */ `
struct Path { a: vec2f, b: vec2f, seed: u32, born: f32, takes: f32, power: f32 }
fn fork(of_: Path, j: u32, t: f32, long: f32) -> Path {
  let seed = of_.seed + 137u * (j + 1u); let d = of_.b - of_.a;
  let way = turned(d, (.35 + .65 * rand(seed + 8u)) * select(-1., 1., (j & 1u) == 0u));
  let start = jag(of_.a, of_.b, of_.seed, t);
  return Path(start, start + way * long * (.6 + .8 * rand(seed + 9u)), seed, of_.born + of_.takes * t, .07, of_.power * .5);
}
fn vert(v: u32, i: u32) -> Corner {
  let s = state[BOLT + i / 21u]; let age = s.b.x; let j = i % 21u; if (age > .5) { return HIDDEN; }
  var path = Path(s.a.xy, s.a.zw, u32(s.b.y), 0., REACH, 1.);
  if (j > 0u) {
    if (rand(path.seed + j * 5u) > P.branches * .92) { return HIDDEN; }
    let k = select((j - 9u) % 8u, j - 1u, j < 9u);
    path = fork(path, k, (f32(k) + .3 + .6 * rand(path.seed + k)) / 8.6, .27);
    if (j > 8u) { path = fork(path, j, .25 + .5 * rand(path.seed + 77u), .45); }
  }
  let grown = clamp((age - path.born) / path.takes, 0., 1.); if (grown <= 0.) { return HIDDEN; }
  let x = f32(v / 2u) / 48.; let t = x * grown; let e = .5 / 48.;
  let at = jag(path.a, path.b, path.seed, t); let u = normalize(at - jag(path.a, path.b, path.seed, t - e) + vec2f(1e-3, 0.));
  let w = normalize(jag(path.a, path.b, path.seed, t + e) - at + vec2f(1e-3, 0.)); let m = normalize(u + w + vec2f(1e-4, 0.));
  let n = vec2f(-m.y, m.x) / max(dot(m, u), .6);             // keeps its width round corners
  // branches go out before the main line does
  let fade = select(exp(-max(age - .12, 0.) * 17.), exp(-max(age - .15, 0.) * 11.), j == 0u) * smoothstep(.5, .32, age) * smoothstep(0., .03, age);
  let y = f32(v & 1u) * 2. - 1.; let taper = select(1. - .8 * t, 1., j == 0u);
  return Corner(at + n * y * 15., vec2f(t, y * 15.), vec4f(fade * (.35 + .65 * s.b.z) * P.lightning, path.power * taper, exp(-(1. - x) * 9.) * (1. - smoothstep(.9, 1., grown)), smoothstep(.13, .28, age)), path.seed);
}
fn frag(c: Corner) -> vec4f {
  let y = abs(c.uv.y); let wide = mix(1.2, 2.6, c.data.y);
  // it dips in and out of the cloud
  let seen = .55 + .45 * smoothstep(-.4, .3, wobble(c.uv.x * 13., c.id + 9u));
  let core = exp(-y * y / (wide * wide)); let edge = exp(-y / (1.6 * wide)) * smoothstep(15., 8., y);
  return vec4f((mix(vec3f(1., .97, 1.), vec3f(.45, .30, 1.), c.data.w) * 3.6 * core * c.data.y + vec3f(.42, .30, 1.) * .85 * edge) * (.35 + .65 * c.data.y) * (seen + c.data.z) * c.data.x, 0.);
}` },
    { name: 'objects', instances: 16, vertices: 4, wgsl: /* wgsl */ `
fn vert(v: u32, i: u32) -> Corner {
  if (i >= W.objectCount) { return HIDDEN; }
  let o = W.objects[i]; let q = square(v) * 2.6;
  return Corner(o.pos + q * o.radius, q, vec4f(state[THING + i].a.xyz, o.presence), i);
}
fn frag(c: Corner) -> vec4f {
  let o = W.objects[c.id]; let r = length(c.uv); let px = r * o.radius - o.radius * 1.08; let a = atan2(c.uv.y, c.uv.x);
  let fall = smoothstep(2.6, 1.7, r); var x = vec3f(0.);
  if (o.role == ROD) {                              // a charged ring with fine sparks, bright when struck
    let struck = exp(-c.data.z * 6.); let n = 40.; let k = floor((a / 6.28318 + .5) * n); let tick = W.time * 11. + rand(u32(k) + 9u) * 10.;
    let alive = pow(mix(rand(u32(k) + u32(tick) * 97u), rand(u32(k) + u32(tick) * 97u + 97u), fract(tick)), 3.);
    let off = (fract((a / 6.28318 + .5) * n) - .5) / n * 6.28318 * r * o.radius; let long = o.radius * (.10 + (.35 + 1.1 * struck) * alive);
    x = vec3f(.50, .45, 1.) * (exp(-px * px / 5.) * (.45 + 1.8 * struck) + .10 * exp(-max(px, 0.) / 22.) * step(0., px) * (1. + 4. * struck))
      + vec3f(.65, .65, 1.) * exp(-off * off / 2.6) * smoothstep(long, 0., px) * step(0., px) * (.4 + 1.6 * struck);
  } else if (o.role == EYE) {                       // thin arcs that go round it
    for (var k = 0; k < 3; k++) {
      let z = f32(k); let y = px - z * o.radius * .17; let arc = pow(.5 + .5 * cos(a - W.time * (1.1 - .25 * z) * P.turn - z * 2.2), 3.);
      x += mix(vec3f(.25, .75, 1.), vec3f(.6, .9, 1.), arc) * exp(-y * y / 4.) * (.05 + arc) * (.7 - .2 * z) * (.6 + .8 * W.bass);
    }
  } else {                                          // a bow wave on the side it moves towards
    let ahead = dot(c.uv / max(r, .01), c.data.xy);
    for (var k = 0; k < 3; k++) {
      let z = f32(k); let y = px - z * o.radius * .16 * (.4 + .6 * max(ahead, 0.));
      x += vec3f(.55, .80, 1.) * exp(-y * y / 4.) * (.06 * f32(k == 0) + smoothstep(.1 + .2 * z, 1., ahead)) * (.75 - .2 * z);
    }
  }
  return vec4f(x * fall, 0.) * c.data.w;
}` },
  ],
};
