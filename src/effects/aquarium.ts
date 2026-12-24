/** A dark pond seen from above, for people standing over the display. Koi and small glowing fish
 *  swim through the same drifting light as `momentum` and stir it as they pass. Glossy backs,
 *  glass bubbles and lily pads are the Frutiger Aero part; the black water is for the display
 *  case's glass (README, Visual reference: depth). */
import type { SceneEffect } from '../engine/effect.ts';

const KOI = 20, SMALL = 130;

/** Koi come first in `state`, then the small fish. In each group a higher index is nearer. */
const FISH = /* wgsl */ `
const KOI = ${KOI}u;
fn halfLength(i: u32) -> f32 {
  if (i < KOI) { return mix(120., 225., (f32(i) + .5) / f32(KOI)) * (.9 + .2 * rand(i + 900u)); }
  return 24. + 16. * rand(i + 900u);
}
`;

export const aquarium: SceneEffect = {
  kind: 'scene',
  name: 'aquarium',
  look: { glow: 0.3, saturation: 1.12 },
  roles: ['food', 'predator', 'bubbles', 'light'],
  params: {
    speed: { value: 1, min: 0.2, max: 3,
      from: 'loudness', about: 'How fast the fish swim. Each fish has its own pace, at random, and some dart on a kick or snare.' },
    schooling: { value: 1, min: 0, max: 3,
      from: 'nothing: a fixed setting', about: 'How closely the small fish stay together and swim the same way.' },
    curiosity: { value: 1, min: 0, max: 3,
      from: 'food and light circles', about: 'How strongly fish are drawn to food and circle a light.' },
    fear: { value: 1, min: 0, max: 3,
      from: 'predators and fast circles', about: 'How strongly fish flee from a predator, or from any circle moved quickly.' },
    wake: { value: 1, min: 0, max: 3,
      from: 'nothing: a fixed setting', about: 'How much the koi stir up the dust as they swim through it.' },
    drift: { value: 60, min: 0, max: 300,
      from: 'loudness and bass', about: 'How fast the dust flows. Its paths wander at random.' },
    dust: { value: 0.085, min: 0, max: 0.3,
      from: 'nothing: a fixed setting', about: 'Brightness of the dust. Moving dust is brighter.' },
    fish: { value: 0.7, min: 0.1, max: 2,
      from: 'kick and snare', about: 'Brightness of all the fish. The stripes of the small ones flash on hits.' },
    gloss: { value: 1, min: 0, max: 2,
      from: 'nothing: a fixed setting', about: 'Shine on the backs of the koi, the bubbles and the lily pads.' },
    caustics: { value: 1, min: 0, max: 4,
      from: 'loudness', about: 'Brightness of the moving net of light in the water. Its shape changes at random.' },
  },
  state: {
    count: KOI + SMALL,
    // a: position, velocity.  b: heading, tail phase, excitement, how hard it is turning
    init: i => {
      const way = Math.random() * 6.283;
      return [200 + Math.random() * 3440, 200 + Math.random() * 1760, Math.cos(way) * 120, Math.sin(way) * 120, way, i, 0, 0];
    },
    wgsl: /* wgsl */ `${FISH}
fn step(i: u32) -> State {
  let me = before[i];
  let p = me.a.xy; var v = me.a.zw; var excite = me.b.z;
  let len = halfLength(i); let koi = i < KOI;
  let reach = select(230., 700., koi);

  // keep apart from fish of any size, and school with your own kind
  var apart = vec2f(0.); var heading = vec2f(0.); var middle = vec2f(0.); var n = 0.;
  for (var j = 0u; j < COUNT; j++) {
    if (j == i) { continue; }
    let d = before[j].a.xy - p; let r = max(length(d), .01);
    let same = (j < KOI) == koi;
    if (same || !koi) { apart -= d / r * max(0., 1. - r / ((len + halfLength(j)) * select(.9, 1.15, same))); }
    if (!same || r > reach) { continue; }
    heading += before[j].a.zw; middle += d; n += 1.;
  }
  var f = apart * select(900., 300., koi);
  if (n > 0.) { f += ((heading / n - v) * select(1.1, .12, koi) + middle / n * select(.7, .02, koi)) * P.schooling; }
  f += flow(p * .55 + vec2f(rand(i) * select(300., 4000., koi), f32(koi) * 700.), W.time * .5 + rand(i) * 20.) * select(120., 75., koi);

  // food draws fish in, light makes them circle, a predator or anything fast scatters them
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; let d = o.pos - p; let r = max(length(d), 1.); let u = d / r; let gap = r - o.radius - len;
    let alarm = smoothstep(700., 2600., length(o.vel)) + select(0., 1., o.role == 1u);
    let close = exp(-max(gap, 0.) / 300.) * o.presence;
    f -= u * alarm * close * select(5000., 2600., koi) * P.fear;
    excite = max(excite, min(1., alarm * close * 1.4 * P.fear));
    if (o.role == 0u) { f += u * o.presence * (1. - min(alarm, 1.)) * P.curiosity * 300. * exp(-max(gap, 0.) / 1000.) * smoothstep(-20., 160., gap); }
    if (o.role == 3u) { f += (vec2f(-u.y, u.x) * 230. + u * clamp(gap - 200., -200., 200.) * .9) * o.presence * P.curiosity * exp(-max(gap - 200., 0.) / 480.); }
    f -= u * o.presence * 2600. * (1. - smoothstep(-.6 * len, 40., gap));   // never under an object
  }

  // turn back at the sides
  f += 1500. * (smoothstep(vec2f(260.), vec2f(-40.), p) - smoothstep(W.size - 260., W.size + 40., p));

  excite = max(excite * exp(-W.dt * 1.3), W.hit * .22 * rand(i + W.step / 60u));
  let old = max(length(v), 1.);
  v += f * W.dt;
  let want = select(150. + 70. * rand(i + 40u), 95. + 45. * rand(i + 40u), koi) * P.speed * (.75 + .5 * W.level) * (1. + select(3., 2.4, koi) * excite);
  v *= 1. + (want / max(length(v), 1.) - 1.) * min(1., W.dt * 1.8);

  // the body follows the way it is going, no faster than a fish can turn
  let limit = select(9., 1.7 + 3. * excite, koi);
  var turn = atan2(v.y, v.x) - me.b.x; turn -= 6.28318 * round(turn / 6.28318);
  let rate = clamp(turn * 5., -limit, limit);
  let way = me.b.x + rate * W.dt;
  if (koi) { v = vec2f(cos(way), sin(way)) * length(v); }
  let bend = me.b.w + (rate / limit - me.b.w) * min(1., W.dt * 3.);
  let beat = me.b.y + W.dt * (2.4 + length(v) / len * select(6., 5., koi));
  return State(vec4f(clamp(p + v * W.dt, vec2f(-200.), W.size + 200.), v), vec4f(way - 6.28318 * round(way / 6.28318), beat, excite, bend));
}`,
  },
  dust: {
    count: 220_000,
    wgsl: /* wgsl */ `${FISH}
fn force(p: vec2f, v: vec2f, i: u32) -> vec2f {
  var f = (flow(p, W.time) * vec2f(1.4, .9) * P.drift * (.5 + W.level + W.bass) - v) * (.6 + .5 * rand(i));
  // koi carry the dust along and leave it curling behind their tails
  for (var k = 0u; k < KOI; k++) {
    let s = state[k]; let len = halfLength(k); let way = vec2f(cos(s.b.x), sin(s.b.x));
    let d = p - s.a.xy + way * len * .35; let r2 = dot(d, d) / (len * len);
    if (r2 > 2.5) { continue; }
    let near = exp(-r2 * 2.2);
    let side = dot(d, vec2f(-way.y, way.x)) / len;
    f += ((s.a.zw * 1.25 - v) * 5. + vec2f(-way.y, way.x) * (sin(s.b.y) * 700. + side * 520.)) * near * P.wake;
  }
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; let d = p - o.pos; let r = max(length(d), 1.); let edge = r / max(o.radius, 1.);
    let near = exp(-max(edge - 1., 0.) * 1.5);
    f += o.presence * (d / r * 5200. * (1. - smoothstep(.9, 1.3, edge)) + (o.vel - v) * 7. * near + vec2f(-d.y, d.x) / r * select(160., 900., o.role == 3u) * near);
  }
  return f + shockwave(p, 5200., 850.);
}
fn color(p: vec2f, v: vec2f, i: u32) -> vec3f {
  let speed = length(v);
  var c = mix(vec3f(.07, .16, .55), vec3f(.35, .65, 1.), smoothstep(25., 260., speed));
  c = mix(c, vec3f(.85, .95, 1.), smoothstep(260., 900., speed));
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k];
    c = mix(c, o.color.rgb * 1.2, o.presence * .7 * exp(-max(distance(p, o.pos) / max(o.radius, 1.) - 1., 0.) * 1.4));
  }
  return c * P.dust * (.7 + smoothstep(0., 500., speed) * 2.2);
}`,
  },
  common: /* wgsl */ `${FISH}
// how much light reaches a spot: the moving net, brighter with the music
fn lightAt(p: vec2f) -> f32 { return caustic(p * .0062, W.time * .55) * P.caustics * (.7 + .6 * W.level); }
// a point on fish i: x 1 at the nose to -1 at the root of the tail, y to the side, both in half lengths
fn swim(i: u32, x: f32, y: f32) -> vec2f {
  let s = state[i]; let k = 1. - x; let size = .012 + .034 * k * k;
  let wave = s.b.y - 2.1 * k;
  let mid = size * sin(wave) + s.b.w * .11 * k * k;
  let slope = -(.068 * k * sin(wave) - size * 2.1 * cos(wave)) - s.b.w * .22 * k;
  let n = normalize(vec2f(-slope, 1.));
  let q = vec2f(x, mid) + n * y;
  let c = cos(s.b.x); let z = sin(s.b.x);
  return s.a.xy + vec2f(q.x * c - q.y * z, q.x * z + q.y * c) * halfLength(i);
}
fn bodyWidth(x: f32) -> f32 { let t = clamp((x + .85) / 1.85, 0., 1.); return .19 * 2.15 * pow(t, .75) * pow(1. - t, .42) + .028 * step(.001, t) * (1. - t); }`,
  background: /* wgsl */ `
fn background(p: vec2f) -> vec3f {
  let q = (p - W.size * .5) / W.size.y;
  let deep = mix(vec3f(.0008, .0030, .0105), vec3f(.0002, .0005, .0025), smoothstep(.1, 1., length(q)));
  let slow = .5 + .5 * sin(p.x * .0011 + W.time * .05) * cos(p.y * .0017 - W.time * .04);
  return deep * (.7 + .9 * slow) + vec3f(.0022, .0105, .0250) * lightAt(p) * (.35 + .65 * slow);
}`,
  layers: [
    { name: 'shadows', instances: KOI, vertices: 34, wgsl: /* wgsl */ `
fn vert(v: u32, i: u32) -> Corner {
  let x = 1.1 - f32(v / 2u) / 16. * 2.5; let y = f32(v & 1u) * 2. - 1.;
  return Corner(swim(i, x, y * .42) + vec2f(38., 62.) * (.5 + f32(i) / f32(KOI)), vec2f(x, y * .42), vec4f(0.), i);
}
fn frag(c: Corner) -> vec4f {
  let w = max(bodyWidth(c.uv.x), .05 * step(c.uv.x, -.7));
  return vec4f(0., 0., 0., .62 * smoothstep(w + .16, w * .4, abs(c.uv.y)) * smoothstep(-1.4, -1., c.uv.x) * smoothstep(1.1, .8, c.uv.x));
}` },
    { name: 'small fish', instances: SMALL, vertices: 18, wgsl: /* wgsl */ `
fn vert(v: u32, n: u32) -> Corner {
  let i = n + KOI; let x = 1.1 - f32(v / 2u) / 8. * 2.7; let y = (f32(v & 1u) * 2. - 1.) * .5;
  return Corner(swim(i, x, y), vec2f(x, y), vec4f(state[i].b.z, rand(i + 3u), 0., 0.), i);
}
fn frag(c: Corner) -> vec4f {
  let x = c.uv.x; let y = abs(c.uv.y); let aa = .05;
  let w = bodyWidth(x) * 1.05;
  let body = smoothstep(aa, -aa, y - w) * step(-.85, x);
  let s = clamp((-.75 - x) / .75, 0., 1.);
  let tail = smoothstep(aa, -aa, y - .30 * s) * step(.001, s) * (1. - s) * .7;
  let hue = mix(vec3f(.10, .95, 1.5), vec3f(.55, .40, 1.6), step(.72, c.data.y));
  let stripe = smoothstep(.09, .0, y) * smoothstep(-.8, -.2, x);
  let light = hue * (.16 + 1.1 * stripe * (.55 + 1.4 * W.hit + c.data.x)) + vec3f(1.2) * stripe * stripe * .5;
  return vec4f(light * P.fish * max(body, tail), max(body * .85, tail * .3));
}` },
    { name: 'koi', instances: KOI, vertices: 50, wgsl: /* wgsl */ `
fn vert(v: u32, i: u32) -> Corner {
  let x = 1.06 - f32(v / 2u) / 24. * 2.62; let y = (f32(v & 1u) * 2. - 1.) * .56;
  return Corner(swim(i, x, y), vec2f(x, y), vec4f(state[i].b.z, state[i].b.y, state[i].b.w, (f32(i) + .5) / f32(KOI)), i);
}
fn blotch(x: f32, y: f32, seed: f32) -> f32 {
  return sin(x * 4.6 + seed * 17.) * cos(y * 9. + seed * 31.) + .7 * sin(x * 8.3 - y * 6. + seed * 47.) + .3 * sin(x * 21. + y * 17. + seed * 5.);
}
fn frag(c: Corner) -> vec4f {
  let x = c.uv.x; let y = c.uv.y; let aa = 1.8 / halfLength(c.id);
  let w = bodyWidth(x); let n = clamp(y / max(w, .01), -1., 1.); let round = sqrt(max(0., 1. - n * n));
  let seed = rand(c.id + 61u); let kind = c.id % 5u;

  let pearl = vec3f(.95, .98, 1.05); let red = vec3f(1.65, .24, .035); let ink = vec3f(.012, .018, .035); let gold = vec3f(1.5, .80, .14);
  var skin = pearl; var fin = vec3f(.55, .72, .95);
  let a = blotch(x, y, seed); let b = blotch(x * .9 + 3., y * 1.1, seed + .37);
  if (kind == 0u || kind == 3u) { skin = mix(pearl, red, smoothstep(-.02, .14, a)); }                                     // white and red
  else if (kind == 1u) { skin = gold * (.85 + .25 * a * .3); fin = vec3f(1.1, .62, .16); }                               // gold
  else if (kind == 2u) { skin = mix(mix(ink, red, smoothstep(.25, .40, a)), pearl, smoothstep(.75, .9, b)); fin = vec3f(.30, .38, .55); }   // black, red, white
  else { skin = mix(vec3f(.10, .30, .80), vec3f(.45, .75, 1.2), smoothstep(-.6, .9, a)); fin = vec3f(.95, .42, .12); }   // blue

  var o = vec4f(0.);
  let sway = c.data.y;
  // tail: a long veil
  let s = clamp((-.72 - x) / .82, 0., 1.);
  let fan = .035 + .27 * pow(s, .8); let split = 1. - .38 * smoothstep(.55, 0., abs(y) / max(fan, .01));
  let tail = smoothstep(aa * 2., -aa * 2., abs(y) - fan) * step(.0001, s) * smoothstep(split, split - .22, s);
  let rays = .62 + .38 * sin(atan2(y, .25 + s) * 46.);
  o = over(o, fin * rays * (.55 + .3 * sin(sway - 2.6 - s * 2.)), tail * .55);
  // side fins, front pair and small rear pair, folding back at speed
  for (var k = 0; k < 2; k++) {
    let front = k == 0; let size = select(.62, 1., front);
    let open = select(.75, .95, front) - .45 * c.data.x + .13 * sin(sway * .8);
    let root = vec2f(select(-.22, .48, front), select(.12, .15, front));
    let q = vec2f(x, abs(y)) - root; let dir = vec2f(-cos(open), sin(open));
    let u = dot(q, dir) / (.34 * size); let across = dot(q, vec2f(-dir.y, dir.x)) / (.13 * size);
    let spread = pow(clamp(u, 0., 1.), .6) * sqrt(max(0., 1. - pow(clamp(u, 0., 1.), 3.)));
    let cover = smoothstep(.12, -.12, abs(across) - spread) * step(0., u) * step(u, 1.);
    o = over(o, fin * (.55 + .35 * sin(across / max(spread, .1) * 9.)), cover * .55);
  }
  // body: round, lit by the light net, scales, and a glossy streak along the back
  let body = smoothstep(aa, -aa, abs(y) - w) * step(-.86, x);
  let scale = sin((x + y) * 62.) * sin((x - y) * 62.);
  var lit = skin * (.16 + .50 * round * round + .42 * lightAt(c.pos)) * (1. + .16 * scale * round * smoothstep(.62, .4, x));
  lit += vec3f(.05, .22, .50) * pow(1. - round, 2.);
  lit += vec3f(.9, 1., 1.1) * P.gloss * (.42 * smoothstep(.20, .02, abs(n + .34)) * smoothstep(-.7, -.1, x) * smoothstep(.93, .6, x));
  lit += vec3f(.8, .95, 1.1) * P.gloss * .35 * smoothstep(.16, 0., length((vec2f(x, y) - vec2f(.80, -.035)) * vec2f(.8, 1.5)));
  o = over(o, lit, body);
  // the fin along the back, seen from above as a ridge
  let ridge = smoothstep(.020, .004, abs(y + .012 * sin(sway - 1.8 * (1. - x)))) * smoothstep(-.42, -.2, x) * smoothstep(.32, .1, x);
  o = over(o, skin * .9 + vec3f(.10, .16, .22), ridge * body * .75);
  // eyes at the sides of the head
  let eye = length((vec2f(x, abs(y)) - vec2f(.77, w * .80)) * vec2f(1., 1.25)) / .034;
  o = over(o, ink, smoothstep(1.1, .8, eye) * step(.6, x)); o = over(o, vec3f(1.6), smoothstep(.38, .2, length(vec2f(x - .782, abs(y) - w * .80 + .008)) / .034));

  let far = 1. - c.data.w;                      // deeper fish are dimmer and bluer
  let seen = mix(o.rgb, o.rgb * vec3f(.35, .55, .85), .75 * far) * P.fish * (1. + .5 * c.data.x);
  return vec4f(seen * o.a, o.a);
}` },
    { name: 'lily pads', instances: 9, vertices: 4, wgsl: /* wgsl */ `
fn vert(v: u32, i: u32) -> Corner {
  let uv = vec2f(f32(v & 1u), f32(v >> 1u)) * 2. - 1.;
  let at = array(vec2f(150., 1890.), vec2f(430., 2075.), vec2f(-10., 1600.), vec2f(3720., 230.), vec2f(3480., 40.), vec2f(3860., 520.), vec2f(3700., 2060.), vec2f(690., 2190.), vec2f(3895., 1840.))[i];
  let size = array(230., 165., 150., 240., 170., 150., 175., 105., 115.)[i];
  var p = at + vec2f(sin(W.time * .13 + f32(i) * 2.), cos(W.time * .11 + f32(i))) * 16.;
  for (var k = 0u; k < W.objectCount; k++) {                       // nudged aside by objects
    let o = W.objects[k]; let d = p - o.pos; let r = max(length(d), 1.);
    p += d / r * max(0., o.radius + size - r) * o.presence;
  }
  let turn = f32(i) * 2.1 + .12 * sin(W.time * .09 + f32(i));
  let q = vec2f(uv.x * cos(turn) - uv.y * sin(turn), uv.x * sin(turn) + uv.y * cos(turn));
  return Corner(p + uv * size, q, vec4f(uv, size, 0.), i);
}
fn frag(c: Corner) -> vec4f {
  let r = length(c.uv); let a = atan2(c.uv.y, c.uv.x); let aa = 1.6 / c.data.z;
  let notch = smoothstep(-aa * 2., aa * 2., abs(a) * r - .035 - .16 * r * r);
  let pad = smoothstep(aa, -aa, r - .97 - .012 * sin(a * 9.)) * notch;
  let veins = smoothstep(.055, 0., abs(sin(a * 8.)) * r) * smoothstep(.05, .3, r);
  var g = mix(vec3f(.003, .022, .018), vec3f(.008, .060, .030), r) * (1. + .5 * lightAt(c.pos)) + vec3f(.006, .040, .026) * veins;
  g += vec3f(.10, .55, .42) * smoothstep(.90, .97, r) * .6;                                                                // rim light
  g += vec3f(.35, .75, .70) * P.gloss * .09 * smoothstep(.75, .1, length((c.data.xy - vec2f(-.25, -.42)) * vec2f(.8, 1.5)));  // sheen
  return vec4f(g, .94) * pad;
}` },
    { name: 'objects', instances: 16, vertices: 4, wgsl: /* wgsl */ `
fn vert(v: u32, i: u32) -> Corner {
  let uv = vec2f(f32(v & 1u), f32(v >> 1u)) * 2. - 1.;
  if (i >= W.objectCount) { return Corner(vec2f(-9e3), uv, vec4f(0.), i); }
  let o = W.objects[i];
  return Corner(o.pos + uv * o.radius * 5., uv * 5., vec4f(o.color.rgb, o.presence), i);
}
fn frag(c: Corner) -> vec4f {
  let o = W.objects[c.id]; let r = length(c.uv); let tint = c.data.rgb;
  var x = vec4f(0.);
  if (r < 1.12) { x = ball(c.uv / (1.1 + .03 * W.hit), tint, P.gloss * .5) * vec4f(vec3f(.62), 1.); }
  let halo = exp(-max(r - 1.1, 0.) * 2.4) * smoothstep(5., 3., r) * smoothstep(1.02, 1.12, r);
  x += vec4f(mix(tint, vec3f(1., .95, .8), select(0., .5, o.role == 3u)) * halo * select(.10, .75, o.role == 3u) * (.7 + .8 * W.hit), 0.);
  // rings on the surface after each hit
  for (var k = 0; k < 2; k++) {
    let wave = (r - 1.1 - W.hitAge * 2.8 + f32(k) * .35) * 11.;
    x += vec4f(mix(vec3f(.35, .7, 1.), tint, .4) * exp(-wave * wave) * W.hit * (.38 - .2 * f32(k)) * smoothstep(5., 3., r) * step(1.1, r), 0.);
  }
  if (o.role == 0u) {                             // food: flakes floating round it
    for (var k = 0u; k < 12u; k++) {
      let z = c.id * 20u + k; let turn = W.time * (.10 + .1 * rand(z)) + rand(z + 1u) * 6.283; let far = 1.35 + 1.2 * rand(z + 2u);
      let q = c.uv - vec2f(cos(turn), sin(turn)) * far;
      x += vec4f(1.3, .72, .22, 1.) * smoothstep(.07, .04, length(q * vec2f(1., 1.5))) * (1. - x.a);
    }
  }
  return x * c.data.w;
}` },
    { name: 'bubbles', instances: 380, vertices: 4, wgsl: /* wgsl */ `
fn vert(v: u32, i: u32) -> Corner {
  let uv = vec2f(f32(v & 1u), f32(v >> 1u)) * 2. - 1.;
  // they rise towards us: small and dim in the deep, large at the surface, then gone
  let life = fract(W.time * (.10 + .10 * rand(i)) + rand(i + 300u)); let round = u32(W.time * (.10 + .10 * rand(i)) + rand(i + 300u));
  var at = vec2f(rand(i * 7u + round * 13u), rand(i * 11u + round * 29u)) * W.size; var show = 1.; var big = 1.;
  if (i < 320u) {                                 // twenty for each object that makes bubbles
    let k = i / 20u; if (k >= W.objectCount) { return Corner(vec2f(-9e3), uv, vec4f(0.), i); }
    let o = W.objects[k]; if (o.role != 2u) { return Corner(vec2f(-9e3), uv, vec4f(0.), i); }
    let a = rand(i * 7u + round * 13u) * 6.283;
    at = o.pos + vec2f(cos(a), sin(a)) * o.radius * (1. + 2.4 * life * (.4 + rand(i + 50u))); show = o.presence; big = 1.3;
  }
  at += vec2f(sin(W.time * 1.1 + f32(i)), cos(W.time * .9 + f32(i) * 2.)) * 14. * life;
  let r = (5. + 26. * pow(rand(i + 600u), 3.)) * big * (.35 + .9 * life);
  return Corner(at + uv * r, uv, vec4f(show * smoothstep(0., .25, life) * smoothstep(1., .985, life), 0., 0., 0.), i);
}
fn frag(c: Corner) -> vec4f { return ball(c.uv, vec3f(.20, .55, .85), P.gloss * .35) * vec4f(vec3f(.75), 1.) * c.data.x; }` },
  ],
};
