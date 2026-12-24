/** A bright Frutiger Aero aquarium from the side: sunlit aqua water, glossy fish and bubbles, swooshes of light and
 *  bright green plants. Fish school with their own kind and react to objects by role. */
import type { SceneEffect } from '../engine/effect.ts';

const FISH = 230;

/** Shared by the simulation and the drawing. Fish are drawn in index order, so a higher index is
 *  nearer: bigger, brighter and in front. */
const SPECIES = /* wgsl */ `
fn species(i: u32) -> u32 {   // 0 neon tetra, 1 clownfish, 2 angelfish, 3 blue tang
  let r = rand(i * 17u + 5u);
  if (r < .66) { return 0u; } if (r < .80) { return 1u; } if (r < .88) { return 2u; } return 3u;
}
fn depth(i: u32) -> f32 { return (f32(i) + .5) / f32(COUNT); }
fn halfLength(i: u32) -> f32 { let k = array(52., 112., 120., 128.); return k[species(i)] * mix(.55, 1.25, depth(i)) * (.9 + .2 * rand(i + 900u)); }
`;

export const aquariumBright: SceneEffect = {
  kind: 'scene',
  name: 'aquarium bright',
  look: { glow: 0.06, saturation: 1.45 },
  roles: ['food', 'predator', 'bubbles', 'light'],
  params: {
    speed: { value: 1, min: 0.2, max: 3,
      from: 'loudness', about: 'How fast the fish swim. Each has its own pace, at random, and some dart on a kick or snare.' },
    schooling: { value: 1, min: 0, max: 3,
      from: 'nothing: a fixed setting', about: 'How closely fish of one kind stay together and swim the same way.' },
    curiosity: { value: 1, min: 0, max: 3,
      from: 'food and light circles', about: 'How strongly fish are drawn to food and circle a light.' },
    fear: { value: 1, min: 0, max: 3,
      from: 'predators and fast circles', about: 'How strongly fish flee from a predator, or from any circle moved quickly.' },
    sunlight: { value: 1, min: 0, max: 2,
      from: 'loudness', about: 'Strength of the sun, its beams and the light net on the sand.' },
    swooshes: { value: 1, min: 0, max: 2,
      from: 'bass', about: 'Brightness of the curved bands of light across the water.' },
    gloss: { value: 1, min: 0, max: 2,
      from: 'high sounds', about: 'Shine on fish, plants and bubbles. High sounds also brighten the floating spots of light.' },
    water: { value: 1, min: 0.1, max: 1.6,
      from: 'nothing: a fixed setting', about: 'Brightness of the water.' },
  },
  state: {
    count: FISH,
    // a: position, velocity.  b: facing (-1 left to 1 right), tail phase, excitement
    init: i => {
      const way = Math.random() < 0.5 ? -1 : 1;
      return [200 + Math.random() * 3440, 250 + Math.random() * 1400, way * 120, 0, way, i, 0, 0];
    },
    wgsl: /* wgsl */ `${SPECIES}
fn step(i: u32) -> State {
  let me = before[i];
  let p = me.a.xy; let kind = species(i); let len = halfLength(i);
  var v = me.a.zw; var excite = me.b.z;
  let reach = select(4.5, 6., kind == 0u) * len;

  // school with nearby fish of the same kind: keep apart, match heading, stay together
  var apart = vec2f(0.); var heading = vec2f(0.); var middle = vec2f(0.); var n = 0.;
  for (var j = 0u; j < COUNT; j++) {
    if (j == i) { continue; }
    let d = before[j].a.xy - p; let r = length(d);
    let room = 1.15 * (len + halfLength(j));            // big fish keep clear of every kind
    if (r > .01) { apart -= d / r * max(0., 1. - r / room) * select(1., .25, halfLength(j) < .6 * len); }
    if (species(j) != kind || r > reach || r < .01) { continue; }
    heading += before[j].a.zw; middle += d; n += 1.;
  }
  var f = apart * 620.;
  if (n > 0.) { f += ((heading / n - v) * .9 + middle / n * .5) * P.schooling * select(.45, 1., kind == 0u); }

  // wander, mostly level
  let s = W.time * .13 + f32(kind) * 9.;
  f += flow(p * .8 + vec2f(f32(kind) * 900. + rand(i) * 400., 0.), s) * vec2f(110., 38.);

  // objects: food draws fish in, a predator scatters them; anything moving fast is alarming
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; let d = o.pos - p; let r = max(length(d), 1.); let u = d / r; let gap = r - o.radius - len;
    let alarm = smoothstep(700., 2600., length(o.vel)) + select(0., 1., o.role == 1u);
    let close = exp(-max(gap, 0.) / 330.) * o.presence;
    f -= u * alarm * close * 5200. * P.fear;
    excite = max(excite, min(1., alarm * close * 1.5 * P.fear));
    if (o.role == 0u) { f += u * o.presence * (1. - min(alarm, 1.)) * P.curiosity * 330. * exp(-max(gap, 0.) / 1100.) * smoothstep(-20., 160., gap); }
    if (o.role == 3u) { f += (vec2f(-u.y, u.x) * 240. + u * clamp(gap - 220., -200., 200.) * .9) * o.presence * P.curiosity * exp(-max(gap - 220., 0.) / 500.); }
    f -= u * o.presence * 2600. * (1. - smoothstep(-.5 * len, 40., gap));   // never inside an object
  }

  // turn back before the glass, the surface and the sand
  f.x += 2600. * (smoothstep(300., 0., p.x) - smoothstep(W.size.x - 300., W.size.x, p.x));
  f.y += 2600. * (smoothstep(420., 120., p.y) - smoothstep(1500., 1850., p.y));

  excite = max(excite * exp(-W.dt * 1.4), W.hit * .25 * rand(i + W.step / 60u));
  v += f * W.dt;
  let want = (select(95., 150., kind == 0u) + 60. * rand(i + 40u)) * P.speed * (.75 + .5 * W.level) * (1. + 3.2 * excite);
  let speed = max(length(v), 1.);
  v *= 1. + (want / speed - 1.) * min(1., W.dt * 2.2);
  v.y *= 1. - .9 * W.dt;                               // fish level out
  let facing = me.b.x + (clamp(v.x / 45., -1., 1.) - me.b.x) * min(1., W.dt * 4.5);
  let beat = me.b.y + W.dt * (4. + length(v) / len * 5.5);
  return State(vec4f(clamp(p + v * W.dt, vec2f(-60., 110.), W.size + vec2f(60., -200.)), v), vec4f(facing, beat, excite, 0.));
}`,
  },
  common: /* wgsl */ `${SPECIES}
const SUN = vec2f(1180., -260.);
fn water(y: f32) -> vec3f {   // surface to depth
  let k = y / 2160.;
  return mix(mix(vec3f(.34, 1.25, 1.35), vec3f(.02, .50, .86), smoothstep(0., .48, k)), vec3f(.0, .12, .40), smoothstep(.40, 1., k));
}
`,
  background: /* wgsl */ `
fn swoosh(p: vec2f, base: f32, bend: f32, width: f32, seed: f32) -> f32 {
  let x = p.x / 3840.;
  let y = base + bend * sin(x * 3.6 + seed + W.time * .06) + bend * .5 * sin(x * 7.1 - seed * 2. + W.time * .09);
  let w = width * (.35 + .65 * sin(x * 3.1416 + .3 * sin(W.time * .1 + seed)));
  let k = (p.y - y) / max(w, 1.);
  // crisp on its upper edge, melting away below it
  return smoothstep(0., .015, k) * exp(-k * 2.6) + .9 * exp(-abs(k) * 70.);
}
fn background(p: vec2f) -> vec3f {
  let t = W.time;
  var c = water(p.y) * P.water;
  let d = p - SUN; let r = length(d); let sun = P.sunlight * (.8 + .4 * W.level);
  c += vec3f(1., 1.05, .8) * sun * (1.5 * exp(-r / 420.) + .35 * exp(-r / 1300.));

  // shafts of sunlight
  let a = atan2(d.x, d.y);
  let shafts = pow(.5 + .5 * sin(a * 23. + t * .11 + 1.3 * sin(a * 9. - t * .07)), 3.) + .6 * pow(.5 + .5 * sin(a * 41. - t * .15), 4.);
  c += vec3f(.55, 1., .85) * shafts * sun * .24 * exp(-p.y / 1250.);

  // the surface, seen from below
  let top = exp(-p.y / 95.);
  c += vec3f(.8, 1.2, 1.1) * top * (.35 + 1.6 * caustic(vec2f(p.x * .006, p.y * .02), t * .8)) * P.sunlight;

  // the swooshes, white-aqua and lime
  let glow = P.swooshes * (.75 + .6 * W.bass);
  c += vec3f(.55, 1., 1.) * swoosh(p, 820., 210., 520., .4) * .26 * glow;
  c += vec3f(.55, 1., .30) * swoosh(p, 1130., 170., 380., 2.3) * .20 * glow;
  c += vec3f(.9, 1., 1.) * swoosh(p, 560., 150., 260., 4.4) * .16 * glow;

  // lens flare on the line from the sun through the middle
  let line = vec2f(1920., 1080.) - SUN;
  for (var k = 0; k < 5; k++) {
    let z = f32(k); let size = array(150., 70., 240., 95., 330.)[k];
    let e = length(p - SUN - line * (.55 + .33 * z)) / size;
    c += rainbow(.42 + .11 * z) * sun * .055 * (smoothstep(1., .93, e) * (.45 + .9 * smoothstep(.5, 1., e)));
  }

  // a rounded green hill, then white sand
  let hill = 1790. - 210. * exp(-pow((p.x - 2950.) / 900., 2.)) - 120. * exp(-pow((p.x - 500.) / 700., 2.));
  let up = p.y - hill;
  if (up > 0.) {
    let shine = exp(-up / 60.);
    let green = mix(vec3f(.42, 1.15, .16), vec3f(.02, .34, .20), smoothstep(0., 330., up)) + vec3f(.8, 1., .5) * shine * .55 * P.gloss;
    c = mix(c, green + caustic(p * .008, t) * vec3f(.35, .6, .25), smoothstep(0., 5., up) * .86);
  }
  let sand = 1985. + 34. * sin(p.x * .0021 + .6) + 14. * sin(p.x * .0063);
  let down = p.y - sand;
  if (down > 0.) {
    let q = vec2f((p.x - 1920.) / (.55 + down / 260.), down * 3.) * .0085;
    let s = mix(vec3f(1.25, 1.12, .80), vec3f(.62, .66, .60), smoothstep(0., 190., down)) + caustic(q, t) * vec3f(1., 1., .75) * P.sunlight;
    c = mix(c, s * .8, smoothstep(0., 7., down));
  }
  return c;
}`,
  layers: [
    { name: 'light spots', instances: 22, vertices: 4, wgsl: /* wgsl */ `
fn vert(v: u32, i: u32) -> Corner {
  let uv = vec2f(f32(v & 1u), f32(v >> 1u)) * 2. - 1.;
  let r = mix(60., 250., rand(i + 70u)); let t = W.time * (.012 + .02 * rand(i));
  let at = vec2f(fract(rand(i * 3u) + t * .4) * 4400. - 280., (rand(i * 5u + 1u) * .8 + .04 * sin(t * 9. + f32(i))) * 2000.);
  return Corner(at + uv * r, uv, vec4f(rand(i + 11u), r, 0., 0.), i);
}
fn frag(c: Corner) -> vec4f {
  let r = length(c.uv);
  let ring = smoothstep(1., .97, r) * (.35 + .65 * smoothstep(.6, 1., r));
  return vec4f(mix(vec3f(.5, 1., 1.), vec3f(.7, 1., .5), c.data.x) * ring * .075 * (1. + W.treble) * P.gloss, 0.);
}` },
    { name: 'far plants', instances: 64, vertices: 36, wgsl: plants(1930, 0.62, 0.0) },
    { name: 'fish', instances: FISH, vertices: 34, wgsl: /* wgsl */ `
// half heights as a fraction of the half length: body, fins, tail
fn shape(k: u32) -> vec3f { return array(vec3f(.23, .10, .25), vec3f(.38, .15, .33), vec3f(.60, .55, .42), vec3f(.42, .15, .38))[k]; }
fn vert(v: u32, i: u32) -> Corner {
  let s = state[i]; let len = halfLength(i); let k = shape(species(i)); let high = k.x + k.y + .06;
  let x = 1.08 - f32(v / 2u) / 16. * 2.2; let y = select(-high, high, (v & 1u) == 0u);
  let back = smoothstep(.35, -1.1, x); let wave = sin(s.b.y - 2.2 * (1. - x));
  // the tail beats towards and away from us, so it shortens and shades rather than bends
  let bodyX = mix(x, .25 + (x - .25) * (.86 + .14 * cos(s.b.y * 2. - 2.)), back);
  let facing = select(-1., 1., s.b.x >= 0.) * max(abs(s.b.x), .16);
  let climb = clamp(s.a.w / (abs(s.a.z) + 60.), -.55, .55);
  let q = vec2f(bodyX * facing, -y + bodyX * abs(facing) * climb + .035 * wave * back);
  return Corner(s.a.xy + q * len, vec2f(x, y), vec4f(wave * back, s.b.z, s.b.y, depth(i)), i);
}
fn frag(c: Corner) -> vec4f {
  let kind = species(c.id); let k = shape(kind); let x = c.uv.x; let y = c.uv.y; let aa = 2.4 / halfLength(c.id);
  let t = clamp((x + .55) / 1.55, 0., 1.);
  let h = k.x * (pow(4. * t * (1. - t) + .0001, .58) * mix(.92, 1.04, t) + .20 * (1. - t)) * step(-.56, x);
  let n = y / max(h, .01);
  var body = vec3f(0.); var fin = vec3f(0.); var tail = vec3f(0.);
  let ink = vec3f(.01, .015, .03);
  if (kind == 0u) {
    body = mix(vec3f(.55, .85, .95), vec3f(.10, .32, .55), smoothstep(-.1, .7, n));
    body = mix(body, vec3f(1.5, .08, .06), smoothstep(-.05, -.2, n) * smoothstep(.30, .12, x));
    body = mix(body, vec3f(.05, 1.5, 1.9) * (1. + 1.5 * W.hit), smoothstep(.30, .12, abs(n - .22)));
    fin = vec3f(.6, .95, 1.); tail = vec3f(.8, .75, .85);
  } else if (kind == 1u) {
    body = mix(vec3f(2.1, .75, .05), vec3f(1.7, .28, .01), smoothstep(-.6, .7, n));
    let q = x + .05 * n * n;
    let band = min(min(abs(q - .47) - .085, abs(q + .02) - .10), abs(q + .43) - .055);
    body = mix(body, ink, smoothstep(.035, .02, band)); body = mix(body, vec3f(1.9, 1.95, 2.), smoothstep(.008, -.008, band));
    fin = vec3f(1.9, .45, .02); tail = fin;
  } else if (kind == 2u) {
    body = mix(vec3f(1.9, 1.8, 1.2), vec3f(1.6, 1.25, .25), smoothstep(-.4, .9, n));
    let band = min(min(abs(x - .62) - .05, abs(x - .18) - .07), abs(x + .30) - .08);
    body = mix(body, ink + vec3f(0., .02, .08), smoothstep(.02, -.01, band));
    fin = mix(vec3f(1.7, 1.4, .4), ink, smoothstep(.03, -.01, abs(x + .02 * abs(y)) - .05)); tail = vec3f(1.7, 1.5, .7);
  } else {
    body = mix(vec3f(.05, .45, 2.1), vec3f(.02, .16, 1.3), smoothstep(-.5, .8, n));
    let mark = abs(length((vec2f(x, y) - vec2f(-.02, .06)) * vec2f(1., 1.9)) - .40) - .075;
    body = mix(body, ink + vec3f(0., .0, .05), smoothstep(.02, -.02, mark) * smoothstep(.62, .35, x));
    fin = vec3f(.03, .25, 1.5); tail = vec3f(2., 1.6, .04);
  }

  var o = vec4f(0.);
  let rays = .78 + .22 * sin(x * 60. + y * 14.);
  // tail fin, forked
  let s = clamp((-.47 - x) / .58, 0., 1.); let w = mix(k.x * .18, k.z, pow(s, .8));
  let fork = -1.05 + .26 * (1. - pow(clamp(abs(y) / max(w, .01), 0., 1.), 1.5));
  let tailA = smoothstep(aa, -aa, abs(y) - w) * smoothstep(-aa, aa, x - fork) * smoothstep(-aa, aa, -.44 - x);
  o = over(o, tail * (.72 + .28 * sin(atan2(y, -.3 - x) * 26.)) * (1. + .35 * c.data.x), tailA * .92);
  // fins above and below, swept back
  let sweep = clamp((.52 - x) / 1.0, 0., 1.);
  let finH = h + k.y * pow(sweep, .7) * smoothstep(1., .82, sweep) * select(.8, 1., y > 0.);
  o = over(o, fin * rays, smoothstep(aa, -aa, abs(y) - finH) * step(h - aa, abs(y)) * step(-.5, x) * .88);
  // the body: lit from above, with a glossy band along the back
  let bodyA = smoothstep(aa, -aa, abs(y) - h) * step(-.56, x);
  var lit = body * (.62 + .42 * n) * (1. + .22 * c.data.x) + body * .16;
  lit += vec3f(.05, .30, .32) * pow(clamp(-n, 0., 1.), 2.);
  lit += vec3f(1.5, 1.7, 1.7) * P.gloss * .62 * smoothstep(.30, .05, abs(n - .56)) * smoothstep(-.5, .1, x) * smoothstep(.95, .6, x);
  lit += caustic(c.pos * .011, W.time) * vec3f(.35, .45, .4) * smoothstep(-.2, .9, n) * P.sunlight;
  o = over(o, lit, bodyA);
  // side fin, beating
  let q = vec2f(x - .22, y + k.x * .22); let flap = .45 + .35 * sin(c.data.z * .7);
  let side = length(vec2f((q.x + .10 + q.y * .5) / .17, (q.y + .02) / (.15 * flap + .03))) - 1.;
  o = over(o, fin * (.95 + .25 * rays), smoothstep(aa * 6., -aa * 6., side) * .55);
  // eye
  let eye = length(vec2f(x - .70, y - k.x * .20)) / (.05 + .05 * k.x);
  o = over(o, vec3f(1.7), smoothstep(1.15, .95, eye) * bodyA); o = over(o, ink, smoothstep(.75, .6, eye) * bodyA);
  o = over(o, vec3f(2.5), smoothstep(.34, .2, length(vec2f(x - .715, y - k.x * .20 - .025)) / (.05 + .05 * k.x)) * bodyA);

  // far fish fade into the water
  let far = 1. - c.data.w;
  let lost = .62 * far * far;
  return vec4f(mix(o.rgb, water(c.pos.y) * P.water, lost), 1.) * o.a * (1. - .25 * far);
}` },
    { name: 'near plants', instances: 34, vertices: 36, wgsl: plants(2190, 1.25, 1.0) },
    { name: 'objects', instances: 16, vertices: 4, wgsl: /* wgsl */ `
fn vert(v: u32, i: u32) -> Corner {
  let uv = vec2f(f32(v & 1u), f32(v >> 1u)) * 2. - 1.;
  if (i >= W.objectCount) { return Corner(vec2f(-9e3), uv, vec4f(0.), i); }
  let o = W.objects[i];
  return Corner(o.pos + uv * o.radius * 4., uv * 4., vec4f(o.color.rgb, o.presence), i);
}
fn frag(c: Corner) -> vec4f {
  let o = W.objects[c.id]; let r = length(c.uv); let tint = c.data.rgb;
  var x = vec4f(0.);
  if (r < 1.12) { x = ball(c.uv / (1.1 + .03 * W.hit), tint, P.gloss); }
  let halo = exp(-max(r - 1.1, 0.) * 2.2) * smoothstep(4., 2.6, r) * smoothstep(1.02, 1.12, r);
  let power = select(.16, 1.0, o.role == 3u) * (.7 + .8 * W.hit + .3 * W.level);
  x += vec4f(mix(tint, vec3f(1., 1., .85), .35) * halo * power, 0.);
  // rings run out after a hit in the music
  let wave = (r - 1.1 - W.hitAge * 2.6) * 9.;
  x += vec4f(vec3f(.6, 1., 1.) * exp(-wave * wave) * W.hit * .45 * smoothstep(4., 2.8, r), 0.);
  if (o.role == 0u) {   // food: flakes drifting down
    for (var k = 0u; k < 9u; k++) {
      let z = c.id * 20u + k; let life = fract(W.time * .13 + rand(z));
      let at = vec2f((rand(z + 1u) - .5) * 2.6 + .2 * sin(W.time + f32(k) * 2.), .4 + life * 2.8);
      x += vec4f(2., 1.1, .3, 1.) * smoothstep(.085, .05, length((c.uv - at) * vec2f(1., 1.6))) * sin(life * 3.1416) * (1. - x.a);
    }
  }
  return x * c.data.w;
}` },
    { name: 'bubbles', instances: 390, vertices: 4, wgsl: /* wgsl */ `
fn vert(v: u32, i: u32) -> Corner {
  let uv = vec2f(f32(v & 1u), f32(v >> 1u)) * 2. - 1.;
  let nothing = Corner(vec2f(-9e3), uv, vec4f(0.), i);
  let life = fract(W.time * (.07 + .07 * rand(i)) + rand(i + 300u));
  var r = 6. + 34. * pow(rand(i + 600u), 4.); var source: vec2f; var rise = 2100.; var show = 1.;
  if (i < 320u) {                                    // twenty for each object that makes bubbles
    let k = i / 20u; if (k >= W.objectCount) { return nothing; }
    let o = W.objects[k]; if (o.role != 2u) { return nothing; }
    source = o.pos + vec2f((rand(i + 50u) - .5) * o.radius, -.6 * o.radius); rise = source.y + 60.; show = o.presence; r *= 1.25;
  } else {                                           // a few columns source the sand
    let column = f32(i % 5u); source = vec2f(420. + column * 760. + 60. * (rand(i + 50u) - .5), 2080.);
    if (rand(i + 77u) < .4) { source.x = rand(i + 78u) * 3840.; }
  }
  let y = source.y - rise * pow(life, 1.25);
  r *= .55 + .6 * life;
  let x = source.x + sin(W.time * (1.4 + rand(i)) + f32(i)) * (8. + 26. * life) + (rand(i + 5u) - .5) * 130. * life;
  let squash = 1. + .07 * sin(W.time * 7. + f32(i) * 3.);
  return Corner(vec2f(x, y) + uv * r * vec2f(squash, 2. - squash), uv, vec4f(show * smoothstep(0., .04, life) * smoothstep(1., .97, life), 0., 0., 0.), i);
}
fn frag(c: Corner) -> vec4f { return ball(c.uv, vec3f(.55, 1.05, 1.15), P.gloss) * c.data.x; }` },
  ],
};

/** Ribbons of glossy green that sway, and lean away from objects. */
function plants(ground: number, size: number, near: number): string {
  return /* wgsl */ `
fn vert(v: u32, i: u32) -> Corner {
  let id = i + ${near ? 500 : 0}u; let y = f32(v / 2u) / 17.; let side = f32(v & 1u) * 2. - 1.;
  // clumps; the near ones frame the corners
  let clump = f32(i % ${near ? 4 : 8}u); var x = ${near ? 'array(90., 3700., 420., 3420.)[u32(clump)]' : '180. + clump * 497.'} + (rand(id) - .5) * ${near ? '360.' : '330.'};
  let tall = (260. + 520. * rand(id + 31u)) * ${size.toFixed(2)};
  let lean = (rand(id + 7u) - .5) * .5;
  let sway = (sin(W.time * .9 + x * .004 + y * 2.4) * (.10 + .10 * W.bass) + .05 * sin(W.time * 2.1 + f32(id) + y * 4.) + lean) * tall * y * y;
  var p = vec2f(x + sway, ${ground}. - y * tall);
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; let d = p.x - o.pos.x; let r = distance(p, o.pos) / (o.radius * 2.4);
    p.x += clamp(d / (o.radius * .6), -1., 1.) * o.radius * 1.3 * exp(-r * r) * y * o.presence;
  }
  let wide = (15. + 16. * rand(id + 3u)) * ${size.toFixed(2)} * pow(1. - y, .55) * (.55 + .9 * sin(min(y * 2.4 + .5, 1.57)));
  return Corner(p + vec2f(side * wide, 0.), vec2f(side, y), vec4f(rand(id + 9u), 0., 0., 0.), id);
}
fn frag(c: Corner) -> vec4f {
  let x = c.uv.x; let y = c.uv.y;
  var g = mix(mix(vec3f(.02, .30, .16), vec3f(.05, .75, .12), c.data.x), vec3f(.75, 1.5, .16), y * y);
  g *= .72 + .28 * smoothstep(1., -.6, x);
  g += vec3f(.8, 1.2, .6) * P.gloss * .55 * smoothstep(.26, .06, abs(x + .42)) * smoothstep(0., .25, y);   // glossy streak
  g += caustic(c.pos * .01, W.time) * vec3f(.3, .5, .15) * P.sunlight;
  let a = smoothstep(1., .82, abs(x)) * smoothstep(0., .10, y);   // the foot melts into the ground
  return vec4f(mix(water(c.pos.y) * P.water, g, ${near ? '1.' : '.62'}), 1.) * a;
}`;
}
