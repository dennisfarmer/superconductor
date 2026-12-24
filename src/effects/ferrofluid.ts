/** A pool of black ferrofluid seen from above. Magnets under it pull it into domes of spikes; the
 *  rest is a smooth mirror. You only see it by what it reflects: thin coloured strip lights.
 *
 *  Everything is worked out per pixel in `background`: which magnet is strongest here, the few spikes
 *  of that magnet's lattice that can cover this pixel, and the light their slope reflects. */
import type { SceneEffect } from '../engine/effect.ts';

const BANDS = 16;

export const ferrofluid: SceneEffect = {
  kind: 'scene',
  name: 'ferrofluid',
  look: { glow: 0.16, saturation: 1.2 },
  roles: ['magnet', 'repel', 'stir'],
  params: {
    height: { value: 1, min: 0, max: 2,
      from: '16 bands, bass and kick', about: 'Height of the spikes. Low sounds raise the middle rings, high sounds the outer ones.' },
    spacing: { value: 104, min: 60, max: 200,
      from: 'nothing: a fixed setting', about: 'Distance between spikes, in TV pixels.' },
    reach: { value: 1, min: 0.5, max: 1.6,
      from: 'nothing: a fixed setting', about: 'How wide an area each magnet raises.' },
    lean: { value: 1, min: 0, max: 2,
      from: 'nothing: a fixed setting', about: 'How far the spikes lean outward from the magnet.' },
    kick: { value: 1, min: 0, max: 2,
      from: 'kick', about: 'How much the spikes jump.' },
    ripple: { value: 1, min: 0, max: 3,
      from: 'snare', about: 'Strength of the ring that runs over the smooth surface.' },
    waves: { value: 1, min: 0, max: 3,
      from: 'loudness over time', about: 'Size of the slow swell on the smooth surface. Its shape drifts at random.' },
    swirl: { value: 1, min: 0, max: 2,
      from: 'stir circles', about: 'Strength of the vortex round a stir circle.' },
    lights: { value: 1, min: 0, max: 2,
      from: 'chord and loudness', about: 'Brightness of the lights mirrored in the fluid. There is one for each note of the scale.' },
    colour: { value: 1, min: 0, max: 1,
      from: 'chord', about: 'How coloured those lights are. 0 makes them all white.' },
    glints: { value: 1, min: 0, max: 3,
      from: 'hi-hat', about: 'Brightness of the sparkles on the tips. Which tips is random.' },
  },
  state: {
    // 0: a: the drifting magnet's position and velocity.  b: how awake the fluid is, hats so far, last hatAge
    // 1 to 16: one ring height each.  a: height, speed
    count: 1 + BANDS,
    init: i => i ? [0, 0, 0, 0, 0, 0, 0, 0] : [1920, 1080, 0, 0, 0, 0, 0, 0],
    wgsl: /* wgsl */ `
fn step(i: u32) -> State {
  let me = before[i];
  if (i > 0u) {
    // a stiff spring, so the fluid overshoots a little and settles
    let ring = f32(i - 1u) / 15.;
    let awake = before[0].b.x;
    let goal = awake * (.07 + .34 * W.bass * (1. - .5 * ring) + 1.25 * pow(band(i - 1u), 2.4) + P.kick * W.kick * (.60 - .30 * ring));
    let speed = me.a.y + ((goal - me.a.x) * 2600. - me.a.y * 58.) * W.dt;
    return State(vec4f(me.a.x + speed * W.dt, speed, 0., 0.), vec4f(0.));
  }
  let t = W.time;
  let home = W.size * .5 + vec2f(sin(t * .071) + .4 * sin(t * .163 + 1.), .8 * sin(t * .093 + 2.) + .3 * sin(t * .19)) * vec2f(560., 230.);
  var f = (home - me.a.xy) * .5 - me.a.zw * 1.4;
  for (var k = 0u; k < W.objectCount; k++) {      // keeps clear of the objects
    let o = W.objects[k]; let d = me.a.xy - o.pos; let r = max(length(d), 1.);
    f += d / r * o.presence * 900. * smoothstep(1500., 300., r);
  }
  let v = me.a.zw + f * W.dt;
  // quiet passages of a normal song are still 0.65-0.7; only silence is near 0 and melts it completely
  let loud = smoothstep(.05, .35, max(W.level, W.energy)) * (.42 + .58 * smoothstep(.62, .80, W.energy));
  let awake = me.b.x + (loud - me.b.x) * min(1., W.dt * 3.);
  return State(vec4f(clamp(me.a.xy + v * W.dt, vec2f(350.), W.size - 350.), v), vec4f(awake, me.b.y + select(0., 1., W.hatAge < me.b.z), W.hatAge, 0.));
}`,
  },
  common: '',
  background: /* wgsl */ `
struct Magnet { pos: vec2f, vel: vec2f, reach: f32, turn: f32 }

fn turned(p: vec2f, a: f32) -> vec2f { let c = cos(a); let s = sin(a); return vec2f(p.x * c - p.y * s, p.x * s + p.y * c); }
// which ring of the lattice a point is on: the lattice's rings are hexagons
fn hexRing(q: vec2f) -> f32 { return max(abs(q.y), abs(q.x) * .8660 + abs(q.y) * .5) / .8660; }
// how high the spikes stand, x 0-1 from the magnet's middle to its edge: the spectrum, low notes inside
fn ringHeight(x: f32) -> f32 {
  let b = clamp(x, 0., 1.) * 15.; let k = min(u32(b), 14u);
  return max(0., mix(state[1u + k].a.x, state[2u + k].a.x, b - f32(k))) * (1. - .45 * x) * smoothstep(1.02, .86, x);
}

// a strip light. On the flat mirror it would spread into a wide band, so it is kept a few pixels thin
fn line(x: f32, half: f32, soft: f32) -> f32 {
  let h = min(half, soft * 6.); let edge = abs(x) / (h + soft);
  return (smoothstep(1., .5, edge) * .6 + .9 * smoothstep(.6, 0., edge)) * h / (h + soft * .5);
}

// the room above the pool. m: the sideways part of the surface's normal; 0 looks straight up
fn room(m: vec2f, soft: f32, open: f32) -> vec3f {
  let r = length(m);
  var c = vec3f(.0003, .0004, .0007) + vec3f(.006, .009, .016) * smoothstep(-.3, 1.1, m.x * .5 - m.y * .8) * smoothstep(.0, .6, r);
  // twelve strip lights, one for each pitch class. Neighbours in harmony (fifths) are neighbours in hue
  for (var k = 0u; k < 12u; k++) {
    let on = smoothstep(.12, .75, harmony(k));
    if (on < .01) { continue; }
    let a = f32(k) * 2.618 + .06 * W.time * .3; let u = vec2f(cos(a), sin(a));
    let far = .07 + .075 * f32((k * 5u) % 12u);
    let x = dot(m, u) - far; let y = dot(m, vec2f(-u.y, u.x));
    let hue = pow(rainbow(f32((k * 7u) % 12u) / 12.), vec3f(1.5)) * .92 + .08;
    c += mix(vec3f(.8, .9, 1.), hue * 1.5, P.colour) * on * 6. * line(x, .011, soft) * smoothstep(.62, .08, abs(y));
  }
  // two white ones that are always there
  c += vec3f(.80, .90, 1.) * (.3 + 1.2 * W.level) * line(dot(m, vec2f(.342, .940)) + .13, .006, soft);
  c += vec3f(1., .95, .88) * 2.6 * line(dot(m, vec2f(-.6, .8)) + .52, .022, soft) * smoothstep(.42, .32, abs(dot(m, vec2f(.8, .6))));
  // one small hard lamp: the sharp speck on every spike
  let lamp = length(m - vec2f(-.30, -.42)); c += vec3f(1., .97, .92) * 5. * smoothstep(.055 + soft, .02, lamp) * .06 / (.06 + soft);
  return c * P.lights * open;
}

fn background(p0: vec2f) -> vec3f {
  let me = state[0]; let middle = W.size * .5;
  var p = p0; var g = vec2f(0.);                  // g: slope of the surface
  var calm = 1.; var hole = 0.; var rim = 0.; var twist = 0.;

  // stirring turns the surface; pushing opens a hole
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; let d = p0 - o.pos; let r = max(length(d), 1.); let u = d / r;
    if (o.role == 1u) {
      let edge = (o.radius * 1.45 + 40.) * o.presence * (1. + .05 * W.kick);
      let x = (r - edge) / 62.;
      if (x > 9.) { continue; }
      calm *= smoothstep(1., 5., x);
      rim += o.presence * exp(-pow((x - .10) / .035, 2.));
      hole = max(hole, smoothstep(.03, -.03, x) * o.presence);
      g += u * o.presence * step(0., x) * (3.2 * exp(-x * 5.) - 2.4 * x * exp(-x * x * .8));   // a rounded lip
    } else if (o.role == 2u) {
      let wide = o.radius * 1.6 + 260.; let x = r / wide;
      if (x > 3.) { continue; }
      let near = exp(-x * x * 1.6) * o.presence;
      let turn = near * P.swirl * (1.5 + .5 * sin(W.time * .7));
      twist += turn; p += turned(d, -turn) - d;
      let arm = 3. * atan2(d.y, d.x) + 9. * log(x + .12) - W.time * (2.2 + 2. * W.level);
      g += (u * 9. / (x + .12) + vec2f(-u.y, u.x) * 3. / max(x, .1)) * .030 * cos(arm) * near * smoothstep(0., .25, x) * P.swirl;
      g += u * 1.1 * x * exp(-x * x * 5.) * o.presence * P.swirl;                              // the dip in the middle
    }
  }

  // the strongest magnet here owns the spikes; all of them raise the surface
  var best = Magnet(me.a.xy, me.a.zw, 860. * P.reach, W.time * .025);
  var d = p - best.pos; var most = 1. - length(d) / best.reach; var second = -1.;
  g -= d / best.reach * .55 * exp(-dot(d, d) / (best.reach * best.reach) * 2.2);
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k];
    if (o.role != 0u) { continue; }
    let reach = (o.radius * 1.9 + 300.) * P.reach * (.2 + .8 * o.presence);
    let e = p - o.pos; let x = 1. - length(e) / reach;
    g -= e / reach * .55 * exp(-dot(e, e) / (reach * reach) * 2.2) * o.presence;
    if (x > most) { second = most; most = x; best = Magnet(o.pos, o.vel, reach, f32(k) * 1.3 - W.time * .03); } else { second = max(second, x); }
  }

  // slow swell, and a ring that runs out from the drifting magnet on each snare
  let w = p * .0031; let t = W.time;
  g += P.waves * (.5 + .6 * W.energy) * .030 * vec2f(cos(w.x * 1.3 + .8 * sin(w.y + t * .23) + t * .31) + .5 * cos(w.x * 2.1 + w.y * 1.7 - t * .43),
                                                    cos(w.y * 1.5 + .9 * sin(w.x * .8 - t * .19) - t * .27) + .5 * cos(w.x * 2.1 + w.y * 1.7 - t * .43));
  let away = p - me.a.xy; let ar = max(length(away), 1.);
  let wave = (ar - 200. - W.snareAge * 1900.) / 95.;
  g += away / ar * P.ripple * .30 * sin(wave * 2.2) * exp(-wave * wave * .35) * exp(-W.snareAge * 1.5);

  // spikes
  var top = 0.; var tall = 0.; var slope = vec2f(0.); var glint = 0.;
  let size = P.spacing; let rings = best.reach / size;
  let here = calm * smoothstep(.01, .18, most - second) * P.height;
  if (most > -.12 && here > .001) {
    d = p - best.pos;
    let view = (p0 - middle) / 3400.;              // things rise towards an eye above the middle
    let tilt = view + (d / best.reach * .48 * P.lean - best.vel * .00025);
    let guess = 370. * ringHeight(length(d) / best.reach) * here;
    tall = guess;                                  // so gaps between spikes are dark too
    // round rings outside, the hexagonal lattice inside
    let q = turned(d - tilt * guess * .5, -best.turn) / size;
    let hex = q * length(q) / max(hexRing(q), .001);
    let row = hex.y / .8660; let col = hex.x - row * .5;
    var a = round(col); var b = round(row); let c = round(-col - row);
    let da = abs(a - col); let db = abs(b - row); let dc = abs(c + col + row);
    if (da > db && da > dc) { a = -b - c; } else if (db > dc) { b = -a - c; }
    for (var k = 0; k < 7; k++) {
      let cell = vec2f(a, b) + array(vec2f(0., 0.), vec2f(1., 0.), vec2f(0., 1.), vec2f(-1., 1.), vec2f(-1., 0.), vec2f(0., -1.), vec2f(1., -1.))[k];
      let at = vec2f(cell.x + cell.y * .5, cell.y * .8660); let ring = hexRing(at);
      let seed = u32(i32(cell.x) * 71 + i32(cell.y) * 1013 + 40000);
      let foot = turned(at * ring / max(length(at), .001), best.turn) * size;
      let high = 370. * ringHeight(ring / rings) * here * (.9 + .2 * rand(seed));
      if (high < .5) { continue; }
      let wide = size * .64; let leans = tilt * high;
      // a cone whose axis leans: x is 0 at the tip and 1 at the foot
      let tip = d - foot - leans; let along = dot(tip, leans); let tt = dot(tip, tip);
      let root = along * along + tt * (wide * wide - dot(leans, leans));
      let under = -along + sqrt(max(root, 0.));
      if (root < 0. || under <= 0.) { continue; }
      let x = tt / under; if (x >= 1.) { continue; }
      let blunt = .055; let xr = sqrt(x * x + blunt * blunt) - blunt;
      let z = high * pow(1. - xr, 2.3);
      let e = (tip + leans * x) / max(wide * x, .001);
      let gz = -high * 2.3 * pow(1. - xr, 1.3) * x / (xr + blunt) * e / max(wide - dot(e, leans), wide * .08);
      // the fluid is round where two spikes meet
      let m = clamp(.5 + .5 * (z - top) / 7., 0., 1.);
      top = mix(top, z, m) + 7. * m * (1. - m); slope = mix(slope, gz, m); tall = mix(tall, high, m);
      if (rand(seed + 7919u * u32(me.b.y)) > .74) {
        let s = abs(tip) / 46.;
        glint += (smoothstep(.22, .05, length(s)) + .8 * exp(-s.x * 5. - s.y * 45.) + .8 * exp(-s.y * 5. - s.x * 45.)) * smoothstep(30., 110., high);
      }
    }
  }
  g += slope;
  g = turned(g, twist);

  // black metal: the slope picks the part of the room it mirrors
  let lit = 1. / sqrt(1. + dot(g, g));
  let m = -g * lit + (p0 - middle) / 6200.;
  let soft = clamp(length(fwidth(m)) * .6, .00004, .5);
  let deep = mix(1., smoothstep(-.05, .75, top / max(tall, 1.)), smoothstep(8., 70., tall));   // between spikes little light gets in
  var c = room(m, soft, .10 + .90 * deep) * (.75 + .25 * (1. - lit)) * smoothstep(.008, .045, lit);   // edge-on slopes would only sparkle
  c *= (1. - hole) * mix(1., .25 + tall / 130., smoothstep(0., 30., tall));   // tall spikes stand up into the light
  c += vec3f(.75, .85, 1.) * rim * (.5 + W.level) * P.lights;
  c += vec3f(1.6, 1.8, 2.) * glint * W.hat * P.glints;
  return c;
}`,
  layers: [],
};
