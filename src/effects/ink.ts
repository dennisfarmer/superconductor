/** Glowing ink in black water. Each part of the music drips its own ink: kicks burst into rings,
 *  snares shoot out jets that curl into mushrooms, hats pop small drops, and every sounding note
 *  draws a thin stream in the colour of its pitch. Bass turns the whole pool. */
import type { FluidEffect } from '../engine/effect.ts';

export const ink: FluidEffect = {
  kind: 'fluid',
  name: 'ink',
  roles: ['kick', 'snare', 'hats', 'melody'],
  inside: { times: 1, add: 12 },
  look: { glow: 0.3, saturation: 1.35 },
  params: {
    fade: { value: 0.5, min: 0.05, max: 2,
      from: 'nothing: a fixed setting', about: 'How quickly ink disappears. Higher is faster.' },
    curl: { value: 0.8, min: 0, max: 4,
      from: 'nothing: a fixed setting', about: 'How strongly the water curls into small whirls.' },
    burst: { value: 1, min: 0, max: 2.5,
      from: 'kick', about: 'How hard a kick pushes its red ring of ink outward.' },
    jets: { value: 1, min: 0, max: 2.5,
      from: 'snare and hi-hat', about: 'How hard snares shoot their three blue jets, and hi-hats their gold darts. The directions change at random.' },
    stream: { value: 1, min: 0, max: 3,
      from: 'notes', about: 'How much ink each note lets out, and how fast it flows.' },
    swirl: { value: 1, min: 0, max: 4,
      from: 'bass', about: 'How strongly bass turns the whole pool.' },
    line: { value: 3.5, min: 2, max: 12,
      from: 'nothing: a fixed setting', about: 'Thickness of the glowing lines.' },
    brightness: { value: 1, min: 0.2, max: 3,
      from: 'nothing: a fixed setting', about: 'Brightness of the ink.' },
  },
  wgsl: /* wgsl */ `
const KICK = 0u; const SNARE = 1u; const HATS = 2u; const MELODY = 3u;
const LOW = 12.; const NOTES = 36.;   // the melody is C3 to B5; lower notes are the bass

struct Dropper { pos: vec2f, radius: f32, on: f32, role: u32 }

// the objects, or four unseen droppers that wander when there are none
fn droppers() -> u32 { return select(W.objectCount, 4u, W.objectCount == 0u); }
fn dropper(k: u32) -> Dropper {
  if (W.objectCount > 0u) { let o = W.objects[k]; return Dropper(o.pos, o.radius, o.presence, o.role); }
  let t = W.time * .09 + f32(k) * 1.7;
  var at = vec2f(.5 + .3 * sin(t * 1.3), .5 + .24 * cos(t));
  if (k == KICK) { at = vec2f(.34 + .1 * sin(t), .52 + .16 * cos(t * 1.4)); }
  if (k == SNARE) { at = vec2f(.67 + .1 * cos(t * 1.2), .47 + .17 * sin(t)); }
  return Dropper(at * W.size, 46., 1., k);
}

fn dir(a: f32) -> vec2f { return vec2f(cos(a), sin(a)); }
fn dot_(x: f32) -> f32 { return exp(-x * x); }
// uneven ink, which the water then draws out into threads
fn threads(d: vec2f) -> f32 {
  let a = atan2(d.y, d.x); let r = length(d);
  return .35 + .4 * (1. + sin(a * 13. + r * .09)) * (.6 + .4 * sin(a * 31. - r * .16));
}
fn hue(h: f32) -> vec3f { return .5 + .5 * cos(6.2832 * (h - vec3f(0., .333, .667))); }

// the nozzle of the note nearest to p: where it is, which way it points and how loud it is
struct Nozzle { pos: vec2f, way: vec2f, loud: f32, pitch: f32 }
fn nozzle(p: vec2f, o: Dropper) -> Nozzle {
  var n = Nozzle(o.pos, vec2f(0.), 0., 0.);
  if (W.objectCount > 0u) {   // round the object, low notes to high
    let d = p - o.pos;
    n.pitch = min(floor(fract(atan2(d.y, d.x) / 6.2832 + .25) * NOTES), NOTES - 1.);
    n.way = dir(((n.pitch + .5) / NOTES - .25) * 6.2832);
    n.pos = o.pos + n.way * (o.radius + 16.);
  } else {                    // across the pool, low notes on the left
    n.pitch = clamp(floor((p.x / W.size.x - .1) / .8 * NOTES), 0., NOTES - 1.);
    let x = (n.pitch + .5) / NOTES;
    n.pos = vec2f(.1 + .8 * x, .5 + .3 * sin(x * 5. + W.time * .17)) * W.size;
    n.way = vec2f(0., select(-1., 1., u32(n.pitch) % 2u == 0u));
  }
  n.loud = smoothstep(.04, .35, note(u32(LOW + n.pitch))) * o.on;
  return n;
}

// where the last hat's drops land: somewhere new each time
fn hatDrop(o: Dropper, i: u32) -> vec2f {
  let hit = W.time - W.hatAge;
  return o.pos + dir(hit * 37. + f32(i) * 2.1) * (o.radius + 30. + 40. * fract(hit * 3.7 + f32(i) * .38));
}

fn stir(p: vec2f, v: vec2f) -> vec2f {
  // the bass turns the pool as two slow wheels; without sound the water comes to rest
  let q = (p / W.size - .5) * vec2f(3.1416, 3.1416);
  let wheel = vec2f(-cos(q.x) * sin(2. * q.y + .6 * sin(W.time * .1)), sin(q.x * 2.) * cos(q.y));
  var f = wheel * P.swirl * 600. * W.bass * W.bass - v * mix(2.5, .9, smoothstep(.1, .5, W.level));
  for (var k = 0u; k < droppers(); k++) {
    let o = dropper(k);
    let d = p - o.pos;
    let r = max(length(d), 1.);
    if (r > o.radius + 500.) { if (o.role != MELODY || W.objectCount > 0u) { continue; } }
    let n = d / r;
    let out_ = r - o.radius;
    let a = atan2(d.y, d.x);
    if (o.role == KICK) {
      // uneven all round, so the ring breaks into fingers
      f += n * cos(a * 7. + (W.time - W.kickAge) * 3.) * dot_((out_ - 40.) / 45.) * W.kick * 9000. * P.burst * o.on;
    } else if (o.role == SNARE) {
      let turn = (W.time - W.snareAge) * 2.3;
      let side = cos((a - turn) * 1.5);
      f += n * pow(side * side, 24.) * dot_((out_ - 50.) / 70.) * W.snare * 42000. * P.jets * o.on;
    } else if (o.role == HATS) {
      for (var i = 0u; i < 4u; i++) {
        let at = hatDrop(o, i);
        f += normalize(at - o.pos) * dot_(distance(p, at) / 24.) * W.hat * 26000. * P.jets * o.on;
      }
    } else {
      let z = nozzle(p, o);
      f += z.way * dot_(distance(p, z.pos + z.way * 20.) / 60.) * z.loud * 7500. * P.stream;
    }
  }
  return f;
}

fn drip(p: vec2f) -> vec4f {
  var c = vec4f(0.);
  for (var k = 0u; k < droppers(); k++) {
    let o = dropper(k);
    let d = p - o.pos;
    let r = max(length(d), 1.);
    if (r > o.radius + 400.) { if (o.role != MELODY || W.objectCount > 0u) { continue; } }
    let out_ = r - o.radius;
    if (o.role == KICK) {
      // a short ring of ink, then clear water behind it that drives it outward
      let size = W.kick * exp(6. * min(W.kickAge, 1.)) * o.on;
      let share = min(1., 120. / (o.radius + 44.));   // a big object has a long rim, so less from each part
      c += vec4f(vec3f(1., .07, .10) * 55. * size * threads(d) * dot_((out_ - 32.) / 22.) * (1. - smoothstep(.03, .07, W.kickAge)),
                 80. * P.burst * size * share * dot_(max(out_ - 8., 0.) / 22.) * (1. - smoothstep(.12, .24, W.kickAge)));
    } else if (o.role == SNARE) {
      let turn = (W.time - W.snareAge) * 2.3;
      let side = cos((atan2(d.y, d.x) - turn) * 1.5);
      c += vec4f(vec3f(.05, .45, 1.) * 45. * W.snare * o.on * threads(d) * pow(side * side, 16.) * dot_((out_ - 30.) / 26.) * (1. - smoothstep(.06, .14, W.snareAge)), 0.);
    } else if (o.role == HATS) {
      for (var i = 0u; i < 4u; i++) {
        c += vec4f(vec3f(1., .76, .10) * 60. * W.hat * o.on * dot_(distance(p, hatDrop(o, i)) / 10.) * (1. - smoothstep(.04, .09, W.hatAge)), 0.);
      }
    } else {
      let z = nozzle(p, o);
      c += vec4f(hue((z.pitch % 12.) / 12.) * 22. * z.loud * P.stream * dot_(distance(p, z.pos) / 11.), 0.);
    }
  }
  return c;
}

fn look(p: vec2f, dye: vec4f, slope: vec2f, v: vec2f) -> vec3f {
  let h = dye.a;
  let steep = length(slope);
  // the strongest colour wins where inks meet, so they stay jewels and never turn grey
  let c = pow(dye.rgb / max(max(dye.r, dye.g), max(dye.b, 1e-4)), vec3f(2.4));
  let hot = c + vec3f(.03, .26, .08);
  let there = smoothstep(.02, .05, h);
  // a crisp line of even width where the ink starts
  let line = dot_((h - .035) / max(steep * P.line, .001)) * smoothstep(.0002, .004, steep);
  // inside, light only where the thickness changes: folds and threads shine, flat ink stays dark
  let fold = steep / (h + .06);
  let silk = there * pow(smoothstep(.002, .075, fold), 1.4);
  let n = normalize(vec3f(-slope * 22., 1.));
  let gloss = pow(max(dot(n, normalize(vec3f(-.45, -.6, .66))), 0.), 50.) * smoothstep(.12, .4, h);
  let light = c * (line * .6 + there * .012) + mix(c, hot, smoothstep(.3, 2.5, h)) * silk * (.2 + .5 * smoothstep(.03, .6, h)) + mix(hot, vec3f(1.), .5) * gloss * .7;
  return light * P.brightness + vec3f(.0003, .0004, .0009);
}`,
};
