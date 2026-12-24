/** Ink whose colours follow the harmony and flow into each other, floating at three heights in deep
 *  black water. The parts keep their shapes from `ink`: kicks push rings out, snares shoot jets, hats
 *  throw darts, notes draw streams, and bass turns the pool.
 *
 *  The dye doesn't hold colour, because mixed colours turn grey. It holds hue as a direction: red and
 *  green are its x and y, blue and alpha the amount of ink. `look` turns that into clean colour. */
import type { FluidEffect } from '../engine/effect.ts';

/** Where the hues come from. `chord`: one for all, chosen by the music. `object`: each object its own. */
export type Hues = 'chord' | 'object';

export const CHORD_HUE = /* wgsl */ `// the hue of the chord that sounds, 0-1. Notes a fifth apart are neighbours, so the notes of a chord
// agree on a direction; doubling it makes chord changes easy to see
fn chordHue() -> f32 {
  let x = dot(W.harmony[0], vec4f(1., -.866, .5, 0.)) + dot(W.harmony[1], vec4f(-.5, .866, -1., .866)) + dot(W.harmony[2], vec4f(-.5, 0., .5, -.866));
  let y = dot(W.harmony[0], vec4f(0., -.5, .866, -1.)) + dot(W.harmony[1], vec4f(.866, -.5, 0., .5)) + dot(W.harmony[2], vec4f(-.866, 1., -.866, .5));
  return atan2(y, x + .02) / TAU * 2. + .52;
}
`;
export const PURE = /* wgsl */ `fn pure(h: f32) -> vec3f {
  let c = clamp(abs(fract(h - vec3f(0., .333, .667)) * 6. - 3.) - 1., vec3f(0.), vec3f(1.));
  // blue looks dark and green bright, so even them out a little
  return c * c * vec3f(1., .72, 1.) + vec3f(0., .10, .02) * c.b;
}
`;

/** Everything except `look`. `deep-ink` and `object-ink` use it too. */
export const colorInkWgsl = (hues: Hues) => /* wgsl */ `
const ALL = 0u; const KICK = 1u; const SNARE = 2u; const HATS = 3u; const MELODY = 4u; const PRISM = 5u; const SINK = 6u;
// how sure the ink is of its hue, and how far parts of the music stray from it
const SURE = ${hues === 'chord' ? '.5' : '1.'}; const STRAY = ${hues === 'chord' ? '1.' : '.12'};
const TAU = 6.2832;
const LOW = 12.; const NOTES = 36.;   // the melody is C3 to B5; lower notes are the bass
const LIGHT = vec2f(-.55, -.83);      // where the light comes from: up and to the left

struct Dropper { pos: vec2f, radius: f32, on: f32, role: u32, hue: f32 }

// the objects, or four unseen droppers that wander when there are none
fn droppers() -> u32 { return select(W.objectCount, 4u, W.objectCount == 0u); }
fn dropper(k: u32) -> Dropper {
  if (W.objectCount > 0u) { let o = W.objects[k]; return Dropper(o.pos, o.radius, o.presence, o.role, o.hue); }
  let t = W.time * .09 + f32(k) * 1.7;
  var at = vec2f(.5 + .3 * sin(t * 1.3), .5 + .24 * cos(t));
  if (k == 0u) { at = vec2f(.36 + .1 * sin(t), .52 + .16 * cos(t * 1.4)); }
  if (k == 1u) { at = vec2f(.67 + .1 * cos(t * 1.2), .47 + .17 * sin(t)); }
  return Dropper(at * W.size, 46., 1., k + 1u, f32(k) * .25);
}
fn plays(o: Dropper, part: u32) -> bool { return o.role == part || o.role == ALL; }

fn dir(a: f32) -> vec2f { return vec2f(cos(a), sin(a)); }
fn dot_(x: f32) -> f32 { return exp(-x * x); }
// uneven ink, which the water then draws out into threads
fn threads(d: vec2f) -> f32 {
  let a = atan2(d.y, d.x); let r = length(d);
  return .35 + .4 * (1. + sin(a * 13. + r * .09)) * (.6 + .4 * sin(a * 31. - r * .16));
}

${CHORD_HUE}// ink of one hue. The surer it is, the less a chord change recolours it
fn inkOf(h: f32, sure: f32, amount: f32) -> vec3f { return vec3f(.5 + .5 * sure * dir(h * TAU), 1.) * amount; }

// the nozzle of the note nearest to p: where it is, which way it points and how loud it is
struct Nozzle { pos: vec2f, way: vec2f, loud: f32, pitch: f32 }
fn nozzle(p: vec2f, o: Dropper) -> Nozzle {
  var n = Nozzle(o.pos, vec2f(0.), 0., 0.);
  if (W.objectCount > 0u) {   // round the object, low notes to high
    let d = p - o.pos;
    n.pitch = min(floor(fract(atan2(d.y, d.x) / TAU + .25) * NOTES), NOTES - 1.);
    n.way = dir(((n.pitch + .5) / NOTES - .25) * TAU);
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

// where the last hat's darts start: somewhere new each time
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
    if (r > o.radius + 500. && (o.role != MELODY || W.objectCount > 0u)) { continue; }
    let n = d / r;
    let out_ = r - o.radius;
    let a = atan2(d.y, d.x);
    if (plays(o, KICK)) {
      // uneven all round, so the ring breaks into fingers
      f += n * cos(a * 5. + (W.time - W.kickAge) * 3.) * dot_((out_ - 40.) / 45.) * W.kick * 9000. * P.burst * o.on;
    }
    if (plays(o, SNARE)) {
      let turn = (W.time - W.snareAge) * 2.3;
      let side = cos((a - turn) * 1.5);
      f += n * pow(side * side, 24.) * dot_((out_ - 50.) / 70.) * W.snare * 42000. * P.jets * o.on;
    }
    if (plays(o, HATS)) {
      for (var i = 0u; i < 4u; i++) {
        let at = hatDrop(o, i);
        f += normalize(at - o.pos) * dot_(distance(p, at) / 24.) * W.hat * 30000. * P.jets * o.on;
      }
    }
    if (plays(o, MELODY)) {
      let z = nozzle(p, o);
      f += z.way * dot_(distance(p, z.pos + z.way * 20.) / 60.) * z.loud * 7500. * P.stream;
    }
    if (o.role == SINK) {   // a whirlpool; drip() lets the water out in the middle
      f += (vec2f(-n.y, n.x) * 1500. - n * 200.) * exp(-max(out_, 0.) / 170.) * (.35 + W.energy) * o.on;
    }
  }
  return f;
}

fn drip(p: vec2f) -> vec4f {
  var c = vec4f(0.);
  for (var k = 0u; k < droppers(); k++) {
    let o = dropper(k); let hue = ${hues === 'chord' ? 'chordHue()' : 'o.hue'};
    let d = p - o.pos;
    let r = max(length(d), 1.);
    if (r > o.radius + 400. && (o.role != MELODY || W.objectCount > 0u)) { continue; }
    let out_ = r - o.radius;
    if (plays(o, KICK)) {
      // a short ring of ink, then clear water behind it that drives it outward
      let size = W.kick * exp(6. * min(W.kickAge, 1.)) * o.on;
      let share = min(1., 120. / (o.radius + 44.));   // a big object has a long rim, so less from each part
      c += vec4f(inkOf(hue, SURE, 55. * size * threads(d) * dot_((out_ - 32.) / 22.) * (1. - smoothstep(.03, .07, W.kickAge))),
                 80. * P.burst * size * share * dot_(max(out_ - 8., 0.) / 22.) * (1. - smoothstep(.12, .24, W.kickAge)));
    }
    if (plays(o, SNARE)) {
      let turn = (W.time - W.snareAge) * 2.3;
      let side = cos((atan2(d.y, d.x) - turn) * 1.5);
      c += vec4f(inkOf(hue + .09 * STRAY, SURE, 45. * W.snare * o.on * threads(d) * pow(side * side, 16.) * dot_((out_ - 30.) / 26.) * (1. - smoothstep(.06, .14, W.snareAge))), 0.);
    }
    if (plays(o, HATS)) {   // the contrasting colour
      for (var i = 0u; i < 4u; i++) {
        c += vec4f(inkOf(hue + .47 * STRAY, 1., 60. * W.hat * o.on * dot_(distance(p, hatDrop(o, i)) / 10.) * (1. - smoothstep(.04, .09, W.hatAge))), 0.);
      }
    }
    if (plays(o, MELODY)) {   // low notes on one side of the chord's hue, high ones on the other
      let z = nozzle(p, o);
      c += vec4f(inkOf(hue + .22 * STRAY * (z.pitch / NOTES - .5), SURE, 22. * z.loud * P.stream * dot_(distance(p, z.pos) / 11.)), 0.);
    }
    if (o.role == PRISM) {   // dyes the ink that passes, another hue in every direction
      let side = floor(fract(atan2(d.y, d.x) / TAU) * 6.);
      let there = dyeAt(p).a;   // less where it is thick already, or it would keep growing
      c += vec4f(inkOf(hue + side / 6., 1., smoothstep(.03, .15, there) * 3.5 * threads(d) * (1. - smoothstep(.4, 1.2, there)) * (1. - smoothstep(20., 130., out_)) * o.on), 0.);
    }
    if (o.role == SINK) { c.a -= 9. * dot_(max(out_, 0.) / 30.) * o.on; }
  }
  return c;
}

${PURE}
// colour of ink: its own hue, pulled towards the chord, shifted along a film like oil on water
const ACCENT = ${hues === 'chord' ? '1.' : '0.'}; const NEAR = ${hues === 'chord' ? '.10' : '.05'};
// turns all hues together, slowly, and leans a little with the chord
fn wheel() -> f32 { return W.time * .012 * P.colorSpeed + .05 * sin(chordHue() * TAU); }
var<private> calmHue: f32 = 0.;
var<private> calm: f32 = 0.;   // 0-1: how much look() wants every colour to agree with the chord here
fn colorOf(dye: vec4f, film: f32, slow: f32) -> vec3f {
  let range = P.colorRange * (1. - .9 * calm);
  let own = dye.rg / max(dye.b, 1e-4) * 2. - 1.;
${hues === 'chord' ? `  let to = own * (1. - .8 * calm) + dir((chordHue() + calmHue) * TAU) * (P.recolor + calm * 1.5);
  let h = atan2(to.y, to.x + 1e-4) / TAU;` : `  // every hue keeps its distance from the others while all of them turn together
  let to = own * (1. - .75 * calm) + dir(calmHue * TAU) * calm * .75;
  let h = atan2(to.y, to.x + 1e-4) / TAU + wheel();`}
  let wave = sin(film);
  // a few neighbouring hues, and now and then a stretch of the opposite one, with a dark edge between
  let other = sin(slow);
  let accent = ACCENT * smoothstep(.87, .90, other) * min(range, 1.);
  let edge = 1. - .8 * ACCENT * dot_((other - .885) / .02) * min(range, 1.);
  return mix(pure(h + NEAR * range * wave), pure(h + .5), accent) * edge;
}

struct Sheet { light: vec3f, cover: f32 }
// ink at one height: round ribbons along the edges, lit from one side, and a dark film inside that
// hides what lies below
fn sheet(p: vec2f, dye: vec4f, slope: vec2f, from_: f32, width: f32, fill: f32) -> Sheet {
  let h = dye.a;
  let steep = length(slope);
  let up = slope / max(steep, 1e-5);          // towards thicker ink
  let there = smoothstep(from_ * .6, from_ * 1.4, h);
  let across = (h - from_) / max(steep * width, .001);   // -1 to 1 over the ribbon
  let ribbon = dot_(across) * smoothstep(.0002, .004, steep);
  let fold = steep / (h + .06);
  let silk = there * pow(smoothstep(.002, .075, fold), 1.4);
  let slow = dot(p, vec2f(.0021, .0016)) + sin(p.y * .003 - p.x * .0011) * 1.3 - W.time * .3 * P.colorSpeed;
  let tilt = dot(up, dir(W.time * .13 * P.colorSpeed));
  let thick = log(h + .02);
  let c = colorOf(dye, thick * 1.1 + tilt * .9 + slow * 1.7, slow + tilt * .3 + thick * .22);
  // a ribbon is a tube: its normal leans out on one side and in on the other
  let lean = dot(up, LIGHT) * clamp(across, -1.2, 1.2);
  let side = .55 + .6 * lean;
  let shine = pow(clamp(.5 + .62 * lean, 0., 1.), 9.) * ribbon;
  let lit = .55 - .45 * dot(up, LIGHT);
  let light = c * (ribbon * max(side, .06) * 1.5 + silk * lit * (.2 + .65 * smoothstep(.03, .6, h)) + there * lit * lit * fill * (.35 + exp(-(h - from_) * 5.))) + mix(c, vec3f(1.), .45) * shine * .55;
  return Sheet(light, clamp(max(there * .72, ribbon), 0., 1.));
}

// ink in a deeper layer, read there at four points: enough for its slope as well
fn deeper(p: vec2f, reach: f32, slope: ptr<function, vec2f>) -> vec4f {
  let a = dyeAt(p + vec2f(-reach, -reach)); let b = dyeAt(p + vec2f(reach, -reach));
  let c = dyeAt(p + vec2f(-reach, reach)); let d = dyeAt(p + vec2f(reach, reach));
  *slope = vec2f(b.a + d.a - a.a - c.a, c.a + d.a - a.a - b.a) / (4. * reach);
  return (a + b + c + d) * .25;
}
// a slope read in the middle layer, as seen from above
fn turn2(s: vec2f) -> vec2f { return vec2f(s.x * .77 + s.y * .64, s.y * .77 - s.x * .64); }
// 0 outside the pool, where the deeper layers have no ink
fn inside(p: vec2f) -> f32 { let room = min(p, W.size - p); return smoothstep(0., 260., min(room.x, room.y)); }

`;

export const colorInk: FluidEffect = {
  kind: 'fluid',
  name: 'color ink',
  // 'all' plays every part of the music, so one object is enough
  roles: ['all', 'kick', 'snare', 'hats', 'melody', 'prism', 'sink'],
  look: { glow: 0.22, saturation: 1.35 },
  params: {
    fade: { value: 0.42, min: 0.05, max: 2,
      from: 'nothing: a fixed setting', about: 'How quickly ink disappears. Higher is faster.' },
    curl: { value: 0.8, min: 0, max: 4,
      from: 'nothing: a fixed setting', about: 'How strongly the water curls into small whirls.' },
    burst: { value: 1, min: 0, max: 2.5,
      from: 'kick', about: 'How hard a kick pushes its ring of ink outward.' },
    jets: { value: 1, min: 0, max: 2.5,
      from: 'snare and hi-hat', about: 'How hard snares shoot their three jets, and hi-hats their darts. The directions change at random.' },
    stream: { value: 1, min: 0, max: 3,
      from: 'notes', about: 'How much ink each note lets out, and how fast it flows.' },
    swirl: { value: 1, min: 0, max: 4,
      from: 'bass', about: 'How strongly bass turns the whole pool.' },
    line: { value: 5, min: 2, max: 12,
      from: 'nothing: a fixed setting', about: 'Thickness of the glowing lines.' },
    depth: { value: 1, min: 0, max: 2.5,
      from: 'nothing: a fixed setting', about: 'Distance between the layers.' },
    bounce: { value: 0, min: 0, max: 2,
      from: 'kick', about: 'How far a kick shoves the deeper layers apart for a moment. 0 keeps them steady.' },
    shadow: { value: 0.85, min: 0, max: 1,
      from: 'nothing: a fixed setting', about: 'How dark the shadows are that upper ink throws on the ink below.' },
    colorSpeed: { value: 1, min: 0, max: 5,
      from: 'nothing: a fixed setting', about: 'How fast colours run along the threads.' },
    colorRange: { value: 1, min: 0, max: 2.5,
      from: 'chord', about: 'How far colours stray from the main one, which the chord chooses.' },
    recolor: { value: 0.85, min: 0, max: 2,
      from: 'chord', about: 'How much old ink changes to the new colour when the chord changes.' },
    brightness: { value: 1, min: 0.2, max: 3,
      from: 'loudness over time and build-up', about: 'Brightness of the ink. The top layer also dims in quiet music and brightens in a build-up.' },
  },
  wgsl: /* wgsl */ `${colorInkWgsl('chord')}
fn look(p: vec2f, dye: vec4f, slope: vec2f, v: vec2f) -> vec3f {
  let mid = W.size * .5;
  // the viewpoint drifts, and a kick pushes the layers apart for a moment
  let kick = min(W.kick * exp(6. * min(W.kickAge, 1.)), 1.) * W.kickAge * 38. * exp(-W.kickAge * 14.);
  let apart = P.depth * (1. + .5 * kick * P.bounce);
  let eye = vec2f(sin(W.time * .11), cos(W.time * .083)) * 90. * apart;
  let high = clamp(.35 + 1.1 * W.energy + .5 * W.build, 0., 1.);   // quiet ink sinks, a build lifts it

  let scale2 = 1. + .22 * apart; let scale3 = 1. + .45 * apart;
  // the deeper layers are turned and mirrored views of the same ink, so they don't look like copies
  let q2 = (p - mid + vec2f(150., 110.) * apart + eye) * scale2;
  let p2 = mid + vec2f(q2.x * .77 - q2.y * .64, q2.x * .64 + q2.y * .77);
  let q3 = (p - mid - vec2f(90., 60.) * apart + eye * 2.) * scale3;
  let p3 = mid + vec2f(-q3.x, q3.y);

  var s2: vec2f; var s3: vec2f;
  let d2 = deeper(p2, 2.5, &s2);
  let d3 = deeper(p3, 5., &s3);
  let near = sheet(p, dye, slope, .035, P.line, .014);
  let middle = sheet(p2, d2, turn2(s2), .06, P.line * scale2 * .8, .16);
  let far = sheet(p3, d3, vec2f(-s3.x, s3.y), .09, P.line * scale3, .35);

  // shadows fall away from the light, further on deeper layers
  let fall = LIGHT * 60. * apart;
  let shade2 = smoothstep(.02, .12, dyeAt(p + fall).a);
  let shade3 = max(smoothstep(.02, .16, dyeAt(p + fall * 2.).a), smoothstep(.06, .2, dyeAt(p2 + vec2f(fall.x * .77 - fall.y * .64, fall.x * .64 + fall.y * .77) * scale2).a));

  let on2 = inside(p2); let on3 = inside(p3);
  let blue = vec3f(.6, .8, 1.5);   // deep water takes the red away first
  var c = vec3f(.0003, .0005, .0012);
  c += far.light * blue * blue * .2 * on3 * (1. - P.shadow * shade3);
  c = c * (1. - middle.cover * .9 * on2) + middle.light * blue * .34 * on2 * (1. - P.shadow * shade2);
  var hole = 0.; var down = 0.;
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k];
    let out_ = distance(p, o.pos) - o.radius;
    hole = max(hole, o.presence * (1. - smoothstep(-6., 6., out_)));
    if (o.role == SINK) { down = max(down, o.presence * exp(-max(out_, 0.) / 170.)); }   // ink goes under here
  }
  c = c * (1. - near.cover) + near.light * mix(.35, 1., high) * mix(vec3f(1.), blue * blue * .3, down);
  return c * (1. - hole) * P.brightness;   // nothing shows through an object
}`,
};
