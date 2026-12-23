/** A map of raised hexagonal tiles, like the board of a strategy table. Land stands up in steps, and each object sends
 *  waves of its own colour from tile to tile. Where the waves of two objects meet, the tiles take turns. */
import { makeMap } from './map-land.ts';

export const hexMap = makeMap({
  name: 'hex map',
  look: { glow: 0.24, saturation: 1.2 },
  start: { land: 1.15 },
  params: {
    waves: { value: 1, min: 0, max: 3,
      from: 'beat, and circles', about: 'Brightness of the waves that run from tile to tile, one on every fourth beat, in the colour of their object.' },
    lift: { value: 1, min: 0, max: 3,
      from: 'waves and kick', about: 'How far tiles jump up when a wave passes or a kick hits.' },
    height: { value: 1, min: 0, max: 2.5,
      from: 'nothing: a fixed setting', about: 'How high the land stands above the sea.' },
    sides: { value: 1, min: 0, max: 3,
      from: 'nothing: a fixed setting', about: 'Brightness of the sides of raised tiles.' },
    tops: { value: 1, min: 0, max: 3,
      from: 'nothing: a fixed setting', about: 'Brightness of the tops of the tiles on land.' },
    sea: { value: 1, min: 0, max: 4,
      from: 'bass', about: 'Brightness of the outlines of sea tiles. Bass makes them glow.' },
    notes: { value: 1, min: 0, max: 3,
      from: 'notes', about: 'Brightness of the tiles that notes light, a few for each note, in its colour, at random places.' },
    sparks: { value: 1, min: 0, max: 3,
      from: 'snare and hi-hat', about: 'Brightness of the single tiles that flash, at random places.' },
  },
  wgsl: /* wgsl */ `
const SIZE = 46.;                        // from the middle of a tile to a corner
const ACROSS = vec2f(79.674, 69.);       // from one tile to the next
fn tileAt(p: vec2f) -> vec2f {           // the middle of the tile below a point
  let a = (floor(p / vec2f(ACROSS.x, ACROSS.y * 2.)) + .5) * vec2f(ACROSS.x, ACROSS.y * 2.);
  let q = p - vec2f(ACROSS.x * .5, ACROSS.y); let b = (floor(q / vec2f(ACROSS.x, ACROSS.y * 2.)) + .5) * vec2f(ACROSS.x, ACROSS.y * 2.) + vec2f(ACROSS.x * .5, ACROSS.y);
  let da = p - a; let db = p - b; return select(b, a, dot(da, da) < dot(db, db));
}
fn rim(d: vec2f) -> f32 { let q = abs(d); return max(q.x, q.x * .5 + q.y * .8660) - ACROSS.x * .5; }     // below 0 inside
struct Tile { up: f32, h: f32, wave: vec3f, tone: vec3f }
fn tile(m: vec2f) -> Tile {
  let d = dyeAt(m); let r = hills(m * .0021 + 5.).x + .5 * hills(m * .0047 + 22.).x;
  let h = d.a * .98 - .27 + .16 * (P.islands - .5) + r * (.15 + .20 * clamp(d.a, 0., 1.)) * P.rugged - P.tide * .05 * W.bass;
  var wave = vec3f(0.); var up = max(ceil(h * 7.), 0.) * 17. * P.height; let sure = min(length(d.rg), 1.) * step(0., h);
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; let far = distance(m, o.pos); let x = far / 1250. - W.beats * .25 + f32(k) * .37;
    let on = exp(-pow((fract(x) - .5) / .06, 2.)) * exp(-far / 1050.) * o.presence * (.5 + 1. * band((k * 3u + 1u) % 16u));
    let kick = exp(-pow((far - W.kickAge * 1500.) / 110., 2.)) * exp(-W.kickAge * 1.7) * exp(-far / 1300.) * o.presence;
    wave += neon(o.hue) * (on + kick * 1.2); up += (on * 13. + kick * 34.) * P.lift;
  }
  return Tile(up, h, wave, mix(vec3f(.05, .28, .34), neon(fract(atan2(d.g, d.r) / 6.28318 + 1.)), sure));
}
fn picture(p: vec2f) -> vec3f {
  var c = vec3f(.0005, .0010, .0018);
  // tiles further down the screen stand in front, so look there first
  for (var j = 5; j >= 0; j--) {
    let foot = tileAt(p + vec2f(0., f32(j) * 34.5));
    // too low to reach up here
    if (foot.y - p.y - SIZE > (max(dyeAt(foot).a, 0.) * 8.8 + 3. * P.rugged + P.islands) * 17. * P.height + 47. * P.lift) { continue; }
    let t = tile(foot); let d = p - foot + vec2f(0., t.up); let edge = rim(d);
    let below = clamp(d.y, 0., t.up); let side = rim(d - vec2f(0., below));
    if (edge > 0. && side > 0.) { continue; }
    let n = hash(u32(foot.x) * 7919u + u32(foot.y) * 104729u); let land = step(0., t.h); let high = clamp(t.h, 0., 1.);
    if (edge <= 0.) {
      let line_ = smoothstep(-6.4, -4.8, edge) * smoothstep(-1.2, -2.6, edge); let k = n % 36u; let on = step(rand(n + 5u), .5) * smoothstep(.12, .7, note(12u + k));
      let struck = u32(max(W.time - W.snareAge, 0.) * 7. + .5); let tick = u32(max(W.time - W.hatAge, 0.) * 7. + .5);
      let spark = step(rand(n + struck * 131u), .05) * W.snare + step(rand(n + tick * 17u), .02) * W.hat;
      c = t.tone * (.004 + land * (.030 + .10 * high) * P.tops) * (1. - .35 * d.y / SIZE) + vec3f(.0005, .001, .0018);
      c += t.tone * line_ * mix((.035 + .16 * W.bass * W.bass) * P.sea, .30 + .45 * high, land) + t.wave * (.05 + .95 * line_ + .10 * smoothstep(-34., -6., edge)) * P.waves;
      let inner = smoothstep(-13., -15., edge); c += (neon(pitchHue(k % 12u)) + .05) * on * inner * .55 * P.notes + vec3f(.8, .95, 1.) * spark * inner * .8 * P.sparks;
    } else {
      let face = select(.55, 1., d.x > 0.);
      c = (t.tone * .055 + t.wave * .12) * face * P.sides * exp(-below / 70.) + (t.tone + t.wave) * .10 * smoothstep(3., 1., below);
    }
    break;
  }
  for (var k = 0u; k < W.objectCount; k++) { let o = W.objects[k]; let q = rim((p - o.pos) * .62) + ACROSS.x * .5 - (o.radius * 1.15 + 26.) * .62; c += (neon(o.hue) + .08) * o.presence * line(q, 2.2) * (.45 + .9 * W.hit); }
  return c;
}`,
});
