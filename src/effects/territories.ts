/** A strategic map: every object holds a territory, marked with a pattern and colour of its own. Each one grows with its
 *  part of the spectrum, so the borders push back and forth with the music, and they flash where a snare hits. */
import { makeMap } from './map-land.ts';

export const territories = makeMap({
  name: 'territories',
  look: { glow: 0.22, saturation: 1.2 },
  params: {
    power: { value: 1, min: 0, max: 4,
      from: 'the 16 bands', about: 'How far borders move when the part of the spectrum that belongs to an object gets louder.' },
    ragged: { value: 1, min: 0, max: 3,
      from: 'nothing: random', about: 'How crooked the borders are.' },
    reach: { value: 1, min: 0.3, max: 3,
      from: 'nothing: a fixed setting', about: 'How far from an object its territory can stretch.' },
    patterns: { value: 1, min: 0, max: 3,
      from: 'bass', about: 'Brightness of the hatching. Each object has one of six patterns.' },
    borders: { value: 1, min: 0, max: 3,
      from: 'beat', about: 'Brightness of the borders. Dashes march along them with the beat.' },
    clashes: { value: 1, min: 0, max: 3,
      from: 'snare', about: 'Brightness of the flashes along borders between two objects, at random places.' },
    fronts: { value: 1, min: 0, max: 3,
      from: 'kick', about: 'Brightness of the wave each object sends through its own territory on a kick. It stops at the border.' },
    contours: { value: 1, min: 0, max: 3,
      from: 'notes', about: 'Brightness of the contour lines. Notes light the line of their height.' },
  },
  wgsl: /* wgsl */ `
fn hatch(kind: u32, p: vec2f) -> f32 {
  let a = (p.x + p.y) * .7071; let b = (p.x - p.y) * .7071; let q = fract(p / 26.) - .5; let half = 1.7;
  switch (kind % 6u) {
    case 0u: { return smoothstep(half + .8, half - .6, abs(fract(a / 26.) - .5) * 26.); }
    case 1u: { return smoothstep(4.4, 3., length(q) * 26.); }
    case 2u: { return smoothstep(half + .8, half - .6, abs(fract(p.y / 22.) - .5) * 22.); }
    case 3u: { return smoothstep(half + .6, half - .6, min(abs(q.x), abs(q.y)) * 26.) * step(max(abs(q.x), abs(q.y)), .28); }
    case 4u: { return smoothstep(half + .8, half - .6, abs(fract(b / 26.) - .5) * 26.); }
    default: { let r = floor(p.y / 24.); let s = vec2f(fract(p.x / 40. + r * .5) - .5, fract(p.y / 24.) - .5) * vec2f(40., 24.); return smoothstep(half + .8, half - .6, abs(s.y - abs(s.x) * .5 + 4.)) * step(abs(s.x), 13.); }
  }
}
fn picture(p: vec2f) -> vec3f {
  let g = ground(p); let coast = shore(g); let land = smoothstep(-1.5, 1.5, coast);
  let bent = vec2f(hills(p * .0024 + 71.).x, hills(p * .0024 + 13.).x) * 150. * P.ragged + vec2f(hills(p * .0085).x, hills(p * .0085 + 31.).x) * 34. * P.ragged;
  // the nearest object holds the place; the gap to the second one is the distance to the border
  var first = 1e6; var second = 1e6; var who = 0u; var rival = 0u;
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; let far = length(p + bent - o.pos - o.vel * .06) - o.radius - (90. + 330. * pow(band((k * 3u + 1u) % 16u), 1.5)) * P.power + (1. - o.presence) * 1600.;
    if (far < first) { second = first; rival = who; first = far; who = k; } else if (far < second) { second = far; rival = k; }
  }
  var c = mix(vec3f(.0006, .0012, .0022), vec3f(.004, .008, .009) * (1. + 1.8 * clamp(g.h, 0., 1.)), land);
  let fine = heights(g, .07, 2.4); let sung = smoothstep(.12, .7, note(u32(clamp(i32(round(g.h / .07)) + 18, 12, 47))));
  var tone = vec3f(.12, .30, .34);
  if (W.objectCount > 0u) {
    let edge = 760. * P.reach - first; let gap = min((second - first) * .5, edge); let held = smoothstep(-1.5, 1.5, gap); let o = W.objects[who];
    tone = mix(tone, neon(o.hue), held); let r = length(p + bent - o.pos);
    // fill: strong on land, faint at sea, and brighter towards the border
    let rim = exp(-max(gap, 0.) / 46.);
    c += tone * held * (hatch(who, p) * mix(.035, .22, land) * (.7 + 1.2 * W.bass) * P.patterns + mix(.004, .013, land) + .035 * rim);
    let front = r - W.kickAge * 1500.; c += tone * held * exp(-front * front / 9000.) * exp(-W.kickAge * 1.8) * (.05 + .55 * hatch(who, p) + .4 * fine) * P.fronts;
    let against = step((second - first) * .5, edge); let along = dot(p, normalize(vec2f(1., .35))) + 60. * hills(p * .004).x;
    let dash = step(.38, fract(along / 54. - W.beats * .5));
    c += (tone + .10) * P.borders * (smoothstep(4.6, 2.8, abs(gap - 5.)) * .95 + smoothstep(2.6, 1.4, abs(gap - 21.)) * .5 * dash);
    let cell = u32(p.x / 130.) * 31u + u32(p.y / 130.) * 977u; let struck = u32(max(W.time - W.snareAge, 0.) * 7. + .5);
    c += (tone + neon(W.objects[rival].hue) + .5) * against * exp(-abs(gap) / 13.) * W.snare * step(rand(cell + struck * 131u), .34) * 1.1 * P.clashes;
    // the seat of each power: a ring of its own strength, open to the ground below
    for (var k = 0u; k < W.objectCount; k++) {
      let s = W.objects[k]; let d = p - s.pos; let q = length(d); let ring = s.radius * 1.25 + 26.; if (q > ring + 60.) { continue; }
      let a = fract(atan2(d.x, -d.y) / 6.28318); let strong = band((k * 3u + 1u) % 16u);
      c += (neon(s.hue) + .10) * s.presence * (line(q - ring, 2.6) * .55 + smoothstep(8., 6., abs(q - ring - 18.)) * step(a, strong) * step(.25, fract(a * 48.)) * .9);
    }
  }
  c += tone * fine * mix(.02, .16, land) * P.contours + (tone + .15) * fine * sung * land * .9 * P.contours;
  c += (tone * .8 + .10) * smoothstep(4., 2., abs(coast)) * .55;
  return c;
}`,
});
