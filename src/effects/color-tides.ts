/** A sea chart in which every object sends out waves of its own colour, one for each beat. They bend with the depth
 *  of the water, cross each other in woven patterns, and light up the hills when they run ashore. */
import { makeMap } from './map-land.ts';

export const colorTides = makeMap({
  name: 'color tides',
  look: { glow: 0.3, saturation: 1.25 },
  params: {
    waves: { value: 1, min: 0, max: 3,
      from: 'beat, and circles', about: 'Brightness of the waves. Each object sends out one in its own colour on every beat.' },
    spacing: { value: 1.45, min: 0.4, max: 3,
      from: 'nothing: a fixed setting', about: 'Distance between one wave and the next. They also run faster when it is larger.' },
    reach: { value: 0.75, min: 0.2, max: 3,
      from: 'nothing: a fixed setting', about: 'How far waves run before they fade.' },
    bend: { value: 0.55, min: 0, max: 3,
      from: 'nothing: random', about: 'How much the sea floor bends the waves. At 0 they are perfect circles.' },
    swell: { value: 1, min: 0, max: 3,
      from: 'kick', about: 'Brightness of the broad surge each object sends out on a kick.' },
    ashore: { value: 1, min: 0, max: 3,
      from: 'waves', about: 'How strongly waves light the contour lines when they pass over land.' },
    contours: { value: 1, min: 0, max: 3,
      from: 'notes', about: 'Brightness of the contour lines on land. They have the colour of the object that raised it; notes light the line of their height.' },
    foam: { value: 1, min: 0, max: 3,
      from: 'snare and hi-hat', about: 'Brightness of the broken lines of surf along the coasts.' },
  },
  wgsl: /* wgsl */ `
fn picture(p: vec2f) -> vec3f {
  let g = ground(p); let coast = shore(g); let land = smoothstep(-1.5, 1.5, coast); let own = mix(vec3f(.10, .35, .42), neon(g.owner), g.sure);
  var c = mix(vec3f(.0006, .0016, .0036), own * (.010 + .030 * clamp(g.h, 0., 1.)) + .0008, land);
  let fine = heights(g, .06, 2.6); let n = clamp(i32(round(g.h / .06)) + 18, 12, 47); let sung = smoothstep(.12, .7, note(u32(n)));
  c += own * fine * mix(.018, .20, land) * P.contours + (own + .12) * fine * sung * land * 1.1 * P.contours;
  let far = 150. * P.spacing;
  // the floor of the sea delays the waves unevenly, more in shallow water
  let late = (hills(p * .0016 + 40.).x * 210. + hills(p * .0041 + 9.).x * 60. + clamp(g.h + .35, 0., 1.2) * 260.) * P.bend;
  var crossing = 0.;
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; let d = p - o.pos; let r = max(length(d), 1.);
    // waves pile up in front of a moving object
    let ahead = dot(d, o.vel) / r * .12 * exp(-r / 900.);
    let way = r + late * smoothstep(0., 500., r) - ahead * 3.; let fades = exp(-r / (1150. * P.reach)) * o.presence; let tone = neon(o.hue);
    let x = way / far - W.beats; let turn = floor(x + .5); let off = (x - turn) * far;
    let strong = .45 + 1.1 * band((k * 3u + 1u) % 16u);
    let crest = exp(-off * off / 7.) + .30 * exp(-pow((off + 15.) / 2.1, 2.)) + .12 * exp(-abs(off) / 13.);
    let every4 = select(1., 1.8, (i32(turn) % 4 + 4) % 4 == 0);
    let light = crest * fades * strong * every4 * P.waves;
    let surge = way - W.kickAge * 1150.; let wide = exp(-surge * surge / 24000.) * exp(-W.kickAge * 1.6) * fades;
    c += tone * light * mix(.75, .10, land) + tone * wide * (.09 + .9 * fine) * P.swell * mix(1., 1.4, land);
    // on land only the contour lines carry the wave
    c += (tone + .08) * fine * land * exp(-off * off / 900.) * fades * strong * 1.5 * P.ashore;
    crossing += light;
  }
  c += vec3f(1.) * pow(max(crossing - 1.1, 0.), 2.) * .25 * (1. - land);
  // surf: lines that follow the coast and come in
  let tick = u32(max(W.time - W.hatAge, 0.) * 7. + .5); let part = rand(u32((p.x + p.y) / 46.) * 31u + u32((p.x - p.y + 4000.) / 46.) * 977u + tick * 7u);
  let surf = line(fract(coast / 34. + W.time * .35) * 34. - 17., 2.6) * smoothstep(-105., -8., coast) * step(coast, 0.);
  c += (own + .25) * surf * (.05 + (W.snare + .8 * W.hat) * step(part, .5)) * .8 * P.foam;
  c += (own * .9 + .12) * smoothstep(4.4, 2.2, abs(coast)) * (.55 + .5 * W.hit);
  return c;
}`,
});
