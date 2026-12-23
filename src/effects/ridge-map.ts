/** The land measured in rows: every line is one profile through the ground, seen at a slant, and hides what lies
 *  behind it. Notes shake the rows of their height, and every kick is an earthquake that starts below the objects. */
import { makeMap } from './map-land.ts';

export const ridgeMap = makeMap({
  name: 'ridge map',
  look: { glow: 0.24, saturation: 1.2 },
  start: { rugged: 1.2, land: 1.25 },
  params: {
    height: { value: 1, min: 0, max: 2.2,
      from: 'nothing: a fixed setting', about: 'How high the land stands.' },
    quake: { value: 1, min: 0, max: 4,
      from: 'kick', about: 'How strongly a kick shakes the ground. The shock runs outward from every object.' },
    tremble: { value: 1, min: 0, max: 4,
      from: 'the 16 bands', about: 'How much the rows tremble: bass in the rows at the front, treble at the back.' },
    lines: { value: 1, min: 0, max: 3,
      from: 'nothing: a fixed setting', about: 'Brightness of the lines.' },
    glints: { value: 1, min: 0, max: 3,
      from: 'notes', about: 'Brightness of the lights that run along the rows, one row for each note.' },
    summits: { value: 1, min: 0, max: 3,
      from: 'snare', about: 'How brightly the summits flash on a snare.' },
    fill: { value: 1, min: 0, max: 4,
      from: 'nothing: a fixed setting', about: 'Brightness of the slopes between the lines.' },
  },
  wgsl: /* wgsl */ `
const APART = 40.; const TALLEST = 12;
struct Row { up: f32, land: f32 }
// how high row n stands at x, in TV pixels
fn row(n: f32, x: f32) -> Row {
  let p = vec2f(x, n * APART); let d = dyeAt(p); let r = hills(p * .0021 + 5.).x + .5 * hills(p * .0047 + 22.).x + .24 * sin(x * .031 + n * 1.3) * sin(x * .0173 - n * .7);
  let h = max(d.a * .98 - .22 + .16 * (P.islands - .5) + r * (.15 + .30 * clamp(d.a, 0., 1.)) * P.rugged - P.tide * .05 * W.bass, 0.);
  var up = h * 370. * P.height;
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; let far = distance(p, o.pos); let gap = (far - W.kickAge * 1500.) / 95.;
    up += o.presence * P.quake * 46. * exp(-gap * gap) * cos(gap * 4.) * exp(-W.kickAge * 1.9) * exp(-far / 1500.);
  }
  let loud = band(u32(clamp(15. - p.y / W.size.y * 15., 0., 15.)));
  up += P.tremble * loud * loud * (6. + 26. * min(h * 2., 1.)) * hills(vec2f(x * .021 + n * 7.7, W.time * 5.)).x;
  return Row(up, h);
}
fn picture(p: vec2f) -> vec3f {
  var c = vec3f(0.); let first = ceil(p.y / APART) + f32(TALLEST);
  // from the front row to the ones behind: the first that reaches above this pixel hides the rest
  for (var j = 0; j <= TALLEST + 1; j++) {
    let n = first - f32(j);
    // too low to reach up here, whatever the rest of the sum says
    if (n * APART - p.y > (max(dyeAt(vec2f(p.x, n * APART)).a, 0.) * 1.25 + .16 * P.rugged + .2 * P.islands) * 370. * P.height + 46. * P.quake * W.kick + 26. * P.tremble + 6.) { continue; }
    let here = row(n, p.x); let top = n * APART - here.up; let gap = p.y - top;
    if (gap < -4.) { continue; }
    var thin = 1.; if (gap < 16.) { let lean = (row(n, p.x + 4.).up - here.up) / 4.; thin = sqrt(1. + lean * lean); }
    let d = dyeAt(vec2f(p.x, n * APART)); let sure = min(length(d.rg), 1.) * smoothstep(0., .06, here.land); let own = mix(vec3f(.05, .30, .36), neon(fract(atan2(d.g, d.r) / 6.28318 + 1.)), sure);
    let high = clamp(here.land, 0., 1.); let l = smoothstep(2.9, 1.1, abs(gap) / thin);
    let sung = note(u32(clamp(47. - n * APART / W.size.y * 36., 12., 47.))); let speck = fract(p.x / 960. - W.beats * .25 + n * .37);
    let light = (.16 + .80 * smoothstep(0., .30, high)) * P.lines + smoothstep(.12, .7, sung) * (.25 + 1.8 * pow(speck, 10.)) * P.glints;
    c += (own * (1. - .45 * high) + vec3f(.62) * high * high) * l * light + vec3f(1., .95, .9) * l * smoothstep(.45, .8, high) * W.snare * 1.3 * P.summits;
    if (gap >= 0.) { c += own * .030 * P.fill * high * exp(-gap / 60.) * (1. - l); break; }
  }
  for (var k = 0u; k < W.objectCount; k++) {
    // a base point, and a mast that shows how far the ground there has risen
    let o = W.objects[k]; let d = p - o.pos; if (abs(d.x) > o.radius * 1.4 + 60. || abs(d.y) > o.radius * 1.4 + 60.) { continue; }
    let q = length(d) - o.radius * 1.15 - 20.; let a = fract(atan2(d.y, d.x) / 6.28318 * 4. + .125);
    c += (neon(o.hue) + .1) * o.presence * line(q, 2.6) * step(a, .25) * (.7 + W.hit);
  }
  return c;
}`,
});
