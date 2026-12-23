/** `matrix` with depth: sheets of rain one behind the other, that you slowly fly through. Far code is small and
 *  dim, near code large and out of focus, and the sheets slide over each other as the view drifts. */
import { FILM, makeMatrix, oneColor } from './matrix.ts';

export const matrixDepth = makeMatrix('matrix depth', FILM, oneColor(0.37), {
  place: 'fn place(cell: vec2f) -> vec2f { return vec2f(-9e4); }',      // many places at once: objects act on the picture
  view: /* wgsl */ `
const SHEETS = 4;
fn view(p: vec2f) -> vec3f {
  var c = vec3f(0.); let bent = bend(p);
  for (var k = 0; k < SHEETS; k++) {
    let travel = f32(k) / f32(SHEETS) + W.time * .016 * P.fly; let z = fract(travel);      // 0 far, 1 at the eye
    let clear = smoothstep(0., .22, z) * smoothstep(1., .84, z); if (clear < .02) { continue; }
    let seed = hash(u32(k) * 71u + u32(floor(travel)) * 1031u);
    let size = exp2(mix(-1.55, 1.75, z)) * (1. + .05 * P.rush * W.kick * z);
    let sway = vec2f(sin(W.time * .13), cos(W.time * .097)) * 210. * P.sway;
    let q = (p + bent.xy * mix(.45, 1.25, z) - W.size * .5 + sway * size) / size / CELL + 900. + f32(seed % 97u);
    let column = floor(q.x); let own = hash(u32(column) + seed);
    // each column of a sheet shows a column of the rain, cut at a height of its own so no seam lines up
    let y = q.y + rand(own) * f32(ROWS); let turn = floor(y / f32(ROWS)); let row = y - turn * f32(ROWS);
    let which = hash(own + u32(turn) * 13u);
    if (rand(which + 1u) > mix(.95, .42, z)) { continue; }
    let blur = .022 * bent.z / size + P.blur * (.10 * smoothstep(.72, 1., z) + .02 * smoothstep(.3, 0., z));
    let show = clear * mix(.30, 1.1, z * z) / (1. + 9. * max(blur - .03, 0.));
    c += symbol(u32(row) * COLS + which % COLS, vec2f(q.x - column, fract(row)), min(blur, .13)) * show * mix(vec3f(.55, .8, 1.25), vec3f(1.), min(z * 1.6, 1.));
  }
  // a cell of the rain is in many places here, so the colour an object leaves in the rain is painted below it
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; let d = p + bent.xy - o.pos; let wide = reach(k) * 1.1; if (d.y < 0. || abs(d.x) > wide * 1.6) { continue; }
    let stain = o.presence * P.stain * smoothstep(wide * 1.5, wide * .8, abs(d.x)) * exp(-d.y / 900.);
    c = mix(c, o.color.rgb * dot(c, vec3f(.3, .5, .3)) * 2.6, min(stain, 1.) * .85);
  }
  return c;
}`,
  params: {
    fly: { value: 1, min: -3, max: 5,
      from: 'slow steady movement', about: 'How fast you move forward through the rain. Below 0 goes backwards.' },
    sway: { value: 1, min: 0, max: 3,
      from: 'slow steady movement', about: 'How far the view drifts sideways, which makes near code slide over far code.' },
    blur: { value: 1, min: 0, max: 1.5,
      from: 'nothing: a fixed setting', about: 'How out of focus the nearest and farthest code is.' },
  },
});
