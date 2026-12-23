/** `matrix` seen from above, for people standing over the display: the code runs down the walls of a deep round
 *  shaft, away from you, to a light at the bottom that bass and kicks brighten. */
import { FILM, makeMatrix, oneColor } from './matrix.ts';

// the shaft is a map of angle and the logarithm of distance, so symbols keep their shape all the way down
const SHAFT = /* wgsl */ `
const MOUTH = 2560.; const HIGH = .0982;
fn middle() -> vec2f { return W.size * .5 + vec2f(sin(W.time * .071), cos(W.time * .093)) * vec2f(230., 110.) * P.wander; }
fn lean(r: f32) -> f32 { return P.twist * (.035 * log(r / 700.) + W.time * .0035); }
`;

export const matrixShaft = makeMatrix('matrix shaft', FILM, oneColor(0.37), {
  place: '',
  down: 'fn down(p: vec2f) -> vec2f { let d = middle() - p; return d / max(length(d), 1.); }',
  view: /* wgsl */ `
fn view(p0: vec2f) -> vec3f {
  let bent = bend(p0); let p = p0 + bent.xy;
  let d = p - middle(); let r = max(length(d), 1.); let deep = log(MOUTH / r) / HIGH;
  let column = fract(atan2(d.y, d.x) / 6.28318 - lean(r)) * f32(COLS);
  let far = exp(-r * r / 26000.);
  let end = neon(P.hue) * far * (.02 + .30 * W.bass * W.bass + .25 * W.kick) * P.floor_;
  if (deep >= f32(ROWS) || deep < 0.) { return end; }
  let c = min(floor(vec2f(column, deep)), vec2f(f32(COLS), f32(ROWS)) - 1.);
  let size = r * 6.28318 / f32(COLS);
  return symbol(u32(c.y) * COLS + u32(c.x), vec2f(column, deep) - c, clamp(1.4 * bent.z / size, .012, .14)) * mix(.35, 1.15, smoothstep(60., 1100., r)) + end;
}`,
  params: {
    twist: { value: 1, min: -4, max: 4,
      from: 'slow steady movement', about: 'How much the shaft winds, and how fast it turns.' },
    wander: { value: 1, min: 0, max: 2.5,
      from: 'slow steady movement', about: 'How far the bottom of the shaft drifts from the middle of the screen.' },
    floor_: { value: 1, min: 0, max: 3,
      from: 'kick and bass', about: 'Brightness of the light at the bottom.' },
  },
});
matrixShaft.common = SHAFT.concat(matrixShaft.common);
matrixShaft.state.wgsl = `${SHAFT}
fn place(cell: vec2f) -> vec2f {
  let r = MOUTH * exp(-cell.y * HIGH); let a = (cell.x / f32(COLS) + lean(r)) * 6.28318;
  return middle() + vec2f(cos(a), sin(a)) * r;
}
${matrixShaft.state.wgsl}`;
