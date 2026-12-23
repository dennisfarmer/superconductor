/** `matrix` in changing colours: the rain drifts round the colour wheel from left to right and with the chord,
 *  and every note's drop has the colour of its pitch. A drop keeps the colour it started with. */
import { FILM, makeMatrix } from './matrix.ts';

export const matrixColors = makeMatrix('matrix colors', FILM, {
  born: /* wgsl */ `
fn hueOf(col: u32, pitch: i32) -> f32 {
  if (pitch >= 0) { return pitchHue(u32(pitch)) + W.time * .01 * P.change; }
  var chord = vec2f(1e-4, 0.);
  for (var k = 0u; k < 12u; k++) { chord += harmony(k) * dir(pitchHue(k) * 6.2832); }
  return fract(.37 + W.time * .02 * P.change + P.range * .5 * f32(col) / f32(COLS) + .12 * chord.y / (1. + length(chord))) + 1e-4;
}`,
  params: {
    change: { value: 1, min: 0, max: 8,
      from: 'slow steady change, and chord', about: 'How fast the colour moves on. A drop keeps the colour it started with; notes have colours of their own.' },
    range: { value: 1, min: 0, max: 3,
      from: 'nothing: a fixed setting', about: 'How much the colour differs from left to right. 0 makes the plain rain one colour.' },
  },
});
