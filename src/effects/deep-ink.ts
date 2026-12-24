/** `color ink` with seven heights instead of three, like looking down a well of ink. Towards the edges
 *  every colour settles on one slowly turning hue, and a faint light of that hue lines the rim, so LEDs
 *  under the table that copy the edge (engine/leds.ts) shine in one family of colours. */
import type { FluidEffect } from '../engine/effect.ts';
import { colorInk, colorInkWgsl } from './color-ink.ts';
import type { Hues } from './color-ink.ts';

const BELOW = 6;     // layers under the top one

/** Seven layers of ink, for either way of choosing hues. */
export const deepInkWgsl = (hues: Hues) => /* wgsl */ `${colorInkWgsl(hues)}
${hues === 'chord' ? `// the hue along the rim: the chord's, drifting a little from side to side
fn rimHue(p: vec2f) -> f32 {
  let q = p / W.size - .5;
  return .055 * sin(atan2(q.y, q.x) + W.time * .16) + .03 * sin(W.time * .07);
}` : `// the hue along the rim: that of the nearest objects, so the light under each side of the table follows them
fn rimHue(p: vec2f) -> f32 {
  var d = vec2f(1e-4, 0.);
  for (var k = 0u; k < droppers(); k++) { let o = dropper(k); d += dir(o.hue * TAU) * o.on * exp(-distance(p, o.pos) / 520.); }
  return atan2(d.y, d.x) / TAU;
}`}

fn look(p: vec2f, dye: vec4f, slope: vec2f, v: vec2f) -> vec3f {
  let mid = W.size * .5;
  let kick = min(W.kick * exp(6. * min(W.kickAge, 1.)), 1.) * W.kickAge * 38. * exp(-W.kickAge * 14.);
  let apart = P.depth * (1. + .35 * kick * P.bounce);
  let eye = vec2f(sin(W.time * .11), cos(W.time * .083)) * 75. * apart;
  let high = clamp(.35 + 1.1 * W.energy + .5 * W.build, 0., 1.);

  let room = min(p, W.size - p); let rim = max(min(room.x, room.y), 0.);
  let edge = 1. - smoothstep(P.edgeWidth * .25, P.edgeWidth, rim);
  calm = edge * P.edgeCalm; calmHue = rimHue(p)${hues === 'chord' ? ' * edge' : ''};

  var hole = 0.; var down = 0.;
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k];
    let out_ = distance(p, o.pos) - o.radius;
    hole = max(hole, o.presence * (1. - smoothstep(-6., 6., out_)));
    if (o.role == SINK) { down = max(down, o.presence * exp(-max(out_, 0.) / 170.)); }
  }

  // from the top down, stopping where nothing more can be seen
  let water = vec3f(.62, .82, 1.35);      // deep water takes the red away first
  let near = sheet(p, dye, slope, .035, P.line, .014);
  var c = near.light * mix(.4, 1., high) * mix(vec3f(1.), water * water * .3, down);
  var clear = 1. - near.cover;
  var tint = vec3f(1.);
  let fall = LIGHT * 42. * apart;
  for (var i = 1; i <= ${BELOW}; i++) {
    let shown = clamp(P.layers - f32(i) + 1., 0., 1.);
    if (clear < .06 || shown <= 0.) { break; }
    let z = f32(i);
    tint *= mix(vec3f(1.), water, .55 * P.fog) * exp(-.42 * P.fog);
    // each layer is the same ink turned, sometimes mirrored, smaller and further off
    let turn = z * 2.4; let ct = cos(turn); let st = sin(turn); let flip = select(1., -1., i % 2 == 0);
    let size = 1. + (.15 * z + .018 * z * z) * apart;
    let q = (p - mid + eye * z + dir(z * 1.9) * 95. * apart) * size;
    let at = mid + vec2f((q.x * ct - q.y * st) * flip, q.x * st + q.y * ct);
    let there = inside(at) * shown;
    if (there <= 0.) { continue; }
    var s: vec2f;
    let d = deeper(at, 1.5 + z * 1.3, &s);
    if (d.a < .004) { continue; }
    let sx = s.x * flip;
    let l = sheet(at, d, vec2f(sx * ct + s.y * st, s.y * ct - sx * st), .045 + .012 * z, P.line * size * (.72 + .06 * z), .10 + .05 * z);
    // the ink above throws its shadow further the deeper it falls
    let shade = smoothstep(.02, .14, dyeAt(p + fall * z).a);
    c += clear * there * l.light * tint * .55 * (1. - P.shadow * shade * .8);
    clear *= 1. - l.cover * .86 * there;
  }
  c += vec3f(.0002, .0004, .0010) * clear;
  // the light along the rim: always there while music plays, a little brighter on each hit
  let glow = (.25 + .9 * W.energy + .5 * W.hit) * smoothstep(.02, .3, W.energy + W.level);
  c += pure(rimHue(p) + ${hues === 'chord' ? 'chordHue()' : 'wheel()'}) * P.edgeLight * .055 * glow * exp(-rim / (P.edgeWidth * .16));
  return c * (1. - hole) * P.brightness;
}`;

export const deepInk: FluidEffect = {
  ...colorInk,
  name: 'deep ink',
  params: {
    ...structuredClone(colorInk.params),            // its own sliders, not shared ones
    layers: { value: BELOW, min: 0, max: BELOW,
      from: 'nothing: a fixed setting', about: 'How many layers of ink lie below the top one.' },
    fog: { value: 1, min: 0.2, max: 2.5,
      from: 'nothing: a fixed setting', about: 'How quickly deeper layers turn blue and dark.' },
    edgeCalm: { value: 1, min: 0, max: 1,
      from: 'chord', about: 'How much all colours near the edges agree on one, which the chord chooses. For the LEDs.' },
    edgeLight: { value: 1, min: 0, max: 4,
      from: 'loudness over time, kick and snare', about: 'Brightness of the light along the rim. For the LEDs.' },
    edgeWidth: { value: 520, min: 100, max: 1100,
      from: 'nothing: a fixed setting', about: 'How far in from the edges the calm colours reach, in TV pixels.' },
  },
  wgsl: deepInkWgsl('chord'),
};
