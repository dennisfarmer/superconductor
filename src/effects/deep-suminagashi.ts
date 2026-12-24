/** Suminagashi, rings of ink floated on water, as broad coloured sheets with real depth. Rings well up slowly, push
 *  the older ones outward and fill the picture. The look comes from the macOS wallpaper (README, "Visual reference:
 *  depth"): each ring is a thin sheet with a bright edge, a fainter second edge that gives it thickness, light that
 *  fades across it, and a soft shadow on the sheets below, which show between the rings.
 *
 *  Everything is slow on purpose: what a hit does is carried along by the ink and stays visible for seconds.
 *
 *  The dye holds no colour. rg: a direction that turns once per ring; edges are worked out from it in `look`, so they
 *  stay sharp however far the water has drawn them. b: hue away from the chord's, a: light. */
import type { FluidEffect } from '../engine/effect.ts';
import { CHORD_HUE, PURE } from './color-ink.ts';

const BELOW = 2;     // planes of sheets under the top one

export const deepSuminagashi: FluidEffect = {
  kind: 'fluid',
  solid: false,
  name: 'deep suminagashi',
  roles: ['pour', 'stir', 'drain'],
  look: { glow: 0.10, saturation: 1.15 },
  params: {
    fade: { value: 1, min: 0, max: 3,
      from: 'nothing: a fixed setting', about: 'How quickly thin, tangled strands melt together into broad shapes.' },
    curl: { value: 0.03, min: 0, max: 2,
      from: 'nothing: a fixed setting', about: 'How strongly the water curls into small whirls.' },
    pour: { value: 1, min: 0, max: 4,
      from: 'nothing: a fixed setting', about: 'How fast new rings well up and push the older ones outward.' },
    swell: { value: 1, min: 0, max: 4,
      from: 'kick', about: 'How much further each kick pushes the rings outward.' },
    drift: { value: 1, min: 0, max: 4,
      from: 'bass, and slow random drift', about: 'How strongly the water bends the rings into marbling.' },
    ringBeats: { value: 8, min: 2, max: 32,
      from: 'beat', about: 'Beats from one ring to the next. Higher gives fewer, wider sheets.' },
    ink: { value: 0.66, min: 0.2, max: 0.9,
      from: 'nothing: a fixed setting', about: 'How much of each ring is ink. The sheets below show through the rest.' },
    kickLight: { value: 1, min: 0, max: 3,
      from: 'kick', about: 'How bright the ink is that wells up during a kick. It keeps its light while it moves outward.' },
    notes: { value: 1, min: 0, max: 3,
      from: 'notes', about: 'How brightly notes light up the sheets. Low notes are on the left, high ones on the right.' },
    edgeLight: { value: 1, min: 0, max: 3,
      from: 'snare and hi-hat', about: 'How much the edges of all sheets light up on a snare, and a little on a hi-hat.' },
    line: { value: 4.5, min: 0, max: 12,
      from: 'nothing: a fixed setting', about: 'Thickness of the bright line along each edge. 0 removes it.' },
    thickness: { value: 22, min: 0, max: 60,
      from: 'nothing: a fixed setting', about: 'How thick the sheets look: distance to the fainter second edge, in TV pixels. 0 removes it.' },
    body: { value: 1, min: 0, max: 3,
      from: 'nothing: a fixed setting', about: 'Brightness of the colour that fills the sheets.' },
    layers: { value: BELOW, min: 0, max: BELOW,
      from: 'nothing: a fixed setting', about: 'How many planes of sheets lie below the top one.' },
    depth: { value: 1, min: 0, max: 2.5,
      from: 'slow steady drift', about: 'Distance between the planes: how far their shadows fall and how much they shift against each other.' },
    shadow: { value: 0.8, min: 0, max: 1,
      from: 'nothing: a fixed setting', about: 'How dark the soft shadows are that sheets throw on those below.' },
    fog: { value: 1, min: 0, max: 2.5,
      from: 'nothing: a fixed setting', about: 'How quickly deeper sheets turn blue, dim and soft.' },
    colorRange: { value: 1, min: 0, max: 3,
      from: 'chord', about: 'How far the rings differ in colour from each other. The chord chooses the main colour.' },
    colour: { value: 0.85, min: 0, max: 1,
      from: 'chord', about: 'From the pale violet of the wallpaper (0) to full colour (1).' },
    brightness: { value: 1, min: 0.2, max: 3,
      from: 'nothing: a fixed setting', about: 'Overall brightness.' },
  },
  wgsl: /* wgsl */ `
const POUR = 0u; const STIR = 1u; const DRAIN = 2u;
const TAU = 6.2832; const LOW = 12.; const NOTES = 36.;   // C3 to B5
const LIGHT = vec2f(-.55, -.83);                          // where the light comes from: up and to the left
fn dir(a: f32) -> vec2f { return vec2f(cos(a), sin(a)); }
fn dot_(x: f32) -> f32 { return exp(-x * x); }
${CHORD_HUE}${PURE}
// where rings well up: at the objects that pour, or at three unseen places that wander when there are no objects
fn wells() -> u32 { return select(W.objectCount, 3u, W.objectCount == 0u); }
fn well(k: u32) -> vec4f {   // place, size, strength
  if (W.objectCount > 0u) { let o = W.objects[k]; return vec4f(o.pos, o.radius + 60., select(0., o.presence, o.role == POUR)); }
  let t = W.time * .05 + f32(k) * 2.1;
  let home = array<vec2f, 3>(vec2f(.25, .40), vec2f(.60, .66), vec2f(.80, .26))[k];
  return vec4f((home + vec2f(.06 * sin(t), .08 * cos(t * 1.3))) * W.size, 120., 1.);
}
fn source(p: vec2f) -> f32 {
  var s = 0.;
  for (var k = 0u; k < wells(); k++) { let w = well(k); let d = (p - w.xy) / w.z; s = max(s, w.w * exp(-dot(d, d))); }
  return s;
}
// a kick as a soft push of about half a second, not a bang
fn push() -> f32 { let x = W.kickAge / .2; return x * exp(1. - x); }
// rings so far. One is ink round a whole number and clear water halfway to the next
fn count() -> f32 { return W.beats / P.ringBeats + W.time * .035; }

fn stir(p: vec2f, v: vec2f) -> vec2f {
  let t = W.time * .06; let q = p * .0017;
  let wander = vec2f(sin(q.y * 1.3 + t) + .6 * sin(q.y * 2.3 - t * 1.4 + q.x * .4), sin(q.x * 1.1 - t * 1.2) + .6 * cos(q.x * 2.1 + t + q.y * .5));
  var f = wander * P.drift * (28. + 110. * W.bass * W.bass) - v * .9;
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; if (o.role == POUR) { continue; }
    let d = (p - o.pos) / (o.radius + 260.); let near = exp(-dot(d, d)) * o.presence;
    f += vec2f(-d.y, d.x) * near * select(200., 700., o.role == STIR) * (.5 + W.energy);
  }
  return f;
}
fn drip(p: vec2f) -> vec4f {
  var a = source(p) * (1.3 * P.pour + 1.8 * P.swell * push());
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; if (o.role != DRAIN) { continue; }
    let d = (p - o.pos) / (o.radius + 40.); a -= 4. * exp(-dot(d, d)) * o.presence;
  }
  return vec4f(0., 0., 0., a);
}

// one plane of sheets at one place
struct Leaf {
  far: f32,      // TV pixels in from the nearest edge, negative between sheets
  across: f32,   // -1 on the edge a ring left last, 1 on its leading edge
  out_: vec2f,   // way out over that edge
  hue: f32, light: f32,
}
const DEEP = 3.1416;
fn leaf(p: vec2f, reach: f32) -> Leaf {
  let a = dyeAt(p + vec2f(-reach, -reach)); let b = dyeAt(p + vec2f(reach, -reach));
  let c = dyeAt(p + vec2f(-reach, reach)); let d = dyeAt(p + vec2f(reach, reach));
  let m = (a + b + c + d) * .25;
  let dx = (b.rg + d.rg - a.rg - c.rg) / (4. * reach); let dy = (c.rg + d.rg - a.rg - b.rg) / (4. * reach);
  let size = max(length(m.rg), 1e-3); let w = P.ink * DEEP;
  // how fast the ring's angle turns from pixel to pixel
  let turn = vec2f(m.r * dx.y - m.g * dx.x, m.r * dy.y - m.g * dy.x) / (size * size);
  let steep = max(length(turn), 1e-4);
  let cos_ = m.r / size; let sin_ = m.g / size;
  let far = (cos_ - cos(w)) / (max(sin(w), .25) * min(steep, .13));
  // newer ink has a larger angle, so the leading edge is where the angle is smallest
  let across = -atan2(sin_, cos_) / w;
  return Leaf(clamp(far, -900., 900.), clamp(across, -1., 1.), turn / steep * sign(sin_), m.b, m.a);
}
// how much ink lies about here, 0-1 with soft edges, in one read: for shadows
fn shadeAt(p: vec2f) -> f32 {
  let z = dyeAt(p).rg; return smoothstep(-.5, .5, z.x / max(length(z), 1e-3) - cos(P.ink * DEEP));
}

// where a pixel of the picture falls in plane i. Deeper planes are turned or mirrored parts of the same water, each
// inside the last, so no plane ever shows a border
fn planeFlip(i: i32) -> vec2f { return vec2f(select(1., -1., i > 0), select(1., -1., i == 1)); }
fn planeSize(i: i32) -> f32 { return pow(.84, f32(i)); }
fn planeAt(p: vec2f, i: i32, eye: vec2f) -> vec2f {
  return W.size * .5 + (p - W.size * .5 + eye * f32(i)) * planeSize(i) * planeFlip(i);
}

fn look(p: vec2f, dye: vec4f, slope: vec2f, v: vec2f) -> vec3f {
  let apart = P.depth;
  let eye = vec2f(sin(W.time * .11), cos(W.time * .083)) * vec2f(80., 50.) * min(apart, 2.);
  let pale = vec3f(.42, .40, 1.);
  let snare = exp(-W.snareAge * 3.) * P.edgeLight; let hat = W.hat * .25 * P.edgeLight;
  var c = vec3f(0.); var clear = 1.; var tint = vec3f(1.); var near = 1.;
  for (var i = 0; i <= ${BELOW}; i++) {
    let z = f32(i); let shown = clamp(P.layers - z + 1., 0., 1.);
    if (clear < .02 || shown <= 0.) { break; }
    let size = planeSize(i);
    let l = leaf(planeAt(p, i, eye), 3. + 2.5 * z * P.fog);
    let far = l.far / size; let out_ = l.out_ * planeFlip(i);      // as seen in the picture
    let soft = 1.2 + 2.2 * z * P.fog;

    // shadow of the plane above, thrown away from the light and wide, and of everything above, close by
    var lit = 1.;
    if (i > 0) {
      lit = (1. - P.shadow * shadeAt(planeAt(p + LIGHT * 110. * apart, i - 1, eye))) * (1. - P.shadow * .6 * near);
      tint *= mix(vec3f(1.), vec3f(.62, .74, 1.1), min(.6 * P.fog, 1.));
    }
    let color = mix(pale, pure(chordHue() + (l.hue + .07 * l.across + .10 * z) * P.colorRange), P.colour);

    let sheet = smoothstep(-soft, soft, far) * shown;
    let front = smoothstep(-.5, .8, l.across);             // the leading edge is the lifted one
    let facing = .5 - .5 * dot(out_, LIGHT);               // edges turned away from the light show their side
    // full colour at the leading edge, deep colour at the other, as on the wallpaper's sheets
    let rise = .5 + .5 * l.across;
    let body = mix(color, pale, .12) * (.055 + .30 * rise * rise) * P.body;
    let glow = color * max(l.light, 0.) * .45;
    let wide = max(P.line, .01) * (1. + .3 * z * P.fog);
    let on = min(P.line, 1.) * shown;
    let line = dot_((far - wide) / wide) * on * (.2 + .8 * front);
    // the second edge lies outside the first, further where the side of the sheet faces the viewer
    let side = P.thickness * (.35 + .65 * facing) * front;
    let rim = smoothstep(-side - 1.5, -side + 1.5, far) * (1. - smoothstep(-soft, soft, far)) * shown * front * min(P.thickness, 1.);
    let rimLine = dot_((far + side) / 2.) * front * on * smoothstep(3., 8., side);
    let shine = mix(color, vec3f(1.), .35) * (.55 + .35 * facing + 1.1 * snare + hat);

    c += clear * tint * (lit * ((body + glow) * sheet + color * rim * .07) + (.35 + .65 * lit) * (shine * line + color * rimLine * .3));
    clear *= 1. - max(sheet, rim) * .97;
    near = exp(-max(-far, 0.) / (90. * max(apart, .05)));
  }
  // under everything: deep water in the colour of the chord
  c += clear * mix(pale, pure(chordHue()), P.colour * .5) * .025 * (1. - P.shadow * .6 * near);
  return c * P.brightness;
}`,
  keep: /* wgsl */ `
fn keep(p: vec2f, carried: vec4f, moved: vec2f) -> vec4f {
  let from_ = p + moved;
  var c = carried;
  if (dot(c.rg, c.rg) < 1e-3) { c = dyeAt(from_); }        // water that came in over the edge brings what was there
  // strands too thin to see blur into their neighbours, and what is left grows back to full strength
  let e = W.size.x / f32(textureDimensions(dye).x);
  let round_ = (dyeAt(from_ + vec2f(e, 0.)) + dyeAt(from_ - vec2f(e, 0.)) + dyeAt(from_ + vec2f(0., e)) + dyeAt(from_ - vec2f(0., e))) * .25;
  c = mix(c, round_, min(.8, 10. * P.fade * F.dt));
  var z = c.rg; let size = length(z);
  z *= 1. + (1. - min(size, 1.)) * min(1., 1.5 * F.dt);

  let n = floor(count() + .5);
  var hue = c.b; var light = c.a * exp(-.35 * F.dt);
  if (size < .01) {        // the start: rings are already there
    var d = 1e5;
    for (var k = 0u; k < wells(); k++) { let w = well(k); if (w.w > 0.) { d = min(d, distance(p, w.xy)); } }
    if (d > 9e4) { d = distance(p, W.size * .5); }
    let r = count() - d / 420.; z = dir(r * TAU); hue = .2 * sin(floor(r + .5) * 2.4); light = 0.;
  }
  // new ink: its ring by the beat, a hue for each ring, and light when it comes with a kick
  let pull = 1. - exp(-7. * smoothstep(.3, .9, source(p)) * F.dt);
  z = mix(z, dir(count() * TAU), pull);
  hue = mix(hue, .2 * sin(n * 2.4), pull);
  light = mix(light, P.kickLight * push(), pull);
  // notes light the sheets above their place, low ones on the left
  let middle = p.x / W.size.x * (NOTES + 4.) - 2.;
  for (var k = -5; k <= 5; k++) {
    let i = floor(middle) + f32(k);
    if (i < 0. || i >= NOTES) { continue; }
    let d = (p - vec2f((i + 2.5) / (NOTES + 4.), .16 + .68 * fract(i * .618 + .1)) * W.size) / vec2f(230., 230.);
    light += smoothstep(.08, .5, note(u32(LOW + i))) * exp(-dot(d, d)) * 1.2 * P.notes * F.dt;
  }
  return vec4f(z, hue, min(light, 2.));
}`,
};
