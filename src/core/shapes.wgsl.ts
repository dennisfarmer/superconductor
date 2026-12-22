/** Drawing helpers for scenes, included in every scene shader. */
export const SHAPES_WGSL = /* wgsl */ `
// paint c over what is there, with alpha a
fn over(under: vec4f, c: vec3f, a: f32) -> vec4f { return vec4f(mix(under.rgb, c, a), max(under.a, a)); }
fn rainbow(x: f32) -> vec3f { return .5 + .5 * cos(6.283 * (x + vec3f(0., .33, .67))); }
// the net of light a water surface throws on things below it
fn caustic(p: vec2f, t: f32) -> f32 {
  var q = p; var c = 0.;
  for (var k = 0; k < 3; k++) {
    let z = f32(k);
    q += vec2f(sin(q.y * 1.3 + t * (.7 + .2 * z) + z), cos(q.x * 1.1 - t * (.6 + .15 * z) + 2. * z)) * .75;
    c += pow(1. - abs(sin(q.x + z) + cos(q.y * 1.1)) * .5, 7.);
  }
  return c / 3.;
}
// a glossy glass ball, q 0-1 from the middle: light rim, bright cap, small highlight
fn ball(q: vec2f, tint: vec3f, gloss: f32) -> vec4f {
  let r = length(q); let edge = 1. - smoothstep(.95, 1., r);
  let rim = pow(clamp(r, 0., 1.), 5.);
  var c = tint * (.10 + .75 * rim) + rainbow(atan2(q.y, q.x) * .16 + r) * rim * .30;
  let cap = (1. - smoothstep(.55, .72, length((q - vec2f(0., -.34)) * vec2f(.85, 1.25)))) * smoothstep(.25, -.85, q.y);
  c += vec3f(.9) * cap * .55 * gloss;
  c += vec3f(2.2) * (1. - smoothstep(.05, .13, length((q - vec2f(-.42, -.48)) * vec2f(1., 1.3))));
  c += vec3f(.5, 1., .9) * .4 * smoothstep(.35, 0., abs(length(q - vec2f(.05, .1)) - .78)) * smoothstep(.2, .9, q.y);
  return vec4f(c, .10 + .28 * rim) * edge;
}
`;
