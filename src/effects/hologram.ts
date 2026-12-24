/** A projected figure of light, turning above its projector. Every eight bars it folds into another shape: a globe, a
 *  ring, a shell, a knot. The spectrum pushes its surface out, kicks make it swell, notes light up points on it, and
 *  snares tear the picture into slices whose red, green and blue come apart. The figure stretches towards objects,
 *  and each of them projects a small globe of its own, tied to the figure by beams. */
import type { SceneEffect } from '../engine/effect.ts';
import { NEON } from './neon.wgsl.ts';

const ROUND = 48, ALONG = 26, LINES = 2 * ROUND * ALONG;

export const hologram: SceneEffect = {
  kind: 'scene',
  name: 'hologram',
  look: { glow: 0.34, saturation: 1.25 },
  roles: ['project', 'repel', 'jam'],
  params: {
    turn: { value: 1, min: -4, max: 4,
      from: 'slow steady movement', about: 'How fast the figure turns.' },
    size: { value: 1, min: 0.5, max: 1.5,
      from: 'nothing: a fixed setting', about: 'Size of the figure.' },
    bulge: { value: 1, min: 0, max: 3,
      from: 'the 16 bands', about: 'How far the spectrum pushes the surface out, bass at one end and treble at the other.' },
    swell: { value: 1, min: 0, max: 3,
      from: 'kick', about: 'How much the whole figure swells on a kick.' },
    glitch: { value: 1, min: 0, max: 3,
      from: 'snare', about: 'How far slices of the picture jump aside on a snare, at random, and how far its colours come apart.' },
    points: { value: 1, min: 0, max: 3,
      from: 'notes', about: 'Brightness of the points of light on the figure, one for every note.' },
    reach: { value: 1, min: 0, max: 2,
      from: 'circles', about: 'How far the figure stretches towards objects, and brightness of the beams between them.' },
    globes: { value: 1, min: 0, max: 3,
      from: 'circles', about: 'Brightness of the small globe round each object. It swells on hits and spins faster when the object moves.' },
    scan: { value: 1, min: 0, max: 2,
      from: 'beat', about: 'Strength of the fine dark lines, and of the bright band that climbs the figure once a beat.' },
    hue: { value: 0.52, min: 0, max: 1,
      from: 'nothing: a fixed setting', about: 'Main colour: 0.33 green, 0.52 cyan, 0.8 magenta. The far side is shifted towards violet.' },
    brightness: { value: 1, min: 0.2, max: 3,
      from: 'nothing: a fixed setting', about: 'Brightness of the lines.' },
  },
  state: { count: 1, init: () => [0, 0, 0, 0, 0, 0, 0, 0], wgsl: 'fn step(i: u32) -> State { return before[i]; }' },
  common: /* wgsl */ `${NEON}
const ROUND = ${ROUND}u; const ALONG = ${ALONG}u; const LINES = ${LINES}u; const FOOT = vec2f(1920., 1905.);
fn shape(k: u32, u: f32, v: f32) -> vec3f {           // u, v: 0-1. About 1 in size
  let a = u * 6.28318; let b = v * 6.28318;
  switch (k % 4u) {
    case 0u: { let c = (v - .5) * 3.14159; return vec3f(cos(a) * cos(c), sin(c), sin(a) * cos(c)); }
    case 1u: { let r = .74 + .32 * cos(b); return vec3f(cos(a) * r, .32 * sin(b), sin(a) * r); }
    case 2u: { let r = .30 + .62 * pow(abs(sin(b * .5 * 1.5)), .8); return vec3f(cos(a + v * 2.6) * r, (v - .5) * 2., sin(a + v * 2.6) * r); }
    default: {
      // a tube along a trefoil knot
      let m = vec3f(sin(a) + 2. * sin(2. * a), cos(a) - 2. * cos(2. * a), -sin(3. * a)) * .30;
      let t = normalize(vec3f(cos(a) + 4. * cos(2. * a), -sin(a) + 4. * sin(2. * a), -3. * cos(3. * a)));
      let n = normalize(cross(t, vec3f(.13, .21, .97))); return m + (n * cos(b) + cross(t, n) * sin(b)) * .17;
    }
  }
}
fn figure(u: f32, v: f32) -> vec3f {
  let part = W.beats / 32.; let k = u32(max(part, 0.)); let x = fract(part);
  // points change over one after the other, from the bottom up
  let fold = smoothstep(0., 1., clamp((x - .90) * 16. - v * .6, 0., 1.));
  var p = mix(shape(k, u, v), shape(k + 1u, u, v), fold);
  let at = abs(v * 2. - 1.) * 14.9; let i = u32(at); let loud = mix(band(i), band(min(i + 1u, 15u)), fract(at));
  p *= 1. + P.bulge * .42 * loud * loud * (.75 + .25 * sin(u * 6.28318 * 6. + W.time)) + .10 * P.swell * W.kick;
  return p;
}
// to the screen: xy, and z from -1 (far) to 1 (near)
fn project(q: vec3f) -> vec3f {
  let a = W.time * .22 * P.turn; let c = cos(a); let s = sin(a);
  var p = vec3f(q.x * c + q.z * s, q.y, q.z * c - q.x * s); let tilt = .38 + .10 * sin(W.time * .17);
  p = vec3f(p.x, p.y * cos(tilt) - p.z * sin(tilt), p.z * cos(tilt) + p.y * sin(tilt));
  let deep = 3.4 / (3.4 - p.z);
  var at = vec2f(1920., 985.) + p.xy * 730. * P.size * deep;
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; let d = at - o.pos; let r = max(length(d), 1.); let wide = o.radius * 1.3 + 60.;
    if (o.role == 1u) { at += d / r * o.presence * wide * exp(-r * r / (wide * wide * 2.)) * 1.7; }
    if (o.role == 0u) {
      // the side that faces the object is drawn out to a point, further on every hit, and lags behind when it moves
      let mid = vec2f(1920., 985.); let way = o.pos - mid; let far = max(length(way), 1.); let q = at - mid;
      let facing = dot(q, way) / (far * max(length(q), 1.));
      let pull = pow(max(facing, 0.), 9.) * smoothstep(100., 500., length(q)) * o.presence * P.reach;
      at += (o.pos - o.vel * .10 - at) * min(pull * (.42 + .22 * W.hit), .85);
    }
  }
  return vec3f(at, p.z);
}
// how far aside the slice at this height has jumped
fn torn(at: vec2f) -> f32 {
  let slice = u32(max(at.y, 0.) / 38.); let frame = u32(W.time * 20.); let r = hash(slice / (1u + frame % 3u) + frame * 877u);
  var x = select(0., (rand(r + 1u) - .5) * 520., rand(r) < .45) * W.snare * W.snare * P.glitch;
  if (rand(frame * 31u + 5u) < .025 * P.glitch && rand(r) < .12) { x += (rand(r + 2u) - .5) * 90.; }
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; if (o.role == 2u) { x += (rand(r + k) - .5) * 260. * o.presence * exp(-pow(distance(at, o.pos) / (o.radius * 2. + 120.), 2.)); }
  }
  return x;
}
`,
  background: /* wgsl */ `
fn background(p: vec2f) -> vec3f {
  let tint = neon(P.hue); var c = vec3f(.0004, .0007, .0012);
  // the projector: rings on the floor, and the beam rising from it
  let q = (p - FOOT) * vec2f(1., 4.2); let r = length(q); let a = atan2(q.y, q.x) / 6.28318;
  c += tint * (line(r - 330., 7.) * .7 + line(r - 372., 5.) * .5 * step(.4, fract(a * 36. + W.beats * .25)) + line(r - 230. - 60. * W.kick, 9.) * (.25 + 1.2 * W.kick) + .05 * exp(-r / 210.) * (1. + 2. * W.bass));
  let up = (FOOT.y - p.y) / 1500.; let wide = 330. + up * 900.; let x = abs(p.x - FOOT.x) / wide;
  if (up > 0.) { c += tint * .010 * exp(-up * 2.6) * smoothstep(1., .75, x) * (.6 + .4 * sin(p.x * .021 + W.time * .7) * sin(p.x * .0083 - W.time * .4)) * (1. + W.level); }
  for (var k = 0u; k < W.objectCount; k++) { let o = W.objects[k]; c += o.color.rgb * o.presence * line(distance(p, o.pos) - o.radius * 1.15, 2.6) * (.4 + W.hit); }
  return c;
}`,
  layers: [
    { name: 'lines', instances: 3 * LINES, vertices: 4, wgsl: /* wgsl */ `
fn vert(v: u32, i: u32) -> Corner {
  let n = i % LINES; let part = i / LINES; let j = n % ROUND; let k = (n / ROUND) % ALONG; let other = n / (ROUND * ALONG);
  let a = vec2f(f32(j) / f32(ROUND), (f32(k) + .5 * f32(other)) / f32(ALONG)); let b = a + select(vec2f(1. / f32(ROUND), 0.), vec2f(0., 1. / f32(ALONG)), other == 1u);
  var A = project(figure(a.x, a.y)); var B = project(figure(b.x, min(b.y, 1.)));
  let apart = (f32(part) - 1.) * (2. + 42. * W.snare * W.snare * P.glitch);
  A.x += torn(A.xy) + apart; B.x += torn(B.xy) + apart;
  let way = B.xy - A.xy; let long = max(length(way), .01); let u = way / long; let end = f32(v & 1u); let y = f32(v >> 1u) * 2. - 1.;
  let wide = 5.; let z = mix(A.z, B.z, end);
  return Corner(mix(A.xy, B.xy, end) + vec2f(-u.y, u.x) * y * wide, vec2f(end, y * wide), vec4f(z, f32(part), select(1., 0., long > 600.), mix(a.y, b.y, end)), n);
}
fn frag(c: Corner) -> vec4f {
  let near = clamp(c.data.x * .5 + .5, 0., 1.); let tint = mix(neon(P.hue + .22), neon(P.hue) + .06, near);
  let one = select(select(vec3f(0., 0., 1.), vec3f(0., 1., 0.), c.data.y < 1.5), vec3f(1., 0., 0.), c.data.y < .5);
  let fine = mix(1., .45 + .55 * sin(c.pos.y * .55 - W.time * 9.), .75 * min(P.scan, 1.));
  let climb = W.size.y * (1.02 - 1.05 * W.beat); let bandLight = exp(-pow((c.pos.y - climb) / 60., 2.)) * P.scan;
  let light = mix(.05, .62, near * near) * fine * (1. + 1.5 * bandLight + .8 * W.kick * P.swell);
  let flickers = .92 + .08 * rand(u32(W.time * 30.));
  return vec4f((tint + .35 * W.snare * P.glitch) * one * line(c.uv.y, 1.9) * light * c.data.z * flickers * P.brightness, 0.);
}` },
    { name: 'globes', instances: 16 * 2 * 16 * 9, vertices: 4, wgsl: /* wgsl */ `
fn globe(o: Object, u: f32, v: f32) -> vec3f {
  let c = (v - .5) * 3.14159; let a = u * 6.28318 + W.time * 1.1; let r = (o.radius * 1.15 + 34.) * (1.22 + .30 * W.hit * sin(v * 3.14159));
  let q = vec3f(cos(a) * cos(c), sin(c), sin(a) * cos(c)); let t = .5 + clamp(o.vel.y / 2500., -.6, .6);
  let s = turned(vec2f(q.x, q.y * cos(t) - q.z * sin(t)), clamp(o.vel.x / 2500., -.7, .7));
  return vec3f(o.pos + s * r - o.vel * .03 * (1. - q.z), q.z * cos(t) + q.y * sin(t));
}
fn vert(v: u32, i: u32) -> Corner {
  let k = i / 288u; let n = i % 288u; let uv = vec2f(f32(v & 1u), f32(v >> 1u) * 2. - 1.);
  if (k >= W.objectCount || W.objects[k].role != 0u) { return Corner(vec2f(-9e3), uv, vec4f(0.), i); }
  let o = W.objects[k]; let u = f32(n % 16u) / 16.; let w = f32(n / 16u % 9u) / 9.; let other = n / 144u;
  let A = globe(o, u, w + f32(1u - other) / 18.); let B = globe(o, u + f32(1u - other) / 16., w + select(1. / 18., 1. / 9., other == 1u));
  let way = B.xy - A.xy; let e = way / max(length(way), .01);
  var at = mix(A.xy, B.xy, uv.x) + vec2f(-e.y, e.x) * uv.y * 5.; at.x += torn(at) * .5;
  return Corner(at, vec2f(uv.x, uv.y * 5.), vec4f(o.color.rgb, o.presence * mix(.06, .9, pow(clamp(mix(A.z, B.z, uv.x) * .5 + .5, 0., 1.), 2.))), k);
}
fn frag(c: Corner) -> vec4f {
  let o = W.objects[c.id]; let fine = .7 + .3 * sin(c.pos.y * .55 - W.time * 9.);
  return vec4f(c.data.rgb * line(c.uv.y, 1.9) * c.data.w * fine * (.7 + 1.3 * W.hit) * P.globes * smoothstep(-6., 6., distance(c.pos, o.pos) - o.radius * 1.15), 0.);
}` },
    { name: 'beams', instances: 16 * 4, vertices: 34, wgsl: /* wgsl */ `
fn vert(v: u32, i: u32) -> Corner {
  let k = i / 4u; let x = f32(v / 2u) / 16.; let y = f32(v & 1u) * 2. - 1.;
  if (k >= W.objectCount || W.objects[k].role != 0u) { return Corner(vec2f(-9e3), vec2f(x, y), vec4f(0.), i); }
  let o = W.objects[k]; let mid = vec2f(1920., 985.); let way = o.pos - mid; let far = max(length(way), 1.); let u = way / far; let side = vec2f(-u.y, u.x);
  let a = f32(i % 4u) * 1.5708 + W.time * .9; let start = mid + u * min(far * .5, 420.); let end = o.pos - u * (o.radius * 1.15 + 34.);
  let swing = sin(x * 9. + a * 2.) * 46. * sin(x * 3.14159) + sin(a) * 90. * (1. - x);
  let sag = dot(o.vel, side) * .10 * sin(x * 3.14159);
  return Corner(mix(start, end, x) + side * (swing - sag + y * 7.), vec2f(x * far, y * 7.), vec4f(o.color.rgb, o.presence * smoothstep(300., 620., far)), i);
}
fn frag(c: Corner) -> vec4f {
  let run = pow(1. - fract(c.uv.x / 420. - W.beats), 6.);
  return vec4f(mix(neon(P.hue), c.data.rgb, .7) * line(c.uv.y, 2.2) * (.10 + run * 1.1 + .5 * W.hit) * c.data.w * P.reach, 0.);
}` },
    { name: 'points', instances: 48 * 3, vertices: 4, wgsl: /* wgsl */ `
fn vert(v: u32, i: u32) -> Corner {
  let n = i % 48u; let on = smoothstep(.12, .7, note(n)); let uv = vec2f(f32(v & 1u), f32(v >> 1u)) * 2. - 1.;
  let at = figure(fract(f32(n % 12u) / 12. + f32(i / 48u) / 3. + .04 * f32(n / 12u)), .12 + .76 * f32(n) / 47.); var p = project(at * 1.03); p.x += torn(p.xy);
  let half = select(0., 74., on > .01);
  return Corner(p.xy + uv * half, uv * 74., vec4f(neon(pitchHue(n % 12u)), on * mix(.35, 1., p.z * .5 + .5)), i);
}
fn frag(c: Corner) -> vec4f {
  let r = length(c.uv); let q = abs(c.uv);
  let star = exp(-r * r / 60.) * 2.4 + (exp(-q.x * .07 - q.y * q.y * .25) + exp(-q.y * .07 - q.x * q.x * .25)) * .5 * smoothstep(74., 40., r);
  return vec4f((c.data.rgb + .25) * star * c.data.w * P.points, 0.);
}` },
  ],
};
