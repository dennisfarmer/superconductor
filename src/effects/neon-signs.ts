/** A narrow street at night, hung with neon signs in the rain, and their reflections on the wet ground. Every sign
 *  belongs to a note and lights up in its colour when it sounds. The largest one says superconductivity (超伝導)
 *  and lights on kicks. Snares make the signs flicker, and hi-hats throw up splashes. Objects feed the signs
 *  round them through crackling arcs, light the wet street in their colour, and set signs swinging as they pass. */
import type { SceneEffect } from '../engine/effect.ts';
import { NEON } from './neon.wgsl.ts';

/** Superconductivity first. Then: electric brain, bar, music, noodles, medicine, future, Tokyo, light, electricity, dream,
 *  cinema, inn, karaoke, hotel, night, wave, robot, sound, city, tea, izakaya, moon. */
const WORDS = ['超伝導', '電脳', '酒場', '音楽', 'ラーメン', '薬', '未来', '東京', '光', '電気', '夢', '映画館', '旅館', 'カラオケ', 'ホテル', '夜', '電波', 'ロボット', '音', '都市', '喫茶', '居酒屋', '月'];
const starts = WORDS.map((_, i) => WORDS.slice(0, i).join('').length);

let seed = 11;
const random = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
/** x, top, size of a letter, nearness 0-1, first letter, letters, hue, note */
type Sign = [number, number, number, number, number, number, number, number];
const HUES = [0.93, 0.5, 0.02, 0.58, 0.86, 0.09, 0.45, 0.75];
const signs: Sign[] = [];
const add = (x: number, top: number, size: number, near: number, word: number) =>
  signs.push([x, top, size, near, starts[word], WORDS[word].length, HUES[(signs.length * 3) % 8], (signs.length * 7) % 24]);
let word = 1;
const nextWord = () => { const w = word; word = word % (WORDS.length - 1) + 1; return w; };
for (let i = 0; i < 17; i++) add(1010 + i * 114 + random() * 30, 560 + random() * 330, 48 + random() * 20, 0, nextWord());
for (let i = 0; i < 10; i++) { const side = i < 5 ? 0 : 1; add((side ? 2330 : 640) + (i % 5) * 190 + random() * 30, 330 + random() * 330, 86 + random() * 28, 0.5, nextWord()); }
for (let i = 0; i < 6; i++) add([150, 420, 690, 3150, 3420, 3690][i], 130 + random() * 300, 150 + random() * 40, 1, nextWord());
signs.push([1920, 170, 250, 0.8, starts[0], 3, 0.92, 99]);
const SIGNS = signs.length, BIG = SIGNS - 1;

const SIGN = /* wgsl */ `
fn ground(near: f32) -> f32 { return mix(1180., 1600., near); }
fn show(c: Corner, blur: f32) -> vec4f {
  let s = state[c.id]; let on = state[SIGNS + c.id].a.x; let size = s.a.z; let many = s.b.y;
  let half = vec2f(size * .62, size * (many * .5 + .14)); let q = abs(c.uv) - half + size * .12;
  let d = length(max(q, vec2f(0.))) + min(max(q.x, q.y), 0.) - size * .12;
  let tint = neon(s.b.z); let second = neon(s.b.z + select(.42, -.16, c.id % 3u == 0u));
  let y = (c.uv.y + size * many * .5) / size; let k = clamp(floor(y), 0., many - 1.);
  let g = glyph(u32(s.b.x + k), vec2f(c.uv.x / size + .5, y - k)); let soft = 1.5 / size + blur;
  // a third of the signs are bent from tube along the outline, the others are filled
  let tube = select(smoothstep(-soft, soft, g), exp(-pow((g - .012) / (.013 + blur), 2.)), c.id % 3u == 1u);
  let frame = exp(-pow((d + size * .02) / (size * .014 + 1. + blur * size), 2.));
  let cover = smoothstep(2., -2., d) * .96;
  var l = tint * (.010 + on * 1.25) * tube + vec3f(1., .92, .95) * on * on * tube * smoothstep(0., .05 + blur, g) * .75;
  l += second * frame * (.006 + .55 * on) * P.frames + tint * on * .030 * exp(-max(d, 0.) / (size * .3)) * (1. - smoothstep(size * .3, size * .45, d));
  l += tint * on * .11 * exp(g * 16.) * cover;
  return vec4f(l * mix(.62, 1., s.a.w), cover);
}
`;

export const neonSigns: SceneEffect = {
  kind: 'scene',
  name: 'neon signs',
  look: { glow: 0.42, saturation: 1.2 },
  roles: ['power', 'short', 'umbrella'],
  glyphs: { symbols: WORDS.join(''), font: '"Hiragino Sans", "Hiragino Kaku Gothic ProN", "Noto Sans JP", sans-serif', weight: 500 },
  params: {
    signs: { value: 1, min: 0, max: 3,
      from: 'notes', about: 'How brightly a sign lights up when its note sounds, in any octave pair.' },
    idle: { value: 0.16, min: 0, max: 1,
      from: 'nothing: a fixed setting', about: 'How much the signs glow while their note is silent.' },
    thump: { value: 1, min: 0, max: 3,
      from: 'kick', about: 'How much the large sign in the middle flares on a kick.' },
    flicker: { value: 1, min: 0, max: 3,
      from: 'snare', about: 'How many signs stutter on a snare, chosen at random. A few always buzz a little.' },
    frames: { value: 1, min: 0, max: 3,
      from: 'nothing: a fixed setting', about: 'Brightness of the tubes round each sign.' },
    arcs: { value: 1, min: 0, max: 3,
      from: 'circles, kick and snare', about: 'Brightness of the sparks between an object and the signs round it. Their path is random.' },
    rain: { value: 1, min: 0, max: 3,
      from: 'loudness over time', about: 'How much rain is visible. Louder music makes it heavier.' },
    splashes: { value: 1, min: 0, max: 3,
      from: 'hi-hat', about: 'Brightness of the rings where drops hit the ground, at random places.' },
    wet: { value: 1, min: 0, max: 2,
      from: 'nothing: a fixed setting', about: 'Brightness of the reflections on the ground.' },
    ripple: { value: 1, min: 0, max: 3,
      from: 'bass', about: 'How much the reflections waver. Bass shakes them.' },
  },
  state: {
    count: 2 * SIGNS,
    // sign: a: middle, top, letter size, nearness.  b: first letter, letters, hue, note
    // then: a: light, how far it swings, how fast.  b: the object that feeds it (-1: none) and how strongly
    init: i => i < SIGNS ? signs[i] : [0, 0, 0, 0, -1, 0, 0, 0],
    wgsl: /* wgsl */ `
const SIGNS = ${SIGNS}u; const BIG = ${BIG}u;
fn step(i: u32) -> State {
  var me = before[i]; if (i < SIGNS) { return me; }
  let k = i - SIGNS; let s = before[k]; var goal = P.idle;
  if (k == BIG) { goal = P.idle + 1.3 * W.kick * P.thump + .25 * W.bass * P.thump; }
  else { let n = u32(s.b.w); goal += 1.15 * P.signs * smoothstep(.12, .7, max(note(n), note(n + 24u))); }
  let beat = u32(W.time * 24.); let struck = u32(max(W.time - W.snareAge, 0.) * 7. + .5);
  if (rand(k * 7u + struck * 131u) < .32 * P.flicker && W.snareAge < .32) { goal *= .1 + 1.6 * rand(beat * 17u + k); }
  if (rand(k + 50u) < .12 * P.flicker) { goal *= select(1., .35, rand(beat / 2u * 23u + k) < .12); }
  let at = vec2f(s.a.x, s.a.y + s.a.z * s.b.y * .5);
  var push = -me.a.y * 22. - me.a.z * 1.3 + (sin(W.time * .9 + f32(k)) * .10 + W.kick * (rand(k + 9u) - .5) * 1.6); me.b = vec4f(-1., 0., 0., 0.);
  for (var j = 0u; j < W.objectCount; j++) {
    let o = W.objects[j]; let near = o.presence * smoothstep(900., 200., distance(at, o.pos) - o.radius - s.a.z);
    push -= o.vel.x * near * .020;
    if (o.role == 0u) { goal = max(goal, near * (.9 + .6 * W.hit)); if (near > me.b.y) { me.b = vec4f(f32(j), near, 0., 0.); } }
    if (o.role == 1u && near > .1) { goal = mix(goal, select(0., 1.4, rand(beat * 29u + k) > .55), near); }
  }
  me.a.x += (goal - me.a.x) * min(1., W.dt * select(9., 60., goal > me.a.x));
  me.a.z += push * W.dt; me.a.y = clamp(me.a.y + me.a.z * W.dt, -.7, .7);
  return me;
}`,
  },
  common: /* wgsl */ `${NEON}
const SIGNS = ${SIGNS}u;
// signs hang from a point above them
fn hung(i: u32, at: vec2f) -> vec2f { let s = state[i].a; let top = vec2f(s.x, s.y - s.z * 1.2); return top + turned(at - top, state[SIGNS + i].a.y); }`,
  background: /* wgsl */ `
fn background(p: vec2f) -> vec3f {
  // the lights of the street in the haze, stronger towards its far end
  let far = (p - vec2f(W.size.x * .5, 1290.)) / vec2f(1500., 620.); let haze = exp(-dot(far, far) * 1.6);
  var c = mix(vec3f(.0022, .0006, .0050), vec3f(.0060, .0008, .0042), .5 + .5 * sin(p.x * .0013)) * haze * (1. + 1.5 * W.energy + 1.5 * W.kick);
  // walls on both sides with a few windows
  let side = abs(p.x - W.size.x * .5); let wall = smoothstep(300., 1500., side);
  let cell = floor(p / vec2f(74., 96.)); let q = fract(p / vec2f(74., 96.)); let n = u32(cell.x) * 131u + u32(cell.y) * 7u;
  let pane = step(.22, q.x) * step(q.x, .78) * step(.25, q.y) * step(q.y, .8) * step(p.y, 1050.) * smoothstep(900., 1100., side);
  c = mix(c, c * .35, wall) + wall * pane * step(rand(n), .12) * mix(vec3f(.007, .0035, .001), vec3f(.001, .0045, .006), step(.5, rand(n + 9u)));
  // the street takes the colour of objects near it, streaked like the reflections
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; let deep = p.y - max(1240., o.pos.y + o.radius); if (deep < 0.) { continue; }
    let x = (p.x - o.pos.x + 9. * sin(p.y * .09 - W.time * 2.4) * P.ripple) / (o.radius * 1.1 + deep * .16);
    c += o.color.rgb * o.presence * P.wet * exp(-x * x * 1.6) * exp(-deep / 420.) * smoothstep(0., 130., deep) * (.72 + .28 * sin(p.y * .11 + W.time + 2.5 * sin(p.x * .008 + p.y * .021 - W.time * .6)) * sin(p.y * .037 - W.time * .5)) * (.05 + .10 * W.hit);
  }
  return c;
}`,
  layers: [
    { name: 'reflections', instances: SIGNS, vertices: 4, wgsl: /* wgsl */ `${SIGN}
fn vert(v: u32, i: u32) -> Corner {
  let s = state[i]; let half = vec2f(s.a.z * 1.1, s.a.z * (s.b.y * .5 + .6)); let uv = (vec2f(f32(v & 1u), f32(v >> 1u)) * 2. - 1.) * half;
  let floor_ = ground(s.a.w); let y = s.a.y + s.a.z * s.b.y * .5 + uv.y;
  let swung = hung(i, vec2f(s.a.x + uv.x, y));
  return Corner(vec2f(swung.x, floor_ + (floor_ - swung.y) * .62), uv, vec4f(0.), i);
}
fn frag(c: Corner) -> vec4f {
  let floor_ = ground(state[c.id].a.w); let deep = c.pos.y - floor_; if (deep < 0.) { return vec4f(0.); }
  let t = W.time; let wave = sin(c.pos.y * .061 - t * 2.1 + sin(c.pos.x * .011)) + .6 * sin(c.pos.y * .137 + t * 3.3) + .5 * sin(c.pos.x * .017 + c.pos.y * .23);
  var d = c; d.uv.x += wave * (2. + deep * .008) * P.ripple * (.6 + 1.8 * W.bass);
  let streak = .55 + .45 * sin(c.pos.y * .21 + 2. * sin(c.pos.x * .009 + t * .4));
  return vec4f(show(d, .035 + deep * .00005).rgb * P.wet * .42 * streak * exp(-deep / 900.), 0.);
}` },
    { name: 'signs', instances: SIGNS, vertices: 4, wgsl: /* wgsl */ `${SIGN}
fn vert(v: u32, i: u32) -> Corner {
  let s = state[i]; let half = vec2f(s.a.z * 1.1, s.a.z * (s.b.y * .5 + .6)); let uv = (vec2f(f32(v & 1u), f32(v >> 1u)) * 2. - 1.) * half;
  return Corner(hung(i, vec2f(s.a.x, s.a.y + s.a.z * s.b.y * .5) + uv), uv, vec4f(0.), i);
}
fn frag(c: Corner) -> vec4f { return show(c, 0.); }` },
    { name: 'arcs', instances: SIGNS * 2, vertices: 4, wgsl: /* wgsl */ `
fn vert(v: u32, i: u32) -> Corner {
  let k = i % SIGNS; let feed = state[SIGNS + k].b; let uv = vec2f(f32(v & 1u), f32(v >> 1u) * 2. - 1.);
  if (feed.x < 0. || feed.y < .05 || u32(feed.x) >= W.objectCount) { return Corner(vec2f(-9e3), uv, vec4f(0.), i); }
  let o = W.objects[u32(feed.x)]; let s = state[k]; let to = hung(k, vec2f(s.a.x, s.a.y + s.a.z * s.b.y + s.a.z * .1)); let way = to - o.pos; let u = way / max(length(way), 1.);
  let start = o.pos + u * o.radius * 1.15; let long = max(length(to - start), 1.); let half = 24. + long * .16;
  return Corner(start + (to - start) * uv.x + vec2f(-u.y, u.x) * uv.y * half, vec2f(uv.x, uv.y * half), vec4f(o.color.rgb, feed.y), i);
}
fn wobble(x: f32, seed: u32) -> f32 { let c = floor(x); return mix(rand(seed + u32(c)), rand(seed + u32(c) + 1u), x - c) * 2. - 1.; }
fn frag(c: Corner) -> vec4f {
  let seed = c.id * 977u + u32(W.time * 18.) * 131u; let x = c.uv.x; let loose = sin(x * 3.14159);
  let y = c.uv.y - loose * (wobble(x * 5., seed) * 34. + wobble(x * 14., seed + 50u) * 15. + wobble(x * 37., seed + 90u) * 6.);
  let on = c.data.w * c.data.w * P.arcs * select(.35, 1., rand(seed + 7u) < .5 + .5 * W.hit) * (.5 + 1.2 * W.hit);
  return vec4f((c.data.rgb * (line(y, 5.) * .9 + .10 * exp(-abs(y) / 14.)) + vec3f(.8) * line(y, 1.8)) * on, 0.);
}` },
    { name: 'rain', instances: 420, vertices: 4, wgsl: /* wgsl */ `
fn vert(v: u32, i: u32) -> Corner {
  let near = rand(i * 3u + 1u); let pace = mix(1.1, 2.0, near); let t = W.time * pace + rand(i * 5u) * 9.; let turn = u32(t);
  let x = rand(hash(i + turn * 991u)) * (W.size.x + 300.); let y = fract(t) * (W.size.y + 500.) - 250.;
  let long = mix(60., 190., near); let uv = vec2f(f32(v & 1u) * 2. - 1., f32(v >> 1u));
  let on = step(rand(i * 11u), .25 + .75 * W.energy * 1.6) * mix(.03, .10, near) * P.rain;
  return Corner(vec2f(x - uv.y * long * .10 - y * .10 + uv.x * 3., y + uv.y * long), uv, vec4f(on), i);
}
fn frag(c: Corner) -> vec4f {
  var show = 1.;
  for (var k = 0u; k < W.objectCount; k++) {      // dry below an umbrella
    let o = W.objects[k]; if (o.role != 2u) { continue; }
    let d = c.pos - o.pos; let wide = o.radius * 1.5 + 40.;
    show *= 1. - o.presence * smoothstep(wide, wide - 12., abs(d.x + d.y * .1)) * step(-sqrt(max(wide * wide - d.x * d.x, 0.)) * .7, d.y);
  }
  return vec4f(vec3f(.55, .75, 1.) * c.data.x * c.uv.y * (1. - c.uv.x * c.uv.x) * show, 0.);
}` },
    { name: 'splashes', instances: 60, vertices: 4, wgsl: /* wgsl */ `
fn vert(v: u32, i: u32) -> Corner {
  let struck = u32(max(W.time - W.hatAge, 0.) * 7. + .5); let r = hash(i * 13u + struck * 577u); let deep = rand(r);
  let at = vec2f(rand(r + 1u) * W.size.x, mix(1400., 2130., deep)); let half = mix(26., 80., deep); let uv = vec2f(f32(v & 1u), f32(v >> 1u)) * 2. - 1.;
  return Corner(at + uv * half * vec2f(1., .34), uv * half, vec4f(half, W.hatAge * 3.2, 0., 0.), i);
}
fn frag(c: Corner) -> vec4f {
  let r = length(c.uv); let ring = line(r - c.data.x * min(c.data.y, 1.) * .9, 2.6);
  return vec4f(vec3f(.40, .70, 1.) * ring * max(1. - c.data.y, 0.) * .55 * P.splashes, 0.);
}` },
    { name: 'objects', instances: 16, vertices: 4, wgsl: /* wgsl */ `
fn vert(v: u32, i: u32) -> Corner {
  let uv = vec2f(f32(v & 1u), f32(v >> 1u)) * 2. - 1.;
  if (i >= W.objectCount) { return Corner(vec2f(-9e3), uv, vec4f(0.), i); }
  let o = W.objects[i]; let half = o.radius * 1.5 + 90.;
  return Corner(o.pos + uv * half, uv * half, vec4f(o.color.rgb, o.presence), i);
}
fn frag(c: Corner) -> vec4f {
  let o = W.objects[c.id]; let d = length(c.uv) - o.radius * 1.15; let buzz = select(1., step(.4, rand(u32(W.time * 24.) + c.id)), o.role == 1u);
  let cover = smoothstep(2., -2., d);
  var l = c.data.rgb * (line(d, 3.4) * (1. + 1.4 * W.hit) + .05 * exp(-abs(d) / 26.) * smoothstep(80., 40., d)) * buzz + vec3f(1.) * line(d, 1.6) * .5 * buzz;
  if (o.role == 2u) { l += vec3f(.5, .75, 1.) * line(length(c.uv) - o.radius * 1.5 - 40., 2.) * smoothstep(0., -60., c.uv.y) * (.2 + W.hat); }
  return vec4f(l, cover) * c.data.w;
}` },
  ],
};
