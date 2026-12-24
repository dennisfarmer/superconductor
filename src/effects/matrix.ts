/** Falling code, after the film. A grid of 72 x 36 symbols stands still; drops run down its columns, and each
 *  symbol lights up as a drop passes and then fades. Notes start drops of their own, kicks make everything rush,
 *  snares flash blocks of code and hi-hats turn symbols into others. Objects are in the way: columns part and
 *  stream round them, rain that touches one takes its colour and splashes, and moving one drags the code along.
 *
 *  All the matrix effects share this rain (`makeMatrix`) and differ in their symbols, their colours, or how the
 *  grid is laid out in space. */
import type { Param, SceneEffect } from '../engine/effect.ts';
import type { Glyphs } from '../engine/glyphs.ts';
import { NEON } from './neon.wgsl.ts';

const COLS = 72, ROWS = 36, DROPS = 3, SPARKS = 192, CELLS = COLS * ROWS;

/** What falls in the film: katakana, digits and a few signs, all of them mirrored. */
export const FILM: Glyphs = {
  symbols: 'モエヤキオカ7ケサスZ152ヨタワ4ネヌナ98ヒ0ホア3ウセ日¦:"=ミラリツテニハソ▪—<>|+*コシマムメ',
  font: '"Hiragino Sans", "Hiragino Kaku Gothic ProN", "Noto Sans JP", sans-serif', mirror: true,
};

const GRID = /* wgsl */ `${NEON}
const COLS = ${COLS}u; const ROWS = ${ROWS}u; const DROP = ${CELLS}u; const DROPS = ${DROPS}u; const HEARD = ${CELLS + COLS * DROPS}u;
const CELL = vec2f(${3840 / COLS}, ${2160 / ROWS}.);
const SPARK = HEARD + 1u; const SPARKS = ${SPARKS}u;
const STONE = 0u; const LENS = 1u; const VORTEX = 2u;
fn reach(k: u32) -> f32 { return W.objects[k].radius * 1.15 + 24.; }
fn hueOfColor(c: vec3f) -> f32 {
  let top = max(c.r, max(c.g, c.b)); let d = max(top - min(c.r, min(c.g, c.b)), 1e-4);
  return fract(select(select((c.r - c.g) / d + 4., (c.b - c.r) / d + 2., c.g >= top), (c.g - c.b) / d, c.r >= top) / 6. + 1.) + 1e-4;
}
`;

export type View = {
  /**  fn place(cell: vec2f) -> vec2f   where a symbol is on the screen, so objects can touch it */
  place: string;
  /**  fn down(p: vec2f) -> vec2f       which way the code falls there, length 1. Without it: down the screen */
  down?: string;
  /**  fn view(p: vec2f) -> vec3f       light at a TV pixel, from `symbol(cell, q, soft)`.
   *       `bend(p)` says how far objects shift the code there (xy) and how much smaller they make it (z) */
  view: string;
  params?: Record<string, Param>;
};

const FLAT: View = {
  place: 'fn place(cell: vec2f) -> vec2f { return cell * CELL; }',
  view: /* wgsl */ `
fn view(p0: vec2f) -> vec3f {
  let bent = bend(p0); let p = p0 + bent.xy; if (any(p < vec2f(0.)) || any(p >= W.size)) { return vec3f(0.); }
  let c = clamp(floor(p / CELL), vec2f(0.), vec2f(f32(COLS), f32(ROWS)) - 1.);
  return symbol(u32(c.y) * COLS + u32(c.x), p / CELL - c, .022 * bent.z);
}`,
};

export type Color = {
  /**  fn hueOf(col: u32, pitch: i32) -> f32   the colour a new drop takes. pitch: its note, -1 for plain rain */
  born: string;
  params: Record<string, Param>;
};

export const oneColor = (hue: number): Color => ({
  born: 'fn hueOf(col: u32, pitch: i32) -> f32 { return P.hue; }',
  params: { hue: { value: hue, min: 0, max: 1,
    from: 'nothing: a fixed setting', about: 'The colour of the code: 0 red, 0.37 the green of the film, 0.5 cyan, 0.8 magenta. New drops take it.' } },
});

export function makeMatrix(name: string, glyphs: Glyphs, color: Color, layout: View = FLAT): SceneEffect {
  const down = layout.down ?? 'fn down(p: vec2f) -> vec2f { return vec2f(0., 1.); }';
  return {
    kind: 'scene',
    name,
    glyphs,
    look: { glow: 0.3, saturation: 1.15 },
    roles: ['stone', 'lens', 'vortex'],
    params: {
      speed: { value: 1, min: 0.2, max: 2.5,
        from: 'nothing: a fixed setting', about: 'How fast the code falls.' },
      rain: { value: 1, min: 0, max: 3,
        from: 'loudness', about: 'How many drops fall. Loud music makes it pour. Columns and moments are random.' },
      trail: { value: 1, min: 0.2, max: 3,
        from: 'nothing: random', about: 'How long the symbols behind a drop stay lit.' },
      heads: { value: 1, min: 0, max: 3,
        from: 'nothing: a fixed setting', about: 'Brightness of the pale symbol at the front of each drop.' },
      notes: { value: 1, min: 0, max: 2,
        from: 'notes', about: 'Brightness of the drops that notes start: low notes left, high notes right (round the shaft in matrix shaft).' },
      rush: { value: 1, min: 0, max: 4,
        from: 'kick', about: 'How much a kick makes everything fall faster and shine for a moment.' },
      glitch: { value: 1, min: 0, max: 3,
        from: 'snare', about: 'How many blocks of code flash and change on a snare, at random places.' },
      flicker: { value: 1, min: 0, max: 4,
        from: 'hi-hat', about: 'How many symbols turn into others. A few always do, many on a hi-hat.' },
      ...color.params,
      ...layout.params,
      bend: { value: 1, min: 0, max: 2,
        from: 'circles', about: 'How far the columns bend round objects, how much a moving object drags them along, and how hard hits shake them.' },
      stain: { value: 1, min: 0, max: 2,
        from: 'circles', about: 'How much code takes the colour of an object: round it, in the rain that has touched it, and in the trail it leaves when it moves.' },
      splash: { value: 1, min: 0, max: 3,
        from: 'circles, kick and snare', about: 'How many symbols fly off objects: a few all the time, more on hits, most when they move. Directions are random.' },
      brightness: { value: 1, min: 0.2, max: 3,
        from: 'nothing: a fixed setting', about: 'Brightness of everything.' },
    },
    state: {
      count: CELLS + COLS * DROPS + 1 + SPARKS,
      // symbol: a: light, which one, hue, how lately a drop was here.  b: fading per second, flash
      // drop:   a: row, rows per second, hue, strength (0: waiting).  b: fading per second, note is on, last row, seconds to wait
      // heard:  a: last W.snareAge
      // spark:  a: position, velocity.  b: life left 0-1, symbol, hue, size
      init: i => i < CELLS ? [0, Math.floor(Math.random() * [...glyphs.symbols].length), 0, 0, 1, 0, 0, 0] : i > CELLS + COLS * DROPS ? [0, 0, 0, 0, 0, 0, 0, 0] : [0, 0, 0, 0, 1, 0, 0, Math.random() * 3],
      wgsl: /* wgsl */ `${GRID}
${layout.place}
${down}
${color.born}
fn drop(i: u32) -> State {
  let n = i - DROP; let col = n / DROPS; let me = before[i]; let r = hash(i * 31u + W.step * 7919u);
  var a = me.a; var b = me.b; b.z = a.x;
  if (n % DROPS == 2u) {
    // the last drop of a column belongs to its note, and starts in view so that it is in time
    let pitch = 12u + col * 36u / COLS; let now = note(pitch);
    let on = select(select(0., 1., now > .4), select(1., 0., now < .22), b.y > .5);
    if (on > b.y) {
      a = vec4f(floor(rand(r) * .6 * f32(ROWS)), 15. + 9. * rand(r + 1u), hueOf(col, i32(pitch)), 1.25 * P.notes);
      b.x = 1.2; b.z = a.x;
    }
    b.y = on;
  } else if (a.w <= 0.) {
    b.w -= W.dt * P.rain * (.16 + 1.5 * W.level * W.level + .5 * W.energy);
    if (b.w < 0.) {
      let from_top = rand(r + 2u) < .7;
      a = vec4f(select(floor(rand(r + 3u) * f32(ROWS) * .7), 0., from_top), mix(6., 17., rand(r + 4u)), hueOf(col, -1), mix(.45, .9, rand(r + 5u)));
      b.x = a.y / mix(9., 26., rand(r + 6u)); b.z = a.x; b.w = rand(r + 7u) * 2.;
    }
  }
  if (a.w <= 0.) { return State(a, b); }
  a.x += a.y * W.dt * P.speed * (1. + 2.2 * P.rush * W.kick);
  if (a.x > f32(ROWS)) { a.w = 0.; }
  let at = place(vec2f(f32(col) + .5, floor(a.x) + .5));
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; let gap = distance(at, o.pos) - reach(k) * 1.25;
    if (gap < 0. && o.presence > .4 && P.stain > .05) { a.z = hueOfColor(o.color.rgb); a.w = max(a.w, 1.1); }
  }
  return State(a, b);
}
// symbols that fly off objects
fn spark(i: u32) -> State {
  var a = before[i].a; var b = before[i].b; let r = hash(i * 53u + W.step * 3571u);
  if (b.x > 0.) {
    a = vec4f(a.xy + a.zw * W.dt, a.zw * exp(-1.1 * W.dt) + down(a.xy) * 900. * W.dt); b.x -= W.dt / mix(.7, 1.6, rand(i));
    if (rand(r) < 6. * W.dt) { b.y = f32(hash(r + 1u) % GLYPHS); }
    return State(a, b);
  }
  if (W.objectCount == 0u) { return State(a, b); }
  let k = i % W.objectCount; let o = W.objects[k]; let fast = min(length(o.vel) / 900., 1.);
  if (rand(r + 2u) > W.dt * P.splash * o.presence * (.35 + 9. * fast + 7. * W.hit * W.hit)) { return State(a, b); }
  // up against the rain, or backwards off a moving object
  let away = normalize(-down(o.pos) * (1. - fast) - o.vel / max(length(o.vel), 1.) * fast + dir(rand(r + 3u) * 6.28318) * .8 + 1e-4);
  return State(vec4f(o.pos + away * reach(k), away * mix(380., 1050., rand(r + 4u)) + o.vel * .35), vec4f(1., f32(hash(r + 5u) % GLYPHS), hueOfColor(o.color.rgb), mix(.7, 1.35, rand(r + 6u))));
}
fn step(i: u32) -> State {
  if (i >= SPARK) { return spark(i); }
  if (i == HEARD) { return State(vec4f(W.snareAge, 0., 0., 0.), vec4f(0.)); }
  if (i >= DROP) { return drop(i); }
  let col = i % COLS; let row = i / COLS; var a = before[i].a; var b = before[i].b;
  let r = hash(i * 17u + W.step * 6151u);
  a.x = max(a.x - b.x / P.trail * W.dt, 0.); a.w *= exp(-24. * W.dt); b.y *= exp(-6. * W.dt);
  var change = P.flicker * (.10 + 3.5 * W.hat);          // times per second
  for (var k = 0u; k < DROPS; k++) {
    let d = before[DROP + col * DROPS + k]; let y = f32(row);
    if (d.a.w <= 0. || y > floor(d.a.x) || y < floor(d.b.z)) { continue; }
    if (a.w < .98) { change = 1e6; }
    a.x = max(a.x, d.a.w); a.z = d.a.z; b.x = d.b.x * P.speed; a.w = 1.;
  }
  if (W.snareAge < before[HEARD].a.x) {
    let block = hash((col + W.step % 7u) / 9u + (row + W.step % 3u) / 3u * 64u + W.step * 977u);
    if (rand(block) < .07 * P.glitch) { a.x = max(a.x, .8); b.x = 2.2; b.y = W.snare; change = 1e6; if (a.z == 0.) { a.z = hueOf(col, -1); } }
  }
  let p = place(vec2f(f32(col), f32(row)) + .5);
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; let gap = distance(p, o.pos) - reach(k); if (gap > 700.) { continue; }
    // an object lights the code round it in its own colour, further out and stronger the faster it moves; the
    // code keeps that light, so it leaves a trail
    let fast = smoothstep(80., 900., length(o.vel));
    let near = o.presence * smoothstep(mix(130., 260., fast) + 70. * W.hit, 0., gap) * select(.6 + .5 * fast + .4 * W.hit, .75, o.role == LENS);
    if (near > .03 && near >= a.x * .7) { a.x = max(a.x, near); b.x = .9; if (P.stain > .05) { a.z = hueOfColor(o.color.rgb); } else if (a.z == 0.) { a.z = hueOf(col, -1); } }
    change += o.presence * smoothstep(300., 0., gap) * (6. * fast + select(0., 14. + 30. * W.hit, o.role == VORTEX));
  }
  if (rand(r) < change * W.dt) { a.y = f32(hash(r + 1u) % GLYPHS); }
  return State(a, b);
}`,
    },
    common: /* wgsl */ `${GRID}
${down}
// how objects shift the code at p (xy), and how much smaller it gets there (z)
fn bend(p: vec2f) -> vec3f {
  var by = vec2f(0.); var small = 1.;
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; let d = p - o.pos; let r = max(length(d), 1.); let R = reach(k); if (r > R * 7. + 900.) { continue; }
    let n = d / r; let near = exp(-max(r - R, 0.) / (R * 1.1 + 60.)); let on = o.presence * P.bend;
    if (o.role == STONE) {
      // the streamlines of water round a post. This map keeps angles, so symbols turn with the stream and keep their shape
      let f = down(o.pos); let across = vec2f(f.y, -f.x); let pull = min(R * R / (r * r), 1.) * on;
      by += (f * dot(d, f) - across * dot(d, across)) * pull; small += pull;
    } else if (o.role == LENS) {
      by -= d * min(.62 * on, .85) * near; small *= 1. - min(.55 * on, .8) * near;
    } else {
      by += turned(d, -near * on * (1.45 + .3 * sin(W.time * .7) + .5 * W.hit)) - d;
    }
    // dragged along by a moving object, and shaken by a round wave on every hit
    by -= o.vel * near * on * .16;
    let wave = (r - R - W.hitAge * 1300.) / 80.; by -= n * exp(-wave * wave) * W.hit * on * 46.;
  }
  return vec3f(by, small);
}
// one symbol: q 0-1 across it, soft: half the width of its edge, in symbols
fn symbol(i: u32, q: vec2f, soft: f32) -> vec3f {
  let s = state[i]; let light = min(s.a.x, 1.3); if (light + s.a.w < .01) { return vec3f(0.); }
  let d = glyph(u32(s.a.y), q); let body = smoothstep(-soft, soft, d); let halo = .10 * exp(min(d, 0.) * 22.);
  let tone = neon(s.a.z);
  let c = tone * light * light * .85 * (1. + .9 * P.rush * W.kick) * (body + halo)
    + (tone * .5 + .55) * body * (s.a.w * 1.5 * P.heads * min(light + .3, 1.) + s.b.y * .8);
  return c * P.brightness;
}`,
    background: /* wgsl */ `${layout.view}
fn background(p: vec2f) -> vec3f {
  var c = view(p);
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; let d = distance(p, o.pos) - reach(k); if (d > 700.) { continue; }
    let near = o.presence * smoothstep(170. + 90. * W.hit, 0., d);
    let bright = dot(c, vec3f(.3, .5, .3)); c = mix(c, o.color.rgb * bright * 2.4, min(near * P.stain, 1.) * .8) * (1. + 1.1 * near);
    c *= mix(1., smoothstep(-5., 5., d), o.presence);         // nothing is drawn under the object itself
    c += o.color.rgb * o.presence * (line(d, 3.) * (.5 + 1.4 * W.hit) + .02 * exp(-abs(d) / 50.));
  }
  return c;
}`,
    layers: [{ name: 'sparks', instances: SPARKS, vertices: 4, wgsl: /* wgsl */ `
fn vert(v: u32, i: u32) -> Corner {
  let s = state[SPARK + i]; let uv = vec2f(f32(v & 1u), f32(v >> 1u)); let half = select(0., 34. * s.b.w, s.b.x > 0.);
  return Corner(s.a.xy + turned((uv * 2. - 1.) * half, (rand(i) - .5) * 5. * (1. - s.b.x)), uv, vec4f(s.b.xyz, 0.), i);
}
fn frag(c: Corner) -> vec4f {
  let d = glyph(u32(c.data.y), c.uv); let l = min(c.data.x * 1.6, 1.);
  return vec4f((neon(c.data.z) + .25 * l) * l * (smoothstep(-.03, .03, d) + .13 * max(exp(min(d, 0.) * 20.) - .06, 0.)) * P.brightness, 0.);
}` }],
  };
}

export const matrix = makeMatrix('matrix', FILM, oneColor(0.37));
