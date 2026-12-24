/** A dark circuit board from above. Three chips send light along the copper: every trace belongs to a note and
 *  carries a pulse outward when it sounds, kicks send a hot surge through many traces at once, snares spark at
 *  the holes where traces end, and the largest chip shows the spectrum. */
import type { SceneEffect } from '../engine/effect.ts';
import { NEON } from './neon.wgsl.ts';

const PITCH = 32, WIDE = 120, HIGH = 68;       // the routing grid, in TV pixels and squares
const CHIPS = [{ x: 60, y: 34, w: 11, h: 8 }, { x: 24, y: 20, w: 6, h: 6 }, { x: 97, y: 49, w: 7, h: 5 }];
const WAYS = [[1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, -1], [1, -1]];

/** Lays the traces like a real board: out of a chip's pins, straight or at 45 degrees, never touching. */
function route() {
  let seed = 7;
  const random = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
  const used = new Uint8Array(WIDE * HIGH), segments: number[][] = [], lengths: number[] = [];
  const free = (x: number, y: number) => x > 0 && y > 0 && x < WIDE && y < HIGH && !used[y * WIDE + x];
  for (const c of CHIPS) for (let y = c.y - c.h - 1; y <= c.y + c.h + 1; y++) for (let x = c.x - c.w - 1; x <= c.x + c.w + 1; x++) used[y * WIDE + x] = 1;
  const trace = (x: number, y: number, way: number, longest: number, start: number) => {
    const path = [[x, y]]; let last = -1, steps = 0;
    const can = (w: number) => {
      const [dx, dy] = WAYS[w];
      return free(x + dx, y + dy) && !(dx && dy && !free(x + dx, y) && !free(x, y + dy));
    };
    while (steps < longest) {
      const lean = random() < 0.09 ? (random() < 0.5 ? 1 : 7) : 0;
      const next = [lean, 0, 1, 7].map(t => (way + t) % 8).find(can);
      if (next === undefined) break;
      if (next !== last) { path.push([x, y]); last = next; }
      way = next; x += WAYS[way][0]; y += WAYS[way][1]; used[y * WIDE + x] = 1; steps++;
      path[path.length - (path.length > 1 ? 1 : 0)] = [x, y];
      if (path.length === 1) path.push([x, y]);
    }
    if (steps < 3) return;
    const net = lengths.length; let far = start;
    const points = path.filter((p, i) => i === 0 || p[0] !== path[i - 1][0] || p[1] !== path[i - 1][1]);
    for (let i = 1; i < points.length; i++) {
      const [ax, ay] = points[i - 1], [bx, by] = points[i];
      segments.push([ax * PITCH, ay * PITCH, bx * PITCH, by * PITCH, far, net, i === 1 ? 1 : 0, i === points.length - 1 ? 1 : 0]);
      far += Math.hypot(bx - ax, by - ay) * PITCH;
    }
    lengths.push(far);
  };
  for (const c of CHIPS) {
    const pins: number[][] = [];
    for (let x = c.x - c.w + 1; x < c.x + c.w; x++) pins.push([x, c.y - c.h - 1, 6], [x, c.y + c.h + 1, 2]);
    for (let y = c.y - c.h + 1; y < c.y + c.h; y++) pins.push([c.x - c.w - 1, y, 4], [c.x + c.w + 1, y, 0]);
    for (const [x, y, way] of pins) trace(x, y, way, 14 + random() * 60, 0);
  }
  for (let i = 0; i < 420; i++) {
    const x = 1 + Math.floor(random() * (WIDE - 1)), y = 1 + Math.floor(random() * (HIGH - 1));
    if (free(x, y)) { used[y * WIDE + x] = 1; trace(x, y, Math.floor(random() * 4) * 2, 6 + random() * 26, 200 + random() * 900); }
  }
  return { segments, lengths };
}
const { segments, lengths } = route(), NETS = lengths.length;

export const circuit: SceneEffect = {
  kind: 'scene',
  name: 'circuit',
  look: { glow: 0.32, saturation: 1.2 },
  roles: ['power', 'antenna', 'cut'],
  params: {
    speed: { value: 1, min: 0.2, max: 3,
      from: 'nothing: a fixed setting', about: 'How fast pulses run along the traces.' },
    tail: { value: 1, min: 0.2, max: 4,
      from: 'nothing: a fixed setting', about: 'Length of the light behind each pulse.' },
    notes: { value: 1, min: 0, max: 3,
      from: 'notes', about: 'Brightness of the pulses that notes send. The pitch chooses the traces and the colour.' },
    surge: { value: 1, min: 0, max: 3,
      from: 'kick', about: 'Brightness of the hot pulses a kick sends through a third of the traces, chosen at random.' },
    sparks: { value: 1, min: 0, max: 3,
      from: 'snare and hi-hat', about: 'Brightness of the flashes where traces end, at random places. Many on a snare, a few on a hi-hat.' },
    copper: { value: 1, min: 0, max: 4,
      from: 'bass', about: 'Brightness of the resting traces. Bass makes them breathe.' },
    spectrum: { value: 1, min: 0, max: 3,
      from: 'the 16 bands', about: 'Brightness of the lit cells on the chips, low notes on the left.' },
  },
  state: {
    count: NETS + segments.length,
    // net: a: seconds since its last three notes, and since its last kick.  b: which note is next, note is on, last W.kickAge, power near it
    // segment: a: from, to.  b: how far along the trace it starts, net, first of its trace, last of its trace
    init: i => i < NETS ? [99, 99, 99, 99, 0, 0, 9, 0] : segments[i - NETS],
    wgsl: /* wgsl */ `
const NETS = ${NETS}u;
fn step(i: u32) -> State {
  var a = before[i].a; var b = before[i].b;
  if (i >= NETS) { return State(a, b); }
  a = min(a + W.dt, vec4f(99.));
  let now = note(12u + hash(i * 7u + 3u) % 36u); let on = select(select(0., 1., now > .38), select(1., 0., now < .22), b.y > .5);
  if (on > b.y) { a[u32(b.x)] = 0.; b.x = f32((u32(b.x) + 1u) % 3u); }
  b.y = on;
  if (W.kickAge < b.z && rand(i * 13u + W.step * 389u) < .34) { a.w = 0.; }
  b.z = W.kickAge;
  return State(a, b);
}`,
  },
  common: /* wgsl */ `${NEON}
const NETS = ${NETS}u;
const CHIPS = array(${CHIPS.map(c => `vec4f(${c.x * PITCH}., ${c.y * PITCH}., ${c.w * PITCH}., ${c.h * PITCH}.)`).join(', ')});
fn box(p: vec2f, half: vec2f, round: f32) -> f32 { let q = abs(p) - half + round; return length(max(q, vec2f(0.))) + min(max(q.x, q.y), 0.) - round; }
fn hueOf(net: u32) -> f32 { return .47 + .42 * fract(pitchHue(hash(net * 7u + 3u) % 36u) * 1.0 + .1); }        // cyan to magenta
`,
  background: /* wgsl */ `
fn background(p: vec2f) -> vec3f {
  let grid = abs(fract(p / ${PITCH}. + .5) - .5) * ${PITCH}.;
  var c = vec3f(.0004, .0011, .0013) + vec3f(.002, .010, .010) * smoothstep(2.6, 1.2, length(grid));
  for (var k = 0; k < 3; k++) {
    let chip = CHIPS[k]; let q = p - chip.xy; let d = box(q, chip.zw, 14.);
    if (d > 60.) { continue; }
    let tint = neon(.5 + .12 * f32(k));
    if (d < 0.) {
      c = vec3f(.0008, .0012, .0018);
      let cells = floor(chip.zw / 26.) - 1.; let at = floor(q / 26. + .5);
      if (abs(at.x) <= cells.x && abs(at.y) <= cells.y) {
        let low = u32((at.x + cells.x) / (2. * cells.x + 1.) * 16.); let high = pow(band(low), 1.4) * 1.5 * (cells.y + 1.);
        let lit = smoothstep(.4, -.4, abs(at.y) - high);
        c += mix(tint, vec3f(1., .25, .5), abs(at.y) / (cells.y + 1.)) * (.012 + .55 * lit * P.spectrum) * smoothstep(8.5, 7., max(abs(q.x - at.x * 26.), abs(q.y - at.y * 26.)));
      }
      c += tint * line(d + 12., 1.8) * .10;
    }
    c += tint * line(d, 2.4) * (.30 + 1.6 * W.kick * P.surge) + tint * exp(-max(d, 0.) / 26.) * step(0., d) * .05 * W.kick * P.surge;
  }
  return c;
}`,
  layers: [
    { name: 'traces', instances: segments.length, vertices: 4, wgsl: /* wgsl */ `
fn vert(v: u32, i: u32) -> Corner {
  let s = state[NETS + i]; let way = s.a.zw - s.a.xy; let long = length(way); let u = way / long;
  let x = select(-15., long + 15., (v & 1u) == 1u); let y = f32(v >> 1u) * 30. - 15.;
  return Corner(s.a.xy + u * x + vec2f(-u.y, u.x) * y, vec2f(x, y), vec4f(long, s.b.x, s.b.z, s.b.w), i);
}
fn frag(c: Corner) -> vec4f {
  let net = u32(state[NETS + c.id].b.y); let s = state[net]; let tint = neon(hueOf(net));
  let long = c.data.x; let x = clamp(c.uv.x, 0., long); let along = c.data.y + x;
  let d = length(c.uv - vec2f(x, 0.)); let r = length(c.uv - vec2f(long, 0.));
  let hole = c.data.w > .5; if (d > 15.) { return vec4f(0.); }
  let wire = select(smoothstep(3.6, 2.2, d), max(smoothstep(3.6, 2.2, d) * smoothstep(7., 9., r), smoothstep(2.6, 1.4, abs(r - 9.))), hole);
  // light: where each pulse is now, brighter in front and trailing off behind
  var pulse = 0.;
  for (var k = 0; k < 3; k++) {
    let gap = s.a[k] * 1500. * P.speed - along;
    pulse += select(exp(-gap * gap / 260.), exp(-gap / (190. * P.tail)), gap > 0.) * exp(-s.a[k] * .7) * step(s.a[k], 8.);
  }
  let gap = s.a.w * 2600. * P.speed - along;
  let hot = select(exp(-gap * gap / 500.), exp(-gap / (300. * P.tail)), gap > 0.) * exp(-s.a.w * 1.6) * step(s.a.w, 8.);
  var light = tint * pulse * 1.5 * P.notes + vec3f(1., .30, .06) * hot * 1.1 * P.surge;
  light += vec3f(.6) * (pow(min(pulse, 1.), 6.) * P.notes + pow(hot, 6.) * P.surge) ;
  var rest = tint * .022 * P.copper * (.6 + 2.2 * W.bass * W.bass);
  var show = 1.;
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; let away = distance(c.pos, o.pos) - o.radius * 1.15; if (away > 1500.) { continue; }
    if (o.role == 0u) {
      let near = o.presence * smoothstep(430., 0., away); let run = fract((away * .0022) - W.beats);
      light += o.color.rgb * near * (.25 + 1.3 * pow(1. - run, 5.));
    } else if (o.role == 1u) {
      light += mix(o.color.rgb, vec3f(1.), .3) * o.presence * line(away - W.hitAge * 1500., 80.) * exp(-W.hitAge * 2.6) * 2.2;
    } else { show *= mix(1., smoothstep(30., 190., away), o.presence); }
  }
  // sparks at the holes
  if (hole) {
    let turn = u32(max(W.time - W.snareAge, 0.) * 7. + .5); let tick = u32(max(W.time - W.hatAge, 0.) * 7. + .5);
    let lit = step(rand(c.id * 31u + turn * 77u), .30) * W.snare + step(rand(c.id * 17u + tick * 91u), .07) * W.hat * 1.4;
    light += vec3f(.8, .95, 1.) * lit * P.sparks * exp(-abs(r - 9.) * .22) * 2.2;
  }
  let halo = exp(-d * .19) * .12 * smoothstep(15., 8., d);
  return vec4f(((rest + light) * wire + light * halo) * show, 0.);
}` },
    { name: 'objects', instances: 16, vertices: 4, wgsl: /* wgsl */ `
fn vert(v: u32, i: u32) -> Corner {
  let uv = vec2f(f32(v & 1u), f32(v >> 1u)) * 2. - 1.;
  if (i >= W.objectCount) { return Corner(vec2f(-9e3), uv, vec4f(0.), i); }
  let o = W.objects[i]; let half = o.radius * 1.15 + 60.;
  return Corner(o.pos + uv * half, uv * half, vec4f(o.color.rgb, o.presence), i);
}
fn frag(c: Corner) -> vec4f {
  let o = W.objects[c.id]; let r = length(c.uv); let d = r - o.radius * 1.15; let a = atan2(c.uv.y, c.uv.x);
  let cover = smoothstep(2., -2., d);
  let pads = smoothstep(.62, .52, abs(fract(a / 6.28318 * 28.) - .5) * 2.) * smoothstep(26., 23., d) * smoothstep(5., 8., d);
  var light = c.data.rgb * line(d, 2.6) * (.6 + 1.5 * W.hit) + c.data.rgb * pads * (.12 + .8 * W.hit);
  if (o.role == 2u) { light = vec3f(1., .12, .05) * line(d, 2.6) * step(.35, fract(a / 6.28318 * 20. + W.beats * .25)) * (.5 + W.hit); }
  return vec4f(vec3f(.0006) * cover + light, cover) * c.data.w;
}` },
  ],
};
