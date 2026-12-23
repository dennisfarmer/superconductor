/** The cover of Bishop's "Pattern Recognition and Machine Learning": an orange building mirrored in
 *  rippling water. Nothing here is a picture. `scene` paints a plain facade (wall, brown band, windows,
 *  silver pipes, patches of sky), and every pixel looks it up at its own place plus the slope of the
 *  water there. Where the slope changes fast the lookup folds back on itself, and that alone makes the
 *  ovals, nested rings and packs of fine lines. */
import type { SceneEffect } from '../core/effect.ts';

const WAVES = 16, KICKS = 4, SNARES = 2, OBJECTS = 16;
const KICK = 1 + WAVES, SNARE = KICK + KICKS, WAKE = SNARE + SNARES;

/** One wave for each band of the spectrum. Turn: 0 runs sideways, 0.5 up. Size: TV pixels from crest to
 *  crest, going up. Reach: how far it shifts the reflection in calm water. */
const WAVE: [turn: number, size: number, reach: number][] = [
  [0.12, 860, 115], [0.43, 390, 82], [0.70, 236, 76], [0.27, 180, 78],
  [0.81, 148, 70], [0.56, 124, 67], [0.20, 105, 55], [0.66, 90, 46],
  [0.41, 79, 34], [0.60, 70, 23], [0.18, 62, 14], [0.52, 55, 8],
  [0.78, 49, 3], [0.36, 44, 0], [0.63, 40, 0], [0.47, 36, 0],
];
const FLAT = 0.33;    // the water is seen from low down, so waves look squeezed from top to bottom

/** A colour as it should look on the screen, 0-255, in linear light. */
const rgb = (...c: number[]) => `vec3f(${c.map(v => ((v / 255) ** 2.2).toFixed(5)).join(', ')})`;

export const reflections: SceneEffect = {
  kind: 'scene',
  name: 'reflections',
  look: { glow: 0.02, saturation: 1 },
  roles: ['stone', 'calm', 'breeze'],
  params: {
    night: { value: 0, min: 0, max: 1,
      from: 'nothing: a fixed setting', about: 'From the daylight colours of the book cover (0) to glowing lines on black water (1).' },
    waves: { value: 1, min: 0, max: 1.6,
      from: 'nothing: a fixed setting', about: 'How much the water bends the picture. 0 shows the building behind it.' },
    music: { value: 1, min: 0, max: 2,
      from: '16 bands', about: 'How much the music adds to the waves. Low sounds make long swells, high sounds fine ripples.' },
    speed: { value: 1, min: 0, max: 3,
      from: 'loudness', about: 'How fast the water flows.' },
    pulse: { value: 1, min: 0, max: 2,
      from: 'kick', about: 'Strength of the ring that runs out from a stone, or from the middle if there is none.' },
    rings: { value: 0, min: 0, max: 2,
      from: 'stone circles and bass', about: 'Strength of the steady ripples round a stone. Off by default.' },
    crease: { value: 0, min: 0, max: 2,
      from: 'snare', about: 'Strength of a straight wave that crosses the whole picture. Off by default.' },
    windows: { value: 1, min: 0, max: 1.5,
      from: 'notes', about: 'Brightness of the windows that light up. The note sets the place.' },
    harmony: { value: 1, min: 0, max: 2,
      from: 'chord', about: 'How much the chord makes the windows and sky warmer or cooler.' },
    glints: { value: 1, min: 0, max: 2,
      from: 'hi-hat', about: 'Brightness of the sparkles on the silver, at random places.' },
    lines: { value: 1, min: 0, max: 1.5,
      from: 'nothing: a fixed setting', about: 'Strength of the thin outlines and mouldings.' },
  },
  state: {
    // 0         a: loudness, warm or cool harmony, bass, hats so far.  b: last kickAge, snareAge, hatAge; kicks + 256 x snares so far
    // waves     a: reach now, its speed, direction.                    b: phase, wave numbers across and down, calm reach
    // kicks     a: age, strength, middle
    // snares    a: age, strength, side it starts from, lean
    // wakes     a: a point trailing behind each object.                b: roughness
    count: WAKE + OBJECTS,
    init: i => {
      if (i === 0) return [0, 0, 0, 0, 9, 9, 9, 0];
      if (i < KICK) {
        const [turn, size, reach] = WAVE[i - 1], x = Math.cos(turn * Math.PI), y = Math.sin(turn * Math.PI), k = 2 * Math.PI / size;
        return [reach, 0, x, y, i * 2.4, x * FLAT * k, y * k, reach];
      }
      return i < WAKE ? [99, 0, 0, 0, 0, 0, 0, 0] : [1920, 1080, 0, 0, 0, 0, 0, 0];
    },
    wgsl: /* wgsl */ `
fn step(i: u32) -> State {
  let me = before[i]; let all = before[0]; let dt = W.dt;
  let kicked = W.kickAge < all.b.x; let snared = W.snareAge < all.b.y;
  let hits = u32(all.b.w); let kicks = hits & 255u; let snares = hits >> 8u;
  if (i == 0u) {
    var warm = 0.; var sum = .3;                    // neighbours in harmony (fifths) are neighbours in colour
    for (var k = 0u; k < 12u; k++) { warm += harmony(k) * cos(f32((k * 7u) % 12u) * .5236 - 1.); sum += harmony(k); }
    // quiet passages of a normal song are still 0.65-0.7
    let loud = smoothstep(.05, .5, max(W.level * .8, W.energy)) * (.35 + .65 * smoothstep(.60, .82, W.energy));
    let ease = me.a.xyz + (vec3f(loud, warm / sum, W.bass) - me.a.xyz) * min(vec3f(1.), dt * vec3f(1.5, .8, 6.));
    return State(vec4f(ease, me.a.w + select(0., 1., W.hatAge < me.b.z)),
      vec4f(W.kickAge, W.snareAge, W.hatAge, f32(((kicks + select(0u, 1u, kicked)) & 255u) + 256u * ((snares + select(0u, 1u, snared)) & 255u))));
  }
  if (i < ${KICK}u) {
    // a spring for each wave, so the water swells and settles and never jumps
    let n = i - 1u; let x = f32(n) / 15.; let calm = me.b.w;
    let own = pow(band(n), 1.6) * mix(75., 13., pow(x, .6));
    let goal = calm * (.97 + .18 * all.a.x) + own * (.35 + .65 * all.a.x) * P.music;
    let stiff = mix(5., 13., x);
    let speed = me.a.y + ((goal - me.a.x) * stiff * stiff - me.a.y * stiff * 1.6) * dt;
    let turn = .62 * sqrt(length(me.b.yz) * 220.) * (1. + .5 * all.a.x) * P.speed;
    return State(vec4f(me.a.x + speed * dt, speed, me.a.zw), vec4f((me.b.x + turn * dt) % 6.28318530718, me.b.yzw));
  }
  if (i < ${SNARE}u) {
    if (!(kicked && kicks % ${KICKS}u == i - ${KICK}u)) { return State(vec4f(me.a.x + dt, me.a.yzw), me.b); }
    var stones = 0u; for (var k = 0u; k < W.objectCount; k++) { if (W.objects[k].role == 0u) { stones++; } }
    var middle = W.size * .5; var pick = kicks % max(stones, 1u);      // stones take turns
    for (var k = 0u; k < W.objectCount; k++) {
      if (W.objects[k].role != 0u) { continue; }
      if (pick == 0u) { middle = W.objects[k].pos; break; }
      pick--;
    }
    return State(vec4f(0., W.kick, middle), me.b);
  }
  if (i < ${WAKE}u) {
    if (!(snared && snares % ${SNARES}u == i - ${SNARE}u)) { return State(vec4f(me.a.x + dt, me.a.yzw), me.b); }
    return State(vec4f(0., W.snare, select(-1., 1., rand(snares) > .5), rand(snares + 99u) - .5), me.b);
  }
  let k = i - ${WAKE}u;
  if (k >= W.objectCount || W.objects[k].presence < .1) { return State(me.a, me.b * (1. - min(1., dt * 2.))); }
  let o = W.objects[k]; let fast = smoothstep(80., 1600., length(o.vel));
  let far = me.a.xy - o.pos; let trail = o.pos + far * (1. - min(1., dt * 1.1)) * min(1., 1300. / max(length(far), 1.));
  return State(vec4f(trail, 0., 0.), vec4f(max(me.b.x * (1. - min(1., dt * .7)), fast), 0., 0., 0.));
}`,
  },
  common: /* wgsl */ `
// how far the waves shift the reflection at p. d: what already shifts it there
fn waves(p: vec2f, d0: vec2f, rough: f32) -> vec2f {
  var d = d0;
  // patches where small ripples are stronger, as gusts leave them
  let gust = .35 + 1.1 * (.5 + .5 * sin(p.x * .0023 + state[2].b.x + 1.8 * sin(p.y * .0041 + state[3].b.x)));
  for (var k = 1u; k < ${KICK}u; k++) {
    let s = state[k]; let small = smoothstep(4., 9., f32(k));
    // each wave is bent by the larger ones under it
    let reach = s.a.x * mix(1., gust, small) + rough * small * 34. * (1.3 - f32(k) * .05);
    d += s.a.zw * vec2f(.85, 1.) * cos(dot(s.b.yz, p + d * .35) + s.b.x) * reach;
  }
  return (d - d0) * P.waves;
}
// where the three silver pipes run in the scene
fn pipe(k: u32, y: f32) -> f32 {
  return array(1130. + 60. * sin(y * .0032), 740. + 50. * sin(y * .004 + 2.), 330. + 40. * sin(y * .003 + 4.))[k];
}`,
  background: /* wgsl */ `
const WALL = ${rgb(221, 169, 110)}; const TAN = ${rgb(174, 122, 63)}; const LINE = ${rgb(98, 54, 18)};
const BROWN = ${rgb(118, 79, 34)}; const DARK = ${rgb(66, 44, 22)}; const MOSS = ${rgb(92, 82, 58)};
const CREAM = ${rgb(218, 197, 154)}; const SILVER = ${rgb(214, 216, 224)}; const STEEL = ${rgb(120, 124, 138)};
const SKY = ${rgb(122, 152, 204)}; const INK = ${rgb(46, 40, 36)}; const WHITE = ${rgb(250, 248, 244)};
const EMBER = vec3f(1.5, .42, .07); const MOON = vec3f(.85, 1.05, 1.5); const DEEP = vec3f(.05, .35, 1.6);

var<private> day: vec3f; var<private> dusk: vec3f;      // the colour painted so far, by day and by night
var<private> qx: vec2f; var<private> qy: vec2f;         // how far the lookup moves to the next pixel across and down

fn paint(c: vec3f, light: vec3f, a: f32) { day = mix(day, c, a); dusk = mix(dusk, light, a); }
// how much of a pixel lies between a and b, when the pixel covers a width w around x
fn cover(x: f32, a: f32, b: f32, w: f32) -> f32 { return clamp((min(x + w * .5, b) - max(x - w * .5, a)) / w, 0., 1.); }
// a soft line, for the shade beside an edge
fn soft(x: f32, middle: f32, half: f32, w: f32) -> f32 { let h = half + w * .5; let e = clamp(1. - abs(x - middle) / h, 0., 1.); return e * e * (3. - 2. * e) * half / h; }
// the same for stripes: part of each unit is filled
fn stripes(x: f32, part: f32, w: f32) -> f32 {
  let a = x - w * .5; let b = x + w * .5;
  return clamp(((floor(b) - floor(a)) * part + min(fract(b), part) - min(fract(a), part)) / w, 0., 1.);
}
// a rounded window. x: distance from its edge, inside is negative; y: width of a pixel there
fn window(q: vec2f, middle: vec2f, half: vec2f) -> vec2f {
  let e = (q - middle) / half; let e2 = e * e; let r = pow(dot(e2, e2), .25);
  let g = e2 * e / half / max(r * r * r, .001); let steep = max(length(g), .0001);
  return vec2f((r - 1.) / steep, length(vec2f(dot(g, qx), dot(g, qy))) / steep * 1.5 + 2.);
}
fn inside(f: vec2f, grow: f32) -> f32 { return clamp(.5 - (f.x - grow) / f.y, 0., 1.); }

fn scene(q: vec2f) {
  let w = vec2f(length(vec2f(qx.x, qy.x)), length(vec2f(qx.y, qy.y))) * 1.5 + 2.5;
  let me = state[0];
  day = WALL; dusk = vec3f(.0012, .0006, .0004);

  // floors: broad darker courses, and mouldings: packs of thin lines, brown on the left and grey on the right
  let tall = 390.; let floor_ = floor(q.y / tall); let y = q.y - floor_ * tall; let odd = rand(u32(i32(floor_) + 500));
  let side = smoothstep(1700., 2300., q.x); let c1 = 40. + 70. * odd;
  paint(TAN, vec3f(.004, .0016, .0006), .95 * soft(y, 330., 75., w.y));
  day *= 1. - .14 * soft(fract(q.x / 700.), .5, .35, w.x / 700.);
  paint(TAN, vec3f(.008, .003, .001), .85 * cover(y, c1, c1 + 56., w.y));
  paint(BROWN, vec3f(.004, .0016, .0006), (.35 + .4 * odd) * cover(y, c1 + 12., c1 + 30., w.y));
  let grey = mix(LINE, ${rgb(96, 90, 70)}, side * .8); let gl = mix(EMBER, vec3f(.16, .42, .52), side * .85);
  paint(TAN, vec3f(.012, .004, .001), P.lines * .7 * min(1., soft(y, c1 - 2., 22., w.y) + soft(y, c1 + 58., 20., w.y) + soft(y, 322., 26., w.y)));
  paint(grey, gl, min(1., P.lines * (cover(y, c1 - 5., c1 + 4., w.y) + cover(y, c1 + 56., c1 + 64., w.y) + .9 * cover(y, c1 + 80., c1 + 86., w.y) + .8 * side * cover(y, c1 + 96., c1 + 101., w.y)
    + cover(y, 317., 325., w.y) + .8 * cover(y, 334., 338., w.y) * side)));
  paint(${rgb(236, 214, 180)}, vec3f(.07, .10, .11), P.lines * .7 * side * (cover(y, 326., 333., w.y) + cover(y, c1 + 64., c1 + 72., w.y) + cover(y, c1 + 87., c1 + 95., w.y)));
  // joints from top to bottom
  let jx = q.x + 60. * sin(q.y * .003); let j = stripes(jx / 470. + .3, .013, w.x / 470.);
  paint(TAN, vec3f(.012, .004, .001), P.lines * .5 * stripes(jx / 470. + .32, .05, w.x / 470. + .03)); paint(LINE, EMBER * .8, P.lines * .85 * j);

  // windows in every floor. Left: cream. Right: shutters
  let wide = 270.; let col = floor((q.x + 90. * odd) / wide); let x = q.x + 90. * odd - col * wide;
  let seed = u32(i32(col) * 57 + i32(floor_) * 1009 + 90000); let r1 = rand(seed); let r2 = rand(seed + 7u);
  let mid = vec2f(wide * (.42 + .16 * r1), 215. + 30. * r2);
  let left = smoothstep(1600., 1100., q.x);
  if (r1 < left * 1.1) {
    let f = window(vec2f(x, y), mid, vec2f(68. + 28. * r2, 46. + 20. * r1));
    paint(LINE, EMBER, inside(f, 9.));
    paint(mix(CREAM, select(${rgb(206, 208, 190)}, ${rgb(240, 200, 140)}, me.a.y > 0.), min(1., abs(me.a.y) * P.harmony)), vec3f(.075, .027, .006), inside(f, 0.));
    paint(TAN, EMBER * .3, .5 * (inside(f, -26.) - inside(f, -30.)));
  } else if (r2 > .68) {
    let half = vec2f(26. + 34. * r1, 34. + 18. * r2 - 16. * r1);
    let here = cover(x, mid.x - half.x, mid.x + half.x, w.x) * cover(y, mid.y - half.y, mid.y + half.y, w.y);
    let slat = select(vec2f(y, w.y), vec2f(x, w.x), r1 > .4) / 17.;
    paint(LINE, EMBER * .8, cover(x, mid.x - half.x - 7., mid.x + half.x + 7., w.x) * cover(y, mid.y - half.y - 7., mid.y + half.y + 7., w.y));
    paint(TAN, vec3f(.02, .025, .04), here);
    paint(INK, vec3f(0.), here * stripes(slat.x, .36, slat.y));
    paint(WHITE, MOON * .7, here * stripes(slat.x + .5, .24, slat.y) * .9);
  } else if (r2 > .25) {
    let f = window(vec2f(x, y), mid, vec2f(34. + 50. * r1, 28. + 30. * r2));
    paint(TAN, vec3f(.012, .004, .001), .8 * inside(vec2f(f.x, f.y + 30.), 14.));
    paint(LINE, EMBER, inside(f, 6.));
    paint(mix(BROWN, TAN, step(r1, .35) * .7), vec3f(.02, .007, .002), inside(f, 0.));
    paint(MOSS, vec3f(.01, .016, .02), .6 * inside(vec2f(f.x, f.y + 14.), -16.));
  }

  // the brown band down the middle, with a pale trim beside it
  let bx = q.x - 1930. - 70. * sin(q.y * .0021 + 1.) ; let half = 150. + 30. * sin(q.y * .0047);
  paint(LINE, EMBER * .8, P.lines * (cover(abs(bx), half + 24., half + 31., w.x)));
  paint(LINE, EMBER, cover(abs(bx), -999., half + 5., w.x));
  let band_ = cover(abs(bx), -999., half, w.x);
  paint(BROWN, vec3f(.008, .003, .001), band_);
  paint(DARK, vec3f(0.), band_ * .55 * smoothstep(40. + w.x, 0., abs(bx + 60.)));
  paint(MOSS, vec3f(.01, .016, .02), band_ * .7 * cover(y, 180., 215., w.y));

  for (var k = 0; k < 2; k++) {
    let up = f32(k); let on = step(.25, fract(odd * 7. + up * .4));
    let lamp = window(vec2f(bx, y), vec2f(150. * (fract(odd * 3. + up * .55) - .5), 105. + 190. * up), vec2f(62., 34.));
    paint(DARK, EMBER * .1, .8 * on * inside(vec2f(lamp.x, lamp.y + 40.), 26.));
    paint(LINE, EMBER, on * inside(lamp, 9.)); paint(WALL, vec3f(.05, .018, .004), on * inside(lamp, 0.));
    paint(LINE, EMBER * .6, on * .8 * (inside(lamp, -13.) - inside(lamp, -19.)));
  }

  // silver pipes and sills: dark edge, white core, grey-blue shade
  for (var k = 0u; k < 3u; k++) { silver(q.x - pipe(k, q.y), 21. - 3. * f32(k), w.x, 1.); }
  silver(q.x - 2700., 8., w.x, cover(fract(q.y / 700.), .1, .4, w.y / 700.));
  silver(y - 372., 8., w.y, cover(q.x, 200., 1250., w.x) * step(.35, odd));

  // sky between the roofs, low on the right
  let sc = floor(q / vec2f(430., 270.)); let sr = rand(u32(i32(sc.x) * 31 + i32(sc.y) * 717 + 70000));
  if (q.x > 2580. && q.y > 1350. && sr > .48) {
    let f = window(q, (sc + vec2f(.5, .5)) * vec2f(430., 270.), vec2f(105., 40.));
    paint(LINE, EMBER, inside(f, 18.)); paint(INK, vec3f(0.), inside(f, 10.));
    paint(mix(SKY, ${rgb(112, 170, 190)}, clamp(-me.a.y * P.harmony, 0., 1.)), DEEP, inside(f, 0.));
  }

  // a window for each note: across by its name, C to B, up by its octave
  let nc = floor(q / vec2f(320., 540.));
  if (nc.x >= 0. && nc.x < 12. && nc.y >= 0. && nc.y < 4.) {
    let n = u32(nc.x) + 12u * (3u - u32(nc.y)); let on = smoothstep(.12, .6, note(n)) * P.windows;
    if (on > .003) {
      let at = (nc + vec2f(.5, .32 + .36 * rand(n + 40u))) * vec2f(320., 540.);
      let f = window(q, at, vec2f(118., 74.) * (.55 + .45 * min(on, 1.)));
      let blue = (n * 5u) % 3u == 0u; let a = min(on * 1.6, 1.);
      paint(LINE, EMBER, (inside(f, 11.) - inside(f, 0.)) * a);
      paint(select(${rgb(255, 240, 200)}, ${rgb(150, 188, 240)}, blue), select(vec3f(2.2, 1.3, .5), DEEP * 1.4, blue), inside(f, 0.) * a);
      paint(select(TAN, SKY, blue), EMBER * .5, .6 * (inside(f, -26.) - inside(f, -31.)) * a);
    }
  }
}

fn silver(x: f32, half: f32, w: f32, a: f32) {
  paint(TAN, vec3f(.008, .003, .001), a * .7 * soft(x, 0., half * 3.5, w));
  paint(INK, EMBER * .25, a * cover(x, -half - 6., half + 4., w));
  paint(STEEL, MOON * .12, a * cover(x, -half, half, w));
  paint(SILVER, MOON * .9, a * .9 * soft(x, half * .1, half * .95, w));
  paint(WHITE, MOON * 2., a * cover(x, -half * .1, half * .5, w));
}

fn background(p: vec2f) -> vec3f {
  let me = state[0];
  var flat_ = 1.; var lull = 1.; var rough = 0.; var lit = 0.; var solid = 0.; var rim = 0.;
  var d = vec2f(0.);            // how far the slope of the water shifts the reflection
  var at = p;                   // where the waves are read, bent round the stones

  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; let e = p - o.pos; let r = max(length(e), 1.); let u = e / r;
    let edge = o.radius * o.presence;
    solid = max(solid, smoothstep(1.5, -1.5, r - edge)); rim = max(rim, smoothstep(9., 5., abs(r - edge - 5.)) * o.presence);
    if (o.role == 0u) {
      let out = max(r - edge, 0.);
      lull *= 1. - .75 * o.presence * exp(-out * out / 90000.);
      at -= e * min(1., edge * edge / (r * r)) * .9;
      d += u * vec2f(.6, 1.) * o.presence * P.rings * (90. + 130. * me.a.z * P.music) * sin(out * .050 - W.time * 5.) * exp(-out / 230.);
    } else if (o.role == 1u) {
      flat_ *= 1. - o.presence * smoothstep(edge * 2.2 + 420., edge + 60., r);
    } else {
      let tail = state[${WAKE}u + k]; let back = tail.a.xy - o.pos;
      let along = clamp(dot(e, back) / max(dot(back, back), 1.), 0., 1.);
      let near = length(e - back * along) / (o.radius + 130. + 160. * along);
      rough = max(rough, o.presence * tail.b.x * exp(-near * near * 1.4) + o.presence * .25 * exp(-r * r / 60000.));
    }
  }

  d += waves(at, d, rough) * lull;
  // a ring for each of the last kicks
  for (var k = ${KICK}u; k < ${SNARE}u; k++) {
    let s = state[k].a; let e = (p - s.zw) * vec2f(1., 1.7); let r = max(length(e), 1.);
    let x = (r - 60. - s.x * 1500.) / 120.;
    let high = P.pulse * s.y * exp(-x * x * .5 - s.x * .9);
    d += e / r * vec2f(.7, 1.) * 200. * high * sin(x * 2.4); lit += high * cos(x * 2.4);
  }
  // a sharp crease for each of the last snares
  for (var k = ${SNARE}u; k < ${WAKE}u; k++) {
    let s = state[k].a; let x = (s.z * (p.x - W.size.x * .5) + W.size.x * .5 + 200. + (p.y - 1080.) * s.w - s.x * 3400.) / 95.;
    let high = P.crease * s.y * exp(-abs(x) * 1.6 - s.x * .5);
    d += vec2f(-.5 * s.z, 1.) * 190. * high * x; lit += .8 * high * (1. - abs(x));
  }
  let q = p + d * flat_;
  qx = dpdx(q); qy = dpdy(q);
  scene(q);

  // the face of a ring or crease that leans to the light is a little brighter
  day *= 1. + .42 * lit * flat_; dusk *= 1. + 1.2 * max(lit, -.6) * flat_;
  day = mix(day, DARK, rim); dusk = mix(dusk, EMBER, rim);
  day = mix(day, INK * .5, solid); dusk *= 1. - solid;
  // undo the roll-off of the final picture, so colours come out as written
  let sun = (1. - P.night) * (1. - P.night);      // daylight goes first, then the lines glow
  return -log(1. - min(day, vec3f(.985))) * sun + dusk * P.night;
}`,
  layers: [{
    // hats: stars of light on the silver pipes, in new places each time
    name: 'glints', instances: 36, vertices: 4,
    wgsl: /* wgsl */ `
fn vert(v: u32, i: u32) -> Corner {
  let seed = u32(state[0].a.w) * 64u + i; let k = i % 3u;
  var p = vec2f(pipe(k, 0.), W.size.y * rand(seed));
  var off = 0.;
  for (var n = 0; n < 6; n++) { let q = p + waves(p, vec2f(0.), 0.); off = pipe(k, q.y) - q.x; p.x += off * .5; }
  let uv = vec2f(f32(v & 1u), f32(v >> 1u)) * 2. - 1.;
  for (var n = 0u; n < W.objectCount; n++) { if (distance(p, W.objects[n].pos) < W.objects[n].radius + 40.) { off = 99.; } }
  let size = select(0., (60. + 90. * rand(seed + 5u)) * (.5 + .5 * W.hat), abs(off) < 40. && W.hat * P.glints > .02);
  return Corner(p + uv * size, uv, vec4f(W.hat * P.glints), i);
}
fn frag(c: Corner) -> vec4f {
  let s = abs(c.uv);
  let ray = exp(-s.x * 5. - s.y * 60.) + exp(-s.y * 5. - s.x * 60.) + smoothstep(.16, .04, length(s));
  return vec4f(vec3f(4.5, 5., 6.) * ray * c.data.x * smoothstep(1., .7, max(s.x, s.y)), 0.);
}`,
  }],
};
