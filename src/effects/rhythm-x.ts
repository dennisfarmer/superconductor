/** The scene of an indoor percussion show (Rhythm X, 2023) from above: a marbled floor mat with silk of the
 *  same pattern over it. `marbled-silk` is only the fabric. The mat
 *  is paint on water, and the silk lifts into domes wherever something is under it.
 *
 *  The dye holds no colour, as carried colour blurs. rg: how far the paint here has been carried (add it
 *  to a place to get where that paint started), b: light from notes (amber above 0, violet below),
 *  a: height of the silk. `look` works out the pattern where the paint started, so its lines stay sharp. */
import type { FluidEffect } from '../engine/effect.ts';

/** The marbling, how objects reach into it, and its bands and lines. `marbled-silk` uses them too. */
export const MARBLE = /* wgsl */ `fn dir(a: f32) -> vec2f { return vec2f(cos(a), sin(a)); }
fn turned(p: vec2f, a: f32) -> vec2f { let c = cos(a); let s = sin(a); return vec2f(p.x * c - p.y * s, p.x * s + p.y * c); }
fn corner(g: vec2i) -> vec2f {
  var h = (bitcast<u32>(g.x) * 1597334677u) ^ (bitcast<u32>(g.y) * 3812015801u);
  h = (h ^ (h >> 15u)) * 2246822519u; h ^= h >> 13u;
  return vec2f(f32(h & 0xffffu), f32(h >> 16u)) / 32768. - 1.;
}
// smooth noise, about -0.8 to 0.8
fn noise(p: vec2f) -> f32 {
  let c = floor(p); let f = p - c; let g = vec2i(c);
  let u = f * f * f * (f * (f * 6. - 15.) + 10.);
  return mix(mix(dot(corner(g), f), dot(corner(g + vec2i(1, 0)), f - vec2f(1., 0.)), u.x),
             mix(dot(corner(g + vec2i(0, 1)), f - vec2f(0., 1.)), dot(corner(g + 1), f - 1.), u.x), u.y);
}
// the marbling. x: a height whose contour lines are the pattern; yz: slow noise for veins and patches
fn marble(q: vec2f, t: f32) -> vec3f {
  let a = vec2f(noise(q + vec2f(0., t)), noise(q + vec2f(31.7, -t)));
  let b = q * 1.7 + a * 2.6;
  let c = b + 1.1 * vec2f(noise(b + vec2f(7.1, t * 1.3)), noise(b + vec2f(-t, 53.)));
  return vec3f(noise(c) + .45 * noise(c * 2.1 + 9.), a);
}

`;
export const REACH = /* wgsl */ `// how strongly an object acts here: most in its middle, fading out well beyond its edge, with no step anywhere
fn reach(o: Object, p: vec2f) -> f32 {
  let d = (p - o.pos) / (o.radius * 1.5 + 170.);
  return exp(-dot(d, d)) * o.presence * P.circles;
}
`;
export const MARKS = /* wgsl */ `// orange, copper or violet: where the harmony leans, by the circle of fifths
fn accent() -> vec3f {
  var c = vec3f(1.1, .22, .015) * .15; var sum = .15;
  for (var k = 0u; k < 12u; k++) {
    let w = harmony(k) * harmony(k); let g = (k * 7u) % 12u;
    c += w * select(select(vec3f(.30, .035, 1.05), vec3f(1.0, .30, .16), g < 8u), vec3f(1.3, .30, .01), g < 4u); sum += w;
  }
  return c / sum;
}

// one band between two contour lines, f 0-1 across it: bright on one side, its shade from its number
fn stripe(n: f32, f: f32, grad: f32, wide: f32, crowded: f32, onSilk: bool, lean: vec3f) -> vec3f {
  let k = i32(n) + 450;
  let shade = rand(u32(k)); let deep = k % 5 == 3; let special = k % 9 == 4;
  let inner = max(f / grad - wide * .5, 0.);
  let fall = mix(mix(exp(-f * mix(.3, 3.2, P.night)), exp(-inner / 7.), smoothstep(.5, 1., P.night)), .75, crowded);
  if (onSilk) {
    var c = mix(vec3f(1.45, .34, .085), vec3f(2.7, .80, .23), shade);
    if (special) { c = mix(c, lean + .12, .5); }
    if (deep && shade < .5) { c = mix(c, vec3f(.16, .035, .03), .8); }
    return mix(c, vec3f(1.9, .52, .14) * (1. - .6 * P.night * P.night), crowded) * mix(1., fall, .85);
  }
  var c = mix(vec3f(.80, .115, .006), vec3f(2.0, .44, .035), shade);
  if (special) { c = mix(c, lean, .85); }
  if (deep) { c = vec3f(.050, .008, .024); }
  return mix(c, vec3f(1.2, .235, .018) * (1. - .7 * P.night * P.night), crowded) * fall;
}

// the pattern at height u: rgb the bands, a the lines
fn marks(u: f32, grad: f32, px: f32, onSilk: bool, lean: vec3f) -> vec4f {
  let n = floor(u); let f = u - n;
  let near = min(f, 1. - f) / grad;                                   // TV pixels to the nearest line
  let wide = clamp(.10 / grad * (.6 + rand(u32(i32(n) + 900))), P.thickness, 20.);
  let aa = px * .8 + .012 / grad;                                     // softer where the pattern is nearly flat and small errors show
  let crowded = smoothstep(.22, .60, grad * P.thickness);             // too fine to draw: use the average
  // a pixel on a boundary gets some of both bands
  var color = stripe(n, f, grad, wide, crowded, onSilk, lean);
  if (near < px) {
    let other = stripe(select(n + 1., n - 1., f < .5), select(0., 1., f < .5), grad, wide, crowded, onSilk, lean);
    color = mix(color, other, .5 * smoothstep(px, 0., near));
  }
  return vec4f(color, mix(1. - smoothstep(wide * .5 - aa * .5, wide * .5 + aa, near), .25, crowded));
}

`;

export const rhythmX: FluidEffect = {
  kind: 'fluid',
  solid: false,
  name: 'rhythm_x',
  roles: ['performer', 'lift', 'spin'],
  look: { glow: 0.08, saturation: 1.05 },
  params: {
    fade: { value: 0.15, min: 0.03, max: 0.5,
      from: 'nothing: a fixed setting', about: 'How quickly the paint drifts back to where it started. Higher is faster and tidier.' },
    curl: { value: 0.5, min: 0, max: 3,
      from: 'nothing: a fixed setting', about: 'How strongly the paint curls into small whirls.' },
    flow: { value: 1, min: 0, max: 3,
      from: 'bass', about: 'How strongly bass moves the marbling. The direction drifts slowly at random.' },
    kick: { value: 1, min: 0, max: 2,
      from: 'kick', about: 'How high a kick lifts the silk, and how hard the air under it pushes the paint away.' },
    snare: { value: 1, min: 0, max: 2.5,
      from: 'snare', about: 'Strength of the small curved ripple a snare sends over the silk. It starts at a varying place.' },
    flutter: { value: 1, min: 0, max: 3,
      from: 'hi-hat', about: 'How much the glowing edge of the mat trembles and flickers.' },
    notes: { value: 1, min: 0, max: 3,
      from: 'notes', about: 'How brightly notes light up the bands. Low notes are on the left, high ones on the right.' },
    silk: { value: 1, min: 0, max: 1.6,
      from: 'loudness, build-up and kick', about: 'Height of the silk, and of the swell over lift circles.' },
    circles: { value: 1, min: 0, max: 2,
      from: 'circles', about: 'How strongly circles shove, twist, lift and tint the pattern around them.' },
    folds: { value: 1, min: 0, max: 2,
      from: 'nothing: a fixed setting', about: 'Depth of the folds and creases in the silk.' },
    lines: { value: 8.5, min: 4, max: 20,
      from: 'nothing: a fixed setting', about: 'How many contour lines the marbling has.' },
    thickness: { value: 3.4, min: 1.5, max: 10,
      from: 'nothing: a fixed setting', about: 'Thickness of the dark contour lines.' },
    night: { value: 0.4, min: 0, max: 1,
      from: 'nothing: a fixed setting', about: 'Darkens the bands, up to glowing lines on black.' },
    brightness: { value: 1, min: 0.3, max: 2,
      from: 'nothing: a fixed setting', about: 'Overall brightness.' },
  },
  wgsl: /* wgsl */ `
const PERFORMER = 0u; const LIFT = 1u; const SPIN = 2u;
const LOW = 12.; const NOTES = 36.;   // C3 to B5

${MARBLE}// the piece of silk that travels over the mat: x is 0 in its middle and 1 at the hem
struct Cloth { x: f32, pos: vec2f, vel: vec2f, r: f32, up: f32 }
fn puff() -> f32 { return P.kick * W.kick * (1. - exp(-W.kickAge * 30.)); }
fn cloth(p: vec2f) -> Cloth {
  let t = W.time; let build = max(W.build, 0.);
  let way = vec2f(sin(t * .083) + .35 * sin(t * .19 + 1.), .8 * sin(t * .117 + 2.) + .25 * sin(t * .23)) * vec2f(760., 330.);
  let go = vec2f(.083 * cos(t * .083) + .0665 * cos(t * .19 + 1.), .0936 * cos(t * .117 + 2.) + .0575 * cos(t * .23)) * vec2f(760., 330.);
  let pos = W.size * vec2f(.52, .5) + way; let r = (620. + 110. * build) * (1. - .10 * puff());
  let up = .10 + .14 * W.energy + 1.0 * build + 1.15 * puff();
  let d = p - pos; let far = length(turned(d, .3) * vec2f(.80, 1.15)) / r;
  if (far > 1.6) { return Cloth(9., pos, go, r, up); }
  let a = atan2(d.y, d.x);
  // a loose square: soft corners, uneven sides
  let hem = 1. + .20 * pow(abs(cos(a * 2. + .5 * sin(a))), 3.) + .07 * sin(a * 2. + t * .05) + .07 * sin(a * 3. + 1. - t * .07) + .035 * sin(a * 7. + 2. * sin(a * 2.)) + .012 * sin(a * 19.);
  return Cloth(far / hem, pos, go, r, up);
}

${REACH}fn turnOfHit() -> f32 { return floor((W.time - W.hitAge) * 7.) * 2.4; }   // another direction for each hit

fn stir(p: vec2f, v: vec2f) -> vec2f {
  let bass = W.bass * (.35 + W.bass);
  var f = (flow(p, W.time * 2.5) + .8 * flow(p.yx * 1.9 + 700., W.time * 2.).yx * vec2f(1., -1.)) * P.flow * (12. + 480. * bass) - v * mix(3., 1.2, smoothstep(.1, .5, W.level));
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; let near = reach(o, p);
    if (near < .002) { continue; }
    let d = (p - o.pos) / (o.radius * 1.5 + 170.);
    if (o.role == SPIN) { f += vec2f(-d.y, d.x) * near * (120. + 420. * W.level); }
    if (o.role == PERFORMER) { f += dir(turnOfHit() + f32(k)) * near * W.hit * 1500.; }   // a step on every hit
  }
  return f;
}

// a kick blows air out from under the silk, which pushes the paint away
fn drip(p: vec2f) -> vec4f {
  if (W.kick < .02) { return vec4f(0.); }
  var air = smoothstep(1., .3, cloth(p).x);
  for (var k = 0u; k < W.objectCount; k++) { if (W.objects[k].role == LIFT) { air = max(air, reach(W.objects[k], p)); } }
  return vec4f(0., 0., 0., 1.6 * P.kick * W.kick * air);
}

fn matEdge(p: vec2f) -> f32 {   // distance to the edge of the mat, more or less; above 0 is on it
  let inside = min(p, W.size - p);
  if (inside.x > 540. && inside.y > 330.) { return 400.; }      // well inside, where the exact distance shows nowhere
  let t = W.time * .05; let beat = 1. + .16 * exp(-W.beat * 5.) * smoothstep(.1, .4, W.level);
  let y = p.y / 260.; let x = p.x / 430.;
  // long fingers on the left and right, gentle waves along the other sides
  let right = p.x > W.size.x * .5; let low = p.y > W.size.y * .5;
  let s = select(3., 23., right); let e_ = select(63., 83., low);
  let n = noise(vec2f(y, s + t)) + .3 * noise(vec2f(y * 2.3, s + 6. - t));
  let side = (sqrt(n * n + .004) * 2.3 - .45) * 205. * beat;   // round tips, narrow gaps
  let end = (noise(vec2f(x, e_ + t)) + .3 * noise(vec2f(x * 2.7, e_ + 16. - t))) * 90. * beat;
  let e = vec2f(select(p.x, W.size.x - p.x, right) - 240. + side, select(p.y, W.size.y - p.y, low) - 115. + end);
  let k = 130.; let h = max(k - abs(e.x - e.y), 0.) / k;
  return min(e.x, e.y) - h * h * k * .25;
}

${MARKS}fn look(p: vec2f, dye: vec4f, slope: vec2f, v: vec2f) -> vec3f {
  let px = W.size.x / f32(W.gridW);
  let c = cloth(p); let h = max(dye.a, 0.);
  let hem = (1. - c.x) * c.r;                          // TV pixels in from the hem
  let onSilk = c.x < 1.;

  var edge = matEdge(p + dye.rg * .3 / (1. + length(dye.rg) / 250.));
  edge += P.flutter * W.hat * 9. * sin((p.x + p.y) * .055 + W.time * 47.) * smoothstep(90., 0., abs(edge));
  let steepEdge = max(length(vec2f(dpdx(edge), dpdy(edge))) / px, .4);
  let out_ = mix(edge / steepEdge, edge, smoothstep(30., 110., edge));
  let along = 1.1 * exp(-max(out_, 0.) / 60.);         // bends the pattern along the edge

  // objects shift, twist and tint the pattern, on the mat and on the silk alike
  var shift = vec2f(0.); var petals = 0.; var tint = 0.; var raised = 0.;
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; let near = reach(o, p);
    if (near < .0005) { continue; }
    let d = p - o.pos; let r = length(d) / (o.radius * 1.5 + 170.);
    if (o.role == SPIN) {
      shift += turned(d, -near * (1.5 + .4 * sin(W.time * .4))) - d;
      petals += near * .5 * cos(5. * (atan2(d.y, d.x) - W.time * .15) + 3. * r) * smoothstep(0., .9, r);
    } else if (o.role == LIFT) {
      shift -= d * near * (.06 + h / 1700.); raised = max(raised, near);
    } else {
      shift += d * near * .12; tint = max(tint, near);
    }
  }

  // a snare: a small uneven ripple from somewhere on the silk, gone before it has crossed it
  let turn = floor((W.time - W.snareAge) * 7.) * 2.4;
  let way = p - c.pos - dir(turn) * c.r * .45; let spread = length(way);
  let round_ = atan2(way.y, way.x);
  let wave = (spread * (1. + .16 * sin(round_ * 2. + turn) + .08 * sin(round_ * 5. - turn)) - 40. - W.snareAge * 1500.) / 62.;
  let ripple = 1.9 * P.snare * exp(-wave * wave * .25) * exp(-pow(spread / (c.r * .85), 2.)) * smoothstep(1.2, .4, W.snareAge);
  var g = vec2f(0.);
  if (onSilk || raised > .002) {   // measured over 14 pixels: the height's rounding would show over less
    let i = dyeAt(p + 7.).a; let j = dyeAt(p - 7.).a; let l = dyeAt(p + vec2f(7., -7.)).a; let o = dyeAt(p + vec2f(-7., 7.)).a;
    g = vec2f(i - j + l - o, i - j - l + o) / 28.;
  }
  if (onSilk) { g += way / max(spread, 1.) * ripple * 1.1 * cos(wave * 2.6) * smoothstep(0., 60., hem); }
  // which bit of cloth is here: it is nearer the eye when high
  let cloth_ = (p - c.pos) * (1. - h / 1700.) + dye.rg * .3 + shift;

  let at = select((p + dye.rg + shift) * vec2f(.0020, .0040), cloth_ * vec2f(.0026, .0030), onSilk);
  let m = marble(at, W.time * select(.012, .006, onSilk));
  let u = (m.x + petals) * P.lines + select(along * 1.6, exp(-hem / 40.), onSilk);
  // contours per TV pixel; never far below what the stretching of the pattern gives, or the top of every squeezed
  // fold would count as flat and get a fat dot
  let stretch = sqrt(max(dot(dpdx(at), dpdx(at)), dot(dpdy(at), dpdy(at)))) / px;
  let grad = max(length(vec3f(vec2f(dpdx(u), dpdy(u)) / px, P.lines * stretch * .45)), 1e-5);
  let veinGrad = max(length(vec2f(dpdx(m.y), dpdy(m.y))) / px, 1e-6);

  // bands between contour lines, each with its own shade, bright on one side
  // where lines get too close to draw, every fourth one carries on alone
  let lean = accent(); let crowded = smoothstep(.22, .50, max(grad, P.lines * stretch * 1.1) * P.thickness);
  var all = vec4f(0.);
  if (crowded < 1.) { all = marks(u, grad, px, onSilk, lean) * (1. - crowded); }
  if (crowded > 0.) { all += marks(u * .25 + 60., grad * .25, px, onSilk, lean) * crowded; }
  var color = all.rgb; let line = all.a;

  let every2 = select(.12, 1., i32(floor(u) + 400.) % 2 == 0) * (1. - line);
  let pitch = clamp(dye.b, -1.6, 1.6);
  let noteLight = select(vec3f(.36, .05, 1.25), vec3f(2.4, .60, .05), pitch > 0.) * abs(pitch) * P.notes * mix(every2, .3 * (1. - line), crowded) * exp(-fract(u) * 4. * P.night * P.night);
  // light from the upper left; the shaded side goes to plum rather than grey
  let normal = normalize(vec3f(-g, 1.)); let sun = normalize(vec3f(-.52, -.60, .62));
  let lit = max(dot(normal, sun), 0.) / sun.z;
  let shade = (.17 + .80 * lit * mix(1., lit, .5)) * mix(vec3f(1., .60, 1.1), vec3f(1.), smoothstep(.1, .9, lit));
  let shine = pow(max(dot(normal, normalize(sun + vec3f(0., 0., 1.))), 0.), 26.);
  if (onSilk) {
    color = mix(color, vec3f(.085, .014, .014), line * .93);
    color *= shade;
    color += vec3f(1.2, .50, .26) * shine * (.24 + 1.1 * ripple) * (1. - .6 * line) + noteLight * .45;
    color *= smoothstep(0., 30., hem) * .4 + smoothstep(0., 5., hem) * .6;
  } else {
    let vein = exp(-pow(m.y / veinGrad / (3. + 14. * smoothstep(.1, .5, m.z)), 2.)) * smoothstep(.04, .2, m.z);
    color = mix(color, vec3f(.030, .005, .012), line);
    color = mix(color, mix(vec3f(.20, .018, .75), lean, .25), vein * .8 * (1. - line * .5));
    color = color * shade / .97 + vec3f(1.2, .40, .10) * shine * .25 * smoothstep(5., 120., h) * (1. - line) + noteLight;
    let r = length((p / W.size - .5) * vec2f(1.7, 1.9));
    color *= 1.12 - .5 * r * r;
    // the rim: a bright line, then a dark one
    color = mix(color, vec3f(.02, .004, .01), smoothstep(5., 0., abs(out_ - 20.) - 2.));
    let flicker = 1. + 2.2 * P.flutter * W.hat * smoothstep(.2, .9, sin((p.x - p.y) * .013) * sin((p.x + p.y) * .021 + floor(W.time * 12.) * 2.));
    color = mix(color, mix(vec3f(1.3, .20, .01), vec3f(2.9, .72, .05), exp(-pow((out_ - 6.) / 5., 2.))) * flicker, smoothstep(17., 14., out_));
    let border = vec3f(.0014, .0006, .0026) + vec3f(.010, .0012, .016) * exp(-pow((out_ + 34.) / 4., 2.));
    color = mix(border, color, smoothstep(-px * .8, px * .8, out_));
  }

  // shadow: is the silk higher towards the light
  var dark = 0.;
  for (var k = 1; k < select(1, 5, c.x < 2. || raised > .0005); k++) {
    let s = f32(k * k) * 26.;
    dark = max(dark, smoothstep(0., 90. + s * .5, dyeAt(p - vec2f(.655, .756) * s).a - h - s * .55));
  }
  color *= (1. - select(.9, .6, onSilk) * dark);
  color *= mix(vec3f(1.), vec3f(.62, .50, .85), .55 * min(tint, 1.));
  if (!onSilk) { let gap = (c.x - 1.) * c.r; color *= smoothstep(0., 5., gap) * (1. - .7 * smoothstep(46., 0., gap)); }     // where the hem meets the mat

  return color * P.brightness;
}`,
  keep: /* wgsl */ `
// how high the silk wants to be: a dome held up at three wandering points, with folds running down from each
fn rise(p: vec2f, c: Cloth) -> f32 {
  if (c.x >= 1.) { return 0.; }
  let d = p - c.pos; let t = W.time;
  var h = .42 * pow(1. - c.x * c.x, 1.5);
  for (var j = 0; j < 3; j++) {
    let k = f32(j);
    let e = d / c.r - dir(k * 2.09 + t * .11) * (.36 + .10 * sin(t * .23 + k * 2.));
    let r = length(e); let a = atan2(e.y, e.x) + .5 * noise(d / 330. + k * 9.);
    let peak = .66 * exp(-3. * (sqrt(r * r + .03) - .17));
    // uneven all round: a few broad folds, some narrow ones
    let fold = sin(a * 3. + k * 1.7 + 1.4 * sin(a * 2. + k)) + .5 * sin(a * 8. - k + 2. * sin(a * 3. + k) - r * 2.);
    h += peak * (1. + P.folds * .30 * fold * smoothstep(.05, .55, r));
  }
  // lying loose it creases, most of all near the hem
  let n = noise(d / 260. + 1.5 * noise(d / 400. + 5.));
  let creases = 1. - sqrt(n * n + .002) * 3.;
  // pleats where the hem spreads over the floor
  let round_ = atan2(d.y, d.x);
  let pleats = sin(round_ * 21. + 3. * sin(round_ * 4.) + 5. * n) * smoothstep(.5, .95, c.x);
  return P.silk * smoothstep(1., .72, c.x) * (420. * c.up * c.r / 700. * h + P.folds * (mix(16., 34., c.x) * creases + 15. * pleats));
}

// a lift raises whatever is over it, mat or silk, with soft folds running down
fn swell(p: vec2f, o: Object, near: f32) -> f32 {
  let d = (p - o.pos) / (o.radius * 1.5 + 170.); let r = length(d);
  let a = atan2(d.y, d.x) + .6 * noise(d * 1.3 + 4.);
  let fold = sin(a * 3. + 1.4 * sin(a * 2.) + W.time * .1) + .5 * sin(a * 7. + 2. * sin(a * 3.) - r * 2.);
  return near * (170. + 190. * puff()) * P.silk * (1. + P.folds * .32 * fold * smoothstep(.1, 1.1, r));
}

fn keep(p: vec2f, carried: vec4f, moved: vec2f) -> vec4f {
  // evened out a little with its neighbours, or small errors would add up and fray the lines
  let from_ = p + moved; let e = W.size.x / f32(textureDimensions(dye).x);
  let near = (dyeAt(from_ + vec2f(e, 0.)) + dyeAt(from_ - vec2f(e, 0.)) + dyeAt(from_ + vec2f(0., e)) + dyeAt(from_ - vec2f(0., e))).rg * .25;
  let back = (mix(carried.rg, near, .2) + moved) * exp(-P.fade * F.dt);
  // each note has its place: low on the left, scattered up and down
  var light = carried.b * exp(-1.7 * F.dt);
  let middle = p.x / W.size.x * (NOTES + 4.) - 2.;
  for (var k = -5; k <= 5; k++) {
    let i = floor(middle) + f32(k);
    if (i < 0. || i >= NOTES) { continue; }
    let place = vec2f((i + 2.5) / (NOTES + 4.), .16 + .68 * fract(i * .618 + .1)) * W.size;
    let d = (p - place) / vec2f(190., 170.);
    let loud = smoothstep(.08, .5, note(u32(LOW + i)));
    light += select(-1., 1., fract(i * .4142) < .55) * loud * exp(-dot(d, d)) * 7. * F.dt;
  }
  let c = cloth(p);
  var goal = rise(p, c); var vel = c.vel * step(c.x, 1.);     // the height goes with the cloth or the lift
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; let there = reach(o, p);
    if (o.role != LIFT || there < .002) { continue; }
    goal += swell(p, o, there); vel = mix(vel, o.vel, min(there * 1.5, 1.));
  }
  let was = dyeAt(p - vel * F.dt).a;
  return vec4f(back, clamp(light, -2., 2.), was + (goal - was) * min(1., select(3., 22., goal > was) * F.dt));
}`,
};
