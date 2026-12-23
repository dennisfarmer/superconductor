/** A weather map. Every object is the centre of a low: a storm that turns over the land it has raised and winds rain
 *  round itself, measured by radar in coarse squares. Isobars close round the centres and arrows show the wind.
 *  The rain is carried by a real flow, so storms that come close tear at each other. */
import { makeMap, words } from './map-land.ts';

export const stormMap = makeMap({
  name: 'storm map',
  look: { glow: 0.2, saturation: 1.15 },
  start: { curl: 0.6 },
  params: {
    wind: { value: 1, min: 0, max: 3,
      from: 'loudness', about: 'How hard the storms turn. Louder music drives them faster; neighbours turn opposite ways.' },
    rain: { value: 1, min: 0, max: 3,
      from: 'kick and bass', about: 'How much rain falls. Kicks let a burst fall round each object.' },
    clearing: { value: 1.2, min: 0.2, max: 4,
      from: 'nothing: a fixed setting', about: 'How fast rain dries up.' },
    squares: { value: 16, min: 4, max: 60,
      from: 'nothing: a fixed setting', about: 'Size of the squares the radar measures, in TV pixels.' },
    radar: { value: 1, min: 0, max: 3,
      from: 'nothing: a fixed setting', about: 'Brightness of the rain: green for light, yellow, red, and violet for the heaviest.' },
    isobars: { value: 1, min: 0, max: 3,
      from: 'beat', about: 'Brightness of the lines of equal pressure. They close in a little on every beat.' },
    arrows: { value: 1, min: 0, max: 3,
      from: 'wind', about: 'Brightness of the wind arrows. They are longer where the wind is stronger.' },
    lightning: { value: 1, min: 0, max: 3,
      from: 'snare', about: 'Brightness of the strikes, small crosses at random places in the heaviest rain.' },
    contours: { value: 1, min: 0, max: 3,
      from: 'notes', about: 'Brightness of the land below. Notes light the line of their height.' },
  },
  wind: /* wgsl */ `
fn wind(p: vec2f) -> vec2f {
  var f = flow(p * .7, W.time) * 26.;
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; let d = p - o.pos; let r = max(length(d), 1.); let eye = o.radius * 1.2 + 60.; let turn = select(-1., 1., k % 2u == 0u);
    f += vec2f(-d.y, d.x) / r * turn * o.presence * smoothstep(0., eye, r) * exp(-r / 520.) * (240. + 760. * W.level) * P.wind;
  }
  return f;
}`,
  mark: /* wgsl */ `
fn mark(p: vec2f, was: f32) -> f32 {
  var wet = was * exp(-.42 * P.clearing * F.dt);
  let patchy = smoothstep(.05, .5, hills(p * .0052 + W.time * .05).x + .3 * hills(p * .014 - W.time * .08).x);
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; let d = p - o.pos; let r = length(d); let eye = o.radius * 1.3 + 90.; let turn = select(-1., 1., k % 2u == 0u);
    let arms = pow(.5 + .5 * sin(2. * atan2(d.y, d.x) * turn - 5.5 * log(max(r, 20.) / 200.) - W.time * .5), 3.);
    wet += o.presence * F.dt * P.rain * (arms * exp(-pow((r - eye - 150.) / 210., 2.)) * (.28 + .9 * W.bass) + patchy * W.kick * 2.2 * exp(-pow((r - eye - 70.) / 120., 2.)));
  }
  return min(wet + patchy * F.dt * .035 * P.rain, 1.6);
}`,
  wgsl: /* wgsl */ `${words({ LOW_: 'L', MB: 'HPA' })}
fn pressure_(p: vec2f) -> vec3f {     // hectopascal below 1016, and its slope
  let n = hills(p * .00085 + vec2f(W.time * .012, 3.)); var h = vec3f(n.x * 9., n.yz * 9. * .00085);
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; let d = p - o.pos; let wide = 430. + 60. * exp(-W.beat * 4.); let x = exp(-dot(d, d) / (2. * wide * wide)) * o.presence * (34. + 14. * W.energy);
    h += vec3f(x, -d / (wide * wide) * x);
  }
  return h;
}
fn radarColor(x: f32) -> vec3f {
  let k = u32(clamp(x * 7., 0., 6.99));
  return array(vec3f(.01, .10, .13), vec3f(.01, .20, .10), vec3f(.03, .42, .07), vec3f(.50, .55, .04), vec3f(.85, .30, .03), vec3f(.95, .05, .05), vec3f(.85, .12, .95))[k];
}
fn picture(p: vec2f) -> vec3f {
  let g = ground(p); let coast = shore(g); let land = smoothstep(-1.5, 1.5, coast); let own = mix(vec3f(.16, .32, .30), neon(g.owner), g.sure * .75);
  var c = mix(vec3f(.0008, .0018, .0032), own * .012 + vec3f(.003, .005, .004), land);
  let fine = heights(g, .08, 2.2); let sung = smoothstep(.12, .7, note(u32(clamp(i32(round(g.h / .08)) + 18, 12, 47))));
  c += own * fine * land * (.10 + 1. * sung) * P.contours + (own + .1) * smoothstep(3.6, 1.8, abs(coast)) * .40 * P.contours;
  // rain, one value for each square
  let cell = floor(p / P.squares); let q = abs(fract(p / P.squares) - .5); let wet = dyeAt((cell + .5) * P.squares).b;
  let n = hash(u32(cell.x) * 7919u + u32(cell.y) * 104729u); let level = wet * (.86 + .28 * rand(n));
  let pane = smoothstep(.47, .41, max(q.x, q.y)); c += radarColor(level) * step(.12, level) * pane * .30 * P.radar;
  let struck = u32(max(W.time - W.snareAge, 0.) * 7. + .5); let wide = floor(p / 96.); let z = (fract(p / 96.) - .5) * 96.; let m = hash(u32(wide.x) * 31u + u32(wide.y) * 977u + struck * 131u);
  let storm_ = smoothstep(.45, .8, dyeAt((wide + .5) * 96.).b); let cross_ = max(line(z.x + z.y, 3.) , line(z.x - z.y, 3.)) * smoothstep(34., 26., length(z));
  c += vec3f(.9, .95, 1.) * step(rand(m), .5) * storm_ * exp(-W.snareAge * 5.) * (cross_ * 1.6 + .10 * exp(-length(z) / 16.)) * P.lightning;
  let air = pressure_(p); let steep = max(length(air.yz), 1e-4); let bar = abs(fract(air.x / 4. + .5) - .5) * 4. / steep; let every5 = abs(round(air.x / 4.)) % 5. < .5;
  c += vec3f(.55, .75, .85) * smoothstep(select(2.4, 3.6, every5), 1., bar) * select(.17, .38, every5) * (.8 + .6 * exp(-W.beat * 5.)) * P.isobars;
  // wind arrows
  let spot = (floor(p / 128.) + .5) * 128.; let v = textureSampleLevel(water, smooth_, spot / W.size, 0.).xy; let fast = length(v); let u = v / max(fast, 1.); let e = p - spot; let x = dot(e, u); let y = abs(dot(e, vec2f(-u.y, u.x)));
  let half = clamp(fast * .11, 4., 46.); let head = half - x;
  c += vec3f(.75, .9, .95) * P.arrows * smoothstep(8., 40., fast) * .42 * max(smoothstep(2.3, 1.1, y) * step(abs(x), half), smoothstep(2.3, 1.1, abs(y - head * .6)) * step(0., head) * step(head, 17.));
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; let d = p - o.pos; let r = length(d); let ring = o.radius * 1.2 + 40.; let tone = neon(o.hue) + .08;
    c += tone * o.presence * (line(r - ring, 2.8) * (.5 + W.hit) + .02 * exp(-abs(r - ring) / 40.));
    let t = (d - vec2f(ring + 22., -24.)); c += tone * o.presence * (say(LOW_, t / 10.) * .9 + number(1016. - pressure_(o.pos).x, 4u, (t - vec2f(44., 0.)) / 6.) * .8 + say(MB, (t - vec2f(44., 38.)) / 3.5) * .45);
  }
  return c;
}
`,
});
