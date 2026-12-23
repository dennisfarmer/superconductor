/** The Underfoot Monitor of the Ranger Union in Pokemon Ranger: Shadows of Almia, redrawn: a floor that is one large
 *  screen, between grey walls with blue lamps, in the colours and the coarse pixels of the Nintendo DS. Every so often
 *  the briefing opens over the map. Objects raise hills in the contour lines and open a small window of their own. */
import { makeMap } from './map-land.ts';

export const rangerUnion = makeMap({
  name: 'ranger union',
  look: { glow: 0.05, saturation: 1 },
  start: { rugged: 0.85, land: 0.9, tide: 0.5 },
  params: {
    pixel: { value: 12, min: 3, max: 24,
      from: 'nothing: a fixed setting', about: 'Size of one pixel, in TV pixels. At 12 the picture is about as coarse as on a Nintendo DS.' },
    briefing: { value: 1, min: 0, max: 1,
      from: 'beat', about: 'The large window with the machine. It opens for 24 of every 64 beats; 0 keeps it closed.' },
    windows: { value: 1, min: 0, max: 1,
      from: 'circles', about: 'How solid the small window beside each object is. 0 closes them.' },
    contours: { value: 1, min: 0, max: 3,
      from: 'notes', about: 'Strength of the contour lines. Notes brighten the line of their height a little.' },
    sheen: { value: 1, min: 0, max: 2,
      from: 'slow steady movement', about: 'Strength of the slanted reflections that glide over the floor.' },
    lamps: { value: 1, min: 0, max: 3,
      from: 'kick', about: 'Brightness of the blue lamps in the walls. They flare on kicks.' },
    walls: { value: 1, min: 0, max: 1,
      from: 'nothing: a fixed setting', about: 'The walls left and right. At 0 the floor fills the whole screen.' },
  },
  wgsl: /* wgsl */ `
// a colour as it was on the DS screen: undoes what the last drawing step does to light
fn ds(r: f32, g: f32, b: f32) -> vec3f { return -log(1. - min(pow(vec3f(r, g, b) / 255., vec3f(2.2)), vec3f(.985))); }
fn inBox(q: vec2f, a: vec2f, b: vec2f) -> bool { return all(q >= a) && all(q < b); }
fn edgeOf(q: vec2f, a: vec2f, b: vec2f) -> bool { return inBox(q, a, b) && !inBox(q, a + 1., b - 1.); }
fn thin(p: vec2f, a: vec2f, b: vec2f) -> bool { let d = b - a; let t = clamp(dot(p - a, d) / dot(d, d), 0., 1.); return length(p - a - d * t) < .62; }
// rows of writing too small to read. 1 on ink
fn writing(q: vec2f, size: vec2f, seed: u32) -> bool {
  if (!inBox(q, vec2f(0.), size)) { return false; }
  let row = u32(q.y / 5.); let long = size.x * (.45 + .55 * rand(seed + row * 17u)); let n = hash(seed + row * 131u + u32(q.x) * 7u); let y = u32(q.y) % 5u;
  let space = rand(seed + row * 31u + u32(q.x / 4.) * 3u) < .16;
  return q.x < long && !space && y < 3u && ((n >> y) & 3u) != 0u;
}
// the machine: a dome with a ribbed collar. x: 0 nothing, 1 inside, 2 line
fn dome(q: vec2f, k: f32) -> f32 {
  let p = q / k; let w = .55 / k; let x = abs(p.x); var in_ = false; var line_ = false;
  let top = length(p / vec2f(20., 19.)) - 1.; if (p.y < 0.) { in_ = top < 0.; line_ = abs(top) * 19. < w; }
  let half = 21. + 6. * sqrt(clamp(p.y / 17., 0., 1.)); if (p.y >= 0. && p.y < 17.) { in_ = x < half; line_ = abs(x - half) < w; }
  let foot = 27.5 + (p.y - 17.) * .08; if (p.y >= 17. && p.y < 30.) { in_ = x < foot; line_ = abs(x - foot) < w; }
  line_ = line_ || (abs(p.y) < w && x < 21.) || (abs(p.y - 17.) < w && x < 27.) || (abs(p.y - 30.) < w && x < 28.);
  line_ = line_ || (p.y > 3. && p.y < 13. && abs(abs(abs(p.x) - 11.) - 5.5) < w * .9);
  return select(select(0., 1., in_), 2., line_);
}
// its lower half, with a joint on either side
fn claw(q: vec2f) -> f32 {
  let x = abs(q.x); let bowl = 24. - pow(x / 27., 2.) * 15.; let joint = length(vec2f(x - 22., q.y - 15.)); let arm = x > 20. && x < 28. && q.y > 15. && q.y < 32.;
  let in_ = (q.y > 0. && q.y < bowl && x < 26.) || joint < 7. || (arm && x < 28. - (q.y - 15.) * .35);
  let line_ = (abs(q.y) < .6 && x < 26.) || (abs(q.y - bowl) < .7 && x < 26.) || (abs(x - 26.) < .6 && q.y > 0. && q.y < 10.) || abs(joint - 7.) < .6 || (arm && abs(x - 28. + (q.y - 15.) * .35) < .6);
  return select(select(0., 1., in_), 2., line_);
}
fn drawing(under: vec3f, d: f32) -> vec3f { return select(select(under, ds(4., 60., 14.), d > .5), ds(16., 98., 34.), d > 1.5); }
fn diamond(under: vec3f, q: vec2f, r: f32) -> vec3f {
  let d = abs(q.x) + abs(q.y) * .8; if (d > r) { return under; }
  return select(ds(38., 168., 72.), ds(26., 200., 48.), min(abs(q.x), abs(q.y)) < .6 || d > r - 1.2);
}
const LARGE = vec2f(150., 118.);
fn large(q: vec2f) -> vec3f {
  var c = ds(17., 41., 8.); let dim = ds(14., 78., 26.); let mid = ds(16., 110., 40.);
  if (inBox(q, vec2f(9., 7.), vec2f(11., 111.)) || (inBox(q, vec2f(9., 7.), vec2f(17., 111.)) && (q.y < 8.5 || q.y > 109.5))) { return ds(26., 158., 58.); }
  if (inBox(q, vec2f(12., 9.), vec2f(select(14., 16., u32(q.y) % 10u == 0u), 109.)) && u32(q.y) % 2u == 0u) { return dim; }
  c = drawing(c, dome(q - vec2f(48., 30.), 1.)); c = diamond(c, q - vec2f(48., 74.), 10.); c = drawing(c, claw(q - vec2f(48., 87.)));
  if (thin(q, vec2f(66., 25.), vec2f(77., 14.)) || thin(q, vec2f(77., 14.), vec2f(122., 14.)) || thin(q, vec2f(88., 43.), vec2f(140., 43.))
    || thin(q, vec2f(60., 75.), vec2f(70., 85.)) || thin(q, vec2f(70., 85.), vec2f(118., 85.))) { return mid; }
  if (writing((q - vec2f(80., 8.)) * vec2f(1., .8), vec2f(18., 3.), 5u) || writing((q - vec2f(92., 37.)) * vec2f(1., .8), vec2f(30., 3.), 9u) || writing((q - vec2f(84., 79.)) * vec2f(1., .8), vec2f(28., 3.), 13u)) { return mid; }
  // the text types itself while the window is open
  let typed = clamp(fract(W.beats / 64.) * 64. - 2., 0., 12.) / 12.;
  if (writing(q - vec2f(79., 18.), vec2f(56., 15. * typed), 21u) || writing(q - vec2f(92., 47.), vec2f(48., 25. * typed), 33u)) { return dim; }
  if (inBox(q, vec2f(88., 91.), vec2f(134., 114.))) {
    if (edgeOf(q, vec2f(88., 91.), vec2f(134., 114.))) { return dim; }
    if (inBox(q, vec2f(91., 93.), vec2f(131., 100.))) { return select(ds(28., 160., 66.), mid, writing(q - vec2f(100., 95.), vec2f(26., 3.), 41u)); }
    if (writing(q - vec2f(92., 102.), vec2f(38., 10.), 55u)) { return dim; }
  }
  return c;
}
const SMALL = vec2f(58., 48.);
fn small(q: vec2f, k: u32) -> vec3f {
  let c = ds(7., 42., 10.);
  switch (k % 4u) {
    case 0u: { return drawing(c, dome(q - vec2f(40., 30.), 1.45)); }
    case 1u: { return select(c, ds(18., 82., 26.), writing(q - vec2f(8., 8.), vec2f(42., 34.), 71u + k)); }
    case 2u: { return select(diamond(c, q - vec2f(16., 23.), 10.), ds(18., 82., 26.), writing(q - vec2f(31., 11.), vec2f(20., 29.), 77u + k)); }
    default: { return drawing(c, claw(q - vec2f(29., 9.))); }
  }
}
fn smallAt(o: Object, room: vec2f, wall: f32) -> vec2f {
  let g = o.pos / P.pixel; let far = o.radius / P.pixel + 12.;
  return floor(clamp(vec2f(g.x + mix(far, -far - SMALL.x, smoothstep(.55, .62, g.x / room.x)), g.y - 44.), vec2f(wall + 5., 5.), room - SMALL - vec2f(wall + 8., 8.)));
}
fn floor_(g: vec2f, room: vec2f, wall: f32) -> vec3f {
  let p = g * P.pixel; let u = g * vec2f(320., 180.) / room;       // u: the layout, whatever the size of a pixel
  let d = ground(p); var h = d.h; var grad = d.grad * P.pixel;
  // the hills that are always there
  let one = (u - vec2f(222., 34.)) / vec2f(46., 38.); let two = (u - vec2f(70., 30.)) / vec2f(34., 26.); let a = .62 * exp(-dot(one, one)); let b = .42 * exp(-dot(two, two));
  h += a + b; grad -= (2. * a * one / vec2f(46., 38.) + 2. * b * two / vec2f(34., 26.)) * vec2f(320., 180.) / room;
  // where the map ends in the distance: small islets instead of lines
  let east = (u - vec2f(284., 86.)) / vec2f(26., 34.); let west = (u - vec2f(38., 142.)) / vec2f(27., 26.); let islets = max(1. - dot(east, east), 1. - dot(west, west));
  let home = (u - vec2f(150., 126.)) / vec2f(46., 31.); let near = dot(home, home); let raised_ = dyeAt(p).a;
  var on = false; let every = .098; let level = floor(h / every);
  if (islets > 0. && raised_ < .12) { let s = hills(u * .135 + 3.); on = s.x > .20 && s.x < .20 + .75 * length(s.yz) * .135 * 1.45; }
  else { on = level != floor((h + grad.x) / every) || level != floor((h + grad.y) / every); if (near < 1. && raised_ < .12) { on = false; } }
  if (raised_ < .12) {
    // the building in the middle, its wall with a gate, and the terraces in front
    let q = u - vec2f(150., 118.); let ring = length((u - vec2f(156., 141.)) / vec2f(30., 11.)); let outer = length((u - vec2f(156., 139.)) / vec2f(40., 17.));
    let size = 320. / room.x * .56; let r1 = max(abs(q.x) - 14., abs(q.y) - 6.); let r2 = max(abs(q.x) - 24., abs(q.y + 2.) - 12.);
    on = on || abs(r1) < size || (abs(r2) < size && abs(q.x) > 4. && q.y < 8.) || (abs(abs(q.x) - 4.) < size && q.y > -20. && q.y < -13.)
      || (abs(ring - 1.) < .045 && u.y > 134.) || (abs(outer - 1.) < .03 && u.y > 131.) || abs(near - 1.) < .035;
  }
  let sung = smoothstep(.12, .7, note(u32(clamp(i32(level) + 22, 12, 47))));
  let s = (g.x - g.y * 1.02) + W.time * 2.4; let x = s - floor(s / 214.) * 214.;
  let gleam = select(select(select(select(0., .22, x > 128. && x < 150.), .5, x > 60. && x < 72.), .75, x > 72. && x < 84.), 1., x < 44. || (x > 84. && x < 92.)) * P.sheen;
  var c = mix(ds(0., 54., 6.), ds(24., 79., 25.), gleam);
  if (islets > 0. && raised_ < .12) { c *= .82; }
  let tile = vec2u(g) % 32u; if (tile.x == 6u || tile.y == 14u) { c *= .55; }
  if (on) { c = mix(c, mix(mix(ds(10., 86., 20.), ds(42., 108., 46.), gleam), ds(90., 220., 100.), .75 * sung), min(P.contours, 1.)) * max(P.contours, 1.); }
  return c;
}
fn picture(p: vec2f) -> vec3f {
  let room = floor(W.size / P.pixel); let g = floor(p / P.pixel) + .5; let wall = floor(room.x * .072) * P.walls;
  var c = vec3f(0.); let bright = ds(34., 166., 38.); let side = min(g.x, room.x - g.x);
  // which window is on top here
  let part = fract(W.beats / 64.) * 64.; let show = P.briefing * smoothstep(0., 1.2, part) * smoothstep(24., 22.8, part);
  let at = floor((room - LARGE) * .5); let q = g - at; let inLarge = inBox(q, vec2f(0.), LARGE);
  if (side < wall) {
    // a wall: steel plates, and a lamp in each
    let x = side; let y = g.y - floor(g.y / 64.) * 64.; let e = wall - x;
    c = select(ds(100., 100., 101.), ds(74., 74., 75.), e > 14.); if (e > 13. && e < 14.6) { c = ds(156., 157., 160.); }
    if (e < 2.) { c = ds(86., 98., 88.); } if (e > 19.) { c = ds(60., 60., 62.); } if (abs(y - 34.) < .6 && e > 2.) { c = ds(46., 46., 48.); }
    if (abs(x - wall + 9.) + abs(abs(y - 34.) - 5.) < 1.6) { c = ds(54., 54., 56.); }
    if (e < 4. && y > 26. && y < 44.) { c = select(ds(19., 126., 23.), ds(52., 88., 54.), e > 1.2); }
    let lamp = length(vec2f(e - 7., y - 6.)); let on = (.8 + .9 * W.kick) * P.lamps;
    c += ds(20., 120., 190.) * smoothstep(9., 2., lamp) * on * .8; if (abs(e - 7.) + abs(y - 6.) < 3.6) { c = ds(130., 232., 255.) * on; } if (abs(e - 7.) + abs(y - 6.) < 1.6) { c = ds(240., 253., 255.) * on; }
    return c;
  }
  c = floor_(g, room, wall); let rim = side - wall; if (rim < 1. && u32(g.y) % 64u > 25u && u32(g.y) % 64u < 44u) { c = ds(24., 170., 30.); }
  if (show > .01) {
    if (inLarge) { c = mix(c, select(large(q), bright, edgeOf(q, vec2f(0.), LARGE)), show); }
    else if (inBox(q, vec2f(4.), LARGE + 3.)) { c = mix(c, vec3f(0.), show); }
  }
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; let on = o.presence * P.windows; let s = g - smallAt(o, room, wall); let m = floor(o.pos / P.pixel) + .5; let e = g - m;
    // the marker: a diamond, and small triangles that point at the object from both sides
    let r = o.radius / P.pixel + 4.; c = mix(c, diamond(c, e, 6. + 2. * W.kick), o.presence);
    let arrow = abs(e.x) - r - 3. * W.beat; if (arrow > 0. && arrow < 5. && abs(e.y) < arrow) { c = mix(c, bright, o.presence); }
    if (on < .02) { continue; }
    if (inBox(s, vec2f(0.), SMALL)) { c = mix(c, select(small(s, k), mix(bright, ds(150., 255., 150.), .6 * W.snare), edgeOf(s, vec2f(0.), SMALL)), on); }
    else if (inBox(s, vec2f(4.), SMALL + 3.)) { c = mix(c, vec3f(0.), on); }
  }
  return c;
}`,
});
