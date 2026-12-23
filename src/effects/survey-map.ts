/** A large monitor set into a table, showing a green computerized map, after the Underfoot Monitor of the Ranger Union in
 *  Pokemon Ranger: Shadows of Almia. Objects raise land, drawn in contour lines, and each opens a window with an
 *  enlarged view of its land and its measurements. Notes light the contour of their height, low notes in the sea and
 *  high ones on the summits, and kicks run uphill. */
import { makeMap, words } from './map-land.ts';

export const surveyMap = makeMap({
  name: 'survey map',
  look: { glow: 0.16, saturation: 1.15 },
  params: {
    contours: { value: 1, min: 0, max: 3,
      from: 'nothing: a fixed setting', about: 'Brightness of the resting contour lines.' },
    notes: { value: 1, min: 0, max: 3,
      from: 'notes', about: 'How brightly a note lights the contour of its height: low notes deep in the sea, high notes on summits.' },
    climb: { value: 1, min: 0, max: 3,
      from: 'kick', about: 'Brightness of the light that runs from the deep up to the summits on a kick.' },
    windows: { value: 1, min: 0, max: 1,
      from: 'circles', about: 'How far the window of each object opens. 0 closes them all.' },
    zoom: { value: 2.6, min: 1, max: 8,
      from: 'circles', about: 'How much the windows enlarge the land.' },
    stations: { value: 1, min: 0, max: 3,
      from: 'hi-hat', about: 'Brightness of the small crosses on the land. Random ones blink on a hi-hat.' },
    spectrum: { value: 1, min: 0, max: 2,
      from: 'the 16 bands', about: 'Brightness of the window with the spectrum, lower left. 0 removes it.' },
    grid: { value: 1, min: 0, max: 4,
      from: 'nothing: a fixed setting', about: 'Strength of the seams between the panels of the screen, and of the numbers at the edge.' },
    sheen: { value: 1, min: 0, max: 3,
      from: 'slow steady movement', about: 'Strength of the broad reflections that lie across the glass.' },
    hue: { value: 0.37, min: 0, max: 1,
      from: 'nothing: a fixed setting', about: 'Colour of the screen: 0.37 green, 0.1 amber, 0.52 cyan.' },
  },
  wgsl: /* wgsl */ `${words({ ELEV: 'ELEV', AREA: 'POS', SPEED: 'DRIFT', SITE: 'SITE', LAND_: 'LAND', TRENCH_: 'TRENCH', ATOLL_: 'ATOLL', SIGNAL: 'SIGNAL' })}
const BOX = vec2f(660., 330.);
// where an object's window is: above or below it, where there is more room, and always on the screen
fn windowAt(k: u32) -> vec2f {
  let o = W.objects[k];
  let far = (o.radius * 2.7 + 230.) * .62 + 60.;
  let y = o.pos.y + mix(far, -far - BOX.y, smoothstep(.46, .54, o.pos.y / W.size.y));
  return clamp(vec2f(o.pos.x - BOX.x * .5 + 120., y), vec2f(90.), W.size - BOX - 110.);
}
fn map_(p: vec2f, near: f32) -> vec3f {
  let tone = neon(P.hue); let g = ground(p); let land = smoothstep(-1.5, 1.5, shore(g)); let high = clamp(g.h, 0., 1.);
  var c = mix(tone * .0052 + vec3f(.0004, .001, .0008), tone * (.017 + .034 * high) + vec3f(.001), land);
  let level = round(g.h / .055); let fine = heights(g, .055, 2.6); let thick = heights(g, .275, 5.2);
  // one semitone for every line
  let n = i32(level) + 20; let sung = select(0., smoothstep(.12, .7, note(u32(clamp(n, 0, 47)))), n >= 4 && n < 48);
  let up = g.h + .55 - W.kickAge * 2.1; let run = exp(-up * up * 60.) * exp(-W.kickAge * 1.3) * P.climb;
  let rest = mix(.055, .22, land) * P.contours;
  c += tone * (fine * rest + thick * rest * .9) + (tone + .10) * fine * (sung * 1.5 * P.notes + run * .9);
  c += (tone + .06) * smoothstep(4., 2., abs(shore(g))) * (.42 + .5 * W.hit) * P.contours;
  // stipple where the sea is shallow
  let q = p / 22.; let cell = floor(q); let r = hash(u32(cell.x + 500.) * 7919u + u32(cell.y + 500.) * 104729u);
  let dot_ = length((fract(q) - .5 + (vec2f(rand(r), rand(r + 1u)) - .5) * .5) * 22.);
  c += tone * .13 * smoothstep(3.2, 1.8, dot_) * step(rand(r + 2u), .5) * smoothstep(-.13, -.02, g.h) * (1. - land) * near;
  // survey stations
  let s = p / 190.; let at = floor(s); let m = hash(u32(at.x + 90.) * 31u + u32(at.y + 90.) * 977u); let e = abs(fract(s) - .5 - (vec2f(rand(m), rand(m + 1u)) - .5) * .6) * 190.;
  let tick = u32(max(W.time - W.hatAge, 0.) * 7. + .5); let blink = step(rand(m + tick * 13u), .22) * W.hat;
  c += (tone + .1) * step(rand(m + 3u), .5) * land * (.20 + 2.4 * blink) * P.stations * max(step(e.x, 1.5) * step(e.y, 10.), step(e.y, 1.5) * step(e.x, 10.));
  return c;
}
fn picture(p: vec2f) -> vec3f {
  let tone = neon(P.hue); let bright = tone * .85 + .05; let ink = tone * .0022 + vec3f(.0004, .0010, .0008);
  // which window covers this pixel, if any
  var top = -1; var shadow = 1.; var q = p;
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; let open = smoothstep(.3, 1., o.presence) * P.windows; if (open < .02) { continue; }
    let d = p - windowAt(k); let size = BOX * vec2f(1., open);
    if (all(d >= vec2f(0.)) && all(d < size)) { top = i32(k); shadow = 1.; q = d; }
    else if (all(d >= vec2f(20.)) && all(d < size + 20.)) { shadow = .12; if (top >= 0) { shadow = .3; } }
  }
  var c: vec3f;
  if (top >= 0) {
    let o = W.objects[u32(top)]; let size = BOX * vec2f(1., smoothstep(.3, 1., o.presence) * P.windows);
    c = ink * 2.2; let pane = 330.;
    if (q.x < pane) {
      // the enlarged land, with a slow scan line and cross hairs
      let z = o.pos + (q - vec2f(pane, BOX.y) * .5) / P.zoom * 1.6; c = map_(z, 0.) * 1.15;
      let h = abs(q - vec2f(pane, BOX.y) * .5); c += bright * .35 * (step(h.x, 1.3) + step(h.y, 1.3)) * step(26., max(h.x, h.y)) * step(max(h.x, h.y), 60.);
      c += bright * .10 * pow(fract(q.y / BOX.y - W.beats * .25), 12.);
    } else {
      let t = (q - vec2f(pane + 26., 26.)) / 6.; let g = ground(o.pos); var on = 0.;
      on += say(SITE, t) + number(f32(top) + 1., 2u, t - vec2f(20., 0.));
      if (o.role == LAND) { on += say(LAND_, t - vec2f(0., 9.)); } else if (o.role == TRENCH) { on += say(TRENCH_, t - vec2f(0., 9.)); } else { on += say(ATOLL_, t - vec2f(0., 9.)); }
      var low = say(ELEV, t - vec2f(0., 20.)) + say(AREA, t - vec2f(0., 28.)) + say(SPEED, t - vec2f(0., 36.));
      on += number(abs(g.h) * 1000., 4u, t - vec2f(26., 20.));
      on += number(o.pos.x / 10., 3u, t - vec2f(18., 28.)) + number(o.pos.y / 10., 3u, t - vec2f(32., 28.)) + number(min(length(o.vel) / 10., 999.), 3u, t - vec2f(30., 36.));
      c += bright * (on * (.75 + .5 * W.hit) + low * .28);
      // a bar in the object's own colour, as long as its part of the spectrum is loud
      let bar = q - vec2f(pane + 26., BOX.y - 44.); let long = 250.;
      if (bar.y > 0. && bar.y < 14. && bar.x > 0. && bar.x < long) { c += neon(o.hue) * (.06 + .8 * step(bar.x / long, band((u32(top) * 5u + 2u) % 16u)) * step(.25, fract(bar.x / 12.))); }
      c += bright * .25 * step(abs(q.x - pane), 1.5);
    }
    let edge = min(min(q.x, q.y), min(size.x - q.x, size.y - q.y)); c = mix(c, bright * (.75 + .6 * W.hit), smoothstep(4.6, 3.2, edge));
  } else {
    c = map_(p, 1.) * mix(1., shadow, 1.);
    // panels, numbered along the edge
    let tile = abs(fract(p / 320. + vec2f(0., .125)) - .5) * 320.; let seam = max(smoothstep(157.4, 159., tile.x), smoothstep(157.4, 159., tile.y));
    c = mix(c, c * .25, seam * min(P.grid, 1.)); c += tone * .012 * P.grid * max(smoothstep(154., 157., tile.x) * step(tile.x, 157.4), smoothstep(154., 157., tile.y) * step(tile.y, 157.4));
    let label = vec2f(p.x - floor(p.x / 320.) * 320. - 12., p.y - (W.size.y - 40.)) / 5.; c += tone * .30 * P.grid * number(floor(p.x / 320.) * 32., 3u, label);
    // callouts: a diamond on the object, and a bent line to its window
    for (var k = 0u; k < W.objectCount; k++) {
      let o = W.objects[k]; let on = o.presence * shadow; let w = windowAt(k); let d = abs(p - o.pos); let r = d.x + d.y; let size = 30. + 8. * W.kick;
      let above = w.y + BOX.y * .5 < o.pos.y; let corner = vec2f(clamp(o.pos.x + 130., w.x + 30., w.x + BOX.x - 30.), w.y + select(0., BOX.y, above));
      let way = sign(corner.y - o.pos.y); let bend = vec2f(corner.x, o.pos.y + way * min(abs(corner.x - o.pos.x), abs(corner.y - o.pos.y)));
      c += bright * on * P.windows * .7 * step(size + 14., r) * max(stroke(p, o.pos, bend, 3.), stroke(p, bend, corner, 3.));
      c = mix(c, neon(o.hue) * .75 + .12, on * smoothstep(size + 1., size - 1., r) * step(1.6, min(d.x, d.y)));
      c += bright * on * line(r - size - 16. - 60. * min(W.hitAge * 3., 1.), 2.6) * (1. - min(W.hitAge * 3., 1.));
    }
  }
  // the music's own window
  let f = p - vec2f(110., W.size.y - 330.); let room = vec2f(560., 230.);
  if (P.spectrum > 0. && all(f > vec2f(0.)) && all(f < room + 18.)) {
    if (all(f < room)) {
      c = ink * 2.; let edge = min(min(f.x, f.y), min(room.x - f.x, room.y - f.y)); c += bright * .7 * smoothstep(4.6, 3.2, edge);
      c += bright * .6 * say(SIGNAL, (f - 22.) / 5.);
      let x = (f.x - 22.) / 32.3; let n = u32(clamp(x, 0., 15.)); let y = (room.y - 20. - f.y) / 140.;
      if (x > 0. && x < 16. && y > 0.) { c += (tone + .04) * step(y, band(n)) * step(.2, fract(x)) * step(.3, fract(y * 14.)) * .7; }
      c = mix(vec3f(0.), c, min(P.spectrum, 1.));
    } else if (all(f > vec2f(18.))) { c *= .12; }
  }
  let lie = dot(p, vec2f(.62, .78)) + W.time * 14.; let gleam = smoothstep(-.05, .05, sin(lie * .0021) - .25) * .6 + smoothstep(-.05, .05, sin(lie * .0021 + .9) - .72) * .5;
  return c * (1. + .45 * gleam * P.sheen) + tone * .0035 * gleam * P.sheen;
}`,
});
