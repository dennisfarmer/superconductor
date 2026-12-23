/** An unknown sea floor in the dark. Every object is a ship that sends out a ping on every other beat, and only where
 *  one passes does the ground show, as points measured by an echo sounder, coloured by their depth. Then it fades again. */
import { makeMap } from './map-land.ts';

export const sonarMap = makeMap({
  name: 'sonar map',
  look: { glow: 0.3, saturation: 1.2 },
  start: { rugged: 1.35, islands: 0.9 },
  params: {
    pings: { value: 1, min: 0, max: 3,
      from: 'beat, and circles', about: 'Brightness of the ping itself. It has the colour of its object.' },
    memory: { value: 5, min: 0.5, max: 30,
      from: 'nothing: a fixed setting', about: 'Seconds the ground stays visible after a ping.' },
    range: { value: 1, min: 0.3, max: 3,
      from: 'loudness over time', about: 'How far pings carry. Louder music carries them further.' },
    echo: { value: 1, min: 0, max: 3,
      from: 'nothing: a fixed setting', about: 'How much brighter slopes are that face the object that pinged.' },
    points: { value: 1, min: 0, max: 3,
      from: 'nothing: a fixed setting', about: 'Brightness of the measured points.' },
    colors: { value: 1, min: 0.2, max: 2,
      from: 'nothing: a fixed setting', about: 'How many colours lie between the deep, in violet, and the summits, in red.' },
    noise: { value: 1, min: 0, max: 4,
      from: 'hi-hat', about: 'How many false echoes sparkle in the dark, at random places. More on a hi-hat.' },
    contacts: { value: 1, min: 0, max: 3,
      from: 'notes', about: 'Brightness of the contacts, one for each note. Low notes are left, high ones right.' },
  },
  mark: /* wgsl */ `
fn mark(p: vec2f, was: f32) -> f32 {
  var seen = was * exp(-F.dt / P.memory);
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; let r = distance(p, o.pos); let front = fract((W.beats + f32(k) * .5) * .5) * 2900.;
    let gap = front - r; let far = exp(-r / (1050. * P.range * (.6 + .8 * W.energy)));
    seen = max(seen, o.presence * far * 1.25 * step(0., gap) * smoothstep(90., 0., gap));
  }
  return min(seen, 1.);
}`,
  wgsl: /* wgsl */ `
fn depthColor(h: f32) -> vec3f { return neon(clamp(.76 - (h + .55) * .56 * P.colors, 0., .80)); }
fn picture(p: vec2f) -> vec3f {
  // points lie on rows a little out of line, as a ship would measure them
  let row = floor(p.y / 13.); let at = vec2f((floor(p.x / 13. + .5 * (row % 2.)) + .5 - .5 * (row % 2.)) * 13., (row + .5) * 13.);
  let g = ground(p); let n = hash(u32(at.x + 40.) * 7919u + u32(row + 9.) * 104729u);
  var facing = 0.; var c = vec3f(.0003, .0006, .0012);
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; let d = p - o.pos; let r = max(length(d), 1.); facing += o.presence * dot(g.grad, d / r) * 330. * exp(-r / 1500.);
    let front = fract((W.beats + f32(k) * .5) * .5) * 2900.; let gap = front - r; let far = exp(-r / (1050. * P.range * (.6 + .8 * W.energy))) * o.presence;
    let tone = neon(o.hue); let bent = gap + g.h * 70.;
    c += tone * P.pings * far * (line(bent, 3.4) * 1.1 + step(0., bent) * exp(-bent / 70.) * .10);
    c += tone * o.presence * (line(r - o.radius * 1.15 - 22., 2.4) * (.35 + .9 * W.hit) + .02 * exp(-r / 170.));
  }
  let seen = g.mark; let light = seen * seen * clamp(.42 + facing * P.echo, .06, 1.7); let tone = depthColor(g.h);
  let size = 2.1 + 2.7 * clamp(light, 0., 1.2); let spot = smoothstep(size + .9, size - .9, length(p - at - (vec2f(rand(n), rand(n + 1u)) - .5) * 5.));
  c += tone * spot * light * 1.05 * P.points + tone * light * .018;
  c += (tone + .12) * smoothstep(3.8, 2., abs(shore(g))) * seen * .8 + tone * heights(g, .11, 2.2) * seen * seen * .28;
  // false echoes
  let when = u32(W.time * 9.); c += vec3f(.25, .6, .7) * spot * step(rand(n + when * 7u), (.0012 + .010 * W.hat) * P.noise) * .7;
  for (var k = 0u; k < 36u; k++) {
    let on = note(12u + k); if (on < .1) { continue; }
    let q = abs(p - vec2f((f32(k) + 1.) / 37., .12 + .76 * fract(f32(k) * .618)) * W.size); if (q.x + q.y > 90.) { continue; }
    let s = max(q.x, q.y); c += (neon(pitchHue(k % 12u)) + .12) * on * P.contacts * (smoothstep(3., 1.5, abs(s - 25.)) * step(12., min(q.x, q.y)) * 1.2 + smoothstep(7., 5., q.x + q.y) * 1.2);
  }
  return c;
}`,
});
