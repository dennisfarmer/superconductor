/** Dust with momentum: it drifts in long horizontal streams, objects shove it and drag it along,
 *  and every hit in the music sends a ring out from each object. */
import type { ParticleEffect } from '../engine/effect.ts';

export const momentum: ParticleEffect = {
  kind: 'particles',
  name: 'momentum',
  roles: ['push', 'pull', 'swirl'],
  count: 1_000_000,
  params: {
    drift: { value: 90, min: 0, max: 400,
      from: 'loudness and bass', about: 'How fast the dust streams flow. The streams themselves wander at random.' },
    drag: { value: 0.9, min: 0.1, max: 6,
      from: 'nothing: a fixed setting', about: 'How quickly dust loses its momentum and falls back in with the stream. Each grain differs a little, at random.' },
    push: { value: 6000, min: 0, max: 30000,
      from: 'circles', about: 'How hard a circle pushes dust away, or pulls it in if it acts as pull.' },
    carry: { value: 9, min: 0, max: 30,
      from: 'moving circles', about: 'How much dust a circle drags along when you move it.' },
    swirl: { value: 500, min: -3000, max: 3000,
      from: 'circles', about: 'How strongly dust circles round each circle. Below zero it turns the other way.' },
    shock: { value: 6000, min: 0, max: 60000,
      from: 'kick and snare', about: 'Strength of the ring that runs out from each circle on a hit.' },
    brightness: { value: 0.035, min: 0.01, max: 0.4,
      from: 'nothing: a fixed setting', about: 'How bright each grain is. Faster grains are always brighter.' },
  },
  wgsl: /* wgsl */ `
fn force(p: vec2f, v: vec2f, i: u32) -> vec2f {
  // the music sets how fast the streams run; sideways is stronger than up and down
  let stream = flow(p, W.time) * vec2f(1.6, .8) * P.drift * (.5 + W.level + W.bass);
  return (stream - v) * P.drag * (.7 + .6 * rand(i))
       + objectForce(p, v, P.push, P.carry, P.swirl)
       + shockwave(p, P.shock, 900.);
}

fn color(p: vec2f, v: vec2f, i: u32) -> vec3f {
  let speed = length(v);
  var c = mix(vec3f(.10, .16, .55), vec3f(.55, .60, 1.), smoothstep(30., 320., speed));
  c = mix(c, vec3f(1., .82, .62), smoothstep(320., 1100., speed));
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k];
    let near = o.presence * exp(-max(distance(p, o.pos) / max(o.radius, 1.) - 1., 0.) * 1.4);
    c = mix(c, o.color.rgb * 1.2, near * .75);
  }
  return c * P.brightness * (.6 + smoothstep(0., 700., speed) * 1.6);
}`,
};
