/** Forces any effect can add together. All return an acceleration. */
export const FORCES_WGSL = /* wgsl */ `
fn band(i: u32) -> f32 { return W.bands[i / 4u][i % 4u]; }         // 0-15, low to high
fn note(i: u32) -> f32 { return W.notes[i / 4u][i % 4u]; }         // 0-47, semitones from C2
fn harmony(i: u32) -> f32 { return W.harmony[i / 4u][i % 4u]; }    // 0-11, C to B, held

// a smooth, slowly changing flow that never bunches particles up (the curl of a potential)
fn flow(p: vec2f, t: f32) -> vec2f {
  let a = p * .0016 + vec2f(t * .05, -t * .03);
  let b = p.yx * .0041 + vec2f(-t * .07, t * .06);
  let c = p * .011 + vec2f(t * .11, t * .09);
  return vec2f(cos(a.y + sin(a.x)) + .5 * cos(b.x + 1.7) + .2 * cos(c.y + b.x),
              -cos(a.x) * cos(a.y + sin(a.x)) - .5 * cos(b.y + .6) - .2 * cos(c.x + b.y));
}

// objects as solid, moving things. role 0 pushes particles out, 1 pulls them in, 2 stirs them round;
// all drag them along
fn objectForce(p: vec2f, v: vec2f, push: f32, carry: f32, swirl: f32) -> vec2f {
  var f = vec2f(0.);
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k];
    let d = p - o.pos;
    let r = max(length(d), 1.);
    let n = d / r;
    let edge = r / max(o.radius, 1.);
    let touch = 1. - smoothstep(.8, 1.25, edge);
    let near = exp(-max(edge - 1., 0.) * 1.6);
    let round = vec2f(-n.y, n.x) * swirl;
    var own = n * push * touch + round * near;
    if (o.role == 1u) { own = n * push * (.8 * touch - .35 * exp(-max(edge - 1., 0.) * .5)) + round * near; }
    if (o.role == 2u) { own = n * push * (touch - .25 * near) + round * 8. * near; }
    f += o.presence * (own + (o.vel - v) * carry * (touch + .35 * near));
  }
  return f;
}

// a ring that runs out from every object after a hit in the music
fn shockwave(p: vec2f, strength: f32, speed: f32) -> vec2f {
  var f = vec2f(0.);
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k];
    let d = p - o.pos;
    let r = max(length(d), 1.);
    let x = (r - o.radius - W.hitAge * speed) / 70.;
    f += o.presence * d / r * strength * W.hit * exp(-x * x);
  }
  return f;
}
`;
