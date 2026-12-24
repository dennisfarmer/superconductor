/** Mixes the pictures of all running effects into one, as `stage.ts` says. At every pixel each effect has a
 *  weight and the weights add up to 1, so nothing gets brighter or darker because of the mixing, and an effect
 *  mixed with itself is just that effect. It works on light before glow and roll-off: the glow then crosses
 *  the borders like real light would. */
import type { Effect } from './effect.ts';
import { FULLSCREEN, LIGHT, shader } from './gpu.ts';
import { MAX_AREAS, MAX_TAKES, SLOTS, STAGE_PARAMS } from './stage.ts';
import type { Stage } from './stage.ts';
import { WORLD } from './world.wgsl.ts';

/** Glow strength and saturation, for each pixel, as effects differ. */
export const LOOK: GPUTextureFormat = 'rg16float';
/** In steps a half float holds exactly: rounded differently with and without the mixer, near-black would shift. */
export const lookOf = (e: Effect) => (e.kind === 'particles' ? [0.35, 1] : [e.look.glow, e.look.saturation]).map(x => Math.round(x * 1024) / 1024);

const TAKE = 8 + 16 * 4, AREA = 12, HEAD = 12;       // in 4-byte numbers
const AT_TAKES = HEAD, AT_AREAS = AT_TAKES + MAX_TAKES * TAKE, AT_LOOKS = AT_AREAS + MAX_AREAS * AREA, SIZE = AT_LOOKS + SLOTS * 4;
const slots = Array.from({ length: SLOTS }, (_, i) => i);

const WGSL = /* wgsl */ `
struct Take { slot: f32, done: f32, reach: f32, count: f32, spread: f32, ragged: f32, softness: f32, patches: f32, from_: array<vec4f, 16> }   // from_: xy, and in the first zw the seed
struct Area { pos: vec2f, radius: f32, strength: f32, shares: array<vec4f, 2> }
struct Mix { takes_: f32, areas_: f32, edge: f32, wobble: f32, divide: f32, patches: f32, turn: vec2f, size: vec2f, pad: vec2f,   // size: of the picture, in pixels
  takes: array<Take, ${MAX_TAKES}>, areas: array<Area, ${MAX_AREAS}>, looks: array<vec4f, ${SLOTS}> }
@group(0) @binding(0) var<uniform> M: Mix;
@group(0) @binding(1) var smooth_: sampler;
${slots.map(i => `@group(0) @binding(${i + 2}) var t${i}: texture_2d<f32>;`).join('\n')}
const SCREEN = vec2f(${WORLD.w}., ${WORLD.h}.);

fn dots(n: vec2i) -> f32 { var h = u32(n.x) * 747796405u + u32(n.y) * 2891336453u; h = (h ^ (h >> 15u)) * 277803737u; h = (h ^ (h >> 13u)) * 1274126177u; return f32((h ^ (h >> 16u)) >> 8u) / 16777215.; }
fn bumps(p: vec2f) -> f32 {
  let n = vec2i(floor(p)); let f = fract(p); let e = f * f * f * (f * (f * 6. - 15.) + 10.);
  return mix(mix(dots(n), dots(n + vec2i(1, 0)), e.x), mix(dots(n + vec2i(0, 1)), dots(n + vec2i(1, 1)), e.x), e.y);
}
// 0-1, uneven in patches about one unit wide
fn uneven(p: vec2f) -> f32 { return bumps(p) * .65 + bumps(p * 2.3 + 17.) * .35; }

// how far a new background covers p. Each place has its turn: first near an object, or at random
fn covered(k: u32, p: vec2f) -> f32 {
  let done = M.takes[k].done;
  if (done >= 1.) { return 1.; }
  if (done <= 0.) { return 0.; }
  var near = 1e9;
  for (var i = 0u; i < u32(M.takes[k].count); i++) { near = min(near, distance(p, M.takes[k].from_[i].xy)); }
  let seed = M.takes[k].from_[0].zw; let rough = M.takes[k].ragged; let soft = M.takes[k].softness;
  let turn = M.takes[k].spread * min(near / M.takes[k].reach, 1.) * (1. - rough) + rough * uneven(p / M.takes[k].patches + seed);
  let last = M.takes[k].spread * (1. - rough) + rough;       // the latest turn there can be
  return smoothstep(0., 1., clamp((done * (last + soft) - turn) / soft, 0., 1.));
}
// pixel for pixel if the sizes match, so that nothing shifts when the mixer comes in or drops out
fn read(t: texture_2d<f32>, uv: vec2f) -> vec3f {
  if (all(vec2f(textureDimensions(t)) == M.size)) { return textureLoad(t, vec2u(uv * M.size), 0).rgb; }
  return textureSampleLevel(t, smooth_, uv, 0.).rgb;
}
fn picture(i: u32, uv: vec2f) -> vec3f {
  switch i {
    ${slots.map(i => `case ${i}u: { return read(t${i}, uv); }`).join('\n    ')}
    default: { return vec3f(0.); }
  }
}
// 0 for anything infinite or not a number, which the glow would spread over the screen
fn finite(v: vec3f) -> vec3f { return select(v, vec3f(0.), (bitcast<vec3u>(v) & vec3u(0x7f800000u)) == vec3u(0x7f800000u)); }

struct Out { @location(0) light: vec4f, @location(1) look: vec4f }
@fragment fn fs(@builtin(position) c: vec4f) -> Out {
  let uv = c.xy / M.size; let p = uv * SCREEN;
  var w = array<f32, ${SLOTS}>();
  for (var k = 0u; k < u32(M.takes_); k++) {
    let on = covered(k, p);
    for (var i = 0u; i < ${SLOTS}u; i++) { w[i] *= 1. - on; }
    if (M.takes[k].slot >= 0.) { w[u32(M.takes[k].slot)] += on; }
  }
  // areas: together they cover 1 - left; where several meet they divide it between them
  var left = 1.; var sum = 0.; var own = array<vec4f, 2>();
  for (var j = 0u; j < u32(M.areas_); j++) {
    let d = p - M.areas[j].pos; let x = length(d) / M.areas[j].radius;
    if (x > 1. + M.wobble * .5) { continue; }
    let edge = x + (uneven(d / M.patches + M.areas[j].shares[1].zw + M.turn) - .5) * M.wobble;     // the outline moves along with the object
    let on = M.areas[j].strength * (1. - smoothstep(1. - M.edge, 1., edge));
    if (on <= 0.) { continue; }
    left *= 1. - on;
    let part = pow(on, M.divide);
    sum += part;
    own[0] += part * M.areas[j].shares[0]; own[1] += part * vec4f(M.areas[j].shares[1].xy, 0., 0.);
  }
  var light = vec3f(0.); var look = vec4f(0.); var total = 0.;
  for (var i = 0u; i < ${SLOTS}u; i++) {
    let mine = w[i] * left + own[i / 4u][i % 4u] / max(sum, 1e-30) * (1. - left);
    if (mine <= 0.) { continue; }
    light += finite(picture(i, uv)) * mine; look += M.looks[i] * mine; total += mine;
  }
  look.y += max(0., 1. - total);                             // black, where nothing is on yet, has plain colours
  return Out(vec4f(light, 1.), look);
}`;

export class Mixer {
  light: GPUTexture | null = null;
  look: GPUTexture | null = null;
  private device: GPUDevice;
  private data = new Float32Array(SIZE);
  private uniform: GPUBuffer;
  private sampler: GPUSampler;
  private layout: GPUBindGroupLayout;
  private pipe: GPURenderPipeline;
  private nothing: GPUTexture;

  constructor(device: GPUDevice) {
    this.device = device;
    this.uniform = device.createBuffer({ size: SIZE * 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    this.nothing = device.createTexture({ size: [1, 1], format: LIGHT, usage: GPUTextureUsage.TEXTURE_BINDING });     // starts black
    this.layout = device.createBindGroupLayout({ entries: [{ buffer: {} }, { sampler: {} }, ...slots.map(() => ({ texture: {} }))].map((e, binding) => ({ binding, visibility: GPUShaderStage.FRAGMENT, ...e })) });
    const module = shader(device, 'mixer', FULLSCREEN + WGSL);
    this.pipe = device.createRenderPipeline({ label: 'mixer', layout: device.createPipelineLayout({ bindGroupLayouts: [this.layout] }), vertex: { module }, fragment: { module, targets: [{ format: LIGHT }, { format: LOOK }] } });
  }

  resize(w: number, h: number) {
    this.light?.destroy(); this.look?.destroy();
    const texture = (format: GPUTextureFormat) => this.device.createTexture({ size: [w, h], format, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    this.light = texture(LIGHT); this.look = texture(LOOK);
  }

  /** `running[i]`: the effect in slot i and its picture this frame. */
  draw(encoder: GPUCommandEncoder, stage: Stage<Effect>, running: ({ effect: Effect; picture: GPUTexture } | null)[], time: number) {
    const { data: d, device } = this, slotOf = (e: Effect) => running.findIndex(r => r?.effect === e), S = STAGE_PARAMS;
    d.fill(0);
    const areas = [...stage.areas.values()].filter(a => a.size > 0).slice(0, MAX_AREAS);
    // `turn` goes round in a circle, so it stays small however long this has been running
    d.set([stage.takes.length, areas.length, S.areaEdge.value, S.areaWobble.value, S.divide.value, S.patches.value, Math.cos(time * 0.21) * 1.2, Math.sin(time * 0.21) * 1.2, this.light!.width, this.light!.height]);
    stage.takes.forEach((t, k) => {
      const at = AT_TAKES + k * TAKE, { spread, ragged, softness, patches } = t.how;
      d.set([slotOf(t.effect), t.done, t.reach, Math.min(16, t.from.length), spread, ragged, Math.max(0.02, softness), Math.max(1, patches)], at);
      t.from.slice(0, 16).forEach((o, i) => d.set([o.x, o.y], at + 8 + i * 4));
      d.set([t.seed * 90, t.seed * 53 + 7], at + 10);
    });
    areas.forEach((a, j) => {
      const at = AT_AREAS + j * AREA, { strength, radius } = stage.open(a);
      d.set([a.x, a.y, Math.max(1, radius), strength], at);
      for (const [e, share] of a.shares) { const s = slotOf(e); if (s >= 0) d[at + 4 + s] = share; }
      d.set([a.seed * 90, a.seed * 53 + 7], at + 10);
    });
    running.forEach((r, i) => { if (r) d.set(lookOf(r.effect), AT_LOOKS + i * 4); });
    device.queue.writeBuffer(this.uniform, 0, d);
    const views = slots.map(i => (running[i]?.picture ?? this.nothing).createView());
    const group = device.createBindGroup({ layout: this.layout, entries: [{ buffer: this.uniform }, this.sampler, ...views].map((resource, binding) => ({ binding, resource })) });
    const pass = encoder.beginRenderPass({ colorAttachments: [this.light!, this.look!].map(t => ({ view: t.createView(), loadOp: 'clear' as const, storeOp: 'store' as const })) });
    pass.setPipeline(this.pipe); pass.setBindGroup(0, group); pass.draw(3); pass.end();
  }
}
