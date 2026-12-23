/** Particle effects: moved by compute, added into a buffer as pixels, with trails that fade. */
import type { Effect } from './effect.ts';
import { bind, compute, effectLayout, FULLSCREEN, fullscreenPass, LIGHT, lightTexture, prelude, render, shader } from './gpu.ts';
import type { Shared, Simulation } from './gpu.ts';
import { WORLD, WORLD_WGSL } from './world.wgsl.ts';

/** Extra buffers the particle shaders can read as `state`; `compute` picks which one. */
export type Extra = { wgsl: string; buffers: GPUBuffer[] };

export class Particles implements Simulation {
  readonly ready: Promise<unknown>;
  outputs: GPUTexture[] = [];
  gridW = 0;
  gridH = 0;
  particleCount: number;
  private shared: Shared;
  private count: number;
  private particles: GPUBuffer;
  private light: GPUBuffer | null = null;
  private step!: GPUComputePipeline;
  private splat!: GPUComputePipeline;
  private trail!: GPURenderPipeline;
  private enlarge!: GPURenderPipeline;
  private splatLayout: GPUBindGroupLayout;
  private extra: GPUBuffer[];
  private stepBinds: GPUBindGroup[];
  private splatBinds: GPUBindGroup[] = [];
  private trailBinds: GPUBindGroup[] = [];
  private frame = 0;

  get share() { return this.particleCount / this.count; }

  constructor(shared: Shared, effect: Effect, source: { count: number; wgsl: string }, extra?: Extra) {
    const { device, world, params } = this.shared = shared;
    this.count = this.particleCount = source.count;
    this.extra = extra?.buffers ?? [];
    this.particles = device.createBuffer({ size: source.count * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const start = new Float32Array(source.count * 4);
    for (let i = 0; i < source.count; i++) { start[i * 4] = Math.random() * WORLD.w; start[i * 4 + 1] = Math.random() * WORLD.h; }
    device.queue.writeBuffer(this.particles, 0, start);

    const code = (binding: number) => `${prelude(effect)}${extra ? `${extra.wgsl}
@group(0) @binding(${binding}) var<storage, read> state: array<State>;` : ''}
${source.wgsl}`;
    const more: 'read-only-storage'[] = extra ? ['read-only-storage'] : [];
    const step = effectLayout(device, GPUShaderStage.COMPUTE, ['storage', ...more]);
    const step_ = compute(device, { layout: step.pipeline, compute: { module: shader(device, `${effect.name} step`, `${code(3)}
@group(0) @binding(2) var<storage, read_write> particles: array<vec4f>;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= W.particleCount) { return; }
  let q = particles[i];
  var v = q.zw + force(q.xy, q.zw, i) * W.dt;
  var p = q.xy + v * W.dt;
  // a few start again somewhere else each step, so the picture never empties out
  let r = hash(i * 31u + W.step * 7919u);
  if ((r & 1023u) == 0u) { p = vec2f(rand(r), rand(r + 1u)) * W.size; v = vec2f(0.); }
  particles[i] = vec4f((p % W.size + W.size) % W.size, v);
}`) } }, p => { this.step = p; });
    this.stepBinds = this.withExtra(x => bind(device, step.group, world, params, this.particles, ...x));

    const splat = effectLayout(device, GPUShaderStage.COMPUTE, ['read-only-storage', 'storage', ...more]);
    this.splatLayout = splat.group;
    const splat_ = compute(device, { layout: splat.pipeline, compute: { module: shader(device, `${effect.name} splat`, `${code(4)}
@group(0) @binding(2) var<storage, read> particles: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> light: array<atomic<u32>>;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= W.particleCount) { return; }
  let q = particles[i];
  let g = min(vec2u(q.xy / W.size * vec2f(f32(W.gridW), f32(W.gridH))), vec2u(W.gridW - 1u, W.gridH - 1u));
  let c = vec3u(clamp(color(q.xy, q.zw, i) * W.grain, vec3f(0.), vec3f(8.)) * 4096. + .5);   // fine steps: faint colours must not round to 0
  let k = (g.y * W.gridW + g.x) * 3u;
  atomicAdd(&light[k], c.x); atomicAdd(&light[k + 1u], c.y); atomicAdd(&light[k + 2u], c.z);
}`) } }, p => { this.splat = p; });

    const module = shader(device, 'trails', `${FULLSCREEN}${WORLD_WGSL}
@group(0) @binding(0) var<uniform> W: World;
@group(0) @binding(1) var<storage, read> light: array<u32>;
@group(0) @binding(2) var before: texture_2d<f32>;
@fragment fn fs(@builtin(position) c: vec4f) -> @location(0) vec4f {
  let g = vec2u(c.xy);
  let k = (g.y * W.gridW + g.x) * 3u;
  let now = vec3f(f32(light[k]), f32(light[k + 1u]), f32(light[k + 2u])) / 4096.;
  let old = textureLoad(before, g, 0).rgb;
  // fade all three colours together, so dim trails keep their hue on the way to black
  let fade = .86 * max(0., 1. - .0007 / max(max(old.r, old.g), max(old.b, 1e-5)));
  return vec4f(old * fade + now, 1.);
}`);
    const copy = shader(device, 'enlarge', `${FULLSCREEN}
@group(0) @binding(0) var old: texture_2d<f32>;
@group(0) @binding(1) var smooth_: sampler;
struct Size { size: vec4f }
@group(0) @binding(2) var<uniform> S: Size;
@fragment fn fs(@builtin(position) c: vec4f) -> @location(0) vec4f { return vec4f(textureSampleLevel(old, smooth_, c.xy / S.size.xy, 0.).rgb, 1.); }`);
    this.ready = Promise.all([step_, splat_,
      render(device, { layout: 'auto', vertex: { module }, fragment: { module, targets: [{ format: LIGHT }] } }, p => { this.trail = p; }),
      render(device, { layout: 'auto', vertex: { module: copy }, fragment: { module: copy, targets: [{ format: LIGHT }] } }, p => { this.enlarge = p; })]);
  }

  /** One bind group, or one for each of the extra buffers. */
  private withExtra(make: (extra: GPUBuffer[]) => GPUBindGroup) { return this.extra.length ? this.extra.map(b => make([b])) : [make([])]; }

  setQuality(quality: number) { this.particleCount = Math.round(this.count * quality); }

  resize(w: number, h: number) {
    const { device, world, params } = this.shared;
    this.light?.destroy();
    const before = this.outputs, latest = (this.frame + 1) % 2;
    this.gridW = w; this.gridH = h;
    const light = this.light = device.createBuffer({ size: w * h * 12, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.outputs = [lightTexture(device, w, h), lightTexture(device, w, h)];
    if (before.length) this.takeOver(before[latest], this.outputs[latest]);     // or the trails would go dark for a moment
    for (const t of before) t.destroy();
    this.splatBinds = this.withExtra(x => bind(device, this.splatLayout, world, params, this.particles, light, ...x));
    this.trailBinds = [1, 0].map(before => bind(device, this.trail.getBindGroupLayout(0), world, light, this.outputs[before]));
  }

  private takeOver(from: GPUTexture, to: GPUTexture) {
    const { device } = this.shared, size = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(size, 0, new Float32Array([to.width, to.height]));
    const e = device.createCommandEncoder(), smooth = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    fullscreenPass(e, to.createView(), this.enlarge, bind(device, this.enlarge.getBindGroupLayout(0), from, smooth, size));
    device.queue.submit([e.finish()]);
    size.destroy();
  }

  compute(pass: GPUComputePassEncoder, steps: number, which = 0) {
    const groups = Math.ceil(this.particleCount / 256);
    pass.setPipeline(this.step); pass.setBindGroup(0, this.stepBinds[which]);
    for (let i = 0; i < steps; i++) pass.dispatchWorkgroups(groups);
    pass.setPipeline(this.splat); pass.setBindGroup(0, this.splatBinds[which]); pass.dispatchWorkgroups(groups);
  }

  draw(encoder: GPUCommandEncoder) {
    const now = this.frame++ % 2;
    fullscreenPass(encoder, this.outputs[now].createView(), this.trail, this.trailBinds[now]);
    return now;
  }

  clear(encoder: GPUCommandEncoder) { encoder.clearBuffer(this.light!); }

  destroy() { this.particles.destroy(); this.light?.destroy(); for (const t of this.outputs) t.destroy(); }
}
