/** Runs one particle effect: fixed-step physics, particles added into a buffer as pixels, light
 *  trails, glow. bench/README.md has the measurements behind each choice. */
import type { ParticleEffect } from './effect.ts';
import { FORCES_WGSL } from './forces.wgsl.ts';
import type { TrackedObject } from './objects.ts';
import type { Signals } from './signals.ts';
import { WORLD, WORLD_BYTES, WORLD_WGSL } from './world.wgsl.ts';

const STEP = 1 / 120;
const MAX_STEPS = 4;          // after a stall, drop time rather than fall further behind
const GLOW_LEVELS = 5;
const LIGHT = 'rg11b10ufloat';

const FULLSCREEN = /* wgsl */ `
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4. - 1., f32(i >> 1u) * 4. - 1., 0., 1.);
}`;

export class Engine {
  /** GPU time of recent frames in ms, or 0 if the browser can't measure it. */
  gpuMs = 0;
  active: number;
  readonly effect: ParticleEffect;
  private device: GPUDevice;
  private context: GPUCanvasContext;
  private format: GPUTextureFormat;
  private world: GPUBuffer;
  private params: GPUBuffer;
  private particles: GPUBuffer;
  private stepPipe: GPUComputePipeline;
  private splatPipe: GPUComputePipeline;
  private lightPipe: GPURenderPipeline;
  private downPipe: GPURenderPipeline;
  private upPipe: GPURenderPipeline;
  private showPipe: GPURenderPipeline;
  private stepBind: GPUBindGroup;
  private sampler: GPUSampler;
  private view!: ReturnType<Engine['makeView']>;
  private timing: { set: GPUQuerySet; resolve: GPUBuffer; free: GPUBuffer[] } | null = null;
  private late = 0;
  private stepCount = 0;
  private frame = 0;
  private worldData = new ArrayBuffer(WORLD_BYTES);

  static async create(canvas: HTMLCanvasElement, effect: ParticleEffect): Promise<Engine> {
    const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('WebGPU is not available in this browser');
    if (!adapter.features.has('rg11b10ufloat-renderable')) throw new Error('this GPU cannot draw to rg11b10ufloat');
    const device = await adapter.requestDevice({
      requiredFeatures: (['rg11b10ufloat-renderable', 'timestamp-query'] as GPUFeatureName[]).filter(f => adapter.features.has(f)),
      requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, maxBufferSize: adapter.limits.maxBufferSize },
    });
    return new Engine(device, canvas, effect);
  }

  /** Resolves if the GPU connection is lost, so the page can start over. */
  get lost() { return this.device.lost; }

  private constructor(device: GPUDevice, canvas: HTMLCanvasElement, effect: ParticleEffect) {
    this.device = device;
    this.effect = effect;
    this.active = effect.count;
    device.addEventListener('uncapturederror', e => console.error((e as GPUUncapturedErrorEvent).error.message));
    this.context = canvas.getContext('webgpu')!;
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.context.configure({ device, format: this.format, alphaMode: 'opaque' });

    const uniform = (size: number) => device.createBuffer({ size, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.world = uniform(WORLD_BYTES);
    this.params = uniform(Math.max(16, Math.ceil(Object.keys(effect.params).length / 4) * 16));
    this.particles = device.createBuffer({ size: effect.count * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const start = new Float32Array(effect.count * 4);
    for (let i = 0; i < effect.count; i++) { start[i * 4] = Math.random() * WORLD.w; start[i * 4 + 1] = Math.random() * WORLD.h; }
    device.queue.writeBuffer(this.particles, 0, start);

    const module = (label: string, code: string) => device.createShaderModule({ label, code });
    const names = Object.keys(effect.params);
    const effectCode = `${WORLD_WGSL}
struct Params { ${(names.length ? names : ['unused']).map(n => `${n}: f32`).join(', ')} }
@group(0) @binding(0) var<uniform> W: World;
@group(0) @binding(1) var<uniform> P: Params;
${FORCES_WGSL}
${effect.wgsl}`;
    this.stepPipe = device.createComputePipeline({ layout: 'auto', compute: { module: module(`${effect.name} step`, `${effectCode}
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
}`) } });
    this.splatPipe = device.createComputePipeline({ layout: 'auto', compute: { module: module(`${effect.name} splat`, `${effectCode}
@group(0) @binding(2) var<storage, read> particles: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> light: array<atomic<u32>>;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= W.particleCount) { return; }
  let q = particles[i];
  let g = min(vec2u(q.xy / W.size * vec2f(f32(W.gridW), f32(W.gridH))), vec2u(W.gridW - 1u, W.gridH - 1u));
  let c = vec3u(clamp(color(q.xy, q.zw, i), vec3f(0.), vec3f(8.)) * 4096. + .5);   // fine steps: faint colours must not round to 0
  let k = (g.y * W.gridW + g.x) * 3u;
  atomicAdd(&light[k], c.x); atomicAdd(&light[k + 1u], c.y); atomicAdd(&light[k + 2u], c.z);
}`) } });

    const pass = (label: string, code: string, format: GPUTextureFormat) => {
      const m = module(label, FULLSCREEN + code);
      return device.createRenderPipeline({ label, layout: 'auto', vertex: { module: m }, fragment: { module: m, targets: [{ format }] } });
    };
    const SAMPLED = '@group(0) @binding(0) var t: texture_2d<f32>; @group(0) @binding(1) var s: sampler;';
    this.lightPipe = pass('light and trails', `${WORLD_WGSL}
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
}`, LIGHT);
    this.downPipe = pass('glow down', `${SAMPLED}
@fragment fn fs(@builtin(position) c: vec4f) -> @location(0) vec4f {
  let d = 1. / vec2f(textureDimensions(t)); let uv = c.xy * 2. * d;
  var r = textureSampleLevel(t, s, uv, 0.) * 4.;
  for (var i = 0; i < 4; i++) { r += textureSampleLevel(t, s, uv + (vec2f(f32(i & 1), f32(i >> 1)) * 2. - 1.) * d, 0.); }
  return r / 8.;
}`, LIGHT);
    this.upPipe = pass('glow up', `${SAMPLED} @group(0) @binding(2) var wide: texture_2d<f32>;
@fragment fn fs(@builtin(position) c: vec4f) -> @location(0) vec4f {
  let uv = c.xy / vec2f(textureDimensions(t)); let d = 1. / vec2f(textureDimensions(wide));
  var r = vec4f(0.);
  for (var i = 0; i < 4; i++) { r += textureSampleLevel(wide, s, uv + (vec2f(f32(i & 1), f32(i >> 1)) - .5) * 1.5 * d, 0.) / 4.; }
  return textureSampleLevel(t, s, uv, 0.) * .5 + r * .75;
}`, LIGHT);
    this.showPipe = pass('show', `${SAMPLED} @group(0) @binding(2) var glow: texture_2d<f32>;
@group(0) @binding(3) var<uniform> size: vec4f;
@fragment fn fs(@builtin(position) c: vec4f) -> @location(0) vec4f {
  let uv = c.xy / size.xy;
  let x = textureSampleLevel(t, s, uv, 0.).rgb + textureSampleLevel(glow, s, uv, 0.).rgb * .35;
  let mapped = 1. - exp(-x);
  let n = fract(sin(dot(c.xy, vec2f(12.9898, 78.233))) * 43758.5453) - .5;   // hides banding in the dark
  return vec4f(pow(mapped, vec3f(1. / 2.2)) + n / 255., 1.);
}`, this.format);

    this.sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    this.stepBind = this.bind(this.stepPipe, this.world, this.params, this.particles);
    if (device.features.has('timestamp-query')) {
      const buffer = (usage: number) => device.createBuffer({ size: 16, usage });
      this.timing = {
        set: device.createQuerySet({ type: 'timestamp', count: 2 }),
        resolve: buffer(GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC),
        free: [0, 1, 2].map(() => buffer(GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST)),
      };
    }
  }

  private bind(pipe: GPUComputePipeline | GPURenderPipeline, ...parts: (GPUBuffer | GPUTexture | GPUSampler)[]) {
    return this.device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: parts.map((p, binding) => ({ binding, resource: p instanceof GPUBuffer ? { buffer: p } : p instanceof GPUTexture ? p.createView() : p })),
    });
  }

  /** `width` x `height` is the canvas. Particles are drawn at `scale` of that. */
  resize(width: number, height: number, scale = 2 / 3) {
    if (this.view) { this.view.light.destroy(); this.view.size.destroy(); for (const t of this.view.textures) t.destroy(); }
    this.view = this.makeView(width, height, scale);
  }

  private makeView(width: number, height: number, scale: number) {
    const w = Math.max(64, Math.round(width * scale)), h = Math.max(64, Math.round(height * scale));
    const texture = (k: number) => this.device.createTexture({ size: [Math.max(1, w >> k), Math.max(1, h >> k)], format: LIGHT, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    const light = this.device.createBuffer({ size: w * h * 12, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const size = this.device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.device.queue.writeBuffer(size, 0, new Float32Array([width, height, 0, 0]));
    const trails = [texture(0), texture(0)];
    const levels = Array.from({ length: GLOW_LEVELS }, (_, i) => i + 1);
    const down = levels.map(texture), up = levels.slice(0, -1).map(texture);
    const sides = trails.map((now, i) => ({
      light: this.bind(this.lightPipe, this.world, light, trails[1 - i]),
      target: now.createView(),
      down: down.map((_, k) => this.bind(this.downPipe, k ? down[k - 1] : now, this.sampler)),
      show: this.bind(this.showPipe, now, this.sampler, up[0], size),
    }));
    const upBinds = up.map((_, k) => this.bind(this.upPipe, down[k], this.sampler, k + 1 < up.length ? up[k + 1] : down[k + 1]));
    return { w, h, light, size, sides, textures: [...trails, ...down, ...up], down: down.map(t => t.createView()), up: up.map(t => t.createView()), upBinds,
      splat: this.bind(this.splatPipe, this.world, this.params, this.particles, light) };
  }

  render(time: number, dt: number, signals: Signals, objects: TrackedObject[]) {
    const { device, view } = this;
    this.late += dt;
    let steps = Math.floor(this.late / STEP);
    this.late -= steps * STEP;
    steps = Math.min(steps, MAX_STEPS);

    const f = new Float32Array(this.worldData), u = new Uint32Array(this.worldData);
    f.fill(0);
    f.set([WORLD.w, WORLD.h, STEP, time, signals.level, signals.bass, signals.treble, signals.hit, signals.hitAge, signals.beat, signals.bar]);
    u[11] = this.stepCount; u[12] = objects.length; u[13] = Math.round(this.active); u[14] = view.w; u[15] = view.h;
    objects.forEach((o, i) => f.set([o.x * WORLD.w, o.y * WORLD.h, o.vx * WORLD.w, o.vy * WORLD.h, o.radius * WORLD.w, o.presence, 0, 0, ...o.color, 1], 16 + i * 12));
    device.queue.writeBuffer(this.world, 0, this.worldData);
    device.queue.writeBuffer(this.params, 0, new Float32Array(Object.values(this.effect.params).map(p => p.value)));

    const e = device.createCommandEncoder(), side = view.sides[this.frame++ % 2], groups = Math.ceil(this.active / 256);
    const slot = this.timing?.free.pop();
    e.clearBuffer(view.light);
    const c = e.beginComputePass(slot ? { timestampWrites: { querySet: this.timing!.set, beginningOfPassWriteIndex: 0 } } : undefined);
    c.setPipeline(this.stepPipe); c.setBindGroup(0, this.stepBind);
    for (let i = 0; i < steps; i++) c.dispatchWorkgroups(groups);
    c.setPipeline(this.splatPipe); c.setBindGroup(0, view.splat); c.dispatchWorkgroups(groups);
    c.end();
    this.stepCount = (this.stepCount + Math.max(steps, 1)) >>> 0;

    const pass = (target: GPUTextureView, pipe: GPURenderPipeline, group: GPUBindGroup, last = false) => {
      const r = e.beginRenderPass({
        colorAttachments: [{ view: target, loadOp: 'clear', storeOp: 'store' }],
        ...(last && slot ? { timestampWrites: { querySet: this.timing!.set, endOfPassWriteIndex: 1 } } : {}),
      });
      r.setPipeline(pipe); r.setBindGroup(0, group); r.draw(3); r.end();
    };
    pass(side.target, this.lightPipe, side.light);
    view.down.forEach((t, i) => pass(t, this.downPipe, side.down[i]));
    for (let i = view.up.length - 1; i >= 0; i--) pass(view.up[i], this.upPipe, view.upBinds[i]);
    pass(this.context.getCurrentTexture().createView(), this.showPipe, side.show, true);
    if (slot) { e.resolveQuerySet(this.timing!.set, 0, 2, this.timing!.resolve, 0); e.copyBufferToBuffer(this.timing!.resolve, 0, slot, 0, 16); }
    device.queue.submit([e.finish()]);
    if (slot) void slot.mapAsync(GPUMapMode.READ).then(() => {
      const [a, b] = new BigUint64Array(slot.getMappedRange());
      const ms = Number(b - a) / 1e6;
      slot.unmap(); this.timing!.free.push(slot);
      if (ms > 0 && ms < 200) this.gpuMs += (ms - this.gpuMs) * (this.gpuMs ? 0.05 : 1);
    }, () => {});
  }
}
