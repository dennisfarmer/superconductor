/** Runs one effect at a time: fixed-step physics, the effect's own drawing, then glow and the
 *  final picture. bench/README.md has the measurements behind each choice. */
import type { Effect } from './effect.ts';
import { Fluid } from './fluid.ts';
import { bind, FULLSCREEN, fullscreenPass, LIGHT, lightTexture, shader } from './gpu.ts';
import type { Shared, Simulation } from './gpu.ts';
import { Leds } from './leds.ts';
import type { TrackedObject } from './objects.ts';
import { Particles } from './particles.ts';
import { Scene } from './scene.ts';
import type { Signals } from '../music/signals.ts';
import { Trails } from './trails.ts';
import { AT, WORLD, WORLD_BYTES, WORLD_WGSL } from './world.wgsl.ts';

const STEP = 1 / 120;
const MAX_STEPS = 4;          // after a stall, drop time rather than fall further behind
const GLOW_LEVELS = 5;
const SCALE = 2 / 3;          // effects draw at this fraction of the canvas...
const LOW_SCALE = 0.45;       // ...or this one, for scenes, fluids and trails over the budget
const PARAM_BYTES = 256;

export class Engine {
  /** GPU time of recent frames in ms, or 0 if the browser can't measure it. */
  gpuMs = 0;
  /** 0.2-1: how much of the effect is running (budget.ts). */
  quality = 1;
  readonly effect: Effect;
  /** Colours for LEDs round the table. Only kept up to date while `ledsOn`. */
  readonly leds: Leds;
  ledsOn = false;
  /** Turns `effect.inside` off, to compare. */
  insideOn = true;
  private device: GPUDevice;
  private context: GPUCanvasContext;
  private shared: Shared;
  private sim: Simulation;
  private downPipe: GPURenderPipeline;
  private upPipe: GPURenderPipeline;
  private showPipe: GPURenderPipeline;
  private sampler: GPUSampler;
  private view: ReturnType<Engine['makeView']> | null = null;
  private canvasSize = { w: 0, h: 0 };
  private scale = SCALE;
  private timing: { set: GPUQuerySet; resolve: GPUBuffer; free: GPUBuffer[] } | null = null;
  private late = 0;
  private stepCount = 0;
  private worldData = new ArrayBuffer(WORLD_BYTES);
  private running = true;

  static async create(canvas: HTMLCanvasElement, effect: Effect): Promise<Engine> {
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

  private constructor(device: GPUDevice, canvas: HTMLCanvasElement, effect: Effect) {
    this.device = device;
    this.effect = effect;
    device.addEventListener('uncapturederror', e => console.error((e as GPUUncapturedErrorEvent).error.message));
    this.context = canvas.getContext('webgpu')!;
    const format = navigator.gpu.getPreferredCanvasFormat();
    this.context.configure({ device, format, alphaMode: 'opaque' });
    const uniform = (size: number) => device.createBuffer({ size, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.shared = { device, world: uniform(WORLD_BYTES), params: uniform(PARAM_BYTES) };
    this.sim = effect.kind === 'particles' ? new Particles(this.shared, effect, effect) : effect.kind === 'fluid' ? new Fluid(this.shared, effect) : effect.kind === 'trails' ? new Trails(this.shared, effect) : new Scene(this.shared, effect);

    const pass = (label: string, code: string, target: GPUTextureFormat) => {
      const module = shader(device, label, FULLSCREEN + code);
      return device.createRenderPipeline({ label, layout: 'auto', vertex: { module }, fragment: { module, targets: [{ format: target }] } });
    };
    const SAMPLED = '@group(0) @binding(0) var t: texture_2d<f32>; @group(0) @binding(1) var s: sampler;';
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
struct Show { size: vec4f, inside: vec4f }   // canvas width and height, glow strength, saturation; radius times, plus, on
@group(0) @binding(3) var<uniform> S: Show;
${WORLD_WGSL}
@group(0) @binding(4) var<uniform> W: World;
fn seen(p: vec2f) -> vec3f { let uv = p / W.size; return textureSampleLevel(t, s, uv, 0.).rgb + textureSampleLevel(glow, s, uv, 0.).rgb * S.size.z; }
// the inside of an object: at the rim the picture folds inwards, so both sides match there; towards the
// middle it gives way to a piece of the picture from close by, a little larger and calmer
fn filled(p: vec2f, middle: vec2f, r: f32) -> vec3f {
  let d = p - middle; let x = length(d) / r;
  let fold = seen(middle + d / max(x, .001) * (2. - x));
  // an uneven, slowly changing outline, so it never looks cut out with a circle
  let round = atan2(d.y, d.x); let t_ = W.time * .3 + middle.y;
  let deep = smoothstep(.98, .2, x * (1.22 + .24 * sin(round * 3. + t_) + .16 * sin(round * 5. - t_ * 1.3)));
  let a = W.time * .05 + middle.x;
  let near = seen(middle + vec2f(cos(a), sin(a) * .8) * r * 2. + d * .8);
  // where both have light, neither is laid over the other: the stronger one wins softly
  let f = dot(fold, vec3f(.4)) * (1. - deep) * (1. - deep); let n = dot(near, vec3f(.4)) * deep * deep;
  let part = n / (f + n + .0002);
  return mix(fold * (1. - deep * .75), near * (.25 + .65 * deep), smoothstep(.3, .7, mix(deep, part, .6)));
}
@fragment fn fs(@builtin(position) c: vec4f) -> @location(0) vec4f {
  let p = c.xy / S.size.xy * W.size;
  var x = seen(p);
  if (S.inside.z > 0.) {
    for (var k = 0u; k < W.objectCount; k++) {
      let o = W.objects[k]; let r = o.radius * S.inside.x + S.inside.y;
      if (distance(p, o.pos) < r) { x = mix(x, filled(p, o.pos, r), o.presence); }
    }
  }
  let soft = 1. - exp(-x);   // rolls off bright light, which also pales it, so colour is put back after
  let mapped = clamp(mix(vec3f(dot(soft, vec3f(.2126, .7152, .0722))), soft, S.size.w), vec3f(0.), vec3f(1.));
  let n = fract(sin(dot(c.xy, vec2f(12.9898, 78.233))) * 43758.5453) - .5;   // hides banding in the dark
  return vec4f(pow(mapped, vec3f(1. / 2.2)) + n / 255., 1.);
}`, format);
    this.sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    this.leds = new Leds(device);
    if (device.features.has('timestamp-query')) {
      const buffer = (usage: number) => device.createBuffer({ size: 16, usage });
      this.timing = {
        set: device.createQuerySet({ type: 'timestamp', count: 2 }),
        resolve: buffer(GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC),
        free: [0, 1, 2].map(() => buffer(GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST)),
      };
    }
  }

  /** The canvas size in device pixels. */
  resize(w: number, h: number) { this.canvasSize = { w, h }; this.rebuild(); }

  /** Particle effects drop particles; the others drop resolution, with a gap so it can't flicker. */
  setQuality(quality: number) {
    this.quality = quality;
    this.sim.setQuality(quality);
    if (this.effect.kind === 'particles') return;
    const scale = quality < 0.6 ? LOW_SCALE : quality > 0.95 ? SCALE : this.scale;
    if (scale !== this.scale) { this.scale = scale; this.rebuild(); }
  }

  destroy() { this.running = false; this.device.destroy(); }

  private rebuild() {
    if (this.view) { this.view.size.destroy(); for (const t of this.view.textures) t.destroy(); }
    this.view = this.makeView();
  }

  private makeView() {
    const { device, sampler } = this, { w: cw, h: ch } = this.canvasSize;
    const w = Math.max(64, Math.round(cw * this.scale)), h = Math.max(64, Math.round(ch * this.scale));
    this.sim.resize(w, h);
    const size = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(size, 0, new Float32Array([cw, ch, ...(this.effect.kind === 'particles' ? [0.35, 1] : [this.effect.look.glow, this.effect.look.saturation])]));
    const level = (k: number) => lightTexture(device, w >> k, h >> k);
    const levels = Array.from({ length: GLOW_LEVELS }, (_, i) => i + 1);
    const down = levels.map(level), up = levels.slice(0, -1).map(level);
    const of = (pipe: GPURenderPipeline, ...parts: Parameters<typeof bind> extends [unknown, unknown, ...infer R] ? R : never) => bind(device, pipe.getBindGroupLayout(0), ...parts);
    const sides = this.sim.outputs.map(picture => ({
      first: of(this.downPipe, picture, sampler),
      show: of(this.showPipe, picture, sampler, up[0], size, this.shared.world),
    }));
    return { size, sides, leds: this.leds.bindTo(down[2]), textures: [...down, ...up], down: down.map(t => t.createView()), up: up.map(t => t.createView()),
      downBinds: down.slice(0, -1).map(t => of(this.downPipe, t, sampler)),
      upBinds: up.map((_, k) => of(this.upPipe, down[k], sampler, k + 1 < up.length ? up[k + 1] : down[k + 1])) };
  }

  render(time: number, dt: number, signals: Signals, objects: TrackedObject[]) {
    const { device, view, sim } = this;
    if (!view || !this.running) return;
    this.late += dt;
    let steps = Math.floor(this.late / STEP);
    this.late -= steps * STEP;
    steps = Math.min(steps, MAX_STEPS);

    const f = new Float32Array(this.worldData), u = new Uint32Array(this.worldData);
    f.fill(0);
    f.set([WORLD.w, WORLD.h, STEP, time, signals.level, signals.bass, signals.treble, signals.hit, signals.hitAge, signals.beat, signals.bar]);
    u[11] = this.stepCount; u[12] = objects.length; u[13] = sim.particleCount; u[14] = sim.gridW; u[15] = sim.gridH;
    f.set([signals.kick, signals.snare, signals.hat, signals.energy, signals.kickAge, signals.snareAge, signals.hatAge, signals.build, signals.brightness, signals.beats], AT.music);
    f.set(signals.bands, AT.bands); f.set(signals.notes, AT.notes); f.set(signals.harmony, AT.harmony);
    objects.forEach((o, i) => {
      const at = AT.objects + i * 12;
      f.set([o.x * WORLD.w, o.y * WORLD.h, o.vx * WORLD.w, o.vy * WORLD.h, o.radius * WORLD.w, o.presence], at);
      u[at + 6] = o.role % this.effect.roles.length;
      f[at + 7] = o.hue;
      f.set([...o.color, 1], at + 8);
    });
    device.queue.writeBuffer(this.shared.world, 0, this.worldData);
    device.queue.writeBuffer(this.shared.params, 0, new Float32Array(Object.values(this.effect.params).map(p => p.value)));

    const fill = this.effect.inside;
    device.queue.writeBuffer(view.size, 16, new Float32Array([fill?.times ?? 0, fill?.add ?? 0, fill && this.insideOn ? 1 : 0, 0]));
    const e = device.createCommandEncoder(), slot = this.timing?.free.pop(), querySet = this.timing?.set;
    sim.clear(e);
    const c = e.beginComputePass(slot ? { timestampWrites: { querySet: querySet!, beginningOfPassWriteIndex: 0 } } : undefined);
    sim.compute(c, steps);
    c.end();
    this.stepCount = (this.stepCount + Math.max(steps, 1)) >>> 0;

    const side = view.sides[sim.draw(e)];
    view.down.forEach((t, i) => fullscreenPass(e, t, this.downPipe, i ? view.downBinds[i - 1] : side.first));
    for (let i = view.up.length - 1; i >= 0; i--) fullscreenPass(e, view.up[i], this.upPipe, view.upBinds[i]);
    const readLeds = this.ledsOn ? this.leds.encode(e, view.leds) : null;
    fullscreenPass(e, this.context.getCurrentTexture().createView(), this.showPipe, side.show, slot ? { querySet: querySet!, endOfPassWriteIndex: 1 } : undefined);
    if (slot) { e.resolveQuerySet(querySet!, 0, 2, this.timing!.resolve, 0); e.copyBufferToBuffer(this.timing!.resolve, 0, slot, 0, 16); }
    device.queue.submit([e.finish()]);
    readLeds?.();
    if (this.ledsOn) this.leds.step(dt);
    if (slot) void slot.mapAsync(GPUMapMode.READ).then(() => {
      const [a, b] = new BigUint64Array(slot.getMappedRange());
      const ms = Number(b - a) / 1e6;
      slot.unmap(); this.timing!.free.push(slot);
      if (ms > 0 && ms < 200) this.gpuMs += (ms - this.gpuMs) * (this.gpuMs ? 0.05 : 1);
    }, () => {});
  }
}
