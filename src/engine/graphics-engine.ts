/** The graphics engine: SuperConductor's own real-time renderer, on WebGPU.
 *
 *  Runs the effects `stage.ts` asks for, usually one: fixed-step physics and each effect's own drawing, then
 *  one mixed picture if there are several (`mixer.ts`), glow and the final picture. bench/README.md has the measurements behind each choice. */
import { makeRoom } from './budget.ts';
import { wiringOf } from './connections.ts';
import { guarded } from './draft.ts';
import type { Effect } from './effect.ts';
import { Fluid } from './fluid.ts';
import { bind, FULLSCREEN, fullscreenPass, LIGHT, lightTexture, shader, watchShaders } from './gpu.ts';
import type { Shared, Simulation } from './gpu.ts';
import { Leds } from './leds.ts';
import { LOOK, lookOf, Mixer } from './mixer.ts';
import type { TrackedObject } from './objects.ts';
import { Particles } from './particles.ts';
import { Scene } from './scene.ts';
import { SLOTS } from './stage.ts';
import type { Stage, Status } from './stage.ts';
import type { Signals } from '../music/signals.ts';
import { Trails } from './trails.ts';
import { HDR_FORMAT, HDR_PARAMS } from './hdr.ts';
import { AT, WORLD, WORLD_BYTES, WORLD_WGSL } from './world.wgsl.ts';

const STEP = 1 / 120;
const MAX_STEPS = 4;          // after a stall, drop time rather than fall further behind
const GLOW_LEVELS = 5;
const SCALE = 2 / 3;          // effects draw at this fraction of the canvas...
const LOW_SCALE = 0.45;       // ...or this one, for scenes, fluids and trails over the budget
const PARAM_BYTES = 256;
const FROZEN_MS = 1000;       // a draft whose frame takes this long would hang the page
const QUALITY_SPEED = 0.6;    // per second, so that fewer particles or more never shows as a jump

/** One running effect. */
type Voice = {
  effect: Effect; shared: Shared; sim: Simulation; worldData: ArrayBuffer;
  ready: boolean;
  age: number;                      // seconds it has been running
  felt: Map<string, number>;        // how much of each object it notices, eased
};
const simulate = (shared: Shared, effect: Effect): Simulation => start(shared, guarded(effect));
const start = (shared: Shared, e: Effect): Simulation => e.kind === 'particles' ? new Particles(shared, e, e) : e.kind === 'fluid' ? new Fluid(shared, e) : e.kind === 'trails' ? new Trails(shared, e) : new Scene(shared, e);

export class GraphicsEngine {
  /** GPU time of recent frames in ms, or 0 if the browser can't measure it. */
  gpuMs = 0;
  /** 0.2-1: how much of each effect should run (budget.ts). `running` follows it smoothly. */
  quality = 1;
  private running = 1;
  /** Create mode in FluxDesigner: whatever it costs, nothing is left out. `quality` waits meanwhile. */
  fullQuality = false;
  readonly stage: Stage<Effect>;
  /** Colours for LEDs round the table. Only kept up to date while `ledsOn`. */
  readonly leds: Leds;
  ledsOn = false;
  /** Turns `effect.inside` off, to compare. */
  insideOn = true;
  private device: GPUDevice;
  private context: GPUCanvasContext;
  private voices: (Voice | null)[] = Array.from({ length: SLOTS }, () => null);
  private failed = new Set<Effect>();
  private mixer: Mixer;
  private world: GPUBuffer;            // for the final pass: all objects, whichever effect they belong to
  private worldData = new ArrayBuffer(WORLD_BYTES);
  private plainLook: GPUTexture;       // glow and saturation while one effect is alone, 1x1
  private plainEffect: Effect | null = null;
  private fills = new Map<string, { times: number; add: number; on: number }>();
  private downPipe: GPURenderPipeline;
  private upPipe: GPURenderPipeline;
  private showPipes: { sdr: GPURenderPipeline; hdr: GPURenderPipeline };
  private format = navigator.gpu.getPreferredCanvasFormat();
  private hdrOn = false;
  private sampler: GPUSampler;
  private view: ReturnType<GraphicsEngine['makeView']> | null = null;
  private canvasSize = { w: 0, h: 0 };
  private scale = SCALE;
  private timing: { set: GPUQuerySet; resolve: GPUBuffer; free: GPUBuffer[] } | null = null;
  private late = 0;
  private rehearsing = false;
  private stepCount = 0;
  private stopped = false;
  private last: { time: number; signals: Signals; objects: TrackedObject[] } | null = null;
  private trial: Promise<unknown> = Promise.resolve();
  /** While a draft is tried out: if the GPU is lost now, that is the cause and not what is on the screen. */
  trying = false;

  static async create(canvas: HTMLCanvasElement, stage: Stage<Effect>): Promise<GraphicsEngine> {
    const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('WebGPU is not available in this browser');
    if (!adapter.features.has('rg11b10ufloat-renderable')) throw new Error('this GPU cannot draw to rg11b10ufloat');
    const device = await adapter.requestDevice({
      requiredFeatures: (['rg11b10ufloat-renderable', 'timestamp-query'] as GPUFeatureName[]).filter(f => adapter.features.has(f)),
      requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, maxBufferSize: adapter.limits.maxBufferSize },
    });
    return new GraphicsEngine(device, canvas, stage);
  }

  /** Resolves if the GPU connection is lost, so the page can start over. */
  get lost() { return this.device.lost; }

  private constructor(device: GPUDevice, canvas: HTMLCanvasElement, stage: Stage<Effect>) {
    this.device = device;
    this.stage = stage;
    device.addEventListener('uncapturederror', e => console.error((e as GPUUncapturedErrorEvent).error.message));
    this.context = canvas.getContext('webgpu')!;
    this.context.configure({ device, format: this.format, alphaMode: 'opaque' });
    this.world = device.createBuffer({ size: WORLD_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.mixer = new Mixer(device);
    this.plainLook = device.createTexture({ size: [1, 1], format: LOOK, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });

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
    const show = (hdr: boolean) => pass(hdr ? 'show hdr' : 'show', `${SAMPLED} @group(0) @binding(2) var glow: texture_2d<f32>;
struct Show { size: vec4f, fill: array<vec4f, 16> }   // canvas width and height, HDR peak; for each object: how far to fill it in, how much
@group(0) @binding(3) var<uniform> S: Show;
${WORLD_WGSL}
@group(0) @binding(4) var<uniform> W: World;
@group(0) @binding(5) var look: texture_2d<f32>;           // glow strength, saturation
fn seen(p: vec2f) -> vec3f { let uv = p / W.size; return textureSampleLevel(t, s, uv, 0.).rgb + textureSampleLevel(glow, s, uv, 0.).rgb * textureSampleLevel(look, s, uv, 0.).x; }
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
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; let r = S.fill[k].x;
    if (S.fill[k].y > 0. && distance(p, o.pos) < r) { x = mix(x, filled(p, o.pos, r), o.presence * S.fill[k].y); }
  }
  let soft = 1. - exp(-x);   // rolls off bright light, which also pales it, so colour is put back after
  let mapped = clamp(mix(vec3f(dot(soft, vec3f(.2126, .7152, .0722))), soft, textureSampleLevel(look, s, c.xy / S.size.xy, 0.).y), vec3f(0.), vec3f(1.));
  let n = fract(sin(dot(c.xy, vec2f(12.9898, 78.233))) * 43758.5453) - .5;   // hides banding in the dark
  ${hdr ? `// Up to .6 nothing changes. The highlights of most effects are at 1 to 2.5, and go on from there towards the
  // peak, in their own colour, instead of flattening out at white
  let over = max(max(x.r, max(x.g, x.b)) - .6, 0.); let more = 1. + (S.size.z - 1.) * (1. - exp(-over * over / (over + .5) * .6));` : 'let more = 1.;'}
  return vec4f(pow(mapped * more, vec3f(1. / 2.2)) + n / 255., 1.);
}`, hdr ? HDR_FORMAT : this.format);
    this.showPipes = { sdr: show(false), hdr: show(true) };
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

  get hdr() { return this.hdrOn; }
  /** Switches the canvas to HDR or back. False if this browser can't. */
  setHdr(on: boolean): boolean {
    const { device, context } = this, plain = () => context.configure({ device, format: this.format, alphaMode: 'opaque' });
    this.hdrOn = false;
    if (!on) { plain(); return true; }
    try { context.configure({ device, format: HDR_FORMAT, alphaMode: 'opaque', toneMapping: { mode: 'extended' } }); } catch { plain(); return false; }
    // a browser that doesn't know the setting ignores it, and then says nothing about it here
    this.hdrOn = context.getConfiguration?.()?.toneMapping?.mode === 'extended';
    if (!this.hdrOn) plain();
    return this.hdrOn;
  }

  /** Particle effects drop particles; the others drop resolution, with a gap so it can't flicker. */
  setQuality(quality: number) { this.quality = quality; }

  destroy() { this.stopped = true; this.device.destroy(); }

  private rebuild() {
    if (this.view) { this.view.size.destroy(); for (const t of this.view.textures) t.destroy(); }
    this.view = this.makeView();
    this.resizeVoices();
  }

  /** The size effects draw at. The mixed picture and the glow keep theirs, so the glow stays as wide as it was. */
  private resizeVoices() { for (const v of this.voices) if (v?.ready) this.resizeVoice(v); }
  private resizeVoice(v: Voice) {
    const { w, h } = this.canvasSize, W = Math.max(64, Math.round(w * this.scale)), H = Math.max(64, Math.round(h * this.scale));
    if (v.sim.gridW !== W || v.sim.gridH !== H) v.sim.resize(W, H);
  }

  private makeView() {
    const { device, sampler, mixer } = this, { w: cw, h: ch } = this.canvasSize;
    const w = Math.max(64, Math.round(cw * SCALE)), h = Math.max(64, Math.round(ch * SCALE));
    mixer.resize(w, h);
    const size = device.createBuffer({ size: 16 + 16 * 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(size, 0, new Float32Array([cw, ch]));
    const level = (k: number) => lightTexture(device, w >> k, h >> k);
    const levels = Array.from({ length: GLOW_LEVELS }, (_, i) => i + 1);
    const down = levels.map(level), up = levels.slice(0, -1).map(level);
    const of = (pipe: GPURenderPipeline, ...parts: Parameters<typeof bind> extends [unknown, unknown, ...infer R] ? R : never) => bind(device, pipe.getBindGroupLayout(0), ...parts);
    const sides = new WeakMap<GPUTexture, { first: GPUBindGroup; sdr: GPUBindGroup; hdr: GPUBindGroup }>();
    /** What reads a picture: the mixed one, or straight from an effect that is alone. */
    const side = (picture: GPUTexture) => {
      let s = sides.get(picture);
      const show = (pipe: GPURenderPipeline) => of(pipe, picture, sampler, up[0], size, this.world, picture === mixer.light ? mixer.look! : this.plainLook);
      if (!s) sides.set(picture, s = {
        first: of(this.downPipe, picture, sampler),
        sdr: show(this.showPipes.sdr), hdr: show(this.showPipes.hdr),
      });
      return s;
    };
    return { w, h, size, side, leds: this.leds.bindTo(down[2]), textures: [...down, ...up], down: down.map(t => t.createView()), up: up.map(t => t.createView()),
      downBinds: down.slice(0, -1).map(t => of(this.downPipe, t, sampler)),
      upBinds: up.map((_, k) => of(this.upPipe, down[k], sampler, k + 1 < up.length ? up[k + 1] : down[k + 1])) };
  }

  private status = (effect: Effect): Status => {
    const v = this.voices.find(v => v?.effect === effect);
    return { ready: !!v?.ready, age: v?.age ?? 0, failed: this.failed.has(effect) };
  };

  /** Starts the effects the stage needs and stops the others. */
  private cast() {
    const { device, voices } = this, needed = this.stage.needed();
    voices.forEach((v, i) => { if (v && !needed.has(v.effect)) { voices[i] = null; v.sim.destroy(); v.shared.world.destroy(); v.shared.params.destroy(); } });
    for (const effect of needed) {
      if (this.failed.has(effect) || voices.some(v => v?.effect === effect)) continue;
      const slot = voices.indexOf(null);
      if (slot < 0) return;                      // full: it waits until something has faded out
      const uniform = (size: number) => device.createBuffer({ size, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      const shared = { device, world: uniform(WORLD_BYTES), params: uniform(PARAM_BYTES) };
      const v: Voice = { effect, shared, sim: simulate(shared, effect), worldData: new ArrayBuffer(WORLD_BYTES), ready: false, age: 0, felt: new Map() };
      voices[slot] = v;
      v.sim.ready.then(() => {
        if (this.stopped || voices[slot] !== v) return;
        if (!this.fullQuality) this.quality = makeRoom(this.quality, this.gpuMs, voices.filter(x => x?.ready).length, voices.filter(x => x?.ready).length + 1);
        this.resizeVoice(v);
        v.ready = true;
      }, error => {
        if (this.stopped || voices[slot] !== v) return;
        console.error(`${effect.name} can't run:`, error);
        this.failed.add(effect);                 // the stage leaves on what is on
      });
      return;                                    // one a frame: starting one takes a few ms
    }
  }

  /** Starts every effect once, unseen, when the first picture is up, and throws it away. The system keeps the
   *  compiled shaders and `glyphs.ts` its letters, so a later change doesn't hang (100 ms for the heavy ones).
   *  Resolves when done; until then a frame may be late. */
  async rehearse(effects: Effect[]) {
    const pause = (ms: number) => new Promise(done => setTimeout(done, ms));
    while (!this.stopped && !this.stage.alone()) await pause(200);
    this.rehearsing = true;
    for (const effect of effects) {
      await pause(150);
      if (this.stopped) return;
      if (this.voices.some(v => v?.effect === effect)) continue;
      const uniform = (size: number) => this.device.createBuffer({ size, usage: GPUBufferUsage.UNIFORM });
      const shared = { device: this.device, world: uniform(WORLD_BYTES), params: uniform(PARAM_BYTES) }, sim = simulate(shared, effect);
      await sim.ready.catch(error => { if (!this.stopped) { console.error(`${effect.name} can't run:`, error); this.failed.add(effect); } });
      sim.destroy(); shared.world.destroy(); shared.params.destroy();
    }
    this.rehearsing = false;
  }

  /** Runs an effect for a few frames, unseen, and says what is wrong with it: mistakes in its shaders, or that it hangs. What it
   *  costs doesn't matter. One at a time; what is on the screen carries on. */
  tryOut(effect: Effect): Promise<string[]> {
    const run = this.trial.then(async () => {
      this.trying = true;
      try { return await Promise.race([this.device.lost.then(() => ['it froze the GPU: is there a loop that never ends, or far too much work?']), this.tryNow(effect)]); }
      finally { this.trying = false; }
    });
    this.trial = run.catch(() => { /* told to whoever asked */ });
    return run;
  }

  private async tryNow(effect: Effect): Promise<string[]> {
    const { device } = this, uniform = (size: number) => device.createBuffer({ size, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const shared = { device, world: uniform(WORLD_BYTES), params: uniform(PARAM_BYTES) };
    let sim: Simulation | null = null;
    /** What the GPU refuses while `work` is going on. The scopes only cover what is called at once. */
    const refused = async (work: () => void) => {
      device.pushErrorScope('out-of-memory'); device.pushErrorScope('validation');
      let thrown = '';
      try { work(); } catch (e) { thrown = e instanceof Error ? e.message : String(e); }
      const errors = await Promise.all([device.popErrorScope(), device.popErrorScope()]);
      return thrown || (errors.find(e => e)?.message ?? '');
    };
    try {
      let mistakes = async (): Promise<string[]> => [];
      const refusal = refused(() => { const w = watchShaders(() => simulate(shared, effect)); sim = w.made; mistakes = w.mistakes; });
      const made = sim as Simulation | null;
      const failure = made ? await made.ready.then(() => '', (e: unknown) => e instanceof Error ? e.message : String(e)) : '';
      const found = await mistakes(), first = await refusal || failure;
      if (found.length) return found;
      if (first || !made) return [first || 'it could not start'];

      const v: Voice = { effect, shared, sim: made, worldData: new ArrayBuffer(WORLD_BYTES), ready: true, age: 0, felt: new Map() };
      for (let i = 0; i < 6 && this.last; i++) {
        const { time, signals, objects } = this.last;
        const problem = await refused(() => {
          if (!i) made.resize(Math.max(64, Math.round(this.canvasSize.w * SCALE)), Math.max(64, Math.round(this.canvasSize.h * SCALE)));
          for (const o of objects) v.felt.set(o.key, 1);
          this.writeWorld(v.worldData, shared.world, time, signals, objects, v);
          device.queue.writeBuffer(shared.params, 0, wiringOf(effect).update(signals, 1 / 60));
          const e = device.createCommandEncoder();
          made.clear(e);
          const c = e.beginComputePass(); made.compute(c, 2); c.end();
          made.draw(e, { x0: 0, y0: 0, x1: WORLD.w, y1: WORLD.h });
          device.queue.submit([e.finish()]);
        });
        if (problem) return [problem];
        const began = performance.now();
        await device.queue.onSubmittedWorkDone();
        if (performance.now() - began > FROZEN_MS) return [`one frame took ${((performance.now() - began) / 1000).toFixed(1)} s, which freezes the page: a loop goes on far too long`];
      }
      await new Promise(done => setTimeout(done, 50));       // a lost GPU is reported a little later, and wins
      return [];
    } finally { (sim as Simulation | null)?.destroy(); shared.world.destroy(); shared.params.destroy(); }
  }

  private writeWorld(data: ArrayBuffer, to: GPUBuffer, time: number, signals: Signals, objects: TrackedObject[], v?: Voice) {
    const f = new Float32Array(data), u = new Uint32Array(data), sim = v?.sim;
    f.fill(0);
    f.set([WORLD.w, WORLD.h, STEP, time, signals.level, signals.bass, signals.treble, signals.hit, signals.hitAge, signals.beat, signals.bar]);
    // an object an effect doesn't notice at all isn't there for it
    const felt = (o: TrackedObject) => v ? v.felt.get(o.key) ?? 0 : 1, noticed = objects.filter(o => felt(o) > 0.01);
    u[11] = this.stepCount; u[12] = noticed.length; u[13] = sim?.particleCount ?? 0; u[14] = sim?.gridW ?? 0; u[15] = sim?.gridH ?? 0;
    f.set([signals.kick, signals.snare, signals.hat, signals.energy, signals.kickAge, signals.snareAge, signals.hatAge, signals.build, signals.brightness, signals.beats], AT.music);
    f[AT.music + 10] = (this.scale / SCALE) ** 2 / (sim?.share || 1);
    f.set(signals.bands, AT.bands); f.set(signals.notes, AT.notes); f.set(signals.harmony, AT.harmony);
    noticed.forEach((o, i) => {
      const at = AT.objects + i * 12;
      f.set([o.x * WORLD.w, o.y * WORLD.h, o.vx * WORLD.w, o.vy * WORLD.h, o.radius * WORLD.w, o.presence * felt(o)], at);
      u[at + 6] = o.role % (v?.effect.roles.length ?? 1);
      f[at + 7] = o.hue;
      f.set([...o.color, 1], at + 8);
    });
    this.device.queue.writeBuffer(to, 0, data);
  }

  /** How far and how strongly each object is filled in: as its own effect or the background wants. */
  private writeFills(size: GPUBuffer, objects: TrackedObject[], dt: number) {
    const data = new Float32Array(16 * 4), k = 1 - Math.exp(-dt * 2), background = this.stage.takes.at(-1)?.effect;
    objects.forEach((o, i) => {
      const inside = (this.stage.ownOf(o.key) ?? background)?.inside, to = { times: inside?.times ?? 0, add: inside?.add ?? 0, on: inside && this.insideOn ? 1 : 0 };
      const f = this.fills.get(o.key) ?? { ...to };
      if (to.on && f.on < 0.01) Object.assign(f, { times: to.times, add: to.add });
      if (to.on) { f.times += (to.times - f.times) * k; f.add += (to.add - f.add) * k; }
      f.on += (to.on - f.on) * k;
      this.fills.set(o.key, f);
      data.set([o.radius * WORLD.w * f.times + f.add, f.on > 0.004 ? f.on : 0], i * 4);
    });
    for (const key of this.fills.keys()) if (!objects.some(o => o.key === key)) this.fills.delete(key);
    this.device.queue.writeBuffer(size, 16, data);
  }

  render(time: number, dt: number, signals: Signals, objects: TrackedObject[]) {
    const { device, view, stage } = this;
    if (!view || this.stopped) return;
    this.last = { time, signals, objects };
    stage.step(dt, objects, signals.beats, this.status);
    this.cast();
    this.running += Math.max(-QUALITY_SPEED * dt, Math.min(QUALITY_SPEED * dt, (this.fullQuality ? 1 : this.quality) - this.running));
    const scale = this.running < 0.6 ? LOW_SCALE : this.running > 0.95 ? SCALE : this.scale;
    if (scale !== this.scale) { this.scale = scale; this.resizeVoices(); }

    this.late += dt;
    let steps = Math.floor(this.late / STEP);
    this.late -= steps * STEP;
    steps = Math.min(steps, MAX_STEPS);

    const on = this.voices.map(v => v?.ready ? v : null);
    for (const v of on) {
      if (!v) continue;
      v.age += dt;
      v.sim.setQuality(this.running);
      for (const o of objects) {
        const to = stage.feels(v.effect, o.key), now = v.felt.get(o.key) ?? to;
        v.felt.set(o.key, now + (to - now) * (1 - Math.exp(-dt * 5)));
      }
      for (const key of v.felt.keys()) if (!objects.some(o => o.key === key)) v.felt.delete(key);
      this.writeWorld(v.worldData, v.shared.world, time, signals, objects, v);
      device.queue.writeBuffer(v.shared.params, 0, wiringOf(v.effect).update(signals, dt));
    }
    this.writeWorld(this.worldData, this.world, time, signals, objects);
    this.writeFills(view.size, objects, dt);

    const e = device.createCommandEncoder(), slot = this.timing?.free.pop(), querySet = this.timing?.set;
    for (const v of on) v?.sim.clear(e);
    const c = e.beginComputePass(slot ? { timestampWrites: { querySet: querySet!, beginningOfPassWriteIndex: 0 } } : undefined);
    for (const v of on) v?.sim.compute(c, steps);
    c.end();
    this.stepCount = (this.stepCount + Math.max(steps, 1)) >>> 0;

    const pictures = on.map(v => v && { effect: v.effect, picture: v.sim.outputs[v.sim.draw(e, stage.extent(v.effect))] });
    // one effect alone is shown as it is: the mixer would give the same picture and cost memory traffic
    const alone = stage.alone(), only = alone && pictures.find(p => p?.effect === alone)?.picture;
    let picture = only && only.width === view.w && only.height === view.h ? only : null;
    if (picture && alone && this.plainEffect !== alone) {
      const [r, g] = lookOf(alone);
      e.beginRenderPass({ colorAttachments: [{ view: this.plainLook.createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r, g, b: 0, a: 0 } }] }).end();
      this.plainEffect = alone;
    }
    if (!picture) { this.mixer.draw(e, stage, pictures, time); picture = this.mixer.light!; }
    const side = view.side(picture);
    view.down.forEach((t, i) => fullscreenPass(e, t, this.downPipe, i ? view.downBinds[i - 1] : side.first));
    for (let i = view.up.length - 1; i >= 0; i--) fullscreenPass(e, view.up[i], this.upPipe, view.upBinds[i]);
    const readLeds = this.ledsOn ? this.leds.encode(e, view.leds) : null;
    const mode = this.hdrOn ? 'hdr' : 'sdr';
    if (this.hdrOn) device.queue.writeBuffer(view.size, 8, new Float32Array([HDR_PARAMS.peak.value]));
    fullscreenPass(e, this.context.getCurrentTexture().createView(), this.showPipes[mode], side[mode], slot ? { querySet: querySet!, endOfPassWriteIndex: 1 } : undefined);
    if (slot) { e.resolveQuerySet(querySet!, 0, 2, this.timing!.resolve, 0); e.copyBufferToBuffer(this.timing!.resolve, 0, slot, 0, 16); }
    device.queue.submit([e.finish()]);
    readLeds?.();
    if (this.ledsOn) this.leds.step(dt);
    if (slot) void slot.mapAsync(GPUMapMode.READ).then(() => {
      const [a, b] = new BigUint64Array(slot.getMappedRange());
      const ms = Number(b - a) / 1e6;
      slot.unmap(); this.timing!.free.push(slot);
      if (ms > 0 && ms < 200 && !this.rehearsing) this.gpuMs += (ms - this.gpuMs) * (this.gpuMs ? 0.05 : 1);
    }, () => {});
  }
}
