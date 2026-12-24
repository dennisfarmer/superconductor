/** Trail effects: agents that follow and renew each other's trails, which makes living networks.
 *  Once a frame: every agent senses, steers, walks and leaves its trail; the trail spreads and fades;
 *  then the distance along the threads from wherever paths start is brought up to date. */
import type { TrailsEffect } from './effect.ts';
import { bind, compute, FULLSCREEN, fullscreenPass, LIGHT, lightTexture, limit, prelude, render, shader } from './gpu.ts';
import type { Shared, Simulation } from './gpu.ts';
import type { Rect } from './stage.ts';
import { WORLD } from './world.wgsl.ts';

const GRID = [1920, 1080], LOW_GRID = [1280, 720];
const PATH = [480, 270];
const ROUNDS = 6;             // of the path, 8 pixels each; even, so the answer ends up in path[0]
const FAR = 60000;            // the longest path; the most a half float holds is 65504
const FORMAT: GPUTextureFormat = 'rgba16float';

const HELPERS = /* wgsl */ `
struct Frame { dt: f32, share: f32, grid: vec2f }   // share: of all agents, how many run
struct Agent { pos: vec2f, way: f32, kind: u32 }
struct Walk { speed: f32, turn: f32, reach: f32, angle: f32, stray: f32 }
@group(0) @binding(2) var<uniform> F: Frame;
@group(0) @binding(3) var smooth_: sampler;
@group(0) @binding(4) var trail_: texture_2d<f32>;
@group(0) @binding(5) var path_: texture_2d<f32>;
fn trailAt(p: vec2f) -> vec4f { return textureSampleLevel(trail_, smooth_, p / W.size, 0.); }
fn pathAt(p: vec2f) -> f32 { return textureSampleLevel(path_, smooth_, p / W.size, 0.).x; }
// 0 for anything infinite or not a number: one such value from an effect would spread and stay
fn finite(v: vec4f) -> vec4f { return select(v, vec4f(0.), (bitcast<vec4u>(v) & vec4u(0x7f800000u)) == vec4u(0x7f800000u)); }
`;

export class Trails implements Simulation {
  readonly ready: Promise<unknown>;
  outputs: GPUTexture[] = [];
  gridW = 0;
  gridH = 0;
  particleCount: number;
  readonly share = 1;                    // `walk` already allows for running fewer
  private shared: Shared;
  private count: number;
  private frame: GPUBuffer;
  private sampler: GPUSampler;
  private agents: GPUBuffer;
  private fresh: GPUBuffer;              // trail left this frame, as whole numbers, 4 per cell
  private trail: GPUTexture[];           // [now, next]
  private path: GPUTexture[];
  private old: GPUTexture[] = [];        // replaced by another size, freed once no longer in use
  private grid = GRID;
  private layouts: Record<'walk' | 'grow' | 'path' | 'look', GPUBindGroupLayout>;
  private pipes = {} as Record<'walk' | 'grow' | 'path', GPUComputePipeline>;
  private lookPipe!: GPURenderPipeline;

  constructor(shared: Shared, effect: TrailsEffect) {
    const { device } = this.shared = shared;
    this.count = this.particleCount = effect.count;
    this.frame = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    this.agents = device.createBuffer({ size: effect.count * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const start = new Float32Array(effect.count * 4);   // kind 0 is the same as a float and as a whole number
    for (let i = 0; i < effect.count; i++) start.set([Math.random() * WORLD.w, Math.random() * WORLD.h, Math.random() * Math.PI * 2], i * 4);
    device.queue.writeBuffer(this.agents, 0, start);
    this.fresh = device.createBuffer({ size: GRID[0] * GRID[1] * 16, usage: GPUBufferUsage.STORAGE });
    this.trail = [0, 1].map(() => this.texture(GRID));
    this.path = [0, 1].map(() => this.texture(PATH));

    // written out, like effectLayout, but these need textures too
    const layout = (visibility: number, ...rest: Omit<GPUBindGroupLayoutEntry, 'binding' | 'visibility'>[]) => device.createBindGroupLayout({
      entries: [{ buffer: {} }, { buffer: {} }, { buffer: {} }, { sampler: {} }, { texture: {} }, { texture: {} }, ...rest]
        .map((entry, binding) => ({ binding, visibility, ...entry })),
    });
    const storage = { buffer: { type: 'storage' as const } }, write = { storageTexture: { access: 'write-only' as const, format: FORMAT } };
    this.layouts = {
      walk: layout(GPUShaderStage.COMPUTE, storage, storage),
      grow: layout(GPUShaderStage.COMPUTE, storage, write),
      path: layout(GPUShaderStage.COMPUTE, write),
      look: layout(GPUShaderStage.FRAGMENT),
    };
    const code = `${prelude(effect)}${HELPERS}${effect.wgsl}`;
    const jobs: Promise<unknown>[] = [];
    const pipe = (name: 'walk' | 'grow' | 'path', wgsl: string) => jobs.push(compute(device, {
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.layouts[name]] }),
      compute: { module: shader(device, `${effect.name} ${name}`, code + wgsl) },
    }, p => { this.pipes[name] = p; }));
    pipe('walk', `
@group(0) @binding(6) var<storage, read_write> agents: array<Agent>;
@group(0) @binding(7) var<storage, read_write> fresh: array<atomic<u32>>;
fn ahead(a: Agent, i: u32, way: f32, reach: f32) -> f32 {
  let p = a.pos + vec2f(cos(way), sin(way)) * reach;
  return sense(p, trailAt(p), a, i);
}
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= W.particleCount) { return; }
  var a = agents[i];
  let r = hash(i * 31u + W.step * 7919u);
  let again = born(a, i, r);
  // the edges are open: threads run off the screen, and agents that leave start again
  if (rand(r) < again.w * F.dt || any(a.pos < vec2f(0.)) || any(a.pos > W.size)) {
    agents[i] = Agent(clamp(finite(vec4f(again.xy, 0., 0.)).xy, vec2f(1.), W.size - 1.), rand(r + 1u) * 6.2832, u32(again.z));
    return;
  }
  let w = walk(a, i);
  let mid = ahead(a, i, a.way, w.reach);
  let left = ahead(a, i, a.way - w.angle, w.reach);
  let right = ahead(a, i, a.way + w.angle, w.reach);
  let turn = min(w.turn * F.dt, max(w.angle, .1));
  if (mid < left && mid < right) { a.way += select(-turn, turn, rand(r + 2u) < .5); }
  else if (left > right && left > mid) { a.way -= turn; }
  else if (right > left && right > mid) { a.way += turn; }
  a.way += (rand(r + 3u) * 2. - 1.) * w.stray * F.dt;
  var p = a.pos + vec2f(cos(a.way), sin(a.way)) * w.speed * F.dt;
  for (var k = 0u; k < W.objectCount; k++) {   // objects are solid: back out, somewhere near the way it came
    let o = W.objects[k];
    let away = p - o.pos;
    if (o.presence > .5 && dot(away, away) < o.radius * o.radius) {
      let n = away / max(length(away), 1e-3);
      p = o.pos + n * (o.radius + 1.);
      a.way = atan2(n.y, n.x) + (rand(r + 4u) - .5) * 2.6;
    }
  }
  a.pos = p;
  a.way = a.way % 6.2832;
  agents[i] = a;
  if (any(p < vec2f(0.)) || any(p >= W.size)) { return; }
  // the same light on any grid and with any number of agents
  let size = vec2u(F.grid); let h = W.size.x / F.grid.x;
  let c = vec4u(clamp(finite(deposit(a, i)) * F.dt * 4. / (h * h * F.share), vec4f(0.), vec4f(16.)) * 65536. + .5);
  let g = min(vec2u(a.pos / h), size - 1u);
  let at = (g.y * size.x + g.x) * 4u;
  for (var k = 0u; k < 4u; k++) { if (c[k] > 0u) { atomicAdd(&fresh[at + k], c[k]); } }
}`);
    pipe('grow', `
@group(0) @binding(6) var<storage, read_write> fresh: array<vec4u>;
@group(0) @binding(7) var out: texture_storage_2d<rgba16float, write>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = textureDimensions(out);
  if (any(id.xy >= size)) { return; }
  let h = W.size.x / f32(size.x);
  let p = (vec2f(id.xy) + .5) * h;
  let k = id.y * size.x + id.x;
  let old = trailAt(p);
  let wide = (trailAt(p + vec2f(h, h) * .8) + trailAt(p + vec2f(-h, h) * .8) + trailAt(p + vec2f(h, -h) * .8) + trailAt(p - vec2f(h, h) * .8)) * .25;
  var c = mix(old, wide, min(P.spread * F.dt * 60. * 4. / (h * h), 1.));
  c = c * exp(-max(finite(fade(p, c)), vec4f(0.)) * F.dt) + vec4f(fresh[k]) / 65536.;
  fresh[k] = vec4u(0u);   // empty for the next frame
  for (var j = 0u; j < W.objectCount; j++) {
    let o = W.objects[j];
    c *= 1. - o.presence * (1. - smoothstep(o.radius - 6., o.radius, distance(p, o.pos)));
  }
  textureStore(out, id.xy, clamp(c, vec4f(0.), vec4f(64.)));
}`);
    pipe('path', `
@group(0) @binding(6) var out: texture_storage_2d<rgba16float, write>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = textureDimensions(out);
  if (any(id.xy >= size)) { return; }
  let h = W.size.x / f32(size.x); let e = h * .25;
  let p = (vec2f(id.xy) + .5) * h;
  // the most trail in the cell, so thin threads count
  let t = max(max(trailAt(p + vec2f(e, e)), trailAt(p + vec2f(-e, e))), max(trailAt(p + vec2f(e, -e)), trailAt(p - vec2f(e, e))));
  let cost = resist(p, t) * h;
  // shortest way through any neighbour. Leaving out the cell itself lets it grow when a thread breaks
  var d = ${FAR}.;
  if (cost <= 0.) { d = 0.; } else {
    for (var k = 0; k < 9; k++) {
      let n = vec2i(k % 3, k / 3) - 1;
      let g = vec2i(id.xy) + n;
      if (k == 4 || any(g < vec2i(0)) || any(g >= vec2i(size))) { continue; }
      d = min(d, textureLoad(path_, g, 0).x + cost * length(vec2f(n)));
    }
  }
  textureStore(out, id.xy, vec4f(d, 0., 0., 0.));
}`);

    const module = shader(device, `${effect.name} look`, `${code}
${FULLSCREEN}
// smooth enlarging (cubic B-spline in 4 reads), so slopes don't show the grid
fn smoothTrail(uv: vec2f) -> vec4f {
  let size = vec2f(textureDimensions(trail_));
  let c = floor(uv * size - .5) + .5; let f = uv * size - c; let e = 1. - f;
  let w0 = e * e * e / 6.; let w3 = f * f * f / 6.;
  let w1 = 2. / 3. - .5 * f * f * (2. - f); let w2 = 1. - w0 - w1 - w3;
  let a = w0 + w1; let b = w2 + w3;
  let lo = (c - 1. + w1 / a) / size; let hi = (c + 1. + w3 / b) / size;
  return a.y * (a.x * textureSampleLevel(trail_, smooth_, lo, 0.) + b.x * textureSampleLevel(trail_, smooth_, vec2f(hi.x, lo.y), 0.))
       + b.y * (a.x * textureSampleLevel(trail_, smooth_, vec2f(lo.x, hi.y), 0.) + b.x * textureSampleLevel(trail_, smooth_, hi, 0.));
}
fn sum(t: vec4f) -> f32 { return t.r + t.g + t.b; }
@fragment fn fs(@builtin(position) c: vec4f) -> @location(0) vec4f {
  let uv = c.xy / vec2f(f32(W.gridW), f32(W.gridH)); let e = 1.5 / W.size;
  let t = smoothTrail(uv);
  let slope = (vec2f(sum(smoothTrail(uv + vec2f(e.x, 0.))), sum(smoothTrail(uv + vec2f(0., e.y)))) - sum(t)) / 1.5;
  return vec4f(max(look(uv * W.size, t, slope, pathAt(uv * W.size)), vec3f(0.)), 1.);
}`);
    jobs.push(render(device, { layout: device.createPipelineLayout({ bindGroupLayouts: [this.layouts.look] }), vertex: { module }, fragment: { module, targets: [{ format: LIGHT }] } }, p => { this.lookPipe = p; }));
    this.ready = Promise.all(jobs);
  }

  private texture([w, h]: number[]) {
    return this.shared.device.createTexture({ size: [w, h], format: FORMAT, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING });
  }

  /** Fewer agents, and below 60% a coarser grid, with a gap so it can't flicker. */
  setQuality(quality: number) {
    this.particleCount = Math.round(this.count * quality);
    this.grid = quality < 0.6 ? LOW_GRID : quality > 0.95 ? GRID : this.grid;
  }

  resize(w: number, h: number) {
    for (const t of this.outputs) t.destroy();
    this.gridW = w; this.gridH = h;
    this.outputs = [lightTexture(this.shared.device, w, h)];
  }

  clear() {}

  private group(layout: GPUBindGroupLayout, path: GPUTexture, ...rest: (GPUBuffer | GPUTexture)[]) {
    const { device, world, params } = this.shared;
    return bind(device, layout, world, params, this.frame, this.sampler, this.trail[0], path, ...rest);
  }

  compute(pass: GPUComputePassEncoder, steps: number) {
    if (!steps) return;
    const { layouts, pipes, path } = this;
    for (const t of this.old.splice(0)) t.destroy();
    // after a change of size, the next trail has the new one and takes over what was there
    if (this.trail[1].width !== this.grid[0]) { this.old.push(this.trail[1]); this.trail[1] = this.texture(this.grid); }
    this.shared.device.queue.writeBuffer(this.frame, 0, new Float32Array([steps / 120, this.particleCount / this.count, ...this.grid]));
    const run = (pipe: GPUComputePipeline, group: GPUBindGroup, x: number, y = 1) => { pass.setPipeline(pipe); pass.setBindGroup(0, group); pass.dispatchWorkgroups(x, y); };
    const over = ([w, h]: number[]) => [Math.ceil(w / 8), Math.ceil(h / 8)] as const;

    run(pipes.walk, this.group(layouts.walk, path[0], this.agents, this.fresh), Math.ceil(this.particleCount / 256));
    run(pipes.grow, this.group(layouts.grow, path[0], this.fresh, this.trail[1]), ...over(this.grid));
    this.trail.reverse();
    for (let i = 0; i < ROUNDS; i++) run(pipes.path, this.group(layouts.path, path[i % 2], path[1 - i % 2]), ...over(PATH));
  }

  draw(encoder: GPUCommandEncoder, part: Rect | null) {
    fullscreenPass(encoder, this.outputs[0].createView(), this.lookPipe, this.group(this.layouts.look, this.path[0]), undefined, pass => limit(pass, part, this.gridW, this.gridH));
    return 0;
  }

  destroy() {
    for (const b of [this.frame, this.agents, this.fresh]) b.destroy();
    for (const t of [...this.trail, ...this.path, ...this.old, ...this.outputs]) t.destroy();
  }
}
