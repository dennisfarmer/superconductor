/** Fluid effects: water that can't be squeezed, on a coarse grid, carrying colour on a finer one.
 *  Once a frame: carry and push the velocity, find the pressure, take out what would squeeze the
 *  water, then carry the colour. The edges are open: water and colour can leave. */
import type { FluidEffect } from './effect.ts';
import { bind, compute, FULLSCREEN, fullscreenPass, LIGHT, lightTexture, limit, prelude, render, shader } from './gpu.ts';
import type { Shared, Simulation } from './gpu.ts';
import type { Rect } from './stage.ts';

const WATER = [480, 270];
const DYE = [1280, 720], LOW_DYE = [960, 540];
const ROUNDS = 19, LOW_ROUNDS = 11;   // of the pressure; odd, so the answer ends up in pressure[0]
const WIDE: GPUTextureFormat = 'rgba16float', EXACT: GPUTextureFormat = 'rg32float';

const HELPERS = /* wgsl */ `
struct Frame { dt: f32, pad1: f32, pad2: f32, pad3: f32 }
@group(0) @binding(2) var<uniform> F: Frame;
@group(0) @binding(3) var smooth_: sampler;
@group(0) @binding(4) var water: texture_2d<f32>;      // velocity
@group(0) @binding(5) var pressure: texture_2d<f32>;   // pressure, and what it has to cancel

// four-point (Catmull-Rom) reading: plain linear reading blurs thin lines away within a second
fn sharp(t: texture_2d<f32>, uv: vec2f) -> vec4f {
  let size = vec2f(textureDimensions(t));
  let at = uv * size;
  let c = floor(at - .5) + .5;
  let f = at - c;
  let w0 = f * (-.5 + f * (1. - .5 * f));
  let w1 = 1. + f * f * (-2.5 + 1.5 * f);
  let w2 = f * (.5 + f * (2. - 1.5 * f));
  let w3 = f * f * (-.5 + .5 * f);
  let mid = w1 + w2;
  let a = (c - 1.) / size; let b = (c + w2 / mid) / size; let d = (c + 2.) / size;
  let sum = textureSampleLevel(t, smooth_, b, 0.) * mid.x * mid.y
    + textureSampleLevel(t, smooth_, vec2f(b.x, a.y), 0.) * mid.x * w0.y
    + textureSampleLevel(t, smooth_, vec2f(b.x, d.y), 0.) * mid.x * w3.y
    + textureSampleLevel(t, smooth_, vec2f(a.x, b.y), 0.) * w0.x * mid.y
    + textureSampleLevel(t, smooth_, vec2f(d.x, b.y), 0.) * w3.x * mid.y;
  let r = sum / (mid.x * mid.y + mid.x * (w0.y + w3.y) + mid.y * (w0.x + w3.x));
  // never beyond the nearest four, or it would ring and grow
  let last = vec2i(size) - 1;
  let g = vec2i(c - .5);
  let p = textureLoad(t, clamp(g, vec2i(0), last), 0);
  let q = textureLoad(t, clamp(g + vec2i(1, 0), vec2i(0), last), 0);
  let s = textureLoad(t, clamp(g + vec2i(0, 1), vec2i(0), last), 0);
  let u = textureLoad(t, clamp(g + 1, vec2i(0), last), 0);
  return clamp(r, min(min(p, q), min(s, u)), max(max(p, q), max(s, u)));
}
// 0 for anything infinite or not a number: one such value from an effect would spread and stay
fn finite(v: vec4f) -> vec4f { return select(v, vec4f(0.), (bitcast<vec4u>(v) & vec4u(0x7f800000u)) == vec4u(0x7f800000u)); }
fn waterAt(p: vec2f) -> vec2f { return textureSampleLevel(water, smooth_, p / W.size, 0.).xy; }
fn cell(g: vec2i) -> vec2f { return textureLoad(water, clamp(g, vec2i(0), vec2i(textureDimensions(water)) - 1), 0).xy; }
// the pressure is 0 outside the grid, which leaves the edges open
fn at(g: vec2i) -> f32 { return select(0., textureLoad(pressure, g, 0).x, all(g >= vec2i(0)) && all(g < vec2i(textureDimensions(pressure)))); }
// objects are solid: the velocity there, and how solid it is
fn solid(p: vec2f) -> vec3f {
  var s = vec3f(0.);
  if (!SOLID) { return s; }
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k];
    let on = o.presence * (1. - smoothstep(o.radius - 12., o.radius + 4., distance(p, o.pos)));
    if (on > s.z) { s = vec3f(o.vel, on); }
  }
  return s;
}
// when they are not solid, moving ones drag the water along softly, with no edge
fn dragged(p: vec2f, v: vec2f) -> vec2f {
  var r = v;
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; let d = (p - o.pos) / max(o.radius, 1.); let fast = length(o.vel);
    r = mix(r, o.vel, o.presence * exp(-dot(d, d) * .8) * min(1., fast / 400.) * min(1., F.dt * 9.));
  }
  return r;
}`;

export class Fluid implements Simulation {
  readonly ready: Promise<unknown>;
  outputs: GPUTexture[] = [];
  gridW = 0;
  gridH = 0;
  readonly particleCount = 0;
  readonly share = 1;
  private shared: Shared;
  private frame: GPUBuffer;
  private sampler: GPUSampler;
  private velocity: GPUTexture[];
  private pressure: GPUTexture[];
  private dye: GPUTexture[];             // [now, next]
  private old: GPUTexture[] = [];        // replaced by another size, freed once no longer in use
  private dyeSize = DYE;
  private rounds = ROUNDS;
  private wide: GPUBindGroupLayout;
  private exact: GPUBindGroupLayout;
  private view: GPUBindGroupLayout;
  private pipes = {} as Record<'stir' | 'project' | 'carry' | 'measure' | 'relax', GPUComputePipeline>;
  private lookPipe!: GPURenderPipeline;
  private pressureBinds: GPUBindGroup[];

  constructor(shared: Shared, effect: FluidEffect) {
    const { device, world, params } = this.shared = shared;
    this.frame = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    this.velocity = [0, 1].map(() => this.texture(WATER, WIDE));
    this.pressure = [0, 1].map(() => this.texture(WATER, EXACT));
    this.dye = [0, 1].map(() => this.texture(DYE, WIDE));

    // written out, like effectLayout, but these need textures too
    const layout = (visibility: number, uniforms: number, ...rest: Omit<GPUBindGroupLayoutEntry, 'binding' | 'visibility'>[]) => device.createBindGroupLayout({
      entries: [...Array.from({ length: uniforms }, () => ({ buffer: { type: 'uniform' } as GPUBufferBindingLayout })), { sampler: {} }, ...rest]
        .map((entry, binding) => ({ binding, visibility, ...entry })),
    });
    const read = { texture: {} }, readExact = { texture: { sampleType: 'unfilterable-float' as const } };
    const write = (format: GPUTextureFormat) => ({ storageTexture: { access: 'write-only' as const, format } });
    this.wide = layout(GPUShaderStage.COMPUTE, 3, read, readExact, read, write(WIDE));
    this.exact = layout(GPUShaderStage.COMPUTE, 3, read, readExact, write(EXACT));
    this.view = layout(GPUShaderStage.FRAGMENT, 2, read, read);

    const jobs: Promise<unknown>[] = [];
    const pipe = (name: keyof Fluid['pipes'], group: GPUBindGroupLayout, code: string) => jobs.push(compute(device, {
      layout: device.createPipelineLayout({ bindGroupLayouts: [group] }),
      compute: { module: shader(device, `${effect.name} ${name}`, `${prelude(effect)}
const SOLID = ${effect.solid !== false};${HELPERS}${code}`) },
    }, p => { this.pipes[name] = p; }));
    const main = '@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u)';
    const WIDE_WGSL = `
@group(0) @binding(6) var dye: texture_2d<f32>;
@group(0) @binding(7) var out: texture_storage_2d<rgba16float, write>;
fn dyeAt(p: vec2f) -> vec4f { return textureSampleLevel(dye, smooth_, p / W.size, 0.); }
${effect.wgsl}`;
    const EXACT_WGSL = '@group(0) @binding(6) var out: texture_storage_2d<rg32float, write>;';
    pipe('stir', this.wide, `${WIDE_WGSL}
fn spin(g: vec2i) -> f32 { return cell(g + vec2i(1, 0)).y - cell(g - vec2i(1, 0)).y - cell(g + vec2i(0, 1)).x + cell(g - vec2i(0, 1)).x; }
${main} {
  let size = textureDimensions(out);
  if (any(id.xy >= size)) { return; }
  let g = vec2i(id.xy); let h = W.size.x / f32(size.x);
  let p = (vec2f(id.xy) + .5) * h;
  let from_ = p - waterAt(p - waterAt(p) * F.dt * .5) * F.dt;
  var v = sharp(water, from_ / W.size).xy;
  // keep small whirls turning, which the coarse grid would lose (vorticity confinement)
  let slope = vec2f(abs(spin(g + vec2i(1, 0))) - abs(spin(g - vec2i(1, 0))), abs(spin(g + vec2i(0, 1))) - abs(spin(g - vec2i(0, 1))));
  let n = slope / (length(slope) + 1.);
  let curl = vec2f(n.y, -n.x) * clamp(spin(g) * .5, -600., 600.) * P.curl;
  v += (finite(vec4f(stir(p, v), 0., 0.)).xy + curl) * F.dt;
  let s = solid(p);
  v = mix(v, s.xy, s.z);
  if (!SOLID) { v = dragged(p, v); }
  v *= min(1., 5000. / max(length(v), 1.));
  textureStore(out, id.xy, vec4f(v, 0., 0.));
}`);
    pipe('measure', this.exact, `${EXACT_WGSL}
fn dyeAt(p: vec2f) -> vec4f { return vec4f(0.); }   // not available here
${effect.wgsl}
${main} {
  let size = textureDimensions(out);
  if (any(id.xy >= size)) { return; }
  let g = vec2i(id.xy); let h = W.size.x / f32(size.x);
  let p = (vec2f(id.xy) + .5) * h;
  let spread = (cell(g + vec2i(1, 0)).x - cell(g - vec2i(1, 0)).x + cell(g + vec2i(0, 1)).y - cell(g - vec2i(0, 1)).y) * .5 / h;
  let added = clamp(finite(drip(p)).a, -200., 200.) * (1. - solid(p).z);
  textureStore(out, id.xy, vec4f(textureLoad(pressure, g, 0).x, (spread - added) * h * h, 0., 0.));
}`);
    pipe('relax', this.exact, `${EXACT_WGSL}
${main} {
  if (any(id.xy >= textureDimensions(out))) { return; }
  let g = vec2i(id.xy); let want = textureLoad(pressure, g, 0).y;
  textureStore(out, id.xy, vec4f((at(g + vec2i(1, 0)) + at(g - vec2i(1, 0)) + at(g + vec2i(0, 1)) + at(g - vec2i(0, 1)) - want) * .25, want, 0., 0.));
}`);
    pipe('project', this.wide, `${WIDE_WGSL}
${main} {
  let size = textureDimensions(out);
  if (any(id.xy >= size)) { return; }
  let g = vec2i(id.xy); let h = W.size.x / f32(size.x);
  let v = cell(g) - vec2f(at(g + vec2i(1, 0)) - at(g - vec2i(1, 0)), at(g + vec2i(0, 1)) - at(g - vec2i(0, 1))) * .5 / h;
  let s = solid((vec2f(id.xy) + .5) * h);
  textureStore(out, id.xy, vec4f(clamp(mix(v, s.xy, s.z), vec2f(-6000.), vec2f(6000.)), 0., 0.));
}`);
    pipe('carry', this.wide, `${WIDE_WGSL}${effect.keep ?? ''}
${main} {
  let size = vec2f(textureDimensions(out));
  if (any(vec2f(id.xy) >= size)) { return; }
  let p = (vec2f(id.xy) + .5) / size * W.size;
  let uv = (p - waterAt(p - waterAt(p) * F.dt * .5) * F.dt) / W.size;
  var c = vec4f(0.);
  if (all(uv >= vec2f(0.)) && all(uv <= vec2f(1.))) { c = sharp(dye, uv); }
${effect.keep ? '  textureStore(out, id.xy, clamp(finite(keep(p, c, uv * W.size - p)), vec4f(-60000.), vec4f(60000.)));\n' : `  // fades by a share and by a little fixed amount, so thin leftovers go to black and not to haze
  c *= exp(-P.fade * F.dt) * max(0., 1. - .01 * F.dt / max(c.a, 1e-4)) * (1. - min(1., solid(p).z * 8. * F.dt));
  let new_ = finite(drip(p));
  let more = max(new_.rgb, vec3f(0.)) * F.dt;
  c /= 1. + max(new_.a, 0.) * F.dt;   // added water thins what is there
  c += vec4f(more, max(more.r, max(more.g, more.b)));
  textureStore(out, id.xy, min(c, vec4f(16.)));
`}}`);
    this.pressureBinds = [0, 1].map(k => bind(device, this.exact, world, params, this.frame, this.sampler, this.velocity[1], this.pressure[k], this.pressure[1 - k]));

    const module = shader(device, `${effect.name} look`, `${prelude(effect)}
@group(0) @binding(2) var smooth_: sampler;
@group(0) @binding(3) var water: texture_2d<f32>;
@group(0) @binding(4) var dye: texture_2d<f32>;
fn dyeAt(p: vec2f) -> vec4f { return textureSampleLevel(dye, smooth_, p / W.size, 0.); }
${effect.wgsl}
${FULLSCREEN}
// smooth enlarging (cubic B-spline in 4 reads), so slopes don't show the grid
fn smoothDye(uv: vec2f) -> vec4f {
  let size = vec2f(textureDimensions(dye));
  let c = floor(uv * size - .5) + .5; let f = uv * size - c; let e = 1. - f;
  let w0 = e * e * e / 6.; let w3 = f * f * f / 6.;
  let w1 = 2. / 3. - .5 * f * f * (2. - f); let w2 = 1. - w0 - w1 - w3;
  let a = w0 + w1; let b = w2 + w3;
  let lo = (c - 1. + w1 / a) / size; let hi = (c + 1. + w3 / b) / size;
  return a.y * (a.x * textureSampleLevel(dye, smooth_, lo, 0.) + b.x * textureSampleLevel(dye, smooth_, vec2f(hi.x, lo.y), 0.))
       + b.y * (a.x * textureSampleLevel(dye, smooth_, vec2f(lo.x, hi.y), 0.) + b.x * textureSampleLevel(dye, smooth_, hi, 0.));
}
@fragment fn fs(@builtin(position) c: vec4f) -> @location(0) vec4f {
  let grid = vec2f(f32(W.gridW), f32(W.gridH)); let uv = c.xy / grid;
  let d = smoothDye(uv); let e = 1.5 / W.size;
  let slope = (vec2f(smoothDye(uv + vec2f(e.x, 0.)).a, smoothDye(uv + vec2f(0., e.y)).a) - d.a) / 1.5;
  return vec4f(max(look(uv * W.size, d, slope, textureSampleLevel(water, smooth_, uv, 0.).xy), vec3f(0.)), 1.);
}`);
    jobs.push(render(device, { layout: device.createPipelineLayout({ bindGroupLayouts: [this.view] }), vertex: { module }, fragment: { module, targets: [{ format: LIGHT }] } }, p => { this.lookPipe = p; }));
    this.ready = Promise.all(jobs);
  }

  private texture([w, h]: number[], format: GPUTextureFormat) {
    return this.shared.device.createTexture({ size: [w, h], format, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING });
  }

  /** Below 60%: a coarser colour grid and fewer pressure rounds, with a gap so it can't flicker. */
  setQuality(quality: number) {
    const low = quality < 0.6 ? true : quality > 0.95 ? false : this.dyeSize === LOW_DYE;
    if (low === (this.dyeSize === LOW_DYE)) return;
    this.dyeSize = low ? LOW_DYE : DYE;
    this.rounds = low ? LOW_ROUNDS : ROUNDS;
    this.old.push(this.dye[1]);
    this.dye[1] = this.texture(this.dyeSize, WIDE);   // the next frame carries the colour over to this size
  }

  resize(w: number, h: number) {
    for (const t of this.outputs) t.destroy();
    this.gridW = w; this.gridH = h;
    this.outputs = [lightTexture(this.shared.device, w, h)];
  }

  clear() {}

  compute(pass: GPUComputePassEncoder, steps: number) {
    if (!steps) return;
    const { device, world, params } = this.shared, { pipes, velocity, pressure } = this;
    for (const t of this.old.splice(0)) t.destroy();
    if (this.dye[1].width !== this.dyeSize[0]) { this.old.push(this.dye[1]); this.dye[1] = this.texture(this.dyeSize, WIDE); }
    device.queue.writeBuffer(this.frame, 0, new Float32Array([steps / 120]));
    const run = (pipe: GPUComputePipeline, group: GPUBindGroup, [w, h]: number[]) => {
      pass.setPipeline(pipe); pass.setBindGroup(0, group); pass.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8));
    };
    const wide = (water: GPUTexture, out: GPUTexture) => bind(device, this.wide, world, params, this.frame, this.sampler, water, pressure[0], this.dye[0], out);
    run(pipes.stir, wide(velocity[0], velocity[1]), WATER);
    run(pipes.measure, this.pressureBinds[0], WATER);
    for (let i = 1; i <= this.rounds; i++) run(pipes.relax, this.pressureBinds[i % 2], WATER);
    run(pipes.project, wide(velocity[1], velocity[0]), WATER);
    run(pipes.carry, wide(velocity[0], this.dye[1]), this.dyeSize);
    this.dye.reverse();
  }

  draw(encoder: GPUCommandEncoder, part: Rect | null) {
    const { device, world, params } = this.shared;
    fullscreenPass(encoder, this.outputs[0].createView(), this.lookPipe, bind(device, this.view, world, params, this.sampler, this.velocity[0], this.dye[0]), undefined, pass => limit(pass, part, this.gridW, this.gridH));
    return 0;
  }

  destroy() {
    this.frame.destroy();
    for (const t of [...this.velocity, ...this.pressure, ...this.dye, ...this.old, ...this.outputs]) t.destroy();
  }
}
