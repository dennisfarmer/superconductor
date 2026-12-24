/** Scene effects: a background and layers of shapes, all in one render pass. */
import type { SceneEffect } from './effect.ts';
import { glyphGroup, glyphsWgsl } from './glyphs.ts';
import { bind, compute, effectLayout, FULLSCREEN, LIGHT, lightTexture, limit, prelude, render, shader } from './gpu.ts';
import type { Shared, Simulation } from './gpu.ts';
import { Particles } from './particles.ts';
import { SHAPES_WGSL } from './shapes.wgsl.ts';
import type { Rect } from './stage.ts';

const STATE = 'struct State { a: vec4f, b: vec4f }';

export class Scene implements Simulation {
  readonly ready: Promise<unknown>;
  outputs: GPUTexture[] = [];
  gridW = 0;
  gridH = 0;
  private shared: Shared;
  private effect: SceneEffect;
  private states: GPUBuffer[];
  private step!: GPUComputePipeline;
  private stepBinds: GPUBindGroup[];
  private background!: GPURenderPipeline;
  private layers: GPURenderPipeline[] = [];
  private drawBinds: GPUBindGroup[];
  private current = 0;
  private dust: Particles | null = null;
  private dustPipe: GPURenderPipeline | null = null;
  private dustBinds: GPUBindGroup[] = [];
  private letters: ReturnType<typeof glyphGroup> | null = null;

  get particleCount() { return this.dust?.particleCount ?? 0; }
  get share() { return this.dust?.share ?? 1; }

  constructor(shared: Shared, effect: SceneEffect) {
    const { device, world, params } = this.shared = shared;
    this.effect = effect;
    const { count, init } = effect.state, start = new Float32Array(count * 8);
    for (let i = 0; i < count; i++) start.set(init(i), i * 8);
    this.states = [0, 1].map(() => device.createBuffer({ size: count * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }));
    for (const s of this.states) device.queue.writeBuffer(s, 0, start);

    const step = effectLayout(device, GPUShaderStage.COMPUTE, ['read-only-storage', 'storage']);
    const code = `${prelude(effect)}
${SHAPES_WGSL}
${STATE}
const COUNT = ${count}u;${effect.glyphs ? `\nconst GLYPHS = ${[...effect.glyphs.symbols].length}u;` : ''}`;
    const jobs: Promise<unknown>[] = [compute(device, { layout: step.pipeline, compute: { module: shader(device, `${effect.name} step`, `${code}
@group(0) @binding(2) var<storage, read> before: array<State>;
@group(0) @binding(3) var<storage, read_write> next: array<State>;
${effect.state.wgsl}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) { if (id.x < COUNT) { next[id.x] = step(id.x); } }`) } }, p => { this.step = p; })];
    this.stepBinds = [0, 1].map(k => bind(device, step.group, world, params, this.states[k], this.states[1 - k]));

    const draw = effectLayout(device, GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, ['read-only-storage']);
    if (effect.glyphs) this.letters = glyphGroup(device, effect.glyphs);
    const layout = this.letters ? device.createPipelineLayout({ bindGroupLayouts: [draw.group, this.letters.layout] }) : draw.pipeline;
    const common = `${code}
@group(0) @binding(2) var<storage, read> state: array<State>;
struct Corner { pos: vec2f, uv: vec2f, data: vec4f, id: u32 }   // pos: TV pixels${effect.glyphs ? glyphsWgsl([...effect.glyphs.symbols].length) : ''}
${effect.common}`;
    const back = shader(device, `${effect.name} background`, `${common}${FULLSCREEN}
${effect.background}
@fragment fn fs(@builtin(position) c: vec4f) -> @location(0) vec4f { return vec4f(background(c.xy / vec2f(f32(W.gridW), f32(W.gridH)) * W.size), 1.); }`);
    jobs.push(render(device, { layout, vertex: { module: back }, fragment: { module: back, targets: [{ format: LIGHT }] } }, p => { this.background = p; }));
    effect.layers.forEach((layer, i) => {
      const module = shader(device, `${effect.name} ${layer.name}`, `${common}
struct Out { @builtin(position) at: vec4f, @location(0) pos: vec2f, @location(1) uv: vec2f, @location(2) data: vec4f, @location(3) @interpolate(flat) id: u32 }
${layer.wgsl}
@vertex fn vs(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> Out {
  let c = vert(v, i);
  return Out(vec4f(c.pos.x / W.size.x * 2. - 1., 1. - c.pos.y / W.size.y * 2., 0., 1.), c.pos, c.uv, c.data, c.id);
}
@fragment fn fs(o: Out) -> @location(0) vec4f { return frag(Corner(o.pos, o.uv, o.data, o.id)); }`);
      const over: GPUBlendComponent = { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' };
      jobs.push(render(device, {
        layout, vertex: { module }, primitive: { topology: 'triangle-strip' },
        fragment: { module, targets: [{ format: LIGHT, blend: { color: over, alpha: over } }] },
      }, p => { this.layers[i] = p; }));
    });
    if (effect.dust) {
      const dust = this.dust = new Particles(shared, effect, effect.dust, { wgsl: `${STATE}\nconst COUNT = ${count}u;`, buffers: this.states });
      jobs.push(dust.ready);
      const module = shader(device, `${effect.name} dust`, `${FULLSCREEN}
@group(0) @binding(0) var dust: texture_2d<f32>;
@fragment fn fs(@builtin(position) c: vec4f) -> @location(0) vec4f { return vec4f(textureLoad(dust, vec2u(c.xy), 0).rgb, 0.); }`);
      const add: GPUBlendComponent = { srcFactor: 'one', dstFactor: 'one' };
      jobs.push(render(device, { layout: 'auto', vertex: { module }, fragment: { module, targets: [{ format: LIGHT, blend: { color: add, alpha: add } }] } }, p => { this.dustPipe = p; }));
    }
    this.drawBinds = this.states.map(s => bind(device, draw.group, world, params, s));
    this.ready = Promise.all(jobs);
  }

  setQuality(quality: number) { this.dust?.setQuality(quality); }

  clear(encoder: GPUCommandEncoder) { this.dust?.clear(encoder); }

  resize(w: number, h: number) {
    for (const t of this.outputs) t.destroy();
    this.gridW = w; this.gridH = h;
    this.outputs = [lightTexture(this.shared.device, w, h)];
    this.dust?.resize(w, h);
    this.dustBinds = (this.dust?.outputs ?? []).map(t => bind(this.shared.device, this.dustPipe!.getBindGroupLayout(0), t));
  }

  compute(pass: GPUComputePassEncoder, steps: number) {
    pass.setPipeline(this.step);
    for (let i = 0; i < steps; i++) {
      pass.setBindGroup(0, this.stepBinds[this.current]);
      pass.dispatchWorkgroups(Math.ceil(this.effect.state.count / 64));
      this.current = 1 - this.current;
    }
    this.dust?.compute(pass, steps, this.current);
  }

  draw(encoder: GPUCommandEncoder, part: Rect | null) {
    const trails = this.dust?.draw(encoder);
    const pass = encoder.beginRenderPass({ colorAttachments: [{ view: this.outputs[0].createView(), loadOp: 'clear', storeOp: 'store' }] });
    limit(pass, part, this.gridW, this.gridH);
    pass.setBindGroup(0, this.drawBinds[this.current]);
    if (this.letters) pass.setBindGroup(1, this.letters.group);
    pass.setPipeline(this.background); pass.draw(3);
    if (trails !== undefined) { pass.setPipeline(this.dustPipe!); pass.setBindGroup(0, this.dustBinds[trails]); pass.draw(3); pass.setBindGroup(0, this.drawBinds[this.current]); }
    this.effect.layers.forEach((l, i) => { pass.setPipeline(this.layers[i]); pass.draw(l.vertices, l.instances); });
    pass.end();
    return 0;
  }

  destroy() { this.dust?.destroy(); this.letters?.texture.destroy(); for (const s of this.states) s.destroy(); for (const t of this.outputs) t.destroy(); }
}
