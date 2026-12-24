/** Small WebGPU helpers shared by the engine and the two kinds of effect. */
import { fieldsOf } from './connections.ts';
import type { Effect } from './effect.ts';
import { FORCES_WGSL } from './forces.wgsl.ts';
import type { Rect } from './stage.ts';
import { WORLD, WORLD_WGSL } from './world.wgsl.ts';

export const LIGHT: GPUTextureFormat = 'rg11b10ufloat';

export const FULLSCREEN = /* wgsl */ `
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32(i & 1u) * 4. - 1., f32(i >> 1u) * 4. - 1., 0., 1.);
}`;

/** What each kind of effect gives the engine. */
export interface Simulation {
  /** Resolves once the shaders are compiled. Until then only `destroy` may be called. */
  readonly ready: Promise<unknown>;
  /** Textures the picture can end up in, for the glow and the final pass to read. */
  readonly outputs: GPUTexture[];
  resize(width: number, height: number): void;
  /** Particles to run, of the full count. Scenes ignore it. */
  setQuality(quality: number): void;
  readonly gridW: number;
  readonly gridH: number;
  readonly particleCount: number;
  /** Which part of all particles run, 0-1. */
  readonly share: number;
  compute(pass: GPUComputePassEncoder, steps: number): void;
  /** Runs before `compute`, for buffers that start each frame empty. */
  clear(encoder: GPUCommandEncoder): void;
  /** Draws the frame and returns which of `outputs` holds it. Outside `part` nothing will be seen, so it
   *  can be left out; null: nothing is seen yet. */
  draw(encoder: GPUCommandEncoder, part: Rect | null): number;
  destroy(): void;
}

export type Shared = { device: GPUDevice; world: GPUBuffer; params: GPUBuffer };

export function shader(device: GPUDevice, label: string, code: string) {
  const module = device.createShaderModule({ label, code });
  watching?.push({ code, module });
  return module;
}

let watching: { code: string; module: GPUShaderModule }[] | null = null;
/** Notes the shaders that `make` creates, to read afterwards what is wrong with them, each with the line it is about. */
export function watchShaders<T>(make: () => T): { made: T; mistakes: () => Promise<string[]> } {
  const seen: NonNullable<typeof watching> = watching = [];
  try {
    return { made: make(), mistakes: async () => {
      const found = new Set<string>();       // the same code is often in several shaders
      for (const { code, module } of seen) for (const m of (await module.getCompilationInfo()).messages) {
        if (m.type !== 'error') continue;
        const line = code.split('\n')[m.lineNum - 1] ?? '', from = Math.max(0, m.linePos - 80);
        found.add(`${m.message.split('\n')[0]}, in: ${line.slice(from, from + 160).trim()}`);
      }
      return [...found].slice(0, 8);
    } };
  } finally { watching = null; }
}

/** Compiles in the background, so a new effect never holds up the picture. `set` gets the pipeline. */
export const compute = (device: GPUDevice, d: GPUComputePipelineDescriptor, set: (p: GPUComputePipeline) => void) => device.createComputePipelineAsync(d).then(set);
export const render = (device: GPUDevice, d: GPURenderPipelineDescriptor, set: (p: GPURenderPipeline) => void) => device.createRenderPipelineAsync(d).then(set);

/** Limits a pass to part of the screen. */
export function limit(pass: GPURenderPassEncoder, part: Rect | null, w: number, h: number) {
  const x = (v: number) => Math.min(w, Math.max(0, v / WORLD.w * w)), y = (v: number) => Math.min(h, Math.max(0, v / WORLD.h * h));
  const x0 = part ? Math.floor(x(part.x0)) : 0, y0 = part ? Math.floor(y(part.y0)) : 0;
  pass.setScissorRect(x0, y0, part ? Math.ceil(x(part.x1)) - x0 : 0, part ? Math.ceil(y(part.y1)) - y0 : 0);
}

/** The start of every effect shader: the world, the sliders and the forces. */
export function prelude(effect: Effect) {
  const names = fieldsOf(effect);
  return `${WORLD_WGSL}
struct Params { ${(names.length ? names : ['unused']).map(n => `${n}: f32`).join(', ')} }
@group(0) @binding(0) var<uniform> W: World;
@group(0) @binding(1) var<uniform> P: Params;
${FORCES_WGSL}`;
}

/** A layout with the world and sliders, then storage buffers. Written out, because an automatic
 *  layout drops whatever a shader happens not to use. */
export function effectLayout(device: GPUDevice, visibility: number, storage: ('read-only-storage' | 'storage')[]) {
  const group = device.createBindGroupLayout({
    entries: (['uniform', 'uniform', ...storage] as GPUBufferBindingType[]).map((type, binding) => ({ binding, visibility, buffer: { type } })),
  });
  return { group, pipeline: device.createPipelineLayout({ bindGroupLayouts: [group] }) };
}

export function bind(device: GPUDevice, layout: GPUBindGroupLayout, ...parts: (GPUBuffer | GPUTexture | GPUSampler)[]) {
  return device.createBindGroup({
    layout,
    entries: parts.map((p, binding) => ({ binding, resource: p instanceof GPUBuffer ? { buffer: p } : p instanceof GPUTexture ? p.createView() : p })),
  });
}

export function lightTexture(device: GPUDevice, w: number, h: number) {
  return device.createTexture({ size: [Math.max(1, w), Math.max(1, h)], format: LIGHT, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
}

export function fullscreenPass(encoder: GPUCommandEncoder, target: GPUTextureView, pipe: GPURenderPipeline, group: GPUBindGroup, timestampWrites?: GPURenderPassTimestampWrites, within?: (pass: GPURenderPassEncoder) => void) {
  const pass = encoder.beginRenderPass({ colorAttachments: [{ view: target, loadOp: 'clear', storeOp: 'store' }], timestampWrites });
  within?.(pass);
  pass.setPipeline(pipe); pass.setBindGroup(0, group); pass.draw(3); pass.end();
}
