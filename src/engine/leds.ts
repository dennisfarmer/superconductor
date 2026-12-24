/** Colours for a strip of LEDs under the rim of the table, taken from the picture near its edge.
 *  They run clockwise from the top left corner. `colors` is what a controller would be sent. */
import { bind, shader } from './gpu.ts';

export const ACROSS = 56, DOWN = 32;          // 60 LEDs a metre round a 938 x 528 mm picture
export const LED_COUNT = 2 * (ACROSS + DOWN);
const DEEP = 0.12;                            // how far in from the edge to look, of the height
const GAIN = 3.2;

export class Leds {
  /** 0-1 red, green and blue for each LED, ready for the screen. */
  readonly colors = new Float32Array(LED_COUNT * 3);
  private device: GPUDevice;
  private pipe: GPUComputePipeline;
  private out: GPUBuffer;
  private sampler: GPUSampler;
  private free: GPUBuffer[];
  private latest: Float32Array | null = null;
  private eased = new Float32Array(LED_COUNT * 3);

  constructor(device: GPUDevice) {
    this.device = device;
    const buffer = (usage: number) => device.createBuffer({ size: LED_COUNT * 16, usage });
    this.out = buffer(GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
    this.free = [0, 1, 2].map(() => buffer(GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST));
    this.sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    this.pipe = device.createComputePipeline({ layout: 'auto', compute: { module: shader(device, 'leds', `
@group(0) @binding(0) var picture: texture_2d<f32>;
@group(0) @binding(1) var smooth_: sampler;
@group(0) @binding(2) var<storage, read_write> leds: array<vec4f>;
const ACROSS = ${ACROSS}.; const DOWN = ${DOWN}.; const DEEP = ${DEEP};
// a place along the rim (0 to the LED count) and inwards (0-1) as a place in the picture
fn place(at: f32, inward: f32) -> vec2f {
  let y = inward * DEEP; let x = y * 9. / 16.;
  if (at < ACROSS) { return vec2f(at / ACROSS, y); }
  if (at < ACROSS + DOWN) { return vec2f(1. - x, (at - ACROSS) / DOWN); }
  if (at < 2. * ACROSS + DOWN) { return vec2f(1. - (at - ACROSS - DOWN) / ACROSS, 1. - y); }
  return vec2f(x, 1. - (at - 2. * ACROSS - DOWN) / DOWN);
}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= arrayLength(&leds)) { return; }
  // bright parts count for more, or thin lines on black would only give a dim grey
  var sum = vec3f(0.); var weight = 0.; var plain = 0.;
  for (var i = 0; i < 4; i++) { for (var j = 0; j < 6; j++) {
    let c = textureSampleLevel(picture, smooth_, place(f32(id.x) + (f32(i) + .5) / 4., (f32(j) + .5) / 6.), 0.).rgb;
    let light = dot(c, vec3f(.3, .5, .2)) + .0005;
    sum += c * light; weight += light; plain += light / 24.;
  } }
  let c = sum / weight; let bright = dot(c, vec3f(.3, .5, .2)) + .0005;
  leds[id.x] = vec4f(c * sqrt(min(plain / bright, 1.)), 1.);
}`) } });
  }

  bindTo(picture: GPUTexture) { return bind(this.device, this.pipe.getBindGroupLayout(0), picture, this.sampler, this.out); }

  /** Adds the work to a frame. Call the result once the frame has been submitted. */
  encode(encoder: GPUCommandEncoder, group: GPUBindGroup): () => void {
    const slot = this.free.pop();
    if (!slot) return () => {};
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.pipe); pass.setBindGroup(0, group); pass.dispatchWorkgroups(Math.ceil(LED_COUNT / 64)); pass.end();
    encoder.copyBufferToBuffer(this.out, 0, slot, 0, LED_COUNT * 16);
    return () => void slot.mapAsync(GPUMapMode.READ).then(() => {
      this.latest = new Float32Array(slot.getMappedRange().slice(0));
      slot.unmap(); this.free.push(slot);
    }, () => {});
  }

  /** Eases towards the newest colours, in time and along the strip. */
  step(dt: number) {
    if (!this.latest) return;
    const k = 1 - Math.exp(-dt * 9), n = LED_COUNT, e = this.eased;
    for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) e[i * 3 + c] += (this.latest[i * 4 + c] - e[i * 3 + c]) * k;
    const near = [0.4, 0.24, 0.06];
    for (let i = 0; i < n; i++) {
      const rgb = [0, 0, 0];
      for (let d = -2; d <= 2; d++) for (let c = 0; c < 3; c++) rgb[c] += e[((i + d + n) % n) * 3 + c] * near[Math.abs(d)];
      const lit = rgb.map(x => (1 - Math.exp(-x * GAIN)) ** (1 / 2.2)), grey = (lit[0] + lit[1] + lit[2]) / 3;
      for (let c = 0; c < 3; c++) this.colors[i * 3 + c] = Math.min(1, Math.max(0, grey + (lit[c] - grey) * 1.3));
    }
  }
}
