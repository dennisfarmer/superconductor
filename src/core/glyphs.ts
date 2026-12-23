/** Letters for scenes. Every symbol is drawn once with a font of this Mac and stored as distances to its edge,
 *  so it stays sharp at any size and can be blurred, outlined or made to glow. In WGSL:
 *    GLYPHS                               how many there are
 *    glyph(k: u32, q: vec2f) -> f32       distance to the edge of symbol k in symbol sizes, above 0 inside.
 *                                         q: 0-1 across its square. Never below -0.16 */

export type Glyphs = {
  /** One symbol per character. A character may appear twice. */
  symbols: string;
  /** A CSS font family list. */
  font: string;
  weight?: number;
  /** Left and right swapped. */
  mirror?: boolean;
  /** Scale each symbol to fill its square, for symbols that differ a lot in size. */
  fit?: boolean;
};

const CELL = 96, FINE = 2, SPREAD = 0.16, ACROSS = 8;

export const glyphsWgsl = (count: number) => /* wgsl */ `
@group(1) @binding(0) var glyphMap: texture_2d<f32>;
@group(1) @binding(1) var glyphSampler: sampler;
fn glyph(k: u32, q: vec2f) -> f32 {
  let edge = .5 / ${CELL}.; let inside = clamp(q, vec2f(edge), vec2f(1. - edge));
  let at = (vec2f(f32(k % ${ACROSS}u), f32(k / ${ACROSS}u)) + inside) / vec2f(${ACROSS}., ${Math.ceil(count / ACROSS)}.);
  return max((textureSampleLevel(glyphMap, glyphSampler, at, 0.).r * 2. - 1.) * ${SPREAD} - length(q - inside), -${SPREAD});
}`;

/** Squared distance from every pixel to the nearest one where `f` is 0 (Felzenszwalb and Huttenlocher). */
function distances(f: Float64Array, n: number) {
  const line = new Float64Array(n), v = new Int32Array(n), z = new Float64Array(n + 1);
  const pass = (start: number, stride: number) => {
    for (let i = 0; i < n; i++) line[i] = f[start + i * stride];
    let k = 0; v[0] = 0; z[0] = -Infinity; z[1] = Infinity;
    for (let q = 1; q < n; q++) {
      let s: number;
      do { const r = v[k]; s = (line[q] - line[r] + q * q - r * r) / (2 * (q - r)); } while (s <= z[k] && --k > -1);
      k++; v[k] = q; z[k] = s; z[k + 1] = Infinity;
    }
    k = 0;
    for (let q = 0; q < n; q++) { while (z[k + 1] < q) k++; f[start + q * stride] = (q - v[k]) ** 2 + line[v[k]]; }
  };
  for (let x = 0; x < n; x++) pass(x, n);
  for (let y = 0; y < n; y++) pass(y * n, 1);
  return f;
}

function drawMap({ symbols, font, weight = 600, mirror, fit }: Glyphs) {
  const list = [...symbols], n = CELL * FINE, rows = Math.ceil(list.length / ACROSS), wide = ACROSS * CELL;
  const map = new Uint8Array(wide * rows * CELL), canvas = new OffscreenCanvas(n, n);
  const c = canvas.getContext('2d', { willReadFrequently: true })!;
  list.forEach((symbol, k) => {
    c.setTransform(1, 0, 0, 1, 0, 0); c.clearRect(0, 0, n, n);
    c.translate(n / 2, n / 2); if (mirror) c.scale(-1, 1);
    let size = n * 0.8;
    const measure = () => { c.font = `${weight} ${size}px ${font}`; return c.measureText(symbol); };
    let m = measure();
    if (fit) {
      size *= Math.min(3, 0.78 * n / Math.max(m.actualBoundingBoxLeft + m.actualBoundingBoxRight, m.actualBoundingBoxAscent + m.actualBoundingBoxDescent, 1));
      m = measure();
      c.fillText(symbol, (m.actualBoundingBoxLeft - m.actualBoundingBoxRight) / 2, (m.actualBoundingBoxAscent - m.actualBoundingBoxDescent) / 2);
    } else c.fillText(symbol, -m.width / 2, size * 0.36);
    const alpha = c.getImageData(0, 0, n, n).data, out = new Float64Array(n * n), into = new Float64Array(n * n);
    for (let i = 0; i < n * n; i++) { const on = alpha[i * 4 + 3] > 127; out[i] = on ? 0 : 1e9; into[i] = on ? 1e9 : 0; }
    distances(out, n); distances(into, n);
    const left = (k % ACROSS) * CELL, top = Math.floor(k / ACROSS) * CELL;
    for (let y = 0; y < CELL; y++) for (let x = 0; x < CELL; x++) {
      let d = 0;
      for (let s = 0; s < FINE * FINE; s++) { const i = (y * FINE + (s >> 1)) * n + x * FINE + (s & 1); d += Math.sqrt(into[i]) - Math.sqrt(out[i]); }
      map[(top + y) * wide + left + x] = Math.round(255 * Math.max(0, Math.min(1, 0.5 + d / (FINE * FINE) / n / SPREAD / 2)));
    }
  });
  return { map, wide, high: rows * CELL };
}

/** Finished maps. One takes up to 100 ms, which must not happen again whenever the effect comes back. */
const maps = new WeakMap<Glyphs, ReturnType<typeof drawMap>>();

/** The second bind group of a scene with letters. */
export function glyphGroup(device: GPUDevice, glyphs: Glyphs) {
  const { map, wide, high } = maps.get(glyphs) ?? drawMap(glyphs);
  maps.set(glyphs, { map, wide, high });
  const texture = device.createTexture({ size: [wide, high], format: 'r8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
  device.queue.writeTexture({ texture }, map, { bytesPerRow: wide }, [wide, high]);
  const layout = device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: {} }, { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: {} }] });
  const group = device.createBindGroup({ layout, entries: [
    { binding: 0, resource: texture.createView() }, { binding: 1, resource: device.createSampler({ magFilter: 'linear', minFilter: 'linear' }) }] });
  return { texture, layout, group };
}
