// The same work as bench.html's first tests, in native Metal: swift -O bench.swift
import Metal
import Foundation
let W = 3840, H = 2160, dev = MTLCreateSystemDefaultDevice()!, q = dev.makeCommandQueue()!
let src = """
#include <metal_stdlib>
using namespace metal;
kernel void integrate(device float4* p [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  float4 q = p[i]; float2 f = float2(0, 40);
  for (uint k = 0; k < 4; k++) { float2 d = float2(600. + 800. * k, 1000.) - q.xy; f += d * (9000. / (dot(d, d) + 4000.)); }
  f += 30. * float2(sin(q.y * .01) + cos(q.x * .013), sin(q.x * .01) - cos(q.y * .013));
  float2 v = (q.zw + f * .0166) * .995; float2 x = q.xy + v * .0166;
  if (x.x < 0 || x.x > 3840) v.x = -v.x; if (x.y < 0 || x.y > 2160) v.y = -v.y;
  p[i] = float4(clamp(x, float2(0), float2(3839, 2159)), v);
}
struct V { float4 c [[position]]; float2 uv; };
vertex V spriteV(uint v [[vertex_id]], device const float4* p [[buffer(0)]]) {
  const uint ks[6] = {0,1,2,2,1,3}; uint k = ks[v % 6]; float2 uv = float2(k & 1, k >> 1) * 2 - 1; float2 x = p[v / 6].xy + uv * 1.5;
  return { float4(x.x / 1920 - 1, 1 - x.y / 1080, 0, 1), uv };
}
fragment float4 soft(V i [[stage_in]]) { return float4(.02, .03, .05, 0) * max(0., 1 - dot(i.uv, i.uv)); }
kernel void splat(device const float4* p [[buffer(0)]], device atomic_uint* a [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  uint2 q = uint2(p[i].xy); atomic_fetch_add_explicit(&a[q.y * 3840 + q.x], 5, memory_order_relaxed); }
vertex float4 tri(uint i [[vertex_id]]) { return float4(float(i & 1) * 4 - 1, float(i >> 1) * 4 - 1, 0, 1); }
fragment float4 resolve(float4 c [[position]], device const uint* a [[buffer(0)]]) { uint2 q = uint2(c.xy); return float4(float3(a[q.y * 3840 + q.x]), 1) / 256; }
fragment float4 noise(float4 c [[position]]) { return fract(sin(float4(dot(c.xy, float2(12.9898, 78.233))) + float4(0, 1, 2, 3)) * 43758.5453); }
fragment float4 copyf(float4 c [[position]], texture2d<float> t [[texture(0)]]) { return t.read(uint2(c.xy)) * .99; }
"""
let lib = try! dev.makeLibrary(source: src, options: nil)
func comp(_ n: String) -> MTLComputePipelineState { try! dev.makeComputePipelineState(function: lib.makeFunction(name: n)!) }
func rend(_ v: String, _ f: String, _ blend: Bool) -> MTLRenderPipelineState {
  let d = MTLRenderPipelineDescriptor(); d.vertexFunction = lib.makeFunction(name: v); d.fragmentFunction = lib.makeFunction(name: f)
  let c = d.colorAttachments[0]!; c.pixelFormat = .rgba16Float
  if blend { c.isBlendingEnabled = true; c.sourceRGBBlendFactor = .one; c.destinationRGBBlendFactor = .one; c.sourceAlphaBlendFactor = .one; c.destinationAlphaBlendFactor = .one }
  return try! dev.makeRenderPipelineState(descriptor: d) }
func tex() -> MTLTexture { let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: W, height: H, mipmapped: false); d.usage = [.renderTarget, .shaderRead]; d.storageMode = .private; return dev.makeTexture(descriptor: d)! }
func parts(_ n: Int) -> MTLBuffer { let b = dev.makeBuffer(length: n * 16, options: .storageModeShared)!; let p = b.contents().bindMemory(to: Float.self, capacity: n * 4)
  for i in 0..<n { p[i*4] = Float.random(in: 0..<3840); p[i*4+1] = Float.random(in: 0..<2160); p[i*4+2] = 0; p[i*4+3] = 0 }; return b }
func time(_ name: String, _ enc: (MTLCommandBuffer) -> Void) {
  func run(_ n: Int) -> Double { let t = Date(); var last: MTLCommandBuffer! ; for i in 0..<n { last = q.makeCommandBuffer()!; enc(last); last.commit(); if i % 32 == 31 { last.waitUntilCompleted() } }; last.waitUntilCompleted(); return Date().timeIntervalSince(t) * 1000 / Double(n) }
  _ = run(10); let n = max(10, min(1500, Int(250 / run(20)))); let r = (0..<5).map { _ in run(n) }.sorted()
  print(String(format: "%7.3f  (%.3f-%.3f)  %@", r[2], r[0], r[4], name)) }
func pass(_ b: MTLCommandBuffer, _ t: MTLTexture, _ f: (MTLRenderCommandEncoder) -> Void) { let d = MTLRenderPassDescriptor(); d.colorAttachments[0].texture = t; d.colorAttachments[0].loadAction = .clear; d.colorAttachments[0].storeAction = .store; let e = b.makeRenderCommandEncoder(descriptor: d)!; f(e); e.endEncoding() }
print(dev.name); let t = tex(), t2 = tex(), I = comp("integrate"), S = comp("splat"), Q = rend("spriteV", "soft", true), R = rend("tri", "resolve", false), C = rend("tri", "copyf", false)
do { let b = q.makeCommandBuffer()!; pass(b, t2) { e in e.setRenderPipelineState(rend("tri", "noise", false)); e.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3) }; b.commit(); b.waitUntilCompleted() }
let acc = dev.makeBuffer(length: W * H * 4, options: .storageModePrivate)!
for m in [1, 4] { let n = m * 1048576, p = parts(n), still = parts(n), tg = MTLSize(width: 64, height: 1, depth: 1), g = MTLSize(width: n, height: 1, depth: 1)
  time("integrate \(m)M particles") { b in let e = b.makeComputeCommandEncoder()!; e.setComputePipelineState(I); e.setBuffer(p, offset: 0, index: 0); e.dispatchThreads(g, threadsPerThreadgroup: tg); e.endEncoding() }
  time("draw \(m)M quads 3px additive") { b in pass(b, t) { e in e.setRenderPipelineState(Q); e.setVertexBuffer(still, offset: 0, index: 0); e.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: n * 6) } }
  time("splat \(m)M particles, 1 channel") { b in let l = b.makeBlitCommandEncoder()!; l.fill(buffer: acc, range: 0..<W*H*4, value: 0); l.endEncoding(); let e = b.makeComputeCommandEncoder()!; e.setComputePipelineState(S); e.setBuffer(still, offset: 0, index: 0); e.setBuffer(acc, offset: 0, index: 1); e.dispatchThreads(g, threadsPerThreadgroup: tg); e.endEncoding(); pass(b, t) { e in e.setRenderPipelineState(R); e.setFragmentBuffer(acc, offset: 0, index: 0); e.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3) } } }
time("4K pass rgba16f, 1 read (render)") { b in pass(b, t) { e in e.setRenderPipelineState(C); e.setFragmentTexture(t2, index: 0); e.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3) } }
