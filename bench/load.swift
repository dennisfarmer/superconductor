// load <seconds> <4K passes per frame> <fps>: a paced graphics load in native Metal.
// Prints JSON: gpu = GPU time of a frame, done = time from a frame's start to its completion.
import Metal
import Foundation
import QuartzCore
let a = CommandLine.arguments, secs = Double(a[1])!, passes = Int(a[2])!, fps = Double(a[3])!
let dev = MTLCreateSystemDefaultDevice()!, q = dev.makeCommandQueue()!
let lib = try! dev.makeLibrary(source: """
#include <metal_stdlib>
using namespace metal;
vertex float4 tri(uint i [[vertex_id]]) { return float4(float(i & 1) * 4 - 1, float(i >> 1) * 4 - 1, 0, 1); }
fragment float4 noise(float4 c [[position]]) { return fract(sin(float4(dot(c.xy, float2(12.9898, 78.233))) + float4(0, 1, 2, 3)) * 43758.5453); }
fragment float4 pass(float4 c [[position]], texture2d<float> t [[texture(0)]]) { return fract(t.read(uint2(c.xy)) * 1.37 + .11); }
""", options: nil)
func pipe(_ f: String) -> MTLRenderPipelineState { let d = MTLRenderPipelineDescriptor(); d.vertexFunction = lib.makeFunction(name: "tri"); d.fragmentFunction = lib.makeFunction(name: f); d.colorAttachments[0].pixelFormat = .rgba16Float; return try! dev.makeRenderPipelineState(descriptor: d) }
let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: 3840, height: 2160, mipmapped: false); d.usage = [.renderTarget, .shaderRead]; d.storageMode = .private
let t = [dev.makeTexture(descriptor: d)!, dev.makeTexture(descriptor: d)!], noise = pipe("noise"), pass = pipe("pass")
func draw(_ b: MTLCommandBuffer, _ p: MTLRenderPipelineState, _ from: Int) { let r = MTLRenderPassDescriptor(); r.colorAttachments[0].texture = t[1 - from]; r.colorAttachments[0].loadAction = .dontCare; r.colorAttachments[0].storeAction = .store
  let e = b.makeRenderCommandEncoder(descriptor: r)!; e.setRenderPipelineState(p); e.setFragmentTexture(t[from], index: 0); e.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3); e.endEncoding() }
let b0 = q.makeCommandBuffer()!; draw(b0, noise, 1); b0.commit(); b0.waitUntilCompleted()
let slots = DispatchSemaphore(value: 3), lock = NSLock(); var gpu: [Double] = [], done: [Double] = [], skipped = 0
let start = CACurrentMediaTime(), total = Int(secs * fps)
for i in 0..<total {
  let due = start + Double(i) / fps, wait = due - CACurrentMediaTime(); if wait > 0 { Thread.sleep(forTimeInterval: wait) }
  if slots.wait(timeout: .now()) == .timedOut { skipped += 1; continue }
  let b = q.makeCommandBuffer()!; for k in 0..<passes { draw(b, pass, k % 2) }
  b.addCompletedHandler { b in lock.lock(); gpu.append((b.gpuEndTime - b.gpuStartTime) * 1000); done.append((b.gpuEndTime - due) * 1000); lock.unlock(); slots.signal() }
  b.commit()
}
for _ in 0..<3 { slots.wait() }
func at(_ v: [Double], _ p: Double) -> Double { let s = v.sorted(); return s.isEmpty ? -1 : s[min(s.count - 1, Int(Double(s.count) * p))] }
let late = done.filter { $0 > 1000 / fps }.count + skipped
print(String(format: "{\"gpu\":%.2f,\"done\":%.2f,\"p99\":%.2f,\"late\":%.4f}", at(gpu, 0.5), at(done, 0.5), at(done, 0.99), Double(late) / Double(total)))
for _ in 0..<3 { slots.signal() }
