/** Keeps an effect inside the GPU time the music model can spare (README, Target hardware).
 *  The particle count drops above LIMIT and only comes back below TARGET. The gap matters: a
 *  lightly loaded GPU lowers its clock, so its times go up, and a single threshold would keep
 *  cutting an effect that is already cheap. */
export const TARGET_MS = 4;
export const LIMIT_MS = 6;

export function nextCount(active: number, full: number, gpuMs: number): number {
  if (gpuMs > LIMIT_MS) return Math.max(full * 0.2, active * 0.85);
  if (gpuMs > 0 && gpuMs < TARGET_MS) return Math.min(full, active * 1.05);
  return active;
}

/** The quality to go to when more effects start running, instead of finding out from slow frames: every
 *  effect is assumed to cost as much as those before it. */
export function makeRoom(quality: number, gpuMs: number, before: number, after: number): number {
  const expected = before ? gpuMs * after / before : 0;
  return expected > LIMIT_MS ? Math.max(0.2, quality * LIMIT_MS / expected) : quality;
}
