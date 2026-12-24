/** HDR: the brightest light (cores of lines, sparks, glow) goes beyond the white of the page, on screens that can.
 *  Everything darker is the same as without it. Off unless asked for. */
import type { Param } from './effect.ts';

export const HDR_FORMAT: GPUTextureFormat = 'rgba16float';
export const HDR_PARAMS = {
  peak: { value: 4, min: 1, max: 12,
    from: 'nothing: a fixed setting', about: 'How bright the brightest light gets, in times the white of the page. 1 is the same as without HDR. The screen may stop earlier, above all when it is set bright.' },
} satisfies Record<string, Param>;

/** Whether the screen the page is on shows HDR now. It changes when the window moves to another one. */
export const screenHasHdr = () => matchMedia('(dynamic-range: high)').matches;
