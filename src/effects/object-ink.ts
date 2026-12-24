/** `deep ink` in which every object drips a colour of its own. An object's hue is chosen when it arrives, as
 *  far as possible from those already there, and stays (engine/objects.ts). All hues turn together, slowly,
 *  so the colours keep shifting while no two objects ever share one. */
import type { FluidEffect } from '../engine/effect.ts';
import { deepInk, deepInkWgsl } from './deep-ink.ts';

const { recolor: _, ...params } = structuredClone(deepInk.params);

export const objectInk: FluidEffect = {
  ...deepInk,
  name: 'object ink',
  inside: { times: 1, add: 12 },
  params: {
    ...params,
    colorSpeed: { value: 1, min: 0, max: 6,
      from: 'slow steady turn, and chord', about: 'How fast all colours shift together. Each object always keeps a colour different from the others.' },
    colorRange: { ...params.colorRange,
      from: 'nothing: a fixed setting', about: "How far colours stray along a thread from their object's own." },
    edgeCalm: { ...params.edgeCalm, value: 0.6,
      from: 'nearest circles', about: 'How much colours near the edges settle on that of the nearest circle. For the LEDs.' },
  },
  wgsl: deepInkWgsl('object'),
};
