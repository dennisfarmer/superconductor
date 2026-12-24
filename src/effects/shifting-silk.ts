/** `marbled silk` in which the gold stays gold and its second colour, violet there, never stops changing. */
import type { FluidEffect } from '../engine/effect.ts';
import { marbledSilk, silkWgsl } from './marbled-silk.ts';

const { violet, ...params } = structuredClone(marbledSilk.params);

export const shiftingSilk: FluidEffect = {
  ...marbledSilk,
  name: 'shifting silk',
  params: {
    ...params,
    violet: { ...violet,
      from: 'nothing: a fixed setting', about: 'How much of the changing colour runs through the gold.' },
    colorSpeed: { value: 1, min: 0, max: 8,
      from: 'slow steady change, and chord', about: 'How fast the second colour changes. The gold always stays gold.' },
    colorRange: { value: 1, min: 0, max: 4,
      from: 'nothing: a fixed setting', about: 'How much the second colour differs from place to place. 0 makes it the same everywhere.' },
  },
  wgsl: silkWgsl('shifting'),
};
