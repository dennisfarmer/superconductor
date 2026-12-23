/** `matrix` as a red memory dump: only the sixteen hexadecimal digits. */
import { makeMatrix, oneColor } from './matrix.ts';

export const matrixHex = makeMatrix('matrix hex', {
  symbols: '0123456789ABCDEF', font: '"SF Mono", Menlo, monospace', weight: 700,
}, oneColor(0.985));
