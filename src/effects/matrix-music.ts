/** `matrix` written in music: notes, rests, clefs, accidentals and dynamics, in amber. */
import { makeMatrix, oneColor } from './matrix.ts';

export const matrixMusic = makeMatrix('matrix music', {
  symbols: '♩♪♫♬♭♮♯𝄞𝄢𝄡𝄐𝄽𝄾𝄿𝄻𝅝𝅗𝅥𝄪𝆑𝆏𝆐𝄆𝄇𝄋𝄌', font: '"Noto Music", "Bravura Text", "Apple Symbols", "Arial Unicode MS", serif', weight: 400, fit: true,
}, oneColor(0.09));
