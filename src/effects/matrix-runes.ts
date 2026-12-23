/** `matrix` in ice blue runes: the elder futhark and some of its later relatives. */
import { makeMatrix, oneColor } from './matrix.ts';

export const matrixRunes = makeMatrix('matrix runes', {
  symbols: 'ᚠᚢᚦᚨᚱᚲᚷᚹᚺᚾᛁᛃᛇᛈᛉᛊᛏᛒᛖᛗᛚᛜᛞᛟᚪᚫᚣᛡᛠᛝᛥᛤ', font: '"Noto Sans Runic", "Apple Symbols", "Arial Unicode MS", sans-serif', weight: 600, fit: true,
}, oneColor(0.56));
