/** Every effect, in collections that belong together. A collection can hold any number; past eight it gets more
 *  pages. Keys 1 to 8 choose, 0 is the next page, 9 shows all. docs/effects.md lists each effect, and
 *  `make thumbnails` takes the pictures for the overview. */
import type { Effect } from '../engine/effect.ts';
import type { Page } from '../engine/sets.ts';
import { aquariumBright } from './aquarium-bright.ts';
import { aquarium } from './aquarium.ts';
import { circuit } from './circuit.ts';
import { colorInk } from './color-ink.ts';
import { constellations } from './constellations.ts';
import { deepInk } from './deep-ink.ts';
import { deepSuminagashi } from './deep-suminagashi.ts';
import { ferrofluid } from './ferrofluid.ts';
import { garden } from './garden.ts';
import { hologram } from './hologram.ts';
import { ink } from './ink.ts';
import { loom } from './loom.ts';
import { matrix } from './matrix.ts';
import { matrixColors } from './matrix-colors.ts';
import { matrixDepth } from './matrix-depth.ts';
import { matrixHex } from './matrix-hex.ts';
import { matrixMusic } from './matrix-music.ts';
import { matrixRunes } from './matrix-runes.ts';
import { matrixShaft } from './matrix-shaft.ts';
import { marbledSilk } from './marbled-silk.ts';
import { moltenMirror } from './molten-mirror.ts';
import { momentum } from './momentum.ts';
import { mycelium } from './mycelium.ts';
import { neonSigns } from './neon-signs.ts';
import { nightCity } from './night-city.ts';
import { objectInk } from './object-ink.ts';
import { rangerUnion } from './ranger-union.ts';
import { reflections } from './reflections.ts';
import { rhythmX } from './rhythm-x.ts';
import { shiftingSilk } from './shifting-silk.ts';
import { singingSand } from './singing-sand.ts';
import { storm } from './storm.ts';
import { colorTides } from './color-tides.ts';
import { hexMap } from './hex-map.ts';
import { ridgeMap } from './ridge-map.ts';
import { sonarMap } from './sonar-map.ts';
import { stormMap } from './storm-map.ts';
import { surveyMap } from './survey-map.ts';
import { territories } from './territories.ts';

export const PAGES: Page<Effect>[] = [
  { name: 'ink', effects: [ink, colorInk, deepInk, objectInk] },
  { name: 'suminagashi', effects: [marbledSilk, shiftingSilk, moltenMirror, reflections, ferrofluid, deepSuminagashi] },
  { name: 'living things', effects: [aquarium, garden, mycelium] },
  { name: 'cyberpunk', effects: [momentum, singingSand, loom, constellations, storm, nightCity] },
  { name: 'matrix', effects: [matrix, matrixColors, matrixDepth, matrixShaft, matrixMusic, matrixRunes, matrixHex] },
  { name: 'neon', effects: [circuit, neonSigns, hologram] },
  { name: 'map table', effects: [surveyMap, colorTides, territories, sonarMap, stormMap, ridgeMap, hexMap] },
  { name: 'extras', effects: [rhythmX, aquariumBright, rangerUnion], extra: true },      // only in the overview
];

export const EFFECTS: Effect[] = PAGES.flatMap(p => p.effects);
