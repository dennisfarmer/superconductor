/** Every effect, in pages of up to eight that belong together: keys 1 to 8, 0 for the next page, 9 for all of
 *  them at once. docs/pages.md describes each; `make thumbnails` takes the pictures for the overview. */
import type { Effect } from '../core/effect.ts';
import type { Page } from '../core/sets.ts';
import { aquariumBright } from './aquarium-bright.ts';
import { aquarium } from './aquarium.ts';
import { colorInk } from './color-ink.ts';
import { constellations } from './constellations.ts';
import { deepInk } from './deep-ink.ts';
import { ferrofluid } from './ferrofluid.ts';
import { garden } from './garden.ts';
import { ink } from './ink.ts';
import { loom } from './loom.ts';
import { marbledSilk } from './marbled-silk.ts';
import { moltenMirror } from './molten-mirror.ts';
import { momentum } from './momentum.ts';
import { mycelium } from './mycelium.ts';
import { nightCity } from './night-city.ts';
import { objectInk } from './object-ink.ts';
import { reflections } from './reflections.ts';
import { rhythmX } from './rhythm-x.ts';
import { shiftingSilk } from './shifting-silk.ts';
import { singingSand } from './singing-sand.ts';
import { storm } from './storm.ts';

export const PAGES: Page<Effect>[] = [
  { name: 'ink', effects: [ink, colorInk, deepInk, objectInk] },
  { name: 'silk and water', effects: [marbledSilk, shiftingSilk, moltenMirror, reflections, ferrofluid] },
  { name: 'living things', effects: [aquarium, garden, mycelium] },
  { name: 'cyberpunk', effects: [momentum, singingSand, loom, constellations, storm, nightCity] },
  { name: 'extras', effects: [rhythmX, aquariumBright], extra: true },      // only in the overview
];

export const EFFECTS: Effect[] = PAGES.flatMap(p => p.effects);
