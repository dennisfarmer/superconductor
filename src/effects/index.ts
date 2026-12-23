/** Every effect, in the order of the number keys and the menu. docs/pages.md describes each. */
import type { Effect } from '../core/effect.ts';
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
import { momentum } from './momentum.ts';
import { mycelium } from './mycelium.ts';
import { nightCity } from './night-city.ts';
import { objectInk } from './object-ink.ts';
import { reflections } from './reflections.ts';
import { rhythmX } from './rhythm-x.ts';
import { shiftingSilk } from './shifting-silk.ts';
import { singingSand } from './singing-sand.ts';
import { storm } from './storm.ts';

export const EFFECTS: Effect[] = [
  momentum, aquarium, aquariumBright, singingSand, loom, constellations, ferrofluid, ink, nightCity,
  garden, storm, mycelium, reflections, colorInk, deepInk, marbledSilk, objectInk, rhythmX, shiftingSilk,
];
