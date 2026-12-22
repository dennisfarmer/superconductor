/** Every effect, in the order of the number keys and the menu. docs/pages.md describes each. */
import type { Effect } from '../core/effect.ts';
import { aquariumBright } from './aquarium-bright.ts';
import { aquarium } from './aquarium.ts';
import { momentum } from './momentum.ts';

export const EFFECTS: Effect[] = [momentum, aquarium, aquariumBright];
