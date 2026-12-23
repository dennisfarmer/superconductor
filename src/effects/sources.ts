/** Where effects come from: the video each was modelled on, at the moment that was looked at. `y` opens it, and
 *  `make docs` lists it. An effect made after a video, picture or place belongs in here. */
export type Source = { what: string; url?: string; at?: string };

const RHYTHM_X = { what: 'Rhythm X, WGI World Championships 2023: the marbled mat and silk', url: 'https://www.youtube.com/watch?v=bjjwVKMnIRg', at: '4:50' };
const UNDERFOOT_MONITOR = { what: 'Pokemon Ranger: Shadows of Almia: the Underfoot Monitor of the Ranger Union', url: 'https://www.youtube.com/watch?v=PODL3z7ORoI', at: '13:39' };

/** By the effect's name. */
export const SOURCES: Record<string, Source> = {
  'rhythm_x': RHYTHM_X,
  'marbled silk': RHYTHM_X,
  'shifting silk': RHYTHM_X,
  'molten mirror': RHYTHM_X,
  'ranger union': UNDERFOOT_MONITOR,
  'survey map': UNDERFOOT_MONITOR,
  'color tides': UNDERFOOT_MONITOR,
  'territories': UNDERFOOT_MONITOR,
  'sonar map': UNDERFOOT_MONITOR,
  'storm map': UNDERFOOT_MONITOR,
  'ridge map': UNDERFOOT_MONITOR,
  'hex map': UNDERFOOT_MONITOR,
  'reflections': { what: 'the cover of Bishop, "Pattern Recognition and Machine Learning"' },
  'aquarium bright': { what: 'the Frutiger Aero style', url: 'https://www.youtube.com/watch?v=CvDACkw4aGs', at: '0:00' },
};

/** The video at its moment, or null without one. */
export function videoOf(name: string): string | null {
  const s = SOURCES[name];
  if (!s?.url) return null;
  const seconds = (s.at ?? '0').split(':').reduce((sum, part) => sum * 60 + Number(part), 0);
  return `${s.url}&t=${seconds}s`;
}
