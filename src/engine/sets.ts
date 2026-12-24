/** Effects come in named collections of any size. Each fills as many pages of eight as it needs. Keys 1 to 8 choose from the current one, 0 goes to the next, 9 shows all.
 *  An `extra` page is only in the overview: 0 passes it by and its effects have no keys. */
import { LIMIT_MS } from './budget.ts';

export type Page<T> = { name: string; effects: T[]; extra?: boolean };
export const PAGE_SIZE = 8;
/** The pages that 0 goes through. A collection of more than eight becomes "ink 1/2", "ink 2/2" and so on. */
export const withKeys = <T>(collections: Page<T>[]): Page<T>[] => collections.filter(c => !c.extra).flatMap(c => {
  const count = Math.ceil(c.effects.length / PAGE_SIZE);
  return Array.from({ length: count }, (_, i) => ({ name: count > 1 ? `${c.name} ${i + 1}/${count}` : c.name, effects: c.effects.slice(i * PAGE_SIZE, (i + 1) * PAGE_SIZE) }));
});
export const nextPage = (page: number, pages: number) => (page + 1) % pages;
/** The page an effect is on, or `otherwise` for an extra. */
export const pageOf = <T>(pages: Page<T>[], effect: T, otherwise = 0) => { const i = withKeys(pages).findIndex(p => p.effects.includes(effect)); return i < 0 ? otherwise : i; };
/** A name to choose an effect by, with a warning if it was made without a thought for its cost. */
export const labelOf = (e: { name: string; gpuMs?: number }) => (e.gpuMs ?? 0) > LIMIT_MS ? `${e.name} (not optimized yet)` : e.name;
/** A name as a file name. */
export const slug = (name: string) => name.replace(/[^a-z0-9]+/gi, '-');
/** Where an effect's picture for the overview is. */
export const thumbnail = (name: string) => `/thumbs/${slug(name)}.jpg`;
