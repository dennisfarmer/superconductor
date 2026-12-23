/** Effects come in named pages. Keys 1 to 8 choose from the current one, 0 goes to the next, 9 shows all.
 *  An `extra` page is only in the overview: 0 passes it by and its effects have no keys. */
export type Page<T> = { name: string; effects: T[]; extra?: boolean };
export const PAGE_SIZE = 8;
/** The pages that have keys. */
export const withKeys = <T>(pages: Page<T>[]) => pages.filter(p => !p.extra);
export const nextPage = (page: number, pages: number) => (page + 1) % pages;
/** The page an effect is on, or `otherwise` for an extra. */
export const pageOf = <T>(pages: Page<T>[], effect: T, otherwise = 0) => { const i = withKeys(pages).findIndex(p => p.effects.includes(effect)); return i < 0 ? otherwise : i; };
/** Where an effect's picture for the overview is. */
export const thumbnail = (name: string) => `/thumbs/${name.replace(/[^a-z0-9]+/gi, '-')}.jpg`;
