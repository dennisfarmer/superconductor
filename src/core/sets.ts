/** Effects come in sets of nine, for the keys 1 to 9. 0 goes to the next set. */
export const SET = 9;
export const setCount = (total: number) => Math.max(1, Math.ceil(total / SET));
export const nextSet = (set: number, total: number) => (set + 1) % setCount(total);
export const setOf = (index: number) => Math.floor(Math.max(0, index) / SET);
/** The effects of one set, each with its key. */
export const inSet = <T>(all: T[], set: number) => all.slice(set * SET, (set + 1) * SET).map((item, i) => ({ item, key: String(i + 1) }));
