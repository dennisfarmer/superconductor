/** Small helpers for building FluxDesigner's page. */
type Child = Node | string | null | false;
export function h<K extends keyof HTMLElementTagNameMap>(tag: K, props: Partial<Omit<HTMLElementTagNameMap[K], 'style' | 'dataset'>> & { css?: string } = {}, ...children: Child[]): HTMLElementTagNameMap[K] {
  const { css, ...rest } = props, e = Object.assign(document.createElement(tag), rest);
  if (css) e.style.cssText = css;
  e.append(...children.filter((c): c is Node | string => !!c));
  return e;
}
export const words = (name: string) => name.replace(/[A-Z]/g, c => ` ${c.toLowerCase()}`);
export const short = (x: number) => String(+x.toPrecision(3));
export function setText(e: HTMLElement, text: string) { if (e.textContent !== text) e.textContent = text; }

type Choice = { value: string; label: string; group?: string };
export function choose(choices: Choice[], value: string, set: (value: string) => void, title = ''): HTMLSelectElement {
  const s = h('select', { title }), groups = new Map<string, HTMLElement>();
  for (const c of choices) {
    let into: HTMLElement = s;
    if (c.group) { into = groups.get(c.group) ?? h('optgroup', { label: c.group }); if (!groups.has(c.group)) { groups.set(c.group, into); s.append(into); } }
    into.append(h('option', { value: c.value, textContent: c.label }));
  }
  s.value = value;
  s.onchange = () => { set(s.value); s.blur(); };
  return s;
}
/** A number you can type. Ignores anything that isn't one. */
export function number(value: number, set: (value: number) => void, { min = -Infinity, max = Infinity, step = 0.1, title = '' } = {}): HTMLInputElement {
  const e = h('input', { type: 'number', value: short(value), step: String(step), title });
  if (min > -Infinity) e.min = String(min);
  if (max < Infinity) e.max = String(max);
  const read = () => e.value.trim() === '' || !Number.isFinite(+e.value) ? null : Math.min(max, Math.max(min, +e.value));
  let last = value;
  e.oninput = () => { const v = read(); if (v !== null) set(last = v); };
  e.onchange = () => { e.value = short(read() ?? last); };
  e.onkeydown = k => { if (k.key === 'Enter') e.blur(); };
  return e;
}
export const niceStep = (range: number) => 10 ** Math.floor(Math.log10(Math.max(range, 1e-6) / 50));
/** For what can't be undone: the first click asks, and a second one within 4 s does it. */
export function twice(button: HTMLButtonElement, question: string, run: () => void): HTMLButtonElement {
  const usual = button.textContent;
  let asked = 0;
  button.onclick = () => {
    if (asked) { clearTimeout(asked); asked = 0; run(); return; }
    button.textContent = question;
    asked = window.setTimeout(() => { asked = 0; button.textContent = usual; }, 4000);
  };
  return button;
}
