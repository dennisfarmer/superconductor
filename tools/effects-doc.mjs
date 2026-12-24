// Writes docs/effects.md from the code: every effect with its picture, roles and sliders.   make docs
import { readFileSync, writeFileSync } from 'node:fs';
import { PAGES } from '../src/effects/index.ts';
import { SOURCES, videoOf } from '../src/effects/sources.ts';
import { thumbnail } from '../src/engine/sets.ts';
import { sentence } from '../src/engine/connections.ts';

const file = {};      // name -> file and its opening comment
for (const line of readFileSync('src/effects/index.ts', 'utf8').matchAll(/import \{ (\w+) \} from '\.\/(.+)\.ts'/g)) {
  const code = readFileSync(`src/effects/${line[2]}.ts`, 'utf8'), effect = (await import(`../src/effects/${line[2]}.ts`))[line[1]];
  const intro = code.match(/^\/\*\*([\s\S]*?)\*\//)?.[1].replace(/\n \* ?/g, '\n').split(/\n\s*\n/)[0].replace(/\s+/g, ' ').trim() ?? '';
  file[effect.name] = { path: `src/effects/${line[2]}.ts`, intro };
}
const unknown = Object.keys(SOURCES).filter(n => !file[n]);
if (unknown.length) throw new Error(`sources.ts names effects that don't exist: ${unknown}`);
const after = name => { const s = SOURCES[name], url = videoOf(name); return s ? `After: ${url ? `[${s.what}, at ${s.at}](${url})` : s.what}.\n\n` : ''; };
let out = '# Every effect\n\nWritten by `make docs` from the code; don\'t edit it by hand.\n';
for (const page of PAGES) {
  out += `\n## ${page.name}${page.extra ? ' (only in the overview, key 9)' : ''}\n`;
  for (const e of page.effects) {
    out += `\n### ${e.name}\n\n![${e.name}](../public${thumbnail(e.name)})\n\n${file[e.name].intro}\n\n${after(e.name)}\`${file[e.name].path}\`, kind \`${e.kind}\`. Circles act as: ${e.roles.join(', ')}.\n\n| Slider | Driven by | What it changes | Default |\n|---|---|---|---|\n`;
    for (const [name, p] of Object.entries(e.params)) out += `| \`${name}\` | ${p.from} | ${p.about} | ${p.value} |\n`;
    if (e.triggers) out += `\nAt a moment:\n\n${Object.entries(e.triggers).map(([name, t]) => `- \`${name}\`, ${t.label}: ${t.about}`).join('\n')}\n`;
    if (e.connections) out += `\nWhat the music does, until it is changed in FluxDesigner (key w):\n\n${[...e.connections.map(c => sentence(e, c)), ...Object.values(e.reactions ?? {}).map(r => `Built in: ${r.about}`)].map(s => `- ${s}`).join('\n')}\n`;
  }
}
writeFileSync('docs/effects.md', out);
console.log(`docs/effects.md: ${PAGES.flatMap(p => p.effects).length} effects`);
