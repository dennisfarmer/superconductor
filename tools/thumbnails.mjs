// Takes the overview's pictures: node tools/thumbnails.mjs [URL] [NAME]. The page has to be running (macOS).
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readdirSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { EFFECTS } from '../src/effects/index.ts';
import { thumbnail } from '../src/engine/sets.ts';

const [url = 'http://localhost:9110', only = ''] = process.argv.slice(2), work = mkdtempSync(`${tmpdir()}/thumbs-`);
const names = EFFECTS.map(e => e.name).filter(n => !only || n === only);
if (!names.length) { console.error(`no effect is called "${only}"`); process.exit(1); }
for (const name of names) {
  const shot = `${work}/shot.png`, out = `public${thumbnail(name)}`;
  execFileSync('node', ['tools/screenshot.mjs', `${url}/?effect=${encodeURIComponent(name)}&music=file&clean`, shot, '9'], { stdio: ['ignore', 'ignore', 'inherit'] });
  execFileSync('sips', ['-s', 'format', 'jpeg', '-s', 'formatOptions', '78', '-Z', '640', shot, '--out', out], { stdio: 'ignore' });
  console.log(out);
}
rmSync(work, { recursive: true, force: true });
console.log(`${readdirSync('public/thumbs').length} pictures`);
