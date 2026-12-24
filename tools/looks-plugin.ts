/** Lets the page read and save looks as files: looks/EFFECT/NAME.json. Part of the Vite server, so it only exists while
 *  `make` runs. A file changed by an editor (or by Claude) reaches the open page at once, without a reload. */
import { mkdir, readdir, readFile, rename, writeFile } from 'node:fs/promises';
import { join, relative, sep } from 'node:path';
import type { Plugin } from 'vite';
import { slug } from '../src/engine/sets.ts';

const LARGEST = 200_000;      // bytes

export function looks(folder = 'looks'): Plugin {
  return {
    name: 'looks',
    configureServer(server) {
      const root = join(server.config.root, folder);
      server.watcher.add(root);
      const tell = (file: string) => {
        const parts = relative(root, file).split(sep);
        if (parts.length === 2 && parts[1].endsWith('.json')) server.ws.send({ type: 'custom', event: 'looks', data: { effect: parts[0] } });
      };
      for (const event of ['add', 'change', 'unlink'] as const) server.watcher.on(event, tell);

      server.middlewares.use('/looks', (req, res) => {
        const answer = (status: number, body: unknown) => { res.statusCode = status; res.setHeader('Content-Type', 'application/json'); res.end(JSON.stringify(body)); };
        void (async () => {
          // slug() leaves only letters, digits and dashes, so a name can't lead out of the folder
          const [effect, name] = decodeURIComponent((req.url ?? '').split('?')[0]).split('/').filter(Boolean).map(slug);
          if (!effect) return answer(400, { error: 'which effect?' });
          const at = join(root, effect);
          if (req.method === 'GET') {
            const files = (await readdir(at).catch(() => [] as string[])).filter(f => f.endsWith('.json')).sort();
            return answer(200, await Promise.all(files.map(async f => {
              const name = f.slice(0, -5);
              try { return { name, data: JSON.parse(await readFile(join(at, f), 'utf8')) as unknown }; } catch (e) { return { name, error: String(e) }; }
            })));
          }
          if (req.method !== 'POST') return answer(405, { error: 'GET or POST' });
          // another site can't send this type without asking first, which Vite refuses
          if (!req.headers['content-type']?.startsWith('application/json')) return answer(415, { error: 'send JSON' });
          if (!name) return answer(400, { error: 'the look needs a name with letters or digits' });
          let text = '';
          for await (const part of req) { text += part; if (text.length > LARGEST) return answer(413, { error: 'too large' }); }
          const data = JSON.parse(text) as unknown, file = join(at, `${name}.json`);
          await mkdir(at, { recursive: true });
          await writeFile(`${file}.tmp`, `${JSON.stringify(data, null, 2)}\n`);
          await rename(`${file}.tmp`, file);          // never half a file
          answer(200, { name });
        })().catch(e => answer(e instanceof SyntaxError || e instanceof URIError ? 400 : 500, { error: String(e) }));
      });
    },
  };
}
