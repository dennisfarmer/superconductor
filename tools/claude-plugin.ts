/** Fluxbot's agents, on the Vite server, each with a conversation of its own: POST /claude/ask {chat, brief, text, model, long}, POST
 *  /claude/stop {chat, forget}. `long`: it writes code, which takes minutes. Only this Mac's own page can
 *  use it, as it spends the limits of the account behind the token. */
import type { Plugin } from 'vite';
import { MODELS } from '../src/fluxdesigner/brief.ts';
import { Chat } from './claude-chat.ts';

const LARGEST = 200_000;      // characters
const MOST = 12;              // conversations; the one that was quiet longest is forgotten
const LONG = 600_000;         // ms

export function claude(make = (brief: string) => new Chat(brief)): Plugin {
  return {
    name: 'claude',
    configureServer(server) {
      const chats = new Map<string, Chat>();       // the one used last at the end
      const end = () => { for (const c of chats.values()) c.stop(); chats.clear(); };
      server.httpServer?.once('close', end);
      process.once('exit', end);
      server.middlewares.use('/claude', (req, res) => {
        const answer = (status: number, body: unknown) => { res.statusCode = status; res.setHeader('Content-Type', 'application/json'); res.end(JSON.stringify(body)); };
        void (async () => {
          const { origin, host } = req.headers, from = req.socket.remoteAddress ?? '';
          if (!/^(::1|(::ffff:)?127\.)/.test(from) || (origin && new URL(origin).host !== host)) return answer(403, { error: 'only from FluxDesigner on this computer' });
          if (req.method !== 'POST' || !req.headers['content-type']?.startsWith('application/json')) return answer(405, { error: 'POST JSON' });
          if (req.url !== '/ask' && req.url !== '/stop') return answer(404, { error: 'ask or stop' });
          let data = '';
          for await (const part of req) { data += part; if (data.length > LARGEST) return answer(413, { error: 'That is too long' }); }
          const ask = JSON.parse(data) as { chat?: unknown; brief?: unknown; text?: unknown; model?: unknown; long?: unknown; forget?: unknown };
          if (req.url === '/stop') { const c = chats.get(String(ask.chat)); c?.stop(); if (ask.forget) chats.delete(String(ask.chat)); return answer(200, {}); }
          if (typeof ask.chat !== 'string' || typeof ask.brief !== 'string' || typeof ask.text !== 'string' || !ask.text.trim()) return answer(400, { error: 'needs chat, brief and text' });
          if (typeof ask.model !== 'string' || !MODELS.includes(ask.model)) return answer(400, { error: `the model is one of ${MODELS.join(', ')}` });
          let mine = chats.get(ask.chat);
          // another mode, or an effect that changed since: what Claude was told no longer holds. The page is told that it starts over
          const anew = !mine || mine.brief !== ask.brief;
          if (!mine || anew) { mine?.stop('Another conversation started'); mine = make(ask.brief); }
          chats.delete(ask.chat); chats.set(ask.chat, mine);
          for (const [id, c] of chats) if (chats.size > MOST && c !== mine && !c.busy) { c.stop(); chats.delete(id); }
          try { answer(200, { ...await mine.ask(ask.text, ask.model, ask.long ? LONG : undefined), limits: mine.limits, anew }); }
          catch (e) { answer(502, { error: e instanceof Error ? e.message : String(e), limits: mine.limits }); }       // also when a limit is reached
        })().catch(e => answer(e instanceof SyntaxError ? 400 : 502, { error: e instanceof Error ? e.message : String(e) }));
      });
    },
  };
}
