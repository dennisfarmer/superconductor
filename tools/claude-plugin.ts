/** FluxDesigner's text box, on the Vite server: POST /claude/ask {chat, brief, text, model}, POST /claude/stop. Only this Mac's own page can
 *  use it, as it spends the limits of the account behind the token. */
import type { Plugin } from 'vite';
import { MODELS } from '../src/fluxdesigner/brief.ts';
import { Chat } from './claude-chat.ts';

const LARGEST = 100_000;      // characters

export function claude(make = (brief: string) => new Chat(brief)): Plugin {
  return {
    name: 'claude',
    configureServer(server) {
      let chat: Chat | null = null, id = '';
      const end = () => { chat?.stop(); chat = null; };
      server.httpServer?.once('close', end);
      process.once('exit', end);
      server.middlewares.use('/claude', (req, res) => {
        const answer = (status: number, body: unknown) => { res.statusCode = status; res.setHeader('Content-Type', 'application/json'); res.end(JSON.stringify(body)); };
        void (async () => {
          const { origin, host } = req.headers, from = req.socket.remoteAddress ?? '';
          if (!/^(::1|(::ffff:)?127\.)/.test(from) || (origin && new URL(origin).host !== host)) return answer(403, { error: 'only from FluxDesigner on this computer' });
          if (req.method !== 'POST' || !req.headers['content-type']?.startsWith('application/json')) return answer(405, { error: 'POST JSON' });
          if (req.url === '/stop') { chat?.stop(); return answer(200, {}); }
          if (req.url !== '/ask') return answer(404, { error: 'ask or stop' });
          let data = '';
          for await (const part of req) { data += part; if (data.length > LARGEST) return answer(413, { error: 'That is too long' }); }
          const ask = JSON.parse(data) as { chat?: unknown; brief?: unknown; text?: unknown; model?: unknown };
          if (typeof ask.chat !== 'string' || typeof ask.brief !== 'string' || typeof ask.text !== 'string' || !ask.text.trim()) return answer(400, { error: 'needs chat, brief and text' });
          if (typeof ask.model !== 'string' || !MODELS.includes(ask.model)) return answer(400, { error: `the model is one of ${MODELS.join(', ')}` });
          // another conversation, or an effect that changed since: what Claude was told no longer holds
          if (!chat || id !== ask.chat || chat.brief !== ask.brief) { chat?.stop('Another conversation started'); chat = make(ask.brief); id = ask.chat; }
          const mine = chat;
          try { answer(200, { ...await mine.ask(ask.text, ask.model), limits: mine.limits }); }
          catch (e) { answer(502, { error: e instanceof Error ? e.message : String(e), limits: mine.limits }); }       // also when a limit is reached
        })().catch(e => answer(e instanceof SyntaxError ? 400 : 502, { error: e instanceof Error ? e.message : String(e) }));
      });
    },
  };
}
