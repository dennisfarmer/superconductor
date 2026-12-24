/** One conversation with Claude Code, for FluxDesigner's text box. The `claude` process stays open between messages, so
 *  they share their context and the server-side cache; if it stops, the next message resumes the same session.
 *
 *  It only ever uses the token in ~/.config/superconductor/ai-music-lab-claude-token (from `claude setup-token`), never the login or the API
 *  keys of whoever runs this: it gets a clean environment and a config folder of its own. It has no tools, so it can only answer. */
import { spawn } from 'node:child_process';
import type { ChildProcess } from 'node:child_process';
import { mkdirSync, readFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { join } from 'node:path';
import { createInterface } from 'node:readline';
import type { Limit, Limits } from '../src/fluxdesigner/usage.ts';

export type Answer = { text: string; /** Tokens. */ fresh: number; cached: number; written: number; ms: number };
type Window = { utilization?: number; resetsAt?: number };
type Result = { rate_limit_info?: { unifiedWindows?: { five_hour?: Window; seven_day?: Window } }; type?: string; subtype?: string; session_id?: string; is_error?: boolean; result?: string; errors?: string[]; duration_ms?: number;
  usage?: { input_tokens?: number; cache_creation_input_tokens?: number; cache_read_input_tokens?: number; output_tokens?: number } };
export type Setup = { folder: string; command: string[]; patience: number; idle: number };

export const usual = (): Setup => ({ folder: join(homedir(), '.config', 'superconductor'), command: ['claude'], patience: 120_000, idle: 600_000 });

export class Chat {
  readonly brief: string;
  /** How much of the account's limits is used, as of the last answer. */
  limits: Limits | null = null;
  private setup: Setup;
  private child: ChildProcess | null = null;
  private session = '';
  private model = '';
  private pending: { done: (a: Answer) => void; fail: (e: Error) => void; timer: NodeJS.Timeout } | null = null;
  private rest: NodeJS.Timeout | undefined;
  private token = '';
  private complaint = '';

  /** `brief`: the instructions, which stay the same for the whole conversation. */
  constructor(brief: string, setup: Setup = usual()) { this.brief = brief; this.setup = setup; }

  get busy() { return !!this.pending; }

  /** Another `model` than last time goes on with the same conversation. */
  ask(text: string, model: string, patience = this.setup.patience): Promise<Answer> {
    if (this.pending) return Promise.reject(new Error('Claude is still answering'));
    if (model !== this.model) { this.stop(); this.model = model; }       // it is chosen when the process starts
    clearTimeout(this.rest);
    return new Promise((done, fail) => {
      try {
        const child = this.child ?? this.start();
        this.pending = { done, fail, timer: setTimeout(() => this.stop('Claude took too long. Try again'), patience) };
        child.stdin!.write(`${JSON.stringify({ type: 'user', message: { role: 'user', content: text }, parent_tool_use_id: null })}\n`);
      } catch (e) { fail(e as Error); }
    });
  }

  /** Ends the process. The conversation can go on: the next message resumes it. */
  stop(why = 'Stopped') {
    clearTimeout(this.rest);
    const child = this.child;
    this.child = null;
    this.settle(p => p.fail(new Error(why)));
    child?.kill();
  }

  private settle(how: (p: NonNullable<Chat['pending']>) => void) {
    const p = this.pending;
    if (!p) return;
    clearTimeout(p.timer); this.pending = null; how(p);
  }

  private start(): ChildProcess {
    const { folder, command } = this.setup, own = join(folder, 'claude');
    try { this.token = readFileSync(join(folder, 'ai-music-lab-claude-token'), 'utf8').trim(); } catch { this.token = ''; }
    if (!this.token) throw new Error(`There is no Claude token in ${join(folder, 'ai-music-lab-claude-token')}. Make one with: claude setup-token`);
    mkdirSync(own, { recursive: true, mode: 0o700 });
    // only what a program needs to run. No ANTHROPIC_API_KEY, which would win from the token and cost money
    const env: NodeJS.ProcessEnv = Object.fromEntries(['HOME', 'USER', 'PATH', 'TMPDIR', 'LANG', 'SystemRoot', 'USERPROFILE', 'APPDATA', 'TEMP'].flatMap(k => process.env[k] ? [[k, process.env[k]]] : []));
    Object.assign(env, { CLAUDE_CONFIG_DIR: own, CLAUDE_CODE_OAUTH_TOKEN: this.token });
    const child = spawn(command[0], [...command.slice(1), '-p', '--input-format', 'stream-json', '--output-format', 'stream-json', '--verbose', '--model', this.model,
      '--tools', '', '--setting-sources', '', '--strict-mcp-config', '--system-prompt', this.brief, ...(this.session ? ['--resume', this.session] : [])], { cwd: own, env, stdio: ['pipe', 'pipe', 'pipe'] });
    this.child = child; this.complaint = '';
    child.stderr!.on('data', d => { this.complaint = (this.complaint + String(d)).slice(-600); });
    child.stdin!.on('error', () => { /* it stopped; `exit` tells */ });
    createInterface({ input: child.stdout! }).on('line', line => {
      if (this.child !== child) return;
      let m: Result;
      try { m = JSON.parse(line) as Result; } catch { return; }
      if (m.session_id) this.session = m.session_id;
      const w = m.rate_limit_info?.unifiedWindows, limit = (x?: Window): Limit | null => typeof x?.utilization === 'number' && typeof x.resetsAt === 'number' ? { used: x.utilization, resets: x.resetsAt } : null;
      if (w) this.limits = { fiveHour: limit(w.five_hour) ?? this.limits?.fiveHour ?? null, week: limit(w.seven_day) ?? this.limits?.week ?? null, at: Date.now() };
      if (m.type !== 'result') return;
      const u = m.usage ?? {};
      this.rest = setTimeout(() => this.stop(), this.setup.idle); this.rest.unref();
      this.settle(p => m.is_error || typeof m.result !== 'string' ? p.fail(new Error(this.clean(m.result || m.errors?.join('; ') || m.subtype || 'Claude gave no answer')))
        : p.done({ text: m.result, fresh: u.input_tokens ?? 0, cached: u.cache_read_input_tokens ?? 0, written: u.output_tokens ?? 0, ms: m.duration_ms ?? 0, ...(u.cache_creation_input_tokens ? { fresh: (u.input_tokens ?? 0) + u.cache_creation_input_tokens } : {}) }));
    });
    const gone = (why: string) => { if (this.child !== child) return; this.child = null; this.settle(p => p.fail(new Error(this.clean(why)))); };
    child.on('error', e => gone((e as NodeJS.ErrnoException).code === 'ENOENT' ? 'The claude command is not installed here' : e.message));
    child.on('close', code => gone(`Claude stopped (${code}). ${this.complaint}`));
    return child;
  }

  private clean(text: string) { return text.replaceAll(this.token, '[token]').replace(/sk-ant-[\w-]+/g, '[token]').trim(); }
}
