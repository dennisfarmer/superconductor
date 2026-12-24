// Stands in for the claude command in tests: remembers its messages, and repeats what it was started with.
import { createInterface } from 'node:readline';
const args = process.argv.slice(2), at = args.indexOf('--resume'), session = at < 0 ? `s${process.pid}` : args[at + 1], seen = [];
const say = m => console.log(JSON.stringify({ session_id: session, ...m }));
createInterface({ input: process.stdin }).on('line', line => {
  const text = JSON.parse(line).message.content;
  seen.push(text);
  if (text === 'die') { console.error(`broken ${process.env.CLAUDE_CODE_OAUTH_TOKEN}`); process.exit(3); }
  if (text === 'hang') return;
  say({ type: 'rate_limit_event', rate_limit_info: { status: 'allowed', unifiedWindows: { five_hour: { utilization: 0.13, resetsAt: 1798092000 }, ...(seen.length > 1 ? {} : { seven_day: { utilization: 0.05, resetsAt: 1798423200 } }) } } });
  if (text === 'refuse') return say({ type: 'result', subtype: 'success', is_error: true, result: `limit reached for ${process.env.CLAUDE_CODE_OAUTH_TOKEN}` });
  say({ type: 'system', subtype: 'init' });
  say({ type: 'result', subtype: 'success', is_error: false, duration_ms: 5, usage: { input_tokens: 2, cache_creation_input_tokens: 10, cache_read_input_tokens: 100, output_tokens: 7 },
    result: JSON.stringify({ pid: process.pid, resumed: at >= 0 ? session : null, seen, args, env: Object.keys(process.env), config: process.env.CLAUDE_CONFIG_DIR }) });
});
