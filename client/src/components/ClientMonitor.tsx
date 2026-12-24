// "To client": what the SuperConductor client is working from right now, lane by lane,
// and every message that got it there, with its reason and its exact body. Read from the
// engine's ledger (GET /sent, composer/ledger.py), which records each request as it is
// posted; nothing here is worked out from the page's own state.

import { useEffect, useRef, useState } from "react";

interface NoteStep {
  frames: number;
  default: number;
  pitches: Record<string, number>;
}
interface DrumStep {
  frames: number;
  first: number;
  rest: number;
}
interface Lane<S> {
  loop: boolean;
  steps: S[];
}
interface Now<T> {
  n: number;
  t: number;
  value: T;
}
interface Entry {
  n: number;
  t: number;
  path: string;
  body: unknown;
  summary: string;
  why: string[];
  ok: boolean;
  error: string;
}
interface Sent {
  last: number;
  entries: Entry[];
  now: {
    prompts?: Now<{ path: string; weights: Record<string, number>; ready: string[] }>;
    notes?: Now<Lane<NoteStep> | null>;
    drums?: Now<Lane<DrumStep> | null>;
    controls?: Now<{ temperature?: number; top_k?: number; cfg_scales?: Record<string, number> }>;
  };
}

const FPS = 25;
const KEEP = 200;
const NAMES = ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"];

export function note_name(midi: number): string {
  return NAMES[midi % 12] + String(Math.floor(midi / 12) - 1);
}

function length_of(steps: { frames: number }[]): number {
  return steps.reduce((n, s) => n + s.frames, 0);
}

/** Notes over drums on one time axis: the pattern as it was sent. */
function Roll({ notes, drums }: { notes?: Now<Lane<NoteStep> | null>; drums?: Now<Lane<DrumStep> | null> }) {
  const n_lane = notes?.value ?? null;
  const d_lane = drums?.value ?? null;
  const total = Math.max(n_lane ? length_of(n_lane.steps) : 0, d_lane ? length_of(d_lane.steps) : 0);
  if (total === 0) return null;
  const bars: { x: number; w: number; p: number; v: number }[] = [];
  let lo = 127;
  let hi = 0;
  if (n_lane) {
    let x = 0;
    for (const s of n_lane.steps) {
      for (const [key, v] of Object.entries(s.pitches)) {
        const p = Number(key);
        if (v === 0) continue;
        bars.push({ x, w: s.frames, p, v });
        lo = Math.min(lo, p);
        hi = Math.max(hi, p);
      }
      x += s.frames;
    }
  }
  if (bars.length === 0) {
    lo = 48;
    hi = 72;
  }
  const span = hi - lo + 1;
  const H = 96;
  const row = H / span;
  let dx = 0;
  const hits = (d_lane ? d_lane.steps : []).map((s) => {
    const at = { x: dx, w: s.frames, first: s.first, rest: s.rest };
    dx += s.frames;
    return at;
  });
  const sent = notes ?? drums!;
  const looping = (n_lane ?? d_lane)!.loop;
  return (
    <div className="cm-roll">
      <span className="cm-roll-hi">{note_name(hi)}</span>
      <span className="cm-roll-lo">{note_name(lo)}</span>
      <div className="cm-roll-plot">
        <svg viewBox={`0 0 ${total} ${H + 18}`} preserveAspectRatio="none" role="img" aria-label="The notes and drum hits last sent">
          {bars.map((b, i) => (
            <rect
              key={i}
              className={b.v === -1 ? "cm-may" : "cm-on"}
              x={b.x}
              y={(hi - b.p) * row}
              width={b.w}
              height={Math.max(row * 0.86, 1)}
            />
          ))}
          {bars
            .filter((b) => b.v === 2)
            .map((b, i) => (
              <rect key={"a" + String(i)} className="cm-attack" x={b.x} y={(hi - b.p) * row} width={Math.max(1, total / 260)} height={Math.max(row * 0.86, 1)} />
            ))}
          {hits.map((h, i) => (
            <g key={"d" + String(i)}>
              {(h.rest === -1 || h.first === -1) && <rect className="cm-may" x={h.x} y={H + 6} width={h.w} height={12} />}
              {h.first === 1 && <rect className="cm-hit" x={h.x} y={H + 6} width={Math.max(1, total / 200)} height={12} />}
            </g>
          ))}
        </svg>
        {looping && (
          <i
            key={sent.n}
            className="cm-head"
            style={{ animationDuration: `${total / FPS}s`, animationDelay: `-${Math.max(0, Date.now() / 1000 - sent.t) % (total / FPS)}s` }}
          />
        )}
      </div>
    </div>
  );
}

function clock(t: number): string {
  const d = new Date(t * 1000);
  return d.toLocaleTimeString([], { hour12: false }) + "." + String(d.getMilliseconds()).padStart(3, "0").slice(0, 1);
}

/** The log's rows, newest first. The steps of one fade are one row, with every body inside. */
function rows_of(log: Entry[]): Entry[][] {
  const rows: Entry[][] = [];
  const fade = (e: Entry) => e.ok && e.why.length > 0 && e.why.every((w) => w.endsWith(" fading"));
  for (const e of log) {
    const row = rows[rows.length - 1];
    if (row && fade(e) && fade(row[0]) && row[0].path === e.path && row[0].why.join() === e.why.join() && e.t - row[row.length - 1].t < 1) row.push(e);
    else rows.push([e]);
  }
  return rows.reverse();
}

export interface ClientMonitorProps {
  engineUrl: string;
  engineOk: boolean;
  status: any; // the engine's /status
  camera: any; // client_midi GET /input: the prompts the camera page sends, or null
}

export function ClientMonitor({ engineUrl, engineOk, status, camera }: ClientMonitorProps) {
  const [now, setNow] = useState<Sent["now"]>({});
  const [log, setLog] = useState<Entry[]>([]);
  const [open, setOpen] = useState<number | null>(null);
  const after = useRef(0);

  useEffect(() => {
    if (!engineUrl || !engineOk) return;
    let live = true;
    let timer: ReturnType<typeof setTimeout>;
    after.current = 0;
    async function poll() {
      try {
        const sent: Sent = await (await fetch(`${engineUrl}/sent?after=${after.current}`)).json();
        if (!live) return;
        if (sent.last < after.current) {
          after.current = 0; // the engine restarted: its count began again
          setLog([]);
        } else {
          after.current = sent.last;
          if (sent.entries.length > 0) {
            // an entry already listed (a poll that overlapped) is not listed twice
            setLog((old) => {
              const first = sent.entries[0].n;
              return [...old.filter((e) => e.n < first), ...sent.entries].slice(-KEEP);
            });
          }
        }
        setNow(sent.now);
      } catch {
        // the engine is away: the status pill says so
      }
      if (live) timer = setTimeout(poll, 300);
    }
    poll();
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [engineUrl, engineOk]);

  const sink = Boolean(status && status.sink);
  const mix = status?.composer?.mix ?? { prompts: [], others: 1, sources: {} };
  const weights = now.prompts?.value.weights ?? {};
  const top = Math.max(1, ...Object.values(weights));
  const controls = now.controls?.value;
  const flat: [string, number][] = controls
    ? [
        ...Object.entries(controls.cfg_scales ?? {}).map(([k, v]): [string, number] => [k, v]),
        ...(["temperature", "top_k"] as const).filter((k) => controls[k] != null).map((k): [string, number] => [k, controls[k] as number]),
      ]
    : [];
  const from_camera = (camera?.rows ?? []).filter((r: any) => r.source !== "composer" && r.source !== "atlas");
  const adding = sink && now.prompts?.value.path === "/prompts";

  function sources_of(text: string): string {
    const own = mix.prompts.filter((p: any) => p.text === text && p.weight > 0).map((p: any) => p.source);
    if (text === "drums" && (status?.settings?.drum_prompt ?? 0) > 0) own.push("Drums page");
    return own.join(" + ");
  }

  function lane_note(lane: "notes" | "drums"): string {
    const cue = mix.sources[lane + "_lane"];
    if (!(lane in now)) return "not sent";
    if (now[lane]!.value == null) return "released: the model chooses";
    return cue ? "cue: " + cue : lane === "notes" ? "Harmony page" : "Drums page";
  }

  return (
    <section className="cm" aria-label="What is sent to the client">
      <div className="cm-title">
        <span className={"dot " + (engineOk && (!sink || status.connected) ? "on" : "off")}></span>
        <h2>{sink || !engineOk ? "To client" : "To Magenta"}</h2>
        <span className="cm-where">
          {!engineOk
            ? "engine offline"
            : !sink
              ? "local mode: prompts and controls only"
              : status.connected
                ? `${status.client_midi} · heard about ${(status.sync.lead_ms / 1000).toFixed(1)} s later`
                : `no client at ${status.client_midi}`}
        </span>
      </div>

      <div className="cm-lane">
        <h3>
          Prompts<span>{adding ? "added to the camera's" : sink && now.prompts ? "the whole recipe" : ""}</span>
        </h3>
        {Object.keys(weights).length === 0 && <p className="cm-none">None sent.</p>}
        {Object.entries(weights).map(([text, w]) => (
          <div className="cm-prompt" key={text}>
            <span className="cm-text">{text}</span>
            <span className="cm-src">{sources_of(text)}</span>
            <span className="cm-num">{w.toFixed(2)}</span>
            <span className="cm-bar">
              <i style={{ width: `${(100 * w) / top}%` }}></i>
            </span>
          </div>
        ))}
        {(now.prompts?.value.ready.length ?? 0) > 0 && (
          <p className="cm-camera" title="Sent at a weight too small to hear, so the server embeds them now. Otherwise the music would stop for about a second the first time their cue plays.">
            Kept ready for their cues: {now.prompts!.value.ready.join(", ")}
          </p>
        )}
        {adding && Object.keys(weights).length > 0 && status.connected && (
          <p className={from_camera.length > 0 ? "cm-camera" : "cm-camera warn"}>
            {from_camera.length > 0
              ? "The camera page adds: " + from_camera.map((r: any) => `${r.prompt} ${Number(r.value).toFixed(2)}`).join(", ")
              : "The camera page passes these on to the model, and it hasn't reported any prompts. If it isn't running, send them as the whole recipe instead."}
          </p>
        )}
      </div>

      {sink && (
        <div className="cm-lane">
          <h3>
            Notes<span>{lane_note("notes")}</span>
          </h3>
          <Roll notes={now.notes} drums={now.drums} />
          <h3 className="cm-under">
            Drums<span>{lane_note("drums")}</span>
          </h3>
        </div>
      )}

      <div className="cm-lane">
        <h3>Controls</h3>
        {flat.length === 0 && <p className="cm-none">{sink ? "None sent." : "The controls row, with no cue changing it."}</p>}
        <dl className="cm-controls">
          {flat.map(([k, v]) => (
            <div key={k} className={mix.sources[k] ? "cued" : ""} title={mix.sources[k] ? "cue: " + mix.sources[k] : "controls row"}>
              <dt>{k}</dt>
              <dd>{Math.round(v * 100) / 100}</dd>
            </div>
          ))}
        </dl>
      </div>

      <div className="cm-lane cm-log">
        <h3>
          Messages<span>newest first; click one for the exact body</span>
        </h3>
        {log.length === 0 && <p className="cm-none">Nothing sent yet.</p>}
        <ol>
          {rows_of(log).map((row) => {
            const e = row[row.length - 1];
            const id = row[0].n;
            return (
              <li key={id} className={e.ok ? "" : "failed"}>
                <button aria-expanded={open === id} onClick={() => setOpen(open === id ? null : id)}>
                  <time>{clock(e.t)}</time>
                  <code>{e.path}</code>
                  <b>{e.why.join(", ") + (row.length > 1 ? `, ${row.length} messages` : "")}</b>
                  <span>{e.ok ? e.summary : `not taken (${e.error}): ${e.summary}`}</span>
                </button>
                {open === id && <pre>{row.map((x) => JSON.stringify(x.body, null, 1)).join("\n")}</pre>}
              </li>
            );
          })}
        </ol>
      </div>
    </section>
  );
}
