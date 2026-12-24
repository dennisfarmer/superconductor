// The Composer page (the home page): what always plays, and the cues that events
// start. "When the piano is touched, high piano for 4 bars" is one cue. It is all
// saved by the app server (data/composer.json) and played by the engine on its beat
// clock (composer/player.py), so a cue comes in on a bar line wherever it was started.
// Beside it, ClientMonitor shows what that sends.

import { useEffect, useRef, useState } from "react";
import type { ReactNode } from "react";
import { getComposer, setComposer } from "../api";
import type { Composer, Cue, Prompt } from "../api";
import { ClientMonitor, note_name } from "./ClientMonitor";
import type { ClientMonitorProps } from "./ClientMonitor";

const RANGES: [string, number, number][] = [
  ["low", 36, 55],
  ["middle", 55, 76],
  ["high", 72, 96],
  ["very high", 84, 108],
];
const CONTROLS: { key: "musiccoca" | "notes" | "drums" | "temperature"; label: string; min: number; max: number; step: number }[] = [
  { key: "musiccoca", label: "follow prompts", min: -1, max: 7, step: 0.2 },
  { key: "notes", label: "follow notes", min: -1, max: 7, step: 0.2 },
  { key: "drums", label: "follow drums", min: -1, max: 7, step: 1 },
  { key: "temperature", label: "temperature", min: 0.1, max: 3, step: 0.05 },
];
const NOTES_PLAY: [string, string][] = [
  ["keep", "as in the top bar"],
  ["block", "block chords"],
  ["arpeggio", "arpeggio"],
  ["improvise", "improvise on the chord"],
  ["free", "the model chooses"],
  ["silent", "no notes"],
];
const DRUMS_PLAY: [string, string][] = [
  ["keep", "as on the Drums page"],
  ["grid", "the Drums page's grid"],
  ["free", "the model chooses"],
  ["silent", "no drums"],
];

/** A text field that commits when you leave it or press Enter, so half-typed prompts are never sent. */
function Text({ value, onCommit, label, className = "", placeholder }: { value: string; onCommit: (v: string) => void; label: string; className?: string; placeholder?: string }) {
  return (
    <input
      key={value}
      className={"cp-in " + className}
      aria-label={label}
      placeholder={placeholder}
      defaultValue={value}
      onBlur={(e) => {
        if (e.target.value.trim() !== value) onCommit(e.target.value.trim());
      }}
      onKeyDown={(e) => {
        if (e.key === "Enter") e.currentTarget.blur();
      }}
    />
  );
}

/** A number field; out-of-range values are brought into range. Empty gives null where allowed. */
function Num({ value, onCommit, label, min, max, step = 1, empty }: { value: number | null; onCommit: (v: number | null) => void; label: string; min: number; max: number; step?: number; empty?: string }) {
  return (
    <input
      key={String(value)}
      className="cp-in cp-num"
      type="number"
      aria-label={label}
      min={min}
      max={max}
      step={step}
      placeholder={empty}
      defaultValue={value == null ? "" : String(value)}
      onBlur={(e) => {
        const raw = e.target.value;
        if (raw === "") {
          if (empty != null && value != null) onCommit(null);
          else e.target.value = value == null ? "" : String(value);
          return;
        }
        const v = Math.min(max, Math.max(min, Math.round(Number(raw) / step) * step));
        const r = Math.round(v * 100) / 100;
        e.target.value = String(r);
        if (r !== value) onCommit(r);
      }}
      onKeyDown={(e) => {
        if (e.key === "Enter") e.currentTarget.blur();
      }}
    />
  );
}

/** A slider that commits when let go. */
function Slider({ value, max, onCommit, label, show }: { value: number; max: number; onCommit: (v: number) => void; label: string; show: (v: number) => string }) {
  const [drag, setDrag] = useState<number | null>(null);
  function done() {
    if (drag != null && drag !== value) onCommit(drag);
    setDrag(null);
  }
  return (
    <span className="cp-slider">
      <input type="range" aria-label={label} min={0} max={max} step={0.05} value={drag ?? value} onChange={(e) => setDrag(Number(e.target.value))} onPointerUp={done} onKeyUp={done} onBlur={done} />
      <span className="cp-val">{show(drag ?? value)}</span>
    </span>
  );
}

function Pick({ value, options, onPick, label }: { value: string; options: [string, string][]; onPick: (v: string) => void; label: string }) {
  return (
    <select className="tb-select" aria-label={label} value={value} onChange={(e) => onPick(e.target.value)}>
      {options.map(([v, t]) => (
        <option key={v} value={v}>
          {t}
        </option>
      ))}
    </select>
  );
}

function Prompts({ list, onChange, add }: { list: Prompt[]; onChange: (p: Prompt[]) => void; add: string }) {
  const [adding, setAdding] = useState(false);
  return (
    <div className="cp-prompts">
      {list.map((p, i) => (
        <div className="cp-prompt" key={i}>
          <Text className="wide" label="Prompt" value={p.text} onCommit={(text) => onChange(text ? list.map((q, j) => (j === i ? { ...q, text } : q)) : list.filter((_, j) => j !== i))} />
          <Slider label={"Weight of " + p.text} value={p.weight ?? 1} max={2} show={(v) => v.toFixed(2)} onCommit={(weight) => onChange(list.map((q, j) => (j === i ? { ...q, weight } : q)))} />
          <button className="layer-x" aria-label={"Remove " + p.text} onClick={() => onChange(list.filter((_, j) => j !== i))}>
            ✕
          </button>
        </div>
      ))}
      {adding ? (
        <input
          className="cp-in wide"
          autoFocus
          aria-label="New prompt"
          placeholder="describe a sound, e.g. bright solo piano"
          onBlur={(e) => {
            const text = e.target.value.trim();
            if (text) onChange([...list, { text, weight: 1 }]);
            setAdding(false);
          }}
          onKeyDown={(e) => {
            if (e.key === "Enter") e.currentTarget.blur();
          }}
        />
      ) : (
        <button className="btn ghost cp-add" onClick={() => setAdding(true)}>
          + {add}
        </button>
      )}
    </div>
  );
}

function Row({ name, children }: { name: string; children: ReactNode }) {
  return (
    <div className="cp-row">
      <span className="cp-label">{name}</span>
      <div className="cp-fields">{children}</div>
    </div>
  );
}

/** One short line: what the cue changes. */
function gist(c: Cue): string {
  const out = (c.prompts ?? []).map((p) => p.text);
  const play = c.notes?.play ?? "keep";
  if (play !== "keep") out.push(NOTES_PLAY.find((n) => n[0] === play)![1]);
  if (c.notes?.low != null && c.notes.high != null) out.push(`${note_name(c.notes.low)}–${note_name(c.notes.high)}`);
  if (c.drums?.play && c.drums.play !== "keep") out.push("drums: " + DRUMS_PLAY.find((d) => d[0] === c.drums!.play)![1]);
  for (const k of CONTROLS) if (c.controls?.[k.key] != null) out.push(`${k.label} ${c.controls[k.key]}`);
  return out.join(" · ") || "changes nothing yet";
}

/** The cue's length as cells, one per bar, filling while it plays. */
function Bars({ cue, playing, armed }: { cue: Cue; playing: any; armed: any }) {
  const beats: number | null = playing ? playing.beats : (cue.bars ?? 4) * 4 || null;
  if (beats == null) {
    return <span className={"cp-bars open" + (playing ? " on" : "")}>{playing ? `bar ${Math.floor(playing.beats_in / 4) + 1}` : "until stopped"}</span>;
  }
  const n = Math.min(32, Math.ceil(beats / 4));
  const per = beats / n;
  return (
    <span className={"cp-bars" + (armed ? " armed" : "")} title={`${beats / 4} bars`}>
      {Array.from({ length: n }, (_, i) => (
        <i key={i}>
          <b style={{ width: playing ? `${100 * Math.min(1, Math.max(0, (playing.beats_in - i * per) / per))}%` : 0 }}></b>
        </i>
      ))}
    </span>
  );
}

function new_id(cues: Cue[]): string {
  let n = cues.length + 1;
  while (cues.some((c) => c.id === `cue-${n}`)) n += 1;
  return `cue-${n}`;
}

export function ComposerPage(props: ClientMonitorProps) {
  const { engineUrl, engineOk, status } = props;
  const [doc, setDoc] = useState<Composer | null>(null);
  const [error, setError] = useState("");
  const [open, setOpen] = useState("");
  const [event, setEvent] = useState("");
  // saves go one after another, so an older one can't land last
  const saving = useRef<Promise<unknown>>(Promise.resolve());

  useEffect(() => {
    getComposer()
      .then(setDoc)
      .catch((e) => setError(String(e)));
  }, []);

  if (doc == null) {
    return (
      <div className="cp-page">
        <main className="cp-main">
          <p className={error ? "err" : "empty"}>{error || "Loading…"}</p>
        </main>
      </div>
    );
  }
  const cues = doc.cues ?? [];
  const view = status?.composer;
  const events = [...new Set(cues.flatMap((c) => c.on ?? []))].sort();
  const heard: { n: number; name: string; did: string[] }[] = [...(view?.events ?? [])].reverse();

  function change(next: Composer) {
    setDoc(next);
    saving.current = saving.current.then(async () => {
      try {
        await setComposer(next);
        setError("");
      } catch (e) {
        setError("Not saved: " + String(e));
      }
    });
  }

  function edit(id: string, part: Partial<Cue>) {
    change({ ...doc!, cues: cues.map((c) => (c.id === id ? { ...c, ...part } : c)) });
  }

  function add_cue(on: string[]) {
    const id = new_id(cues);
    const cue: Cue = {
      id,
      name: on[0] ? `When ${on[0]}` : "New cue",
      on,
      start: "bar",
      bars: 4,
      again: "restart",
      then: "",
      prompts: [],
      others: 1,
      fade_beats: 0,
      notes: { play: "keep", low: null, high: null },
      drums: { play: "keep" },
      controls: { musiccoca: null, notes: null, drums: null, temperature: null },
    };
    change({ ...doc!, cues: [...cues, cue] });
    setOpen(id);
  }

  function remove(id: string) {
    change({ ...doc!, cues: cues.filter((c) => c.id !== id).map((c) => (c.then === id ? { ...c, then: "" } : c)) });
  }

  function move(i: number, by: number) {
    const list = [...cues];
    const [c] = list.splice(i, 1);
    list.splice(i + by, 0, c);
    change({ ...doc!, cues: list });
  }

  async function post(path: string, body: unknown) {
    try {
      await saving.current; // a cue just edited plays as edited
      const resp = await fetch(engineUrl + path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      const data = await resp.json();
      setError(resp.ok ? "" : String(data.error));
    } catch (e) {
      setError("The engine didn't answer: " + String(e));
    }
  }

  function send_event() {
    if (event.trim()) post("/event", { name: event });
  }

  return (
    <div className="cp-page">
      <main className="cp-main">
        <header className="cp-head">
          <form
            onSubmit={(e) => {
              e.preventDefault();
              send_event();
            }}
          >
            <input className="cp-in" list="cp-events" aria-label="Event name" placeholder="object.action, e.g. piano.touched" value={event} onChange={(e) => setEvent(e.target.value)} />
            <datalist id="cp-events">
              {events.map((e) => (
                <option key={e} value={e} />
              ))}
            </datalist>
            <button className="btn primary" disabled={!engineOk || !event.trim()} title="Does what the object will do when it is touched: POST /event to the engine">
              Send event
            </button>
          </form>
          <button className="btn" disabled={!engineOk || !(view?.playing.length || view?.armed.length)} onClick={() => post("/cue", { play: false })}>
            Stop all cues
          </button>
          {view && <span className="cp-clock">bar {view.bar + 1}, beat {view.bar_beat + 1}</span>}
        </header>
        {error && <p className="err" role="alert">{error}</p>}

        <section className="cp-base">
          <h2>Always on</h2>
          <Prompts list={doc.prompts ?? []} add="prompt" onChange={(prompts) => change({ ...doc, prompts })} />
          <Row name="Sent as">
            <Pick
              label="How prompts are sent"
              value={doc.prompt_route ?? "add"}
              options={[
                ["add", "an addition to the camera's prompts"],
                ["own", "the whole recipe"],
              ]}
              onPick={(v) => change({ ...doc, prompt_route: v as "add" | "own" })}
            />
            <span className="cp-hint">
              {doc.prompt_route === "own" ? "For running without the camera page. If it runs, it replaces this recipe four times a second." : "The camera's own prompts keep their weights; cues can only turn down the ones on this page."}
            </span>
          </Row>
        </section>

        <section>
          <h2>Cues</h2>
          {cues.map((c, i) => {
            const playing = view?.playing.find((p: any) => p.id === c.id);
            const armed = view?.armed.find((a: any) => a.id === c.id);
            const is_open = open === c.id;
            return (
              <article key={c.id} className={"cp-cue" + (playing ? " playing" : armed ? " armed" : "")}>
                <div className="cp-cue-head">
                  <button
                    className="icon-btn cp-play"
                    disabled={!engineOk}
                    aria-label={(playing || armed ? "Stop " : "Play ") + c.name}
                    title={playing || armed ? "Stop this cue now" : "Play this cue, as its event would"}
                    onClick={() => post("/cue", { id: c.id, play: !(playing || armed) })}
                  >
                    {playing || armed ? "■" : "▶"}
                  </button>
                  <button className="cp-open" aria-expanded={is_open} onClick={() => setOpen(is_open ? "" : c.id)}>
                    <span className="cp-name">{c.name}</span>
                    <span className="cp-on">{(c.on ?? []).join(", ") || "no event yet"}</span>
                    <span className="cp-gist">{gist(c)}</span>
                  </button>
                  <Bars cue={c} playing={playing} armed={armed} />
                </div>
                {is_open && (
                  <div className="cp-edit">
                    <Row name="Name">
                      <Text label="Name" value={c.name ?? ""} onCommit={(name) => edit(c.id, { name: name || "Cue" })} />
                    </Row>
                    <Row name="When">
                      <Text className="wide" label="Events that start it" placeholder="object.action, separated by commas" value={(c.on ?? []).join(", ")} onCommit={(v) => edit(c.id, { on: v.split(",").map((x) => x.trim().toLowerCase()).filter(Boolean) })} />
                    </Row>
                    <Row name="Starts">
                      <Pick label="Starts" value={c.start ?? "bar"} options={[["bar", "on the next bar"], ["beat", "on the next beat"], ["now", "at once"]]} onPick={(v) => edit(c.id, { start: v as Cue["start"] })} />
                      <span>and plays for</span>
                      <Num label="Bars" value={c.bars ?? 4} min={0} max={128} onCommit={(v) => edit(c.id, v === 0 ? { bars: 0, then: "" } : { bars: v ?? 4 })} />
                      <span>{c.bars === 0 ? "bars: 0 means until it is stopped" : "bars"}</span>
                    </Row>
                    <Row name="Again">
                      <Pick label="If its event comes again while it plays" value={c.again ?? "restart"} options={[["restart", "starts over"], ["extend", "adds its bars to the end"], ["ignore", "does nothing"]]} onPick={(v) => edit(c.id, { again: v as Cue["again"] })} />
                      <span className="cp-hint">if the event comes while it plays</span>
                    </Row>
                    {c.bars !== 0 && (
                      <Row name="Then">
                        <Pick label="Then" value={c.then ?? ""} options={[["", "back to what was playing"], ...cues.map((o): [string, string] => [o.id, o.id === c.id ? `${o.name} again` : o.name ?? o.id])]} onPick={(v) => edit(c.id, { then: v })} />
                      </Row>
                    )}
                    <Row name="Prompts">
                      <Prompts list={c.prompts ?? []} add="prompt" onChange={(prompts) => edit(c.id, { prompts })} />
                    </Row>
                    <Row name="Meanwhile">
                      <span>always-on prompts at</span>
                      <Slider label="Always-on prompts meanwhile" value={c.others ?? 1} max={1} show={(v) => `${Math.round(v * 100)}%`} onCommit={(others) => edit(c.id, { others })} />
                      <span>fading over</span>
                      <Num label="Fade, in beats" value={c.fade_beats ?? 0} min={0} max={64} step={0.5} onCommit={(v) => edit(c.id, { fade_beats: v ?? 0 })} />
                      <span>beats</span>
                    </Row>
                    <Row name="Notes">
                      <Pick label="Notes" value={c.notes?.play ?? "keep"} options={NOTES_PLAY} onPick={(v) => edit(c.id, { notes: { ...c.notes, play: v as any } })} />
                      <Pick
                        label="Range"
                        value={c.notes?.low == null ? "" : `${c.notes.low}-${c.notes.high}`}
                        options={[
                          ["", "any height"],
                          ...RANGES.map(([n, lo, hi]): [string, string] => [`${lo}-${hi}`, `${n} (${note_name(lo)}–${note_name(hi)})`]),
                          ...(c.notes?.low != null && !RANGES.some((r) => r[1] === c.notes!.low && r[2] === c.notes!.high)
                            ? [[`${c.notes.low}-${c.notes.high}`, `${note_name(c.notes.low)}–${note_name(c.notes.high!)}`] as [string, string]]
                            : []),
                        ]}
                        onPick={(v) => {
                          const [low, high] = v ? v.split("-").map(Number) : [null, null];
                          edit(c.id, { notes: { ...c.notes, play: c.notes?.play ?? "keep", low, high } });
                        }}
                      />
                    </Row>
                    <Row name="Drums">
                      <Pick label="Drums" value={c.drums?.play ?? "keep"} options={DRUMS_PLAY} onPick={(v) => edit(c.id, { drums: { play: v as any } })} />
                    </Row>
                    <Row name="Controls">
                      {CONTROLS.map((k) => (
                        <label key={k.key} className="cp-ctl">
                          {k.label}
                          <Num label={k.label} value={c.controls?.[k.key] ?? null} min={k.min} max={k.max} step={k.step} empty="–" onCommit={(v) => edit(c.id, { controls: { ...c.controls, [k.key]: v } })} />
                        </label>
                      ))}
                    </Row>
                    <div className="cp-actions">
                      <button className="btn ghost" disabled={i === 0} title="The cue nearest the top wins the notes, drums and controls when several play" onClick={() => move(i, -1)}>
                        Move up
                      </button>
                      <button className="btn ghost" disabled={i === cues.length - 1} onClick={() => move(i, 1)}>
                        Move down
                      </button>
                      <button className="btn ghost cp-delete" onClick={() => remove(c.id)}>
                        Delete cue
                      </button>
                    </div>
                  </div>
                )}
              </article>
            );
          })}
          <button className="btn cp-new" onClick={() => add_cue([])}>
            New cue
          </button>
        </section>

        <section>
          <h2>Events heard</h2>
          {heard.length === 0 && <p className="empty">None yet. Send one above, or from any program: POST {'{"name": "piano.touched"}'} to {engineUrl || "the engine"}/event.</p>}
          <ol className="cp-heard">
            {heard.slice(0, 12).map((h) => (
              <li key={h.n}>
                <code>{h.name}</code>
                <span>{h.did.length > 0 ? h.did.join("; ") : "no cue listens for it"}</span>
                {h.did.length === 0 && !events.includes(h.name) && (
                  <button className="btn ghost" onClick={() => add_cue([h.name])}>
                    Make a cue
                  </button>
                )}
              </li>
            ))}
          </ol>
        </section>
      </main>
      <aside className="cp-side">
        <ClientMonitor {...props} />
      </aside>
    </div>
  );
}
