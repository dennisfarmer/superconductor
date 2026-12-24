// How the map decides, written as Markdown and rendered below the interface, with the
// function flow chart. What the code does is in server/harmony and server/theory.

import { useState } from "react";
import type { CSSProperties, ReactNode } from "react";

const RULES_MD = `## How the next chords are found

**1. How often.** Each percentage is a share of real music: of all the times these two chords came in a row, how often this one came next. The counts are from people's analyses of Bach chorales, Lieder, piano sonatas and more (the "When in Rome" corpus).

**2. Where it leads.** Every option comes with the likeliest path from it to a cadence, so each path on the map is a phrase that arrives. Going back, each path starts from the tonic. All paths are weighed, not only the ones that start well.

**3. Which notes.** Four voices are then led through the whole path by the rules below. They choose the notes, never the chord.

### What closes a phrase

- **Authentic** V or V⁷ → I, both in root position. Perfect (PAC) with 1̂ on top, imperfect (IAC) otherwise.
- **Half (HC)** the phrase stops on V. In minor, iv⁶ → V is Phrygian (PHC).
- **Plagal (PC)** IV → I, or ♭VII → I.
- **Deceptive (DC)** V → vi, or VI in minor.

A phrase has at least four chords, with a pre-dominant before its V. V⁶₅ → I along the way isn't a cadence.

### Harmonic function flow

[[flow]]

Some chords lead one way: **Cad⁶₄ → V**; **V/x, V⁷/x, vii°⁷/x → x**; **It⁺⁶, Fr⁺⁶, Ger⁺⁶ → V** (or Cad⁶₄); **N⁶ → V**.

### Voicing (SATB)

- **Ranges** S C4–G5 · A G3–D5 · T C3–G4 · B E2–D4; no voice crossing.
- **Spacing** S–A ≤ P8, A–T ≤ P8, T–B ≤ P12.
- **Completeness** every chord tone present; only the 5th of a root-position chord may be omitted.
- **Doubling** prefer the root; in vii° and N⁶ double the 3rd; in Cad⁶₄ double the bass (5̂). Never double 7̂, a chordal 7th, ♭2̂, or an augmented-sixth tone.

### Voice leading, chord to chord

- **Last resort** parallel 5ths and octaves: every other fault is preferred to them.
- **Avoided** contrary 5ths and octaves; direct 5ths and octaves in the outer voices with a soprano leap; leaps beyond an octave; the augmented 2nd ♭6̂–♯7̂; melodic tritones; cross relations.
- **Discouraged** d5 → P5 against the bass; voice overlap; all four voices moving the same way; upper-voice leaps beyond a 5th.
- **Preferred** the nearest voicing, with common tones held.

### Tendency tones

- **7̂ → 1̂** up by step. In an inner voice, 7̂ may fall to 5̂ into I.
- **Chordal 7th** down by step, or held.
- **Cad⁶₄** 6–5 and 4–3 over the bass.
- **Augmented sixth** ♭6̂ and ♯4̂ expand outward by semitone to the octave on 5̂.
- **N⁶** ♭2̂ falls to 7̂.
- **d5 of vii°** and **borrowed ♭6̂** fall by step.`;

/** Inline Markdown: **bold** spans. */
function inline(text: string): ReactNode[] {
  const out: ReactNode[] = [];
  text.split("**").forEach((part, i) => {
    if (i % 2 === 1) out.push(<b key={"b" + String(i)}>{part}</b>);
    else if (part) out.push(<span key={"t" + String(i)}>{part}</span>);
  });
  return out;
}

const fstyle = (prop: string, f: string) => ({ [prop]: "var(--f-" + f + ")" }) as CSSProperties;

/** Roman numeral in a box, outlined in its function's colour. */
function rn_box(x: number, y: number, f: string, rn: string, w = 68) {
  return (
    <g key={"b" + rn + String(x)}>
      <rect className="fn-box" x={x - Math.floor(w / 2)} y={y - 18} width={w} height={36} rx={9} style={fstyle("stroke", f)} />
      <text className="fn-rn" x={x} y={y + 6} textAnchor="middle">
        {rn}
      </text>
    </g>
  );
}

/** A function heading (underlined, in its colour) with the rest of its chords below. */
function heading(x: number, f: string, name: string, also: string) {
  return (
    <g key={"h" + name + String(x)}>
      <text className="fn-name" x={x} y={0} textAnchor="middle" style={fstyle("fill", f)}>
        {name}
      </text>
      <line className="fn-under" x1={x - 52} y1={6} x2={x + 52} y2={6} style={fstyle("stroke", f)} />
      {also && (
        <text className="fn-also" x={x} y={22} textAnchor="middle">
          {also}
        </text>
      )}
    </g>
  );
}

function arrow(d: string, cls = "") {
  return <path key={d} className={"fn-edge " + cls} d={d} markerEnd="url(#fn-ah)" />;
}

function label(x: number, y: number, t: string, cls = "") {
  return (
    <text key={t + String(x)} className={"fn-label " + cls} x={x} y={y} textAnchor="middle">
      {t}
    </text>
  );
}

const UP = 80;
const MID = 110;
const LO = 140;

/** Dashed arrow down the right side of a two-chord column: movement within the area. */
function within(x: number) {
  return (
    <g key={"w" + String(x)}>
      {arrow(`M ${x + 36} ${UP + 4} C ${x + 62} ${UP + 16}, ${x + 62} ${LO - 16}, ${x + 36} ${LO - 4}`, "dashed")}
    </g>
  );
}

/** Short arrow between two columns at mid-height (from the right of a to the left of b). */
function step(xa: number, xb: number, y: number) {
  return arrow(`M ${xa + 42} ${y} L ${xb - 42} ${y}`);
}

const half = (n: number) => Math.floor(n / 2);

/** Tonic → tonic prolongation → pre-dominant → dominant → tonic, drawn after the two
 * standard flow charts (major and minor). Dashed arrows are possible moves within a functional area. */
function FunctionFlow(mode: string) {
  const major = mode !== "minor";
  const T = 70;
  const TP = major ? 270 : 330;
  const PD = major ? 470 : 520;
  const D = major ? 670 : 700;
  const T2 = 860;
  const VII = 190;
  return (
    <svg className="fn-flow" viewBox="0 -80 930 430" role="img" aria-label={"Harmonic function flow chart, " + (major ? "major" : "minor")}>
      <defs>
        <marker id="fn-ah" viewBox="0 0 10 10" refX={9} refY={5} markerWidth={7} markerHeight={7} orient="auto-start-reverse">
          <path d="M0,0 L10,5 L0,10 z" className="fn-head" />
        </marker>
      </defs>

      {heading(T, "T", "Tonic", major ? "also I⁶" : "")}
      {heading(TP, "TX", "Tonic prolongation", "")}
      {heading(PD, "PD", "Pre-dominant", major ? "also ii⁷ · iv · ♭VI · iiø⁶₅" : "also iiø⁷")}
      {heading(D, "D", "Dominant", major ? "also V⁷ · viiø⁷" : "also V⁷ · vii°⁷")}
      {heading(T2, "T", "Tonic", "")}

      {arrow(`M ${T + 40} -4 L ${TP - 82} -4`)}
      {arrow(`M ${TP + 82} -4 L ${PD - 62} -4`)}
      {arrow(`M ${PD + 62} -4 L ${D - 50} -4`)}
      {arrow(`M ${D + 50} -4 L ${T2 - 40} -4`)}
      {arrow(`M ${T} -16 C ${T} -52, ${PD} -52, ${PD} -20`)}
      {arrow(`M ${T} -16 C ${T} -76, ${D} -76, ${D} -20`)}
      {label(half(T + PD), -46, "T → PD")}
      {label(half(T + D) + 60, -66, "T → D")}

      {major ? (
        <g>
          {rn_box(T, MID, "T", "I")}
          {step(T, TP, MID)}
          {rn_box(TP, UP, "TX", "iii")}
          {rn_box(TP, LO, "TX", "vi")}
          {within(TP)}
          {step(TP + 30, PD, MID)}
          {rn_box(PD, UP, "PD", "IV")}
          {rn_box(PD, LO, "PD", "ii")}
          {within(PD)}
          {step(PD + 30, D, MID)}
          {rn_box(D, UP, "D", "vii°")}
          {rn_box(D, LO, "D", "V")}
          {within(D)}
          {step(D + 30, T2, MID)}
          {rn_box(T2, MID, "T", "I")}
        </g>
      ) : (
        <g>
          {rn_box(T, MID, "T", "i")}
          {step(T, VII, MID)}
          {rn_box(VII, MID, "MIX", "VII")}
          {arrow(`M ${VII + 36} ${MID - 8} L ${TP - 38} ${UP + 6}`)}
          {rn_box(TP, UP, "TX", "III")}
          {rn_box(TP, LO, "TX", "VI")}
          {within(TP)}
          {arrow(`M ${T} ${MID + 20} C ${T} ${LO + 52}, ${TP - 40} ${LO + 44}, ${TP - 38} ${LO + 8}`)}
          {step(TP + 30, PD, MID)}
          {rn_box(PD, UP, "PD", "iv")}
          {rn_box(PD, LO, "PD", "ii°")}
          {within(PD)}
          {step(PD + 30, D, MID)}
          {rn_box(D, UP, "D", "vii°")}
          {rn_box(D, LO, "D", "V")}
          {within(D)}
          {step(D + 30, T2, MID)}
          {rn_box(T2, MID, "T", "i")}
        </g>
      )}

      {arrow(`M ${D - 8} ${LO + 20} C ${D - 8} ${LO + 70}, ${TP + 8} ${LO + 70}, ${TP + 8} ${LO + 22}`, "dashed deceptive")}
      {label(half(TP + D), LO + 66, "deceptive V → " + (major ? "vi" : "VI"))}

      <line className="fn-rule" x1={10} y1={238} x2={920} y2={238} />
      <text className="fn-also" x={920} y={256} textAnchor="end">
        colour and chromatic chords
      </text>
      {rn_box(TP, 300, "MIX", major ? "♭VII · ♭III" : "Picardy I", 112)}
      {major ? (
        <g>
          {arrow(`M ${TP - 58} 300 C ${T + 40} 300, ${T} 280, ${T} ${MID + 22}`)}
          {label(T + 96, 322, "♭VII → I")}
        </g>
      ) : (
        <g>{label(TP, 336, "change of mode")}</g>
      )}
      {rn_box(PD, 300, "NEAP", "N⁶", 76)}
      {arrow(`M ${PD + 40} 300 L ${D - 40} 300`)}
      {rn_box(D, 300, "CAD64", "Cad⁶₄", 76)}
      {arrow(`M ${D} 282 L ${D} ${LO + 22}`)}
      {label(PD, 336, "→ V")}
      {rn_box(T2 - 30, 300, "APP", "V/x · vii°⁷/x", 128)}
      {label(T2 - 30, 336, "→ x")}
    </svg>
  );
}

/** Block Markdown: ##/### headings, - lists, `code` lines, paragraphs, [[flow]].
 * The flow chart follows the session's mode until the selector picks one. */
export function Rules({ mode }: { mode: string }) {
  const [shown, setShown] = useState("");
  const chart_mode = shown ? shown : mode;
  const blocks: ReactNode[] = [];
  let items: ReactNode[] = [];
  RULES_MD.split("\n").forEach((raw, i) => {
    const line = raw.trim();
    if (line.startsWith("- ")) {
      items.push(<li key={"li" + String(i)}>{inline(line.slice(2))}</li>);
      return;
    }
    if (items.length) {
      blocks.push(<ul key={"ul" + String(i)}>{items}</ul>);
      items = [];
    }
    if (!line) return;
    if (line.startsWith("### ")) {
      blocks.push(<h3 key={"h" + String(i)}>{line.slice(4)}</h3>);
    } else if (line.startsWith("## ")) {
      blocks.push(<h2 key={"h" + String(i)}>{line.slice(3)}</h2>);
    } else if (line === "[[flow]]") {
      blocks.push(
        <div key="flow" className="fn-wrap">
          <div className="seg">
            <button className={chart_mode !== "minor" ? "on" : ""} title="Show the flow chart for major keys" onClick={() => setShown("major")}>
              Major
            </button>
            <button className={chart_mode === "minor" ? "on" : ""} title="Show the flow chart for minor keys" onClick={() => setShown("minor")}>
              Minor
            </button>
          </div>
          {FunctionFlow(chart_mode)}
          <p className="fn-note">Dashed arrows: possible movement within a functional area.</p>
        </div>
      );
    } else if (line.startsWith("`") && line.endsWith("`")) {
      blocks.push(
        <pre key={"c" + String(i)}>
          <code>{line.slice(1, -1)}</code>
        </pre>
      );
    } else {
      blocks.push(<p key={"p" + String(i)}>{inline(line)}</p>);
    }
  });
  if (items.length) blocks.push(<ul key="ul-end">{items}</ul>);
  return (
    <div className="card rules">
      <div className="card-b md">{blocks}</div>
    </div>
  );
}
