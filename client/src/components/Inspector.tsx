// Details for the focused node of the search: the path, the SATB voicing the
// chord is played with, how usual the move is, the voice-leading rules at work in it, and
// actions (add to the progression, LLM description).

import type { ChordView, PathStory } from "../api";

const VOICES = ["S", "A", "T", "B"];

function percent(share: number): string {
  return share >= 0.01 ? String(Math.round(share * 100)) + "%" : "under 1%";
}

/** The share in words: what it is a share of, and the plain count behind it. */
function odds(cv: ChordView, chain: ChordView[], startRn: string, backward: boolean): string {
  const from = chain.length > 1 ? chain[chain.length - 2].rn : startRn;
  const side = backward ? "before" : "after";
  if (cv.seen === 0) return `never seen straight ${side} ${from} in the corpus`;
  return `of what comes ${side} ${from} here. Seen ${cv.seen.toLocaleString()} times in ${cv.out_of.toLocaleString()} straight ${side} ${from}`;
}

export interface InspectorProps {
  focusNode: ChordView | null;
  chain: ChordView[];
  startRn: string;
  backward: boolean;
  isHovered: boolean;
  story: PathStory | null;
  storyLoading: boolean;
  llmEnabled: boolean;
  local: boolean;
  onKeepFirst: () => void;
  onKeepPath: () => void;
  onDescribe: () => void;
}

export function Inspector(props: InspectorProps) {
  const { focusNode, chain, startRn, backward, isHovered, story, storyLoading, llmEnabled, local, onKeepFirst, onKeepPath, onDescribe } = props;
  if (focusNode == null) {
    return (
      <div className="card">
        <div className="card-h">
          <h2>Inspector</h2>
        </div>
        <div className="card-b empty">
          Hover any chord on the map to hear the path to it looped by Magenta, starting from the chord you're on. Click it to add
          that path to the progression; click a chord of the progression to take it out again. Click the dot on any edge to see
          its voice leading.
        </div>
      </div>
    );
  }
  const cv = focusNode;
  // backwards, the chain runs back in time from the anchor: show it in time order
  let path_rns = [startRn, ...chain.map((c) => c.rn)];
  if (backward) {
    path_rns = [startRn];
    for (const c of chain) path_rns.unshift(c.rn);
  }
  // the voice-leading rules at work in the move, each once (held notes go without saying)
  const told = (cv.leads ?? []).filter((l, n, all) => l.kind !== "hold" && all.findIndex((m) => m.title === l.title && m.detail === l.detail) === n);
  const satb = [cv.names[3], cv.names[2], cv.names[1], cv.names[0]];
  return (
    <div className="card">
      <div className="card-h">
        <h2>{isHovered ? "Hovering" : "Last hovered"}</h2>
        <span className="sub">{cv.family}</span>
      </div>
      <div className="card-b">
        <div className="insp-title">
          <span className="rn">{cv.rn}</span>
          {cv.alt_rn && <span className="rn alt">{cv.alt_rn}</span>}
          <span className="sym">{cv.symbol}</span>
          {cv.cadence && <span className="pill">{cv.cadence_name}</span>}
        </div>
        {cv.also && <div className="also">{cv.also}</div>}
        <div className="path-line">{path_rns.join(" → ")}</div>
        {cv.layer > 0 && <div className="rule">{cv.rule}</div>}
        <div className="satb">
          {satb.map((nm, i) => (
            <div key={"v" + String(i)}>
              <b>{VOICES[i]}</b>
              <span>{nm}</span>
            </div>
          ))}
        </div>
        {cv.layer > 0 && (
          <div className="insp-odds">
            <b>{cv.out_of === 0 ? "?" : percent(cv.chance)}</b>
            <span>{odds(cv, chain, startRn, backward)}</span>
          </div>
        )}
        {told.length > 0 && (
          <ul className="marks">
            {told.map((l, i) => (
              <li key={"m" + String(i)} className={l.kind} title={l.text}>
                <span>
                  {l.title}
                  <br />
                  {l.detail}
                </span>
              </li>
            ))}
          </ul>
        )}
        {cv.layer > 0 && (
          <div className="actions">
            <button
              className="btn primary"
              title="Add the whole path to this chord to the progression (the same as clicking the chord)"
              onClick={() => onKeepPath()}
            >
              {chain.length > 1 ? "Add path (" + String(chain.length) + ")" : "Add " + cv.rn}
            </button>
            {chain.length > 1 && (
              <button className="btn" title="Add only the first chord of this path" onClick={() => onKeepFirst()}>
                {"Add " + chain[0].rn + " only"}
              </button>
            )}
            {local && (
              <button
                className="btn ghost"
                disabled={storyLoading || !llmEnabled}
                title={llmEnabled ? "Ask the local LLM (Ollama) for a short description of this path" : "The LLM is switched off (engine menu ⋯ in the top bar)"}
                onClick={() => onDescribe()}
              >
                {storyLoading ? "Describing…" : "✦ Describe this path (LLM)"}
              </button>
            )}
          </div>
        )}
        {story != null && (story.title || story.explanation) && (
          <div className="story">
            {story.title && <h3>{story.title}</h3>}
            {story.mood && (
              <p>
                <i>{story.mood}</i>
              </p>
            )}
            <p>{story.explanation}</p>
          </div>
        )}
      </div>
    </div>
  );
}
