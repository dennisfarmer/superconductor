/** A text box with Vim bindings. It starts in insert mode, so it can also be used without knowing Vim. Enter sends in every
 *  mode, Shift+Enter starts a new line. Escape in normal mode, with no command half typed, leaves the box, so that the page's
 *  shortcuts work again. A click goes back in, in insert mode. */
import { history, historyKeymap, standardKeymap } from '@codemirror/commands';
import { EditorState, Prec } from '@codemirror/state';
import { drawSelection, EditorView, keymap, placeholder } from '@codemirror/view';
import { getCM, Vim, vim } from '@replit/codemirror-vim';
import { h } from './dom.ts';

export class VimBox {
  readonly root = h('div', { className: 'vim' });
  private view: EditorView;
  private mode = h('span', { className: 'mode' });

  constructor(hint: string, label: string, send: () => void) {
    this.view = new EditorView({ parent: this.root, state: EditorState.create({ extensions: [
      // while a word is being composed (Japanese, say) Enter belongs to that
      Prec.highest(keymap.of([{ key: 'Enter', run: v => { if (v.composing) return false; send(); return true; } },
        { key: 'Escape', run: v => {
          const s = getCM(v)?.state.vim, i = s?.inputState;
          if (!s || s.insertMode || s.visualMode || i?.operator || i?.keyBuffer.length || i?.prefixRepeat.length || i?.motionRepeat.length) return false;
          v.contentDOM.blur(); return true;
        } }])),
      vim(), history(), drawSelection(), EditorView.lineWrapping, placeholder(hint), keymap.of([...standardKeymap, ...historyKeymap]),
      EditorView.domEventHandlers({ blur: () => { this.insert(); } }),
      EditorView.contentAttributes.of({ 'aria-label': label, spellcheck: 'true' }), EditorView.theme({}, { dark: true }),
    ] }) });
    this.root.append(this.mode);
    getCM(this.view)!.on('vim-mode-change', (m: { mode: string }) => { this.mode.textContent = m.mode; });
    this.insert();
  }

  get text() { return this.view.state.doc.toString(); }
  set text(text: string) { this.view.dispatch({ changes: { from: 0, to: this.view.state.doc.length, insert: text }, selection: { anchor: text.length } }); }

  private insert() { const cm = getCM(this.view)!; if (!cm.state.vim?.insertMode) Vim.handleKey(cm, 'i', 'mapping'); }
}
