/** The right-click menu. `keys` is the shortcut shown beside an item; an item without `run` is only
 *  a reminder. */
export type Item = { label: string; keys?: string; checked?: boolean; run?: () => void } | { heading: string };

export function openMenu(x: number, y: number, items: Item[]) {
  closeMenu();
  const menu = document.createElement('div');
  menu.id = 'menu';
  for (const item of items) {
    if ('heading' in item) {
      const h = document.createElement('div');
      h.className = 'heading'; h.textContent = item.heading;
      menu.append(h);
      continue;
    }
    const { run } = item, b = document.createElement(run ? 'button' : 'div'), keys = document.createElement('kbd');
    b.className = 'row';
    b.append(`${item.checked === undefined ? '' : item.checked ? '✓ ' : '   '}${item.label}`, keys);
    keys.textContent = item.keys ?? '';
    if (run) b.onclick = () => { closeMenu(); run(); };
    menu.append(b);
  }
  document.body.append(menu);
  menu.style.left = `${Math.max(0, Math.min(x, innerWidth - menu.offsetWidth - 8))}px`;
  menu.style.top = `${Math.max(0, Math.min(y, innerHeight - menu.offsetHeight - 8))}px`;
}

/** Calls `open` for a right-click, a Control-click or a two-finger click anywhere on the page. It
 *  listens for the press itself, because full-screen (kiosk) windows and text lying over the picture
 *  can swallow the browser's own context menu event. */
export function onRightClick(open: (e: MouseEvent) => void) {
  let opened = 0;
  const handle = (e: MouseEvent) => {
    if ((e.target as Element).closest?.('#menu, #overview')) return;
    e.preventDefault(); e.stopPropagation();
    if (e.timeStamp - opened < 400) return;          // the press and the menu event of one click
    opened = e.timeStamp;
    open(e);
  };
  addEventListener('pointerdown', e => { if (e.button === 2 || (e.button === 0 && e.ctrlKey)) handle(e); }, true);
  addEventListener('contextmenu', e => { e.preventDefault(); handle(e); }, true);
}

/** True if a menu was open. */
export function closeMenu(): boolean {
  const menu = document.getElementById('menu');
  menu?.remove();
  return !!menu;
}
