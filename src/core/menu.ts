/** The right-click menu. */
export type Item = { label: string; checked?: boolean; run: () => void } | { heading: string };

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
    const b = document.createElement('button');
    b.textContent = `${item.checked === undefined ? '' : item.checked ? '✓ ' : '   '}${item.label}`;
    b.onclick = () => { closeMenu(); item.run(); };
    menu.append(b);
  }
  document.body.append(menu);
  menu.style.left = `${Math.max(0, Math.min(x, innerWidth - menu.offsetWidth - 8))}px`;
  menu.style.top = `${Math.max(0, Math.min(y, innerHeight - menu.offsetHeight - 8))}px`;
}

/** True if a menu was open. */
export function closeMenu(): boolean {
  const menu = document.getElementById('menu');
  menu?.remove();
  return !!menu;
}
