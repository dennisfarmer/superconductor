/** Camera to screen. Both sides are 0-1, x right and y down. */
export type Point = { x: number; y: number };
/** A 3x3 homography, row by row, with the last entry 1. */
export type Mapping = number[];
export const IDENTITY: Mapping = [1, 0, 0, 0, 1, 0, 0, 0, 1];

export function apply(m: Mapping, p: Point): Point {
  const w = m[6] * p.x + m[7] * p.y + m[8];
  return { x: (m[0] * p.x + m[1] * p.y + m[2]) / w, y: (m[3] * p.x + m[4] * p.y + m[5]) / w };
}

/** The mapping that takes four camera points to four screen points, or null if they can't define
 *  one (three in a line). Handles a camera at an angle, mirrored or rotated. */
export function solve(from: Point[], to: Point[]): Mapping | null {
  const a: number[][] = [];
  for (let i = 0; i < 4; i++) {
    const { x, y } = from[i], u = to[i].x, v = to[i].y;
    a.push([x, y, 1, 0, 0, 0, -u * x, -u * y, u], [0, 0, 0, x, y, 1, -v * x, -v * y, v]);
  }
  for (let c = 0; c < 8; c++) {
    let best = c;
    for (let r = c + 1; r < 8; r++) if (Math.abs(a[r][c]) > Math.abs(a[best][c])) best = r;
    if (Math.abs(a[best][c]) < 1e-9) return null;
    [a[c], a[best]] = [a[best], a[c]];
    for (let r = 0; r < 8; r++) {
      if (r === c) continue;
      const k = a[r][c] / a[c][c];
      for (let j = c; j < 9; j++) a[r][j] -= k * a[c][j];
    }
  }
  return [...a.map((row, i) => row[8] / row[i]), 1];
}
