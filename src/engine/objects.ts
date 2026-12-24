/** The things on or over the screen that effects react to: tracked objects, hands, the mouse.
 *
 *  Tracking sends about 15 updates a second (superconductor_client docs/CAMERA_PROTOCOL.md) and
 *  the screen draws 60, so each object is moved on between updates with its own velocity. */
import { apply, IDENTITY } from './mapping.ts';
import type { Mapping, Point } from './mapping.ts';

export const MAX_OBJECTS = 16;

export type Sighting = Point & { key: string; radius: number; color: [number, number, number]; seen: boolean; role?: number };

export type TrackedObject = {
  key: string;
  x: number; y: number;       // 0-1 of the screen
  vx: number; vy: number;     // screens per second
  radius: number;             // fraction of the screen width
  presence: number;           // 0-1, eases in and out so nothing pops
  color: [number, number, number];
  role: number;               // place in the effect's `roles`
  /** 0-1, unlike any other object's. Given once, so nothing changes colour when others come or go. */
  hue: number;
  target: number;
  age: number;                // seconds since the last update
};

const PREDICT = 0.15;         // seconds to keep moving an object without news
const MAX_SPEED = 4;          // screens per second; faster is a detection jump

export class Objects {
  readonly all = new Map<string, TrackedObject>();
  private hues = new Map<string, number>();     // also of objects that left, in case they come back

  /** New positions from one source. Objects of that source it leaves out fade away. */
  update(source: string, sightings: Sighting[], interval: number) {
    const here = new Set<string>();
    for (const s of sightings) {
      const key = `${source}:${s.key}`;
      here.add(key);
      const o = this.all.get(key);
      if (!o || o.presence < 0.02) {
        this.all.set(key, { key, x: s.x, y: s.y, vx: 0, vy: 0, radius: s.radius, presence: o?.presence ?? 0, color: s.color, role: s.role ?? 0, hue: o?.hue ?? this.newHue(key), target: 1, age: 0 });
        continue;
      }
      if (s.seen) {
        // alpha-beta filter: correct the predicted position and velocity by part of the error
        const dt = Math.max(interval, 1 / 120), ex = s.x - o.x, ey = s.y - o.y;
        o.x += 0.6 * ex; o.y += 0.6 * ey;
        o.vx += 0.3 * ex / dt; o.vy += 0.3 * ey / dt;
        const speed = Math.hypot(o.vx, o.vy);
        if (speed > MAX_SPEED) { o.vx *= MAX_SPEED / speed; o.vy *= MAX_SPEED / speed; }
        o.age = 0;
      }
      o.radius += 0.3 * (s.radius - o.radius);
      o.color = s.color;
      o.role = s.role ?? 0;
      o.target = s.seen ? 1 : 0.5;
    }
    for (const o of this.all.values()) if (o.key.startsWith(`${source}:`) && !here.has(o.key)) o.target = 0;
  }

  /** Its old hue if it was here before and that is still free, otherwise the middle of the widest gap. */
  private newHue(key: string): number {
    const used = [...this.all.values()].filter(o => o.key !== key).map(o => o.hue).sort((a, b) => a - b);
    const old = this.hues.get(key), apart = (a: number, b: number) => Math.abs(a - b - Math.round(a - b));
    let hue = 0.58;
    if (old !== undefined && used.every(h => apart(h, old) > 0.06)) hue = old;
    else if (used.length) {
      let widest = 0;
      used.forEach((h, i) => { const gap = i + 1 < used.length ? used[i + 1] - h : used[0] + 1 - h; if (gap > widest + 1e-6) { widest = gap; hue = (h + gap / 2) % 1; } });
    }
    this.hues.set(key, hue);
    return hue;
  }

  step(dt: number) {
    for (const [key, o] of this.all) {
      o.age += dt;
      if (o.age > PREDICT) { const k = Math.exp(-dt * 12); o.vx *= k; o.vy *= k; }
      o.x += o.vx * dt; o.y += o.vy * dt;
      o.presence += (o.target - o.presence) * (1 - Math.exp(-dt * 8));
      if (o.target === 0 && o.presence < 0.01) this.all.delete(key);
    }
  }

  /** For the GPU: in a steady order, because effects may remember an object by its place. */
  visible(): TrackedObject[] {
    const all = [...this.all.values()];
    if (all.length <= MAX_OBJECTS) return all;
    return all.sort((a, b) => b.presence - a.presence).slice(0, MAX_OBJECTS);
  }
}

type Box = [number, number, number, number];
export type Overlay = {
  type: string; width: number; height: number;
  objects?: { identity: number; box: Box; color?: string; coasted?: boolean }[];
  hands?: Box[];
};

export function parseColor(hex = '#ffffff'): [number, number, number] {
  const n = parseInt(hex.slice(1), 16);
  return Number.isFinite(n) ? [(n >> 16 & 255) / 255, (n >> 8 & 255) / 255, (n & 255) / 255] : [1, 1, 1];
}

/** One /ws/tracking message as sightings on the screen. Hands have no identity, so each keeps the
 *  key of the nearest hand in `previous`. */
export function readOverlay(m: Overlay, mapping: Mapping, previous: Sighting[] = [], aspect = 16 / 9): { objects: Sighting[]; hands: Sighting[] } {
  const place = (b: Box) => {
    const corners = [[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]].map(([x, y]) => apply(mapping, { x: x / m.width, y: y / m.height }));
    const xs = corners.map(c => c.x), ys = corners.map(c => c.y);
    const w = Math.max(...xs) - Math.min(...xs), h = (Math.max(...ys) - Math.min(...ys)) / aspect;
    return { ...apply(mapping, { x: (b[0] + b[2]) / 2 / m.width, y: (b[1] + b[3]) / 2 / m.height }), radius: (w + h) / 4 };
  };
  const objects = (m.objects ?? []).map(o => ({ ...place(o.box), key: String(o.identity), color: parseColor(o.color), seen: !o.coasted }));
  const free = [...previous], used = new Set<string>();
  const near = (m.hands ?? []).map(b => {
    const p = place(b);
    free.sort((a, c) => Math.hypot(a.x - p.x, a.y - p.y) - Math.hypot(c.x - p.x, c.y - p.y));
    const match = free.length && Math.hypot(free[0].x - p.x, free[0].y - p.y) < 0.3 ? free.shift()! : null;
    if (match) used.add(match.key);
    return { p, key: match?.key };
  });
  let next = 0;
  const fresh = () => { while (used.has(String(next))) next++; used.add(String(next)); return String(next); };
  const hands = near.map(({ p, key }) => ({ ...p, key: key ?? fresh(), color: [1, 0.85, 0.7] as [number, number, number], seen: true }));
  return { objects, hands };
}

/** Listens to the client's /ws/tracking and reconnects by itself. */
export class Tracking {
  connected = false;
  rate = 0;                          // updates per second
  mapping: Mapping = IDENTITY;
  /** Newest sightings in camera space (0-1), for calibration. */
  raw: Sighting[] = [];
  private hands: Sighting[] = [];
  private last = 0;
  private objects: Objects;
  private url: string;

  constructor(objects: Objects, url: string) {
    this.objects = objects;
    this.url = url;
    this.open();
  }

  private open() {
    const ws = new WebSocket(this.url);
    ws.onopen = () => { this.connected = true; };
    ws.onmessage = e => { try { this.receive(JSON.parse(e.data)); } catch (error) { console.warn('tracking message ignored', error); } };
    ws.onclose = () => {
      this.connected = false; this.rate = 0; this.raw = []; this.hands = [];
      this.objects.update('object', [], 1); this.objects.update('hand', [], 1);
      setTimeout(() => this.open(), 2000);
    };
  }

  private receive(m: Overlay) {
    if (m.type !== 'overlay' || !m.width || !m.height) return;
    const now = performance.now() / 1000, interval = this.last ? Math.min(0.5, now - this.last) : 1 / 15;
    this.last = now;
    this.rate += 0.1 * (1 / Math.max(interval, 0.001) - this.rate);
    const camera = readOverlay(m, IDENTITY), screen = readOverlay(m, this.mapping, this.hands);
    this.raw = [...camera.objects, ...camera.hands].filter(s => s.seen);
    this.hands = screen.hands;
    this.objects.update('object', screen.objects, interval);
    this.objects.update('hand', screen.hands, interval);
  }
}
