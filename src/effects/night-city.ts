/** A city at night from an aircraft straight above. Traffic flows along the avenues one step a beat,
 *  notes light up blocks in their own colour, a kick sends a surge out along the main streets, a
 *  snare switches districts off and on again, hats flash the beacons, and bass lights the river.
 *
 *  The street plan is worked out once, in TypeScript, and kept in `state`: avenues as rows of points,
 *  small streets, buildings and cars. Everything is then drawn as small shapes, so no pixel has to
 *  search for the street or the building it is on. */
import type { SceneEffect } from '../engine/effect.ts';

const NOTES = 48, KICKS = 4, DISTRICTS = 40, POINTS = 96, ROADS = 15, AVENUES = 9, STREETS = 1500, BUILDINGS = 4600, CARS = 5000, BEACONS = 90;
const AT_KICK = NOTES + 1, AT_DISTRICT = AT_KICK + KICKS, AT_ROAD = AT_DISTRICT + DISTRICTS, AT_RIVER = AT_ROAD + ROADS * POINTS,
  AT_STREET = AT_RIVER + POINTS, AT_BUILDING = AT_STREET + STREETS, AT_CAR = AT_BUILDING + BUILDINGS, AT_BEACON = AT_CAR + CARS, COUNT = AT_BEACON + BEACONS;

type Point = [number, number];
const MIDDLE: Point = [1960, 1030];               // downtown; the eye is above the middle of the screen
const STEP = 160;                                 // how far traffic goes in a beat, TV pixels
const RIVER_HALF = 74;
// half the width of each avenue: four lanes, or two
const HALF = [21, 13, 21, 13, 13, 13, 21, 21, 13];
const PARK = { x: 3030, y: 400, rx: 290, ry: 185, turn: -0.35 };

/** The plan: for every place in `state`, its eight numbers. */
function plan(): Float32Array {
  const out = new Float32Array(COUNT * 8);
  let seed = 7;
  const random = () => { seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const put = (at: number, ...n: number[]) => out.set(n, at * 8);

  // a smooth curve through the points, as POINTS points an equal distance apart
  const curve = (through: Point[], closed = false) => {
    const n = through.length, get = (i: number) => closed ? through[(i + n) % n] : through[Math.max(0, Math.min(n - 1, i))], fine: Point[] = [];
    for (let i = 0; i < (closed ? n : n - 1); i++) for (let k = 0; k < 40; k++) {
      const t = k / 40, [a, b, c, d] = [get(i - 1), get(i), get(i + 1), get(i + 2)];
      fine.push([0, 1].map(j => b[j] + 0.5 * t * (c[j] - a[j] + t * (2 * a[j] - 5 * b[j] + 4 * c[j] - d[j] + t * (3 * (b[j] - c[j]) + d[j] - a[j])))) as Point);
    }
    fine.push(get(closed ? 0 : n - 1));
    const far = [0]; for (let i = 1; i < fine.length; i++) far.push(far[i - 1] + Math.hypot(fine[i][0] - fine[i - 1][0], fine[i][1] - fine[i - 1][1]));
    const length = far[far.length - 1], points: Point[] = [];
    for (let i = 0, k = 0; i < POINTS; i++) {
      const s = length * i / (POINTS - 1); while (k < far.length - 2 && far[k + 1] < s) k++;
      const t = (s - far[k]) / (far[k + 1] - far[k]); points.push([fine[k][0] + (fine[k + 1][0] - fine[k][0]) * t, fine[k][1] + (fine[k + 1][1] - fine[k][1]) * t]);
    }
    const along = points.map((_, i): Point => {
      const a = points[i ? i - 1 : closed ? POINTS - 2 : 0], b = points[i < POINTS - 1 ? i + 1 : closed ? 1 : i], l = Math.hypot(b[0] - a[0], b[1] - a[1]);
      return [(b[0] - a[0]) / l, (b[1] - a[1]) / l];
    });
    return { points, along, length, closed };
  };
  const oval = (x: number, y: number, rx: number, ry: number, wobble: number, turn = 0) => curve(Array.from({ length: 12 }, (_, i): Point => {
    const a = i / 12 * 2 * Math.PI, w = 1 + wobble * (Math.sin(a * 2 + 1) + Math.sin(a * 3)), u = Math.cos(a) * rx * w, v = Math.sin(a) * ry * w;
    return [x + u * Math.cos(turn) - v * Math.sin(turn), y + u * Math.sin(turn) + v * Math.cos(turn)];
  }), true);
  const beside = (c: ReturnType<typeof curve>, by: number) => curve(c.points.map((p, i): Point => [p[0] - c.along[i][1] * by, p[1] + c.along[i][0] * by]));

  const river = curve([[-260, 1010], [250, 1130], [800, 1430], [1450, 1590], [2150, 1500], [2750, 1560], [3270, 1840], [3560, 2380]]);
  const roads = [
    curve([[-220, 330], [600, 600], [1400, 900], [1960, 970], [2650, 900], [3300, 680], [4060, 560]]),
    curve([[760, -180], [1130, 380], [1640, 830], [2060, 1200], [2400, 1690], [2520, 2340]]),
    curve([[2620, -180], [2560, 300], [2300, 760], [1860, 1200], [1330, 1700], [980, 2340]]),
    curve([[-220, 1960], [650, 1810], [1700, 1890], [2700, 2010], [3400, 1700], [4060, 1560]]),
    curve([[1760, -180], [1810, 420], [2090, 900], [2700, 1190], [3400, 1270], [4060, 1130]]),
    curve([[470, -180], [400, 500], [560, 1100], [460, 1700], [560, 2340]]),
    curve([[3520, -180], [3400, 600], [3500, 1200], [3260, 1700], [3080, 2340]]),
    oval(1950, 1060, 980, 680, 0.05, 0.12),
    oval(MIDDLE[0] - 20, MIDDLE[1] + 10, 330, 215, 0.06, -0.3),
    // from here on: rows of lamps without cars
    beside(river, RIVER_HALF + 12), beside(river, -RIVER_HALF - 12),
    oval(PARK.x, PARK.y, PARK.rx * 0.93, PARK.ry * 0.9, 0.02, PARK.turn),
    curve([[2790, 520], [2940, 440], [3040, 320], [3250, 290]]), curve([[2860, 330], [2980, 420], [3090, 440], [3200, 400]]),
    curve([[-220, 1420], [180, 1560], [470, 1540], [900, 1600], [1180, 1800], [1500, 1980], [1780, 2340]]),
  ];

  // a coarse map of what is where: 0 free, 1 avenue, 2 river, 3 park, and from 4 the districts
  const CELL = 6, EDGE = 180, gw = Math.ceil((3840 + 2 * EDGE) / CELL), gh = Math.ceil((2160 + 2 * EDGE) / CELL), map = new Uint8Array(gw * gh);
  const cell = (x: number, y: number) => { const i = Math.floor((x + EDGE) / CELL), j = Math.floor((y + EDGE) / CELL); return i < 0 || j < 0 || i >= gw || j >= gh ? -1 : j * gw + i; };
  const at = (x: number, y: number) => { const c = cell(x, y); return c < 0 ? 1 : map[c]; };
  const stamp = (c: ReturnType<typeof curve>, half: number, value: number) => {
    for (let i = 0; i < POINTS - 1; i++) for (let k = 0; k < 10; k++) {
      const x = c.points[i][0] + (c.points[i + 1][0] - c.points[i][0]) * k / 10, y = c.points[i][1] + (c.points[i + 1][1] - c.points[i][1]) * k / 10;
      for (let u = -half; u <= half; u += CELL) for (let v = -half; v <= half; v += CELL) if (u * u + v * v <= half * half) { const m = cell(x + u, y + v); if (m >= 0) map[m] = value; }
    }
  };
  for (let y = -EDGE; y < 2160 + EDGE; y += CELL) for (let x = -EDGE; x < 3840 + EDGE; x += CELL) {
    const u = x - PARK.x, v = y - PARK.y, c = Math.cos(PARK.turn), s = Math.sin(PARK.turn);
    if (Math.hypot((u * c + v * s) / PARK.rx, (v * c - u * s) / PARK.ry) < 1) map[cell(x, y)] = 3;
  }
  stamp(river, RIVER_HALF + 26, 2);
  const bridge = roads.map(r => r.points.map(p => { let near = 1e9; for (const q of river.points) near = Math.min(near, Math.hypot(p[0] - q[0], p[1] - q[1])); return near < RIVER_HALF + 30 ? 1 : 0; }));
  for (let r = 0; r < AVENUES; r++) stamp(roads[r], HALF[r] + 7, 1);
  stamp(roads[14], 12, 1);

  roads.forEach((r, k) => r.points.forEach((p, i) => put(AT_ROAD + k * POINTS + i, ...p, ...r.along[i], r.length, k < AVENUES ? bridge[k][i] : 0, HALF[k] ?? 9, k)));
  river.points.forEach((p, i) => put(AT_RIVER + i, ...p, ...river.along[i], river.length, 0, RIVER_HALF, 0));

  // the land between avenues falls into districts, each with its own grid
  type Lot = { x: number; y: number; hx: number; hy: number; angle: number; tall: number; semitone: number; district: number; block: number };
  const lots: Lot[] = [], stack: number[] = [];
  let streets = 0, district = 0, blocks = 0;
  const street = (x0: number, y0: number, x1: number, y1: number, id: number, wide: number) => { if (streets < STREETS) put(AT_STREET + streets++, x0, y0, x1, y1, id, random(), Math.hypot(x1 - x0, y1 - y0), wide); };
  const found: { cells: number[]; id: number }[] = [];
  for (let start = 0; start < map.length; start++) {
    if (map[start]) continue;
    const id = 4 + found.length, cells: number[] = [];
    if (id > 250) break;
    map[start] = id; stack.push(start);
    while (stack.length) {
      const c = stack.pop()!, i = c % gw; cells.push(c);
      for (const n of [i ? c - 1 : -1, i < gw - 1 ? c + 1 : -1, c - gw, c + gw]) if (n >= 0 && n < map.length && !map[n]) { map[n] = id; stack.push(n); }
    }
    found.push({ cells, id });
  }
  found.sort((a, b) => b.cells.length - a.cells.length);
  for (const { cells, id } of found) {
    if (cells.length < 90 || district >= DISTRICTS) continue;
    let x = 0, y = 0; for (const c of cells) { x += c % gw; y += Math.floor(c / gw); }
    x = x / cells.length * CELL - EDGE; y = y / cells.length * CELL - EDGE;
    // the grid follows the nearest avenue
    let near = 1e9, angle = 0;
    for (let r = 0; r < AVENUES; r++) roads[r].points.forEach((p, i) => { const d = Math.hypot(p[0] - x, p[1] - y) * (r === 7 ? 1.3 : 1); if (d < near) { near = d; angle = Math.atan2(roads[r].along[i][1], roads[r].along[i][0]); } });
    angle += (random() - 0.5) * 0.24;
    const c = Math.cos(angle), s = Math.sin(angle), world = (u: number, v: number): Point => [x + u * c - v * s, y + u * s + v * c];
    let reach = 0; for (const m of cells) reach = Math.max(reach, Math.hypot(m % gw * CELL - EDGE - x, Math.floor(m / gw) * CELL - EDGE - y));
    put(AT_DISTRICT + district, x, y, c, s, reach, random(), cells.length, 0);

    // rows of blocks. Some cross streets are missing, so blocks differ in length
    const du = 112 + random() * 70, dv = 74 + random() * 30, wide = 8, us: number[] = [], vs: number[] = [];
    for (let u = -reach; u < reach + du; u += du * (0.8 + 0.4 * random())) us.push(u);
    for (let v = -reach; v < reach + dv; v += dv * (0.85 + 0.3 * random())) vs.push(v);
    const line = (from: Point, to: Point) => {
      const l = Math.hypot(to[0] - from[0], to[1] - from[1]), n = Math.ceil(l / 8), ux = (to[0] - from[0]) / l, uy = (to[1] - from[1]) / l;
      let began = -1;
      for (let i = 0; i <= n + 1; i++) {
        const t = Math.min(l, i * 8), inside = i <= n && at(from[0] + ux * t, from[1] + uy * t) === id;
        if (inside && began < 0) began = t;
        if (began >= 0 && (!inside || t - began > 420)) {
          if (t - began > 40) street(from[0] + ux * (began - 10), from[1] + uy * (began - 10), from[0] + ux * (t + (inside ? 0 : 4)), from[1] + uy * (t + (inside ? 0 : 4)), district, wide);
          began = inside ? t : -1;
        }
      }
    };
    for (const v of vs) line(world(-reach, v), world(reach, v));
    for (let j = 0; j < vs.length - 1; j++) {
      const cuts = us.filter((_, i) => i === 0 || i === us.length - 1 || random() > 0.24);
      for (let i = 0; i < cuts.length - 1; i++) {
        line(world(cuts[i], vs[j]), world(cuts[i], vs[j + 1]));
        const block = random(), semitone = (blocks * 29 + Math.floor(blocks / NOTES) * 7) % NOTES, small = 26 + random() * 26;
        let used = false;
        const lot = (u0: number, v0: number, u1: number, v1: number) => {
          const w = u1 - u0, h = v1 - v0;
          if (w < 13 || h < 13) return;
          if (Math.max(w, h) > small * (1 + random() * 0.8) && Math.max(w, h) > 30) {
            const cut = 0.36 + random() * 0.28;
            if (w > h) { lot(u0, v0, u0 + w * cut - 1.5, v1); lot(u0 + w * cut + 1.5, v0, u1, v1); } else { lot(u0, v0, u1, v0 + h * cut - 1.5); lot(u0, v0 + h * cut + 1.5, u1, v1); }
            return;
          }
          let fits = true;
          for (let a = 0; a < 5 && fits; a++) for (let b = 0; b < 5 && fits; b++) fits = at(...world(u0 + w * a / 4, v0 + h * b / 4)) === id;
          if (!fits) { if (Math.max(w, h) > 27) { const cu = (u0 + u1) / 2, cv = (v0 + v1) / 2; if (w > h) { lot(u0, v0, cu - 1, v1); lot(cu + 1, v0, u1, v1); } else { lot(u0, v0, u1, cv - 1); lot(u0, cv + 1, u1, v1); } } return; }
          if (random() < 0.05) return;            // a yard
          const [px, py] = world((u0 + u1) / 2, (v0 + v1) / 2), centre = Math.exp(-(((px - MIDDLE[0]) / 520) ** 2 + ((py - MIDDLE[1]) / 400) ** 2)), east = Math.exp(-((px - 3150) ** 2 + (py - 1080) ** 2) / 200 ** 2);
          const r = random(), tall = (20 + 26 * random()) / Math.max(500, Math.hypot(px - 1920, py - 1080)) + centre * (0.04 + 0.42 * r ** 2.4) + east * 0.09 * r * r;
          lots.push({ x: px, y: py, hx: w / 2, hy: h / 2, angle, tall, semitone, district, block }); used = true;
        };
        lot(cuts[i] + wide + 3, vs[j] + wide + 3, cuts[i + 1] - wide - 3, vs[j + 1] - wide - 3);
        if (used) blocks++;
      }
    }
    district++;
  }
  // far ones first, because those nearer the middle lean over them
  const far = (l: Lot) => Math.hypot(l.x - 1920, l.y - 1080);
  lots.sort((a, b) => far(b) - far(a));
  const kept = lots.filter(l => l.x > -90 && l.x < 3930 && l.y > -90 && l.y < 2250).slice(-BUILDINGS);
  kept.forEach((l, i) => put(AT_BUILDING + i, l.x, l.y, l.hx, l.hy, l.angle, l.tall, l.semitone + NOTES * l.district, l.block));
  [...kept].sort((a, b) => b.tall * (0.3 + far(b) / 900) - a.tall * (0.3 + far(a) / 900)).slice(0, BEACONS).forEach((l, i) => put(AT_BEACON + i, l.x, l.y, l.tall, random()));

  // cars drive in groups one beat's travel apart. The middle of a group is there first, the gaps fill up last
  let car = 0;
  for (let r = 0; r < AVENUES; r++) for (const lane of HALF[r] > 15 ? [-14.5, -5.5, 5.5, 14.5] : [-5.5, 5.5]) {
    const groups = Math.round(roads[r].length / STEP), shift = random();
    for (let g = 0; g < groups; g++) for (let k = 0; k < 6 && car < CARS; k++) {
      const u = (k + 0.7 * random()) / 6, late = Math.min(1, 0.55 * Math.abs(2 * u - 1) + 0.6 * random());
      put(AT_CAR + car++, r, (g + u + shift) * roads[r].length / groups, lane, late, roads[r].closed ? 1 : 0, roads[r].length / groups, random(), 0);
    }
  }
  return out;
}
let made: Float32Array | null = null;

const CITY = /* wgsl */ `
const NOTES = ${NOTES}u; const KICK = ${AT_KICK}u; const KICKS = ${KICKS}u; const DISTRICT = ${AT_DISTRICT}u;
const ROAD = ${AT_ROAD}u; const POINTS = ${POINTS}u; const RIVER = ${AT_RIVER}u; const STREET = ${AT_STREET}u;
const BUILDING = ${AT_BUILDING}u; const CAR = ${AT_CAR}u; const BEACON = ${AT_BEACON}u;
const MIDDLE = vec2f(${MIDDLE[0]}., ${MIDDLE[1]}.);
`;

export const nightCity: SceneEffect = {
  kind: 'scene',
  name: 'night city',
  look: { glow: 0.16, saturation: 1.15 },
  roles: ['plaza', 'blackout', 'tower'],
  params: {
    traffic: { value: 1, min: 0, max: 2,
      from: 'loudness over time', about: 'How many cars are on the road. More when the city is awake.' },
    speed: { value: 1, min: 0.25, max: 2,
      from: 'beat', about: 'How far cars drive each beat. At 1, one group of cars takes the place of the next.' },
    pulse: { value: 0.7, min: 0, max: 1,
      from: 'beat', about: 'How much cars surge on the beat. 0 is a steady flow.' },
    cars: { value: 1, min: 0, max: 3,
      from: 'nothing: a fixed setting', about: 'Brightness of the headlights and tail lights.' },
    lamps: { value: 1, min: 0, max: 3,
      from: 'loudness over time', about: 'Brightness of the street lamps. They dim when the city sleeps.' },
    windows: { value: 1, min: 0, max: 3,
      from: 'nothing: random', about: 'Brightness of ordinary windows. Which ones are lit is random.' },
    notes: { value: 1, min: 0, max: 3,
      from: 'notes', about: 'Brightness of the coloured blocks. Each note has its own buildings.' },
    ring: { value: 1.3, min: 0.2, max: 5,
      from: 'nothing: a fixed setting', about: 'How long a note\'s windows take to go out, in seconds.' },
    surge: { value: 1, min: 0, max: 3,
      from: 'kick', about: 'Brightness of the light that runs out from the centre along the avenues.' },
    snare: { value: 1, min: 0, max: 3,
      from: 'snare', about: 'Strength of the blackout and the white line that brings a district back. Which districts is random.' },
    beacons: { value: 1, min: 0, max: 3,
      from: 'hi-hat', about: 'Brightness of the flashing lights on tall roofs. Which ones is random.' },
    river: { value: 1, min: 0, max: 3,
      from: 'bass', about: 'Brightness of the lights on the river.' },
    sleep: { value: 1, min: 0, max: 1,
      from: 'loudness over time', about: 'How far the city goes dark in quiet passages. 0 keeps it awake.' },
    height: { value: 1, min: 0, max: 1.6,
      from: 'nothing: a fixed setting', about: 'How tall the buildings look.' },
    sway: { value: 70, min: 0, max: 200,
      from: 'slow random drift', about: 'How far the viewpoint drifts, in TV pixels. 0 holds it still.' },
  },
  state: {
    // 0 to 47: a semitone.  a: light of its windows
    // 48: a: how awake the city is, snares so far, last snareAge, snare strength.  b: hats so far, last hatAge, hat strength
    // KICK: the last few kicks.  a: seconds since, strength, last kickAge, kicks so far
    // the rest is the plan and never changes.  District: a: middle, direction of its grid.  b: reach, random
    // road, river: a: position, direction.  b: length, on a bridge, half width, which road
    // street: a: both ends.  b: district, random, length, half width
    // building: a: position, half size.  b: angle, height, semitone + 48 * district, random number of its block
    // car: a: road, distance along it, lane, random.  b: on a ring, distance between groups, random.  beacon: a: position, height, random
    count: COUNT,
    init: i => { made ??= plan(); return i > NOTES && i < AT_DISTRICT ? [9, 0, 0, 0, 0, 0, 0, 0] : Array.from(made.subarray(i * 8, i * 8 + 8)); },
    wgsl: /* wgsl */ `${CITY}
fn step(i: u32) -> State {
  var s = before[i];
  if (i >= DISTRICT) { return s; }
  if (i < NOTES) {
    let level = note(i);
    s.a.x = max(s.a.x * exp(-W.dt / P.ring), smoothstep(.25, .85, level));
    return s;
  }
  if (i >= KICK) {
    s.a.x += W.dt;
    if (W.kickAge < s.a.z) {
      s.a.w += 1.;
      if (u32(s.a.w) % KICKS == i - KICK) { s.a.x = 0.; s.a.y = W.kick; }
    }
    s.a.z = W.kickAge;
    return s;
  }
  // a quiet passage of a normal song still has an energy of about 0.65
  let want = smoothstep(.05, .4, W.energy) * (.25 + .75 * smoothstep(.62, .80, W.energy + .10 * W.build));
  s.a.x += (want - s.a.x) * min(1., W.dt * 1.2);
  if (W.snareAge < s.a.z) { s.a.y += 1.; s.a.w = W.snare; }
  s.a.z = W.snareAge;
  if (W.hatAge < s.b.y) { s.b.x += 1.; s.b.z = W.hat; }
  s.b.y = W.hatAge;
  return s;
}`,
  },
  common: /* wgsl */ `${CITY}
// neighbours on the circle of fifths get neighbouring hues, so a chord's colours belong together
fn pitchColor(i: u32) -> vec3f {
  return array(vec3f(1., .50, .08), vec3f(.05, .62, 1.), vec3f(1., .13, .24), vec3f(.06, .95, .55), vec3f(.60, .20, 1.), vec3f(.95, .74, .12),
    vec3f(.13, .42, 1.), vec3f(1., .28, .10), vec3f(.05, .85, .85), vec3f(1., .13, .56), vec3f(.35, .95, .30), vec3f(.32, .28, 1.))[i % 12u];
}
const SODIUM = vec3f(1., .52, .14); const COOL = vec3f(.72, .87, 1.);
fn eye() -> vec2f { return W.size * .5 + vec2f(sin(W.time * .11), cos(W.time * .083)) * P.sway; }
fn awake() -> f32 { return mix(1., state[48].a.x, P.sleep); }
// the clear space around an object: a plaza's roundabout runs just inside it
fn room(o: Object) -> f32 { return (o.radius * 1.25 + 46.) * o.presence; }
// streets make way for a plaza
fn bend(at: vec2f) -> vec2f {
  var p = at;
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; if (o.role != 0u) { continue; }
    let d = p - o.pos; let r = max(length(d), .5); let wide = room(o) + .01; let x = r / wide;
    if (x < 8.) { p = o.pos + d / r * sqrt(r * r + wide * wide * exp(-x * x * .09)); }
  }
  return p;
}
// is there power here? The edge of a blackout flickers, each thing by itself
fn power(p: vec2f, seed: u32) -> f32 {
  var on = 1.;
  for (var k = 0u; k < W.objectCount; k++) {
    let o = W.objects[k]; if (o.role != 1u) { continue; }
    let x = (length(p - o.pos) - o.radius * 1.2 - 300. * o.presence - 40. * W.kick) / 110. + rand(seed) - .5;
    let flicker = step(rand(seed + u32(W.time * 13.) * 911u), .5 + .5 * x) * (.35 + .65 * rand(seed + u32(W.time * 24.)));
    on *= 1. - o.presence * (1. - select(select(flicker, 1., x > 1.), 0., x < -1.));
  }
  return on;
}
// the last snare in a district.  x: power, y: flash. The light comes back along a line across it
fn snare(p: vec2f, district: u32) -> vec2f {
  let n = u32(state[48].a.y);
  if (n == 0u || W.snareAge > 1.2 || P.snare == 0.) { return vec2f(1., 0.); }
  if ((district + hash(n)) % 8u != 0u) { return vec2f(1., 0.); }
  let d = state[DISTRICT + district];
  let late = W.snareAge - .05 - .24 * clamp(.5 + .5 * dot(p - d.a.xy, d.a.zw) / d.b.x, 0., 1.);
  if (late < 0.) { return vec2f(.08, 0.); }
  return vec2f(1., (exp(-late * 48.) * 1.8 + .16 * exp(-late * 7.)) * state[48].a.w * P.snare);   // a sharp line with a short tail
}
// kicks running outward, at a distance from downtown
fn surge(r: f32) -> f32 {
  var sum = 0.;
  for (var k = 0u; k < KICKS; k++) {
    let s = state[KICK + k]; if (s.a.x > 1.6) { continue; }
    let gone = s.a.x * 2100. - r;                 // sharp in front, a tail behind
    sum += s.a.y * select(exp(gone / 14.), exp(-gone / 170.), gone > 0.) * exp(-s.a.x * 1.1);
  }
  return sum * P.surge;
}
// a row of soft dots: x across, y along in dots, size in the same pixels as x
fn dots(x: f32, y: f32, gap: f32, size: f32) -> f32 {
  let d = vec2f(x, (fract(y) - .5) * gap); return exp(-dot(d, d) / (size * size));
}`,
  background: /* wgsl */ `
fn background(p: vec2f) -> vec3f { return vec3f(.0006, .0006, .0009); }`,
  layers: [
    { name: 'river', instances: 1, vertices: POINTS * 2, wgsl: /* wgsl */ `
fn vert(v: u32, i: u32) -> Corner {
  let s = state[RIVER + v / 2u]; let side = f32(v & 1u) * 2. - 1.; let half = s.b.z + 3.;
  let at = f32(v / 2u) / f32(POINTS - 1u) * s.b.x;
  return Corner(bend(s.a.xy + vec2f(-s.a.w, s.a.z) * side * half), vec2f(side * half, at), vec4f(s.b.z, power(s.a.xy, 7u), 0., 0.), i);
}
fn frag(c: Corner) -> vec4f {
  let x = c.uv.x; let y = c.uv.y; let edge = c.data.x - abs(x); let t = W.time;
  // the current: thin broken lines of light that drift downstream
  let wave = sin(y * .021 - t * .5) + sin(y * .0093 + 2.);
  let rows = (x + 3.5 * wave * smoothstep(0., 40., edge)) / 9.; let row = floor(rows); let seed = u32(row + 40.);
  let drift = y * (.010 + .006 * rand(seed)) - W.beats * (.35 + .3 * rand(seed + 50u)) + rand(seed + 99u) * 40.; let dash = floor(drift);
  let long = .25 + .6 * rand(seed * 71u + u32(dash + 9000.)); let u = (fract(drift) - .5) / long * 2.;
  let lines = exp(-pow((fract(rows) - .5) * 9. / 1.5, 2.)) * smoothstep(1., .3, abs(u)) * rand(seed * 37u + u32(dash + 9000.));
  // bass swells down the river
  let swell = pow(.5 + .5 * sin(y * .0052 - W.beats * 1.5708), 2.);
  let bass = W.bass * W.bass * (.25 + 1.2 * swell) * P.river;
  let middle = smoothstep(0., 30., edge);
  var l = vec3f(.0008, .0018, .0036) + vec3f(.05, .30, .80) * lines * (.05 + 2.4 * bass) * middle;
  l += vec3f(.001, .006, .014) * bass * middle;
  // lamps of the quays, mirrored near the banks
  let mirror = exp(-pow((fract(y / 46.) - .5) * 46. / 3.2, 2.)) * smoothstep(46., 4., edge) * (.6 + .4 * sin(x * .5 + t * 2. + floor(y / 46.) * 2.4));
  l += SODIUM * mirror * .10 * P.lamps * c.data.y;
  return vec4f(l, 1.) * smoothstep(0., 3., edge);
}` },
    { name: 'streets', instances: STREETS, vertices: 18, wgsl: /* wgsl */ `
fn vert(v: u32, i: u32) -> Corner {
  let s = state[STREET + i]; let t = f32(v / 2u) / 8.; let side = f32(v & 1u) * 2. - 1.;
  if (s.b.z == 0.) { return Corner(vec2f(-9e3), vec2f(0.), vec4f(0.), i); }
  let u = (s.a.zw - s.a.xy) / s.b.z; let mid = mix(s.a.xy, s.a.zw, t); let district = u32(s.b.x);
  let p = bend(mid + vec2f(-u.y, u.x) * side * 10.);
  let sn = snare(mid, district);
  // streets dim with the city, not all together
  let on = .30 + .70 * smoothstep(-.12, .12, awake() - s.b.y * .8);
  return Corner(p, vec2f(side * 10., t * s.b.z), vec4f(power(mid, i * 9u + v / 2u) * sn.x * on, sn.y, state[DISTRICT + district].b.y, s.b.z), i);
}
fn frag(c: Corner) -> vec4f {
  let n = max(1., round(c.data.w / 30.)); let y = c.uv.y / c.data.w * n; let gap = c.data.w / n;
  let tint = mix(SODIUM, vec3f(.80, .86, .92), step(.70, c.data.z));
  let ground = exp(-c.uv.x * c.uv.x / 34.);
  let lamp = dots(c.uv.x, y, gap, 2.1) * .55 + dots(c.uv.x, y, gap, 7.) * .035;
  return vec4f(tint * (ground * .0045 + lamp) * P.lamps * c.data.x + COOL * lamp * c.data.y * 1.2, 0.);
}` },
    { name: 'avenues', instances: ROADS, vertices: POINTS * 2, wgsl: /* wgsl */ `
fn vert(v: u32, n: u32) -> Corner {
  let i = ${ROADS - 1}u - n; let s = state[ROAD + i * POINTS + v / 2u]; let side = f32(v & 1u) * 2. - 1.; let half = s.b.z + 6.;
  let at = f32(v / 2u) / f32(POINTS - 1u) * s.b.x; let across = vec2f(-s.a.w, s.a.z);
  let p = bend(s.a.xy); let q = bend(s.a.xy + s.a.zw * 8.);      // keep its width where it bends
  let along = normalize(q - p + vec2f(1e-4, 0.));
  return Corner(p + vec2f(-along.y, along.x) * side * half, vec2f(side * half, at), vec4f(s.b.y, power(s.a.xy, i * 200u + v / 2u), s.b.z, s.b.x), i);
}
fn frag(c: Corner) -> vec4f {
  let x = abs(c.uv.x); let y = c.uv.y; let on = c.data.y * P.lamps; let up = .45 + .55 * awake();
  let n = round(c.data.w / 46.);
  if (c.id >= ${AVENUES}u) {                      // quays and paths
    let quay = c.id < ${AVENUES + 2}u;
    let m = round(c.data.w / select(30., 46., quay)); let d = c.data.w / m;
    let lamp = dots(x, y / d, d, 2.4) * .8 + dots(x, y / d, d, 8.) * .04;
    return vec4f(select(vec3f(.70, .95, .80) * .55, SODIUM, quay) * lamp * on * up, 0.);
  }
  let gap = c.data.w / n;
  let half = c.data.z; let cover = smoothstep(half + 6., half + 3., x);
  var l = vec3f(.0011, .0010, .0011) + SODIUM * .0032 * on * up * smoothstep(half + 6., 6., x);
  // lamps on both sides, in turn
  let row = y / gap + select(0., .5, c.uv.x > 0.);
  l += SODIUM * (dots(x - half, row, gap, 2.5) * 1.1 + dots(x - half, row, gap, 9.) * .06) * on * up;
  l += COOL * c.data.x * on * up * (.42 * exp(-pow((x - half - 1.) / 1.5, 2.)) + .9 * dots(x - half - 1., y / gap * 2., gap * .5, 2.4));   // bridges
  // the surge: both kerbs light up like wires
  let s = surge(length(c.pos - MIDDLE)) * c.data.y;
  l += vec3f(1., .80, .46) * s * (2.8 * exp(-pow((x - half) / 2.1, 2.)) + .03);
  return vec4f(l * max(cover, .001), cover);
}` },
    { name: 'cars', instances: CARS, vertices: 4, wgsl: /* wgsl */ `
fn onRoad(road: u32, s: f32, lane: f32) -> vec2f {
  let x = clamp(s, 0., .99999) * f32(POINTS - 1u); let k = u32(x); let a = state[ROAD + road * POINTS + k].a; let b = state[ROAD + road * POINTS + k + 1u].a;
  let q = mix(a, b, x - f32(k)); return q.xy + vec2f(-q.w, q.z) * lane;
}
fn vert(v: u32, i: u32) -> Corner {
  let c = state[CAR + i]; let uv = vec2f(f32(v & 1u), f32(v >> 1u)) * 2. - 1.;
  let show = smoothstep(-.04, .04, P.traffic * (.10 + .58 * awake()) - c.a.w);
  if (c.b.y == 0. || show == 0.) { return Corner(vec2f(-9e3), uv, vec4f(0.), i); }
  let road = u32(c.a.x); let far = state[ROAD + road * POINTS].b.x; let way = sign(c.a.z);   // on the right
  let beats = W.beats + P.pulse * sin((W.beats - .1) * 6.28318) * .13;
  let s = fract((c.a.y + way * beats * P.speed * c.b.y) / far + 8.);
  let at = onRoad(road, s, c.a.z); let to = onRoad(road, fract(s + way * 6. / far), c.a.z);
  let p = bend(at); let u = normalize(bend(to) - p + vec2f(1e-4, 0.));
  var seen = show * smoothstep(0., .01, s) * smoothstep(1., .99, s);
  if (c.b.x > 0.) { seen = show; }
  for (var k = 0u; k < W.objectCount; k++) {      // under a plaza the roundabout's own cars take over
    let o = W.objects[k]; if (o.role == 0u) { seen *= smoothstep(room(o) + 2., room(o) + 22., length(p - o.pos)); }
  }
  return Corner(p + (u * uv.x * 24. + vec2f(-u.y, u.x) * uv.y * 9.), uv * vec2f(24., 9.), vec4f(seen, c.b.z, .5 + .5 * dot(u, normalize(eye() - p + vec2f(.1, 0.))), 0.), i);
}
fn frag(c: Corner) -> vec4f {
  let x = c.uv.x; let y = abs(c.uv.y);
  let head = exp(-(pow((x - 5.) / 2.3, 2.) + pow((y - 1.7) / 1.7, 2.)));
  let tail = exp(-(pow((x + 6.) / 2.1, 2.) + pow((y - 1.7) / 1.6, 2.)));
  let beam = smoothstep(5., 9., x) * smoothstep(24., 7., x) * exp(-pow(c.uv.y / (1.5 + .16 * x), 2.));
  let tint = mix(vec3f(1., .86, .62), vec3f(.80, .91, 1.), step(.45, c.data.y));
  // headlights show from in front: cars coming towards the middle look white, those leaving look red
  let front = smoothstep(.15, .85, c.data.z);
  return vec4f((tint * (head * 2.6 + beam * .16) * mix(.12, 1., front) + vec3f(1., .035, .02) * tail * mix(2.1, .2, front)) * c.data.x * P.cars, 0.);
}` },
    { name: 'buildings', instances: BUILDINGS, vertices: 18, wgsl: /* wgsl */ `
fn vert(v: u32, i: u32) -> Corner {
  let s = state[BUILDING + i]; let part = v / 6u; let k = u32(clamp(i32(v % 6u) - 1, 0, 3));   // two walls, then the roof
  let e = eye(); var high = s.b.y * P.height; var size = s.a.zw; let base = bend(s.a.xy);
  for (var n = 0u; n < W.objectCount; n++) {      // none on a plaza
    let o = W.objects[n]; if (o.role != 0u) { continue; }
    let k = smoothstep(room(o) + 24., room(o) + 90., length(base - o.pos)); size *= k; high *= k;
  }
  if (size.x < 2.) { return Corner(vec2f(-9e3), vec2f(0.), vec4f(0.), i); }
  let co = cos(s.b.x); let si = sin(s.b.x); let q = e - base; let local = vec2f(q.x * co + q.y * si, q.y * co - q.x * si);
  let q0 = W.size * .5 - s.a.xy; let local0 = vec2f(q0.x * co + q0.y * si, q0.y * co - q0.x * si);
  let corner = vec2f(f32(k & 1u), f32(k >> 1u));
  var at = (corner * 2. - 1.) * size; var up = 1.; var uv = at; var data = vec4f(size, 0., 0.);
  let sn = snare(s.a.xy, u32(s.b.z) / NOTES);
  data.z = power(s.a.xy, i) * sn.x; data.w = sn.y;
  if (part < 2u) {
    // the wall that faces the eye, with a whole number of windows across and floors up
    let wide = select(size.x, size.y, part == 0u); let deep = select(size.y, size.x, part == 0u);
    let see = select(local.y, local.x, part == 0u); let see0 = select(local0.y, local0.x, part == 0u);
    let out = sign(see) * deep; let along = (corner.x * 2. - 1.) * wide;
    at = select(vec2f(along, out), vec2f(out, along), part == 0u); up = corner.y;
    let across = max(1., round(wide * 2. / 8.5)); let floors = max(1., round((abs(see0) - deep) * high / 7.));
    uv = corner * vec2f(across, floors); data.x = across; data.y = floors; data.w = -1. - sn.y;
    if (abs(see) < deep) { at = vec2f(0.); }
  }
  let ground = base + vec2f(at.x * co - at.y * si, at.x * si + at.y * co);
  return Corner(e + (ground - e) * (1. + high * up), uv, data, i * 4u + part);
}
// lit part of a row of windows, averaged over a pixel w wide
fn pane(x: f32, w: f32, duty: f32) -> f32 {
  let a = x - .5 * (1. - duty) - .5 * w; let b = a + w;
  return clamp((floor(b) * duty + min(fract(b), duty) - floor(a) * duty - min(fract(a), duty)) / w, 0., 1.);
}
fn frag(c: Corner) -> vec4f {
  let w = max(fwidth(c.uv), vec2f(1e-4)); let i = c.id / 4u; let s = state[BUILDING + i];
  let semitone = u32(s.b.z) % NOTES; let level = state[semitone].a.x * P.notes; let tint = pitchColor(semitone);
  // its block is asleep or awake
  let up = smoothstep(-.05, .05, awake() * 1.1 - s.b.w);
  if (c.data.w < 0.) {
    let flash = -1. - c.data.w; let room = vec2u(max(floor(c.uv), vec2f(0.))); let seed = c.id * 977u + room.x * 31u + room.y * 1013u;
    let glass = pane(c.uv.x, w.x, .52) * pane(c.uv.y, w.y, .5); let tiny = smoothstep(.5, 1.1, max(w.x, w.y));
    let r = rand(seed);
    let idle = mix(step(r, .05 + .30 * up), .05 + .30 * up, tiny);
    let sung = mix(step(rand(seed + 5u), level * 1.15) * step(.02, level), level, tiny);     // they go out one by one
    let warm = mix(vec3f(1., .66, .30), COOL, step(.62, rand(i * 3u + 1u)));
    var l = warm * idle * (.16 + .60 * pow(rand(seed + 9u), 2.)) * P.windows * (1. - .8 * min(level, 1.));
    l += tint * sung * (.6 + 2.2 * min(level, 1.)) + COOL * flash * .25;
    let low = 1. - c.uv.y / c.data.y;
    let wall = SODIUM * .010 * low * low * P.lamps + tint * .012 * level;
    return vec4f(vec3f(.0008, .0008, .0012) + (wall + l * glass) * c.data.z, 1.);
  }
  // the roof: black, with a thin edge that catches light
  let edge = c.data.xy - abs(c.uv); let d = min(edge.x, edge.y);
  let line = smoothstep(3.6, 2.2, d) * smoothstep(0., 1.4, d);
  let tall = smoothstep(.03, .15, s.b.y);
  var l = mix(vec3f(.009, .007, .006), vec3f(.020, .025, .034), tall) * line * (.4 + .6 * up);
  l += tint * level * sqrt(level) * (line * 1.1 + .008) + COOL * c.data.w * (line * 1.1 + .012);
  return vec4f(vec3f(.0005, .0006, .0009) + l * c.data.z, 1.);
}` },
    { name: 'beacons', instances: BEACONS, vertices: 4, wgsl: /* wgsl */ `
fn vert(v: u32, i: u32) -> Corner {
  let s = state[BEACON + i]; let uv = vec2f(f32(v & 1u), f32(v >> 1u)) * 2. - 1.; let e = eye(); let base = bend(s.a.xy);
  let hats = state[48].b; let mine = step(rand(i * 37u + u32(hats.x) * 101u), .38);
  let flash = mine * exp(-W.hatAge * 11.) * hats.z * 1.5; var on = power(s.a.xy, i + 77u);
  for (var k = 0u; k < W.objectCount; k++) { let o = W.objects[k]; if (o.role == 0u) { on *= smoothstep(room(o) + 60., room(o) + 91., length(base - o.pos)); } }
  let half = 14.;
  return Corner(e + (base - e) * (1. + s.a.z * P.height) + uv * half, uv * half, vec4f(on, flash * P.beacons, s.a.w, 0.), i);
}
fn frag(c: Corner) -> vec4f {
  let r = length(c.uv); let q = abs(c.uv); let dim = exp(-r * r / 5.); let core = exp(-r * r / 9.);
  let star = exp(-q.x * .32 - q.y * q.y * .9) + exp(-q.y * .32 - q.x * q.x * .9);
  let tint = mix(vec3f(1., .10, .06), vec3f(.9, .95, 1.), step(.55, c.data.z));
  return vec4f((vec3f(1., .06, .03) * dim * .25 * P.beacons + tint * c.data.y * (core * 3. + star * .8) * smoothstep(14., 9., r)) * c.data.x, 0.);
}` },
    { name: 'objects', instances: 16, vertices: 4, wgsl: /* wgsl */ `
fn vert(v: u32, i: u32) -> Corner {
  let uv = vec2f(f32(v & 1u), f32(v >> 1u)) * 2. - 1.;
  if (i >= W.objectCount || W.objects[i].role == 1u) { return Corner(vec2f(-9e3), uv, vec4f(0.), i); }
  let o = W.objects[i]; let half = select(room(o) + 30., o.radius * 1.15 + 250., o.role == 2u);
  return Corner(o.pos + uv * half, uv * half, vec4f(o.color.rgb, o.presence), i);
}
fn frag(c: Corner) -> vec4f {
  let o = W.objects[c.id]; let r = length(c.uv); let angle = atan2(c.uv.x, c.uv.y); let show = c.data.w;
  if (o.role == 0u) {
    // the roundabout: dark road between two rings of lamps
    let big = room(o); let ring = r - big; let cover = smoothstep(16., 12., ring);
    let n = round(big * 6.2832 / 40.); let y = angle / 6.2832 * n;
    var l = vec3f(.0012) + SODIUM * .008 * smoothstep(16., 4., abs(ring + 4.));
    l += mix(SODIUM, c.data.rgb, .6) * (dots(ring + 24., y, 40., 2.6) * 1.4 + exp(-pow((ring + 30.) / 1.6, 2.)) * (.3 + 1.3 * W.kick));
    l += SODIUM * dots(ring - 9., y + .5, 40., 2.4) * .9;
    return vec4f(l * cover, cover) * show;
  }
  // the tower: sixteen bands as columns of windows on each side, low notes at the bottom
  let inner = o.radius * 1.15 + 14.; let x = abs(angle) / 3.14159 * 16.; let k = min(u32(x), 15u);
  let h = (r - inner) / 11.; let cell = floor(h); let wide = r * 3.14159 / 16.;
  let side = abs(fract(x) - .5) * wide; let bar = min(wide * .5 - 5., 13.);
  let pane = smoothstep(bar + .8, bar - .8, side) * smoothstep(.12, .26, fract(h)) * smoothstep(.88, .74, fract(h)) * step(0., cell) * step(cell, 17.5);
  let level = pow(band(k), 1.5) * 24.; let lit = smoothstep(-.2, .8, level - cell);
  let tip = lit * smoothstep(2., 1., level - cell);
  let cover = smoothstep(inner + 240., inner + 200., r);
  var l = vec3f(.0008) + mix(COOL, c.data.rgb, .75) * pane * (.012 + lit * (.5 + .7 * cell / 18.)) + vec3f(1., .96, .9) * pane * tip * 1.3;
  l += COOL * exp(-pow((r - inner + 7.) / 1.7, 2.)) * (.5 + W.level);
  return vec4f(l * cover, cover * .985) * show;
}` },
    { name: 'roundabouts', instances: 16 * 28, vertices: 4, wgsl: /* wgsl */ `
fn vert(v: u32, i: u32) -> Corner {
  let k = i / 28u; let n = i % 28u; let uv = vec2f(f32(v & 1u), f32(v >> 1u)) * 2. - 1.;
  if (k >= W.objectCount || W.objects[k].role != 0u) { return Corner(vec2f(-9e3), uv, vec4f(0.), i); }
  let o = W.objects[k]; let far = room(o) - select(11., 2., n % 2u == 0u); let show = smoothstep(-.04, .04, P.traffic * (.25 + .65 * awake()) - rand(i * 5u));
  let beats = W.beats + P.pulse * sin((W.beats - .1) * 6.28318) * .13;
  let a = (f32(n / 4u) + f32(n % 4u) * .15 - beats * P.speed) * .8976;          // seven groups, one step a beat
  let u = vec2f(sin(a), -cos(a));
  return Corner(o.pos + vec2f(cos(a), sin(a)) * far + u * uv.x * 14. + vec2f(-u.y, u.x) * uv.y * 9., uv * vec2f(14., 9.), vec4f(show * o.presence, rand(i), 0., 0.), i);
}
fn frag(c: Corner) -> vec4f {
  let x = c.uv.x; let y = abs(c.uv.y) - 1.7;
  let head = exp(-(pow((x - 5.) / 2.3, 2.) + pow(y / 1.7, 2.))); let tail = exp(-(pow((x + 6.) / 2.1, 2.) + pow(y / 1.6, 2.)));
  return vec4f((mix(vec3f(1., .86, .62), COOL, step(.45, c.data.y)) * head * 2.1 + vec3f(1., .035, .02) * tail * 1.7) * c.data.x * P.cars, 0.);
}` },
  ],
};
