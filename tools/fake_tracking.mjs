// Stands in for the client's /ws/tracking: two objects and a hand, 15 times a second, in the format
// of superconductor_client's docs/CAMERA_PROTOCOL.md.   npm run fake-tracking   then open
// http://localhost:9110/?tracking=ws://localhost:9111/ws/tracking
import { WebSocketServer } from 'ws';
const port = +(process.argv[2] ?? 9111), wss = new WebSocketServer({ port, host: '127.0.0.1', path: '/ws/tracking' });
let seq = 0;
const box = (x, y, r) => [x - r, y - r, x + r, y + r].map(Math.round);
setInterval(() => {
  const t = performance.now() / 1000;
  const text = JSON.stringify({
    type: 'overlay', seq: seq++, width: 960, height: 540,
    objects: [
      { identity: 1, track_id: 1, class_name: 'toy', box: box(480 + 300 * Math.sin(t * 0.7), 270 + 150 * Math.cos(t * 0.9), 45), color: '#ff7a30', coasted: false },
      { identity: 2, track_id: 2, class_name: 'toy', box: box(250, 380, 35), color: '#40ffc0', coasted: Math.sin(t) > 0.8 },
    ],
    hands: [box(700 + 80 * Math.sin(t * 2), 180, 50)],
  });
  for (const c of wss.clients) c.send(text);
}, 1000 / 15);
console.log(`ws://localhost:${port}/ws/tracking`);
