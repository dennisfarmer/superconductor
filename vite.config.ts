import { defineConfig } from 'vite';

// Browsers don't let a page read the music server's /tempo/status directly, so it goes through here.
export default defineConfig({
  // var/chrome is the browser's own profile, which changes all the time
  server: { watch: { ignored: ['**/var/**', '**/reference/**'] }, proxy: { '/superconductor': { target: 'http://localhost:9000', rewrite: path => path.replace(/^\/superconductor/, '') } } },
});
