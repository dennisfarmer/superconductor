import { defineConfig } from 'vite';
import { claude } from './tools/claude-plugin.ts';
import { looks } from './tools/looks-plugin.ts';

// Browsers don't let a page read the music server's /tempo/status directly, so it goes through here.
export default defineConfig({
  plugins: [looks(), claude()],
  // var/chrome is the browser's own profile, which changes all the time
  server: { watch: { ignored: ['**/var/**', '**/reference/**'] }, proxy: { '/superconductor': { target: 'http://localhost:9000', rewrite: path => path.replace(/^\/superconductor/, '') } } },
});
