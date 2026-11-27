import { defineConfig } from 'vite';

// The Python API runs on :8000; the dev server forwards /api calls to it,
// so the browser sees a single origin and no CORS setup is needed.
// TRYON_API overrides the target, e.g. to run a second copy on other ports.
export default defineConfig({
  server: {
    port: 5173,
    proxy: { '/api': process.env.TRYON_API ?? 'http://127.0.0.1:8000' },
  },
  // three.js alone is ~600 kB minified; that is expected for a 3D app.
  build: { chunkSizeWarningLimit: 800 },
});
