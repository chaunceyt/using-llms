// Standard Vite config — used when dependencies are installed from a registry
// (`npm install && npm run dev:vite`). The bundled `tools/` scripts provide an
// equivalent zero-dependency dev/build path for offline environments.
import { defineConfig } from 'vite';

export default defineConfig({
  base: './',
  server: { port: 5173, open: false },
  build: { target: 'es2022', outDir: 'dist-vite' },
});