import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import { jointTileService } from './scripts/joint-tile-service.mjs';

export default defineConfig({
  cacheDir: '.vite-cache',
  plugins: [react(), jointTileService()],
});
