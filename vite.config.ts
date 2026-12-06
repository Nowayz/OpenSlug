import { defineConfig } from 'vite';
import fs from 'node:fs';
import path from 'node:path';

/**
 * Serves the sibling ../Fonts and ../Albums .slug asset directories during dev & preview
 * so the OpenSlug WebGPU demo can load the original SlugDemo assets directly without duplicating them.
 */
function serveSlugAssetsPlugin() {
  const parentDir = path.resolve(__dirname, '..');
  const handler = (req: any, res: any, next: any) => {
    const urlPath: string = (req.url || '').split('?')[0];
    if (urlPath.startsWith('/slug-assets/')) {
      const rel = urlPath.slice('/slug-assets/'.length);
      const safeRel = path.normalize(rel).replace(/^(\.\.(\/|\\|$))+/, '');
      if (safeRel.startsWith('Fonts') || safeRel.startsWith('Albums')) {
        const absPath = path.join(parentDir, safeRel);
        if (fs.existsSync(absPath) && fs.statSync(absPath).isFile()) {
          res.setHeader('Content-Type', 'application/octet-stream');
          res.setHeader('Cache-Control', 'public, max-age=3600');
          fs.createReadStream(absPath).pipe(res);
          return;
        }
      }
    }
    next();
  };

  return {
    name: 'serve-slug-assets',
    configureServer(server: any) {
      server.middlewares.use(handler);
    },
    configurePreviewServer(server: any) {
      server.middlewares.use(handler);
    },
  };
}

export default defineConfig({
  base: './',
  plugins: [serveSlugAssetsPlugin()],
  server: {
    port: 5173,
    strictPort: false,
  },
  build: {
    target: 'es2022',
  },
});
