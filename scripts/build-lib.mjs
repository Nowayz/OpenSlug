import { build } from 'esbuild';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const outDir = path.join(root, 'dist');
fs.mkdirSync(outDir, { recursive: true });

const outfile = path.join(outDir, 'index.js');
await build({
  entryPoints: [path.join(root, 'src', 'index.ts')],
  outfile,
  bundle: true,
  platform: 'neutral',
  format: 'esm',
  target: 'es2022',
  sourcemap: true,
  minify: false,
});

const bytes = fs.statSync(outfile).size;
console.log(`Built library: dist/index.js (${(bytes / 1024).toFixed(1)} KiB)`);
