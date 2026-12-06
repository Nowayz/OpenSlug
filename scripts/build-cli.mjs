import { build } from 'esbuild';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const outDir = path.join(root, 'dist-cli');
fs.mkdirSync(outDir, { recursive: true });

for (const name of ['openslug-font', 'openslug-icon']) {
  const entry = path.join(root, 'src', 'cli', `${name}.ts`);
  const outfile = path.join(outDir, `${name}.mjs`);
  await build({
    entryPoints: [entry],
    outfile,
    bundle: true,
    platform: 'node',
    format: 'esm',
    target: 'node18',
    sourcemap: false,
    minify: false,
  });
  try {
    fs.chmodSync(outfile, 0o755);
  } catch {
    // Windows chmod no-op
  }
  const bytes = fs.statSync(outfile).size;
  console.log(`Built CLI: dist-cli/${name}.mjs (${(bytes / 1024).toFixed(1)} KiB)`);
}
