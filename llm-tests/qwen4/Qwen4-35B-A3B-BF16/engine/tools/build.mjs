// Zero-dependency production build for offline environments.
// Transpiles src/**/*.ts with Node's native type stripping into dist/,
// rewrites module specifiers, and vendors the three.js files the app uses.
//
// On a machine with network access, `npm run build:vite` runs the real Vite
// build instead (tsc --noEmit && vite build).

import { readFile, writeFile, readdir, mkdir, cp, rm } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { stripTypeScriptTypes } from 'node:module';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const DIST = path.join(ROOT, 'dist');

const THREE_BUILD_FILES = ['three.module.js', 'three.core.js'];

function mapSpecifier(spec) {
  if (spec === 'three') return '/node_modules/three/build/three.module.js';
  if (spec.startsWith('three/addons/')) return '/node_modules/three/examples/jsm/' + spec.slice('three/addons/'.length);
  if (spec.startsWith('three/examples/jsm/')) return '/node_modules/three/' + spec;
  if (/^\.{1,2}\//.test(spec) && spec.endsWith('.ts')) return spec.slice(0, -3) + '.js';
  return spec;
}

function rewriteImports(code) {
  return code.replace(
    /(from\s*|import\s*\(\s*|import\s*|export\s*\*\s*from\s*)(['"])([^'"]+)\2/g,
    (m, pre, q, spec) => pre + q + mapSpecifier(spec) + q,
  );
}

async function walk(dir) {
  const out = [];
  for (const entry of await readdir(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) out.push(...(await walk(full)));
    else out.push(full);
  }
  return out;
}

async function build() {
  await rm(DIST, { recursive: true, force: true });
  await mkdir(DIST, { recursive: true });

  // 1. Transpile src/
  const srcDir = path.join(ROOT, 'src');
  let count = 0;
  for (const file of await walk(srcDir)) {
    const rel = path.relative(ROOT, file);
    const dest = path.join(DIST, rel.replace(/\.ts$/, '.js'));
    if (file.endsWith('.ts')) {
      const js = stripTypeScriptTypes(await readFile(file, 'utf8'), { mode: 'transform' });
      await mkdir(path.dirname(dest), { recursive: true });
      await writeFile(dest, rewriteImports(js));
      count++;
    } else {
      await mkdir(path.dirname(dest), { recursive: true });
      await cp(file, dest);
    }
  }

  // 2. Vendor three.js runtime files
  for (const f of THREE_BUILD_FILES) {
    const src = path.join(ROOT, 'node_modules/three/build', f);
    const dest = path.join(DIST, 'node_modules/three/build', f);
    await mkdir(path.dirname(dest), { recursive: true });
    await cp(src, dest);
  }
  const jsmSrc = path.join(ROOT, 'node_modules/three/examples/jsm');
  if (existsSync(jsmSrc)) {
    for (const file of await walk(jsmSrc)) {
      const rel = path.relative(jsmSrc, file);
      const dest = path.join(DIST, 'node_modules/three/examples/jsm', rel);
      await mkdir(path.dirname(dest), { recursive: true });
      await writeFile(dest, rewriteImports(await readFile(file, 'utf8')));
    }
  }

  // 3. index.html (entry already points at /src/main.js — see note in index.html)
  const html = await readFile(path.join(ROOT, 'index.html'), 'utf8');
  await writeFile(path.join(DIST, 'index.html'), html);

  // 4. Optional static assets
  if (existsSync(path.join(ROOT, 'public'))) {
    await cp(path.join(ROOT, 'public'), DIST, { recursive: true });
  }

  console.log(`Build complete: ${count} TypeScript files transpiled -> dist/`);
}

build().catch((err) => {
  console.error(err);
  process.exit(1);
});