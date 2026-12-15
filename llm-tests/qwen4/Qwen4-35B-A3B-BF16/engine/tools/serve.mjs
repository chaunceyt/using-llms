// Zero-dependency dev server for offline environments (npm registry unreachable).
// Serves the Vite-style project layout: transpiles src/**/*.ts on the fly using
// Node's native type stripping, and rewrites bare/import-map specifiers so the
// browser can load ES modules directly.
//
// On a machine with network access, `npm run dev:vite` uses real Vite instead —
// the project layout (index.html -> /src/main.ts) is standard Vite.

import http from 'node:http';
import { readFile, stat } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { stripTypeScriptTypes } from 'node:module';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const DIST_MODE = process.argv.includes('--dist');
const SERVE_ROOT = DIST_MODE ? path.join(ROOT, 'dist') : ROOT;
const PORT = Number(process.env.PORT || (DIST_MODE ? 4173 : 5173));

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.ts': 'text/javascript; charset=utf-8', // NOT video/mp2t (system MIME db default)
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.svg': 'image/svg+xml',
  '.ico': 'image/x-icon',
  '.wasm': 'application/wasm',
  '.woff2': 'font/woff2',
  '.webm': 'video/webm',
};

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

async function loadFile(filePath) {
  const isTsSource = filePath.endsWith('.ts') && !filePath.includes('node_modules');
  const isThreeAddon = filePath.includes('/node_modules/three/examples/');
  if (isTsSource || isThreeAddon) {
    let src = await readFile(filePath, 'utf8');
    if (isTsSource) src = stripTypeScriptTypes(src, { mode: 'transform' });
    return { body: rewriteImports(src), type: 'text/javascript; charset=utf-8' };
  }
  const body = await readFile(filePath);
  const type = MIME[path.extname(filePath).toLowerCase()] || 'application/octet-stream';
  return { body, type };
}

async function resolvePath(pathname) {
  let filePath = path.join(SERVE_ROOT, pathname);
  if (!filePath.startsWith(SERVE_ROOT)) return null;
  if (existsSync(filePath)) {
    const s = await stat(filePath);
    if (!s.isDirectory()) return filePath;
    filePath = path.join(filePath, 'index.html');
    if (existsSync(filePath)) return filePath;
    return null;
  }
  // module requests for transpiled output: /src/foo.js -> /src/foo.ts
  if (!DIST_MODE && filePath.endsWith('.js')) {
    const alt = filePath.slice(0, -3) + '.ts';
    if (existsSync(alt)) return alt;
  }
  return null;
}

const server = http.createServer(async (req, res) => {
  try {
    const url = new URL(req.url || '/', 'http://localhost');
    let pathname = decodeURIComponent(url.pathname);
    if (pathname.endsWith('/')) pathname += 'index.html';

    const filePath = await resolvePath(pathname);
    if (!filePath) {
      res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' }).end('Not found: ' + pathname);
      return;
    }

    const { body, type } = await loadFile(filePath);
    res.writeHead(200, { 'Content-Type': type, 'Cache-Control': 'no-store' });
    res.end(body);
  } catch (err) {
    res.writeHead(500, { 'Content-Type': 'text/plain; charset=utf-8' }).end('Server error: ' + (err && err.message));
  }
});

server.listen(PORT, () => {
  console.log(`V8 simulator ${DIST_MODE ? 'preview' : 'dev'} server: http://localhost:${PORT}/`);
});