// Zero-dependency static server for the diorama.
// Serves the project as plain ES modules and rewrites the bare "three" /
// "three/addons/" specifiers to the vendored copies under node_modules/three,
// so the app runs offline with a single command: `npm start`.

import http from 'node:http';
import { readFile, stat } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '.');
const PORT = Number(process.env.PORT || 5173);

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.svg': 'image/svg+xml',
  '.ico': 'image/x-icon',
  '.wasm': 'application/wasm',
};

function mapSpecifier(spec) {
  if (spec === 'three') return '/node_modules/three/build/three.module.js';
  if (spec.startsWith('three/addons/'))
    return '/node_modules/three/examples/jsm/' + spec.slice('three/addons/'.length);
  if (spec.startsWith('three/examples/jsm/'))
    return '/node_modules/three/' + spec;
  return spec;
}

function rewriteImports(code) {
  return code.replace(
    /(from\s*|import\s*\(\s*|import\s*|export\s+\*\s+from\s*)(['"])([^'"]+)\2/g,
    (m, pre, q, spec) => pre + q + mapSpecifier(spec) + q,
  );
}

async function loadFile(filePath) {
  const isModule = filePath.endsWith('.js') || filePath.endsWith('.mjs');
  if (isModule) {
    const src = await readFile(filePath, 'utf8');
    return { body: rewriteImports(src), type: 'text/javascript; charset=utf-8' };
  }
  const body = await readFile(filePath);
  const type = MIME[path.extname(filePath).toLowerCase()] || 'application/octet-stream';
  return { body, type };
}

async function resolvePath(pathname) {
  let filePath = path.join(ROOT, pathname);
  if (!filePath.startsWith(ROOT)) return null;
  if (existsSync(filePath)) {
    const s = await stat(filePath);
    if (!s.isDirectory()) return filePath;
    filePath = path.join(filePath, 'index.html');
    return existsSync(filePath) ? filePath : null;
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
  console.log(`Subway diorama running at  http://localhost:${PORT}/`);
  console.log('Drag to orbit (360°), scroll or pinch to zoom. Auto-orbit resumes when idle.');
});