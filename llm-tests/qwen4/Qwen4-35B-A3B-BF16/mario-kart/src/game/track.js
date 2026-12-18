// Turbo Kart — track builder (CONTRACT §5.1).
//
// createTrack(def) turns a track definition (src/game/tracks/*.js) into a
// complete racing surface: spline curve, fast spatial queries (project /
// surfaceAt / respawnPoint), grid + checkpoint + item-box + boost-pad data,
// and all static meshes (road ribbon, curbs, start line, gantry, pads).
//
// Conventions (CONTRACT §0):
//   - Y up, 1 unit = 1 m. Closed loop parameter order = racing direction.
//   - Lateral '+' is to the RIGHT of the tangent: right = tangent × up.
//   - All canvas work is guarded by `typeof document !== 'undefined'` so the
//     module is importable and testable in Node.

import * as THREE from 'three';

// Polyline resolution used by project() for coarse-to-fine nearest-point search.
const PROJECT_SAMPLES = 600;

// Road ribbon sampling: one vertex ring every ~2 m.
const ROAD_SEGMENT_LEN = 2.0;

// Curb strip geometry.
const CURB_WIDTH = 0.9;
const CURB_RISE = 0.13;

// Boost pad footprint (matches main.js pad overlap checks — size is in world m).
const PAD_SIZE = { w: 3.4, l: 5.0 };

// Theme-driven surface look & feel.
const THEMES = {
  sunset: {
    shoulder: 'grass',
    roadBase: '#4a3f45',
    roadNoise: ['#54474e', '#40363d', '#5c4a4a'],
    roadEdge: '#e8d9c8',
    roadDash: '#ffb066',
    curbA: '#ff7b29',
    curbB: '#fff3e0',
    padColor: '#ffa63d',
    bannerBg: ['#ff9e5e', '#c65b7e'],
    gantry: '#3a2f38',
  },
  lagoon: {
    shoulder: 'sand',
    roadBase: '#d9b98a',
    roadNoise: ['#e2c497', '#cfae7d', '#e8cda2'],
    roadEdge: '#fffaf0',
    roadDash: null,
    curbA: '#ffffff',
    curbB: '#2ec4b6',
    padColor: '#37e6d0',
    bannerBg: ['#37e6d0', '#1b8a99'],
    gantry: '#27505a',
  },
  peaks: {
    shoulder: 'snow',
    roadBase: '#6b6f78',
    roadNoise: ['#767a84', '#5f636c', '#7e828c'],
    roadEdge: '#f1faee',
    roadDash: '#e63946',
    curbA: '#e63946',
    curbB: '#f1faee',
    padColor: '#ff5a5a',
    bannerBg: ['#8ecae6', '#3d5a80'],
    gantry: '#33415c',
  },
};

// Deterministic tiny PRNG (same as environment.js) — texture noise must be
// stable so a track looks identical on every load.
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hashString(str) {
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

function wrap01(x) {
  return ((x % 1) + 1) % 1;
}

// Canvas-backed texture when a DOM exists; inert Texture in Node (§7 contract fix).
function makeTexture(size, draw, { wrapS, wrapT, repeatY } = {}) {
  let texture;
  if (typeof document !== 'undefined') {
    const canvas = document.createElement('canvas');
    canvas.width = size;
    canvas.height = size;
    draw(canvas.getContext('2d'), size);
    texture = new THREE.CanvasTexture(canvas);
  } else {
    texture = new THREE.Texture();
  }
  if (wrapS !== undefined) texture.wrapS = wrapS;
  if (wrapT !== undefined) texture.wrapT = wrapT;
  if (repeatY !== undefined) texture.repeat.set(1, repeatY);
  texture.needsUpdate = true;
  return texture;
}

function drawRoadTexture(ctx, size, theme, rng) {
  ctx.fillStyle = theme.roadBase;
  ctx.fillRect(0, 0, size, size);
  // Subtle asphalt/sand/stone noise speckle.
  for (let i = 0; i < 1400; i++) {
    ctx.fillStyle = theme.roadNoise[(rng() * theme.roadNoise.length) | 0];
    ctx.globalAlpha = 0.25 + rng() * 0.4;
    const s = 1 + rng() * 2.4;
    ctx.fillRect(rng() * size, rng() * size, s, s);
  }
  ctx.globalAlpha = 1;
  // Faint horizontal banding (slab seams / speed lines).
  ctx.globalAlpha = 0.12;
  ctx.fillStyle = '#000000';
  for (let y = 0; y < size; y += size / 8) ctx.fillRect(0, y, size, 1.5);
  ctx.globalAlpha = 1;
  // Edge lines (u = 0 and u = 1 are the road edges).
  ctx.fillStyle = theme.roadEdge;
  ctx.globalAlpha = 0.85;
  ctx.fillRect(0, 0, size * 0.028, size);
  ctx.fillRect(size * 0.972, 0, size * 0.028, size);
  ctx.globalAlpha = 1;
  // Optional center dashes.
  if (theme.roadDash) {
    ctx.fillStyle = theme.roadDash;
    ctx.globalAlpha = 0.5;
    ctx.fillRect(size * 0.485, size * 0.15, size * 0.03, size * 0.4);
    ctx.globalAlpha = 1;
  }
}

function drawCheckerTexture(ctx, size) {
  const n = 8;
  const cell = size / n;
  for (let y = 0; y < n; y++) {
    for (let x = 0; x < n; x++) {
      ctx.fillStyle = (x + y) % 2 === 0 ? '#f5f5f5' : '#141414';
      ctx.fillRect(x * cell, y * cell, cell + 0.5, cell + 0.5);
    }
  }
}

function drawBannerTexture(ctx, size, name, theme) {
  const h = size / 4; // banner canvas is 4:1 (we draw into a size×size/4 area)
  const grad = ctx.createLinearGradient(0, 0, size, 0);
  grad.addColorStop(0, theme.bannerBg[0]);
  grad.addColorStop(1, theme.bannerBg[1]);
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, h);
  ctx.fillStyle = 'rgba(0,0,0,0.28)';
  ctx.fillRect(0, h - 8, size, 8);
  ctx.fillStyle = '#ffffff';
  ctx.font = `italic 900 ${Math.round(h * 0.52)}px system-ui, sans-serif`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.shadowColor = 'rgba(0,0,0,0.5)';
  ctx.shadowBlur = 8;
  ctx.fillText(name.toUpperCase(), size / 2, h / 2 + 2);
}

function drawPadTexture(ctx, size, color) {
  // Additive-blended chevron pad: black = invisible, chevrons glow.
  ctx.fillStyle = '#000000';
  ctx.fillRect(0, 0, size, size);
  ctx.strokeStyle = color;
  ctx.lineWidth = size * 0.09;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.shadowColor = color;
  ctx.shadowBlur = size * 0.06;
  const chevrons = 3;
  for (let i = 0; i < chevrons; i++) {
    const cy = size * (0.2 + (i / chevrons) * 0.62);
    ctx.beginPath();
    ctx.moveTo(size * 0.18, cy + size * 0.14);
    ctx.lineTo(size * 0.5, cy - size * 0.1);
    ctx.lineTo(size * 0.82, cy + size * 0.14);
    ctx.stroke();
  }
}

export function createTrack(def) {
  const theme = THEMES[def.theme] || THEMES.sunset;
  const width = def.width ?? 14;
  const halfWidth = width / 2;

  const curve = new THREE.CatmullRomCurve3(
    def.points.map((p) => new THREE.Vector3(p[0], p[1], p[2])),
    true,
    'centripetal',
  );
  curve.arcLengthDivisions = 400;
  const length = curve.getLength();

  // ------------------------------------------------------------------
  // Precomputed sampling (used by project(), meshes, minimap, placement)
  // ------------------------------------------------------------------
  const N = PROJECT_SAMPLES;
  const sx = new Float32Array(N);
  const sy = new Float32Array(N);
  const sz = new Float32Array(N);
  // Horizontal right vector per sample: right = normalize(tangent × up).
  const srx = new Float32Array(N);
  const srz = new Float32Array(N);

  const _p = new THREE.Vector3();
  const _tg = new THREE.Vector3();

  function rightAt(tangent, out) {
    // tangent × up, flattened + normalized (up = (0,1,0)).
    let rx = -tangent.z;
    let rz = tangent.x;
    const len = Math.hypot(rx, rz);
    if (len < 1e-6) { rx = 1; rz = 0; } else { rx /= len; rz /= len; }
    out.x = rx;
    out.z = rz;
    return out;
  }

  const _right = { x: 0, z: 0 };

  for (let i = 0; i < N; i++) {
    const u = i / N;
    curve.getPointAt(u, _p);
    curve.getTangentAt(u, _tg);
    sx[i] = _p.x; sy[i] = _p.y; sz[i] = _p.z;
    rightAt(_tg, _right);
    srx[i] = _right.x; srz[i] = _right.z;
  }

  // Centroid + bounding radius (shadow camera / fog sizing in environment).
  let cx = 0, cy = 0, cz = 0;
  for (let i = 0; i < N; i++) { cx += sx[i]; cy += sy[i]; cz += sz[i]; }
  cx /= N; cy /= N; cz /= N;
  const center = new THREE.Vector3(cx, cy, cz);
  let boundingRadius = 0;
  let minY = Infinity;
  let maxY = -Infinity;
  for (let i = 0; i < N; i++) {
    const d = Math.hypot(sx[i] - cx, sy[i] - cy, sz[i] - cz);
    if (d > boundingRadius) boundingRadius = d;
    if (sy[i] < minY) minY = sy[i];
    if (sy[i] > maxY) maxY = sy[i];
  }

  // ------------------------------------------------------------------
  // project(pos) — coarse-to-fine nearest point on the centerline
  // ------------------------------------------------------------------
  const _projPoint = new THREE.Vector3();
  const _projTan = new THREE.Vector3();

  function project(pos) {
    // Coarse pass over the precomputed polyline.
    let best = 0;
    let bestD = Infinity;
    for (let i = 0; i < N; i++) {
      const dx = pos.x - sx[i];
      const dz = pos.z - sz[i];
      const d = dx * dx + dz * dz;
      if (d < bestD) { bestD = d; best = i; }
    }
    // Fine passes: evaluate the true curve around the coarse hit.
    const dist2AtU = (u) => {
      curve.getPointAt(u, _projPoint);
      const dx = pos.x - _projPoint.x;
      const dz = pos.z - _projPoint.z;
      return dx * dx + dz * dz;
    };
    let u = best / N;
    let hw = 2.0 / N;
    for (let pass = 0; pass < 3; pass++) {
      let bu = u;
      let bd = dist2AtU(bu);
      for (let k = -2; k <= 2; k++) {
        const uu = wrap01(u + (k * hw) / 2);
        const d = dist2AtU(uu);
        if (d < bd) { bd = d; bu = uu; }
      }
      u = bu;
      hw /= 3;
    }
    u = wrap01(u);

    curve.getPointAt(u, _projPoint);
    curve.getTangentAt(u, _projTan);
    rightAt(_projTan, _right);
    const dx = pos.x - _projPoint.x;
    const dz = pos.z - _projPoint.z;
    return {
      t: u,
      lateral: dx * _right.x + dz * _right.z,
      groundY: _projPoint.y,
      dist: Math.hypot(dx, dz),
    };
  }

  // ------------------------------------------------------------------
  // Water zones (resolved from def)
  // ------------------------------------------------------------------
  const waterZones = (def.waterZones || []).map((z) => {
    const t0 = wrap01(z.t0);
    const t1 = wrap01(z.t1);
    const level = def.waterLevel !== undefined
      ? def.waterLevel
      : curve.getPointAt(t0).y - 0.35;
    return { t0, t1, side: z.side || 'both', y: level };
  });

  function zoneContains(zone, t, lateral) {
    const span = wrap01(zone.t1 - zone.t0);
    if (wrap01(t - zone.t0) > span) return false;
    if (zone.side === 'right' && lateral <= 0) return false;
    if (zone.side === 'left' && lateral >= 0) return false;
    return true;
  }

  function surfaceAt(pos) {
    const pr = project(pos);
    if (Math.abs(pr.lateral) > halfWidth) {
      for (const z of waterZones) {
        if (zoneContains(z, pr.t, pr.lateral)) {
          return { type: 'water', grip: 0.2, maxSpeedMul: 0.35, groundY: z.y };
        }
      }
    }
    if (Math.abs(pr.lateral) <= halfWidth) {
      return { type: 'road', grip: 1, maxSpeedMul: 1, groundY: pr.groundY };
    }
    return { type: theme.shoulder, grip: 0.55, maxSpeedMul: 0.62, groundY: pr.groundY };
  }

  // ------------------------------------------------------------------
  // Checkpoints (16, evenly spaced by arc length)
  // ------------------------------------------------------------------
  const checkpoints = [];
  for (let i = 0; i < 16; i++) {
    const u = i / 16;
    checkpoints.push({
      position: curve.getPointAt(u),
      tangent: curve.getTangentAt(u),
      t: u,
    });
  }

  // ------------------------------------------------------------------
  // Spawn grid: 2 columns × 4 rows behind the start line
  // ------------------------------------------------------------------
  const spawnPoints = [];
  {
    const rowGap = 2.6;
    const colGap = 2.2;
    const firstRowBack = 7.0; // m behind the line
    for (let row = 0; row < 4; row++) {
      for (let col = 0; col < 2; col++) {
        const back = firstRowBack + row * rowGap;
        const u = wrap01(1 - back / length);
        curve.getPointAt(u, _p);
        curve.getTangentAt(u, _tg);
        rightAt(_tg, _right);
        const lat = (col - 0.5) * colGap;
        const position = new THREE.Vector3(
          _p.x + _right.x * lat,
          _p.y + 0.02,
          _p.z + _right.z * lat,
        );
        const yaw = Math.atan2(_tg.x, _tg.z);
        const quaternion = new THREE.Quaternion().setFromEuler(new THREE.Euler(0, yaw, 0));
        spawnPoints.push({ position, quaternion });
      }
    }
  }

  // ------------------------------------------------------------------
  // Item box spots (from def.itemBoxRows)
  // ------------------------------------------------------------------
  const itemBoxSpots = [];
  for (const rowDef of def.itemBoxRows || []) {
    const u = wrap01(rowDef.t);
    curve.getPointAt(u, _p);
    curve.getTangentAt(u, _tg);
    rightAt(_tg, _right);
    const count = rowDef.count ?? 5;
    const spread = rowDef.spread ?? 9;
    for (let i = 0; i < count; i++) {
      const lat = count > 1 ? spread * (i / (count - 1) - 0.5) : 0;
      itemBoxSpots.push({
        position: new THREE.Vector3(_p.x + _right.x * lat, _p.y + 1.0, _p.z + _right.z * lat),
      });
    }
  }

  // ------------------------------------------------------------------
  // Boost pads (from def.boostPads)
  // ------------------------------------------------------------------
  const boostPads = [];
  for (const padDef of def.boostPads || []) {
    const u = wrap01(padDef.t);
    curve.getPointAt(u, _p);
    curve.getTangentAt(u, _tg);
    rightAt(_tg, _right);
    const lat = padDef.lateral ?? 0;
    boostPads.push({
      position: new THREE.Vector3(_p.x + _right.x * lat, _p.y + 0.04, _p.z + _right.z * lat),
      yaw: Math.atan2(_tg.x, _tg.z),
      size: { ...PAD_SIZE },
      t: u,
    });
  }

  // ------------------------------------------------------------------
  // respawnPoint(pos)
  // ------------------------------------------------------------------
  function respawnPoint(pos) {
    const pr = project(pos);
    curve.getPointAt(pr.t, _p);
    curve.getTangentAt(pr.t, _tg);
    rightAt(_tg, _right);
    // Pull up to 1.5 m toward the centerline.
    const lat = pr.lateral - Math.sign(pr.lateral) * Math.min(1.5, Math.abs(pr.lateral));
    const position = new THREE.Vector3(
      _p.x + _right.x * lat,
      _p.y + 0.05,
      _p.z + _right.z * lat,
    );
    const yaw = Math.atan2(_tg.x, _tg.z);
    const quaternion = new THREE.Quaternion().setFromEuler(new THREE.Euler(0, yaw, 0));
    return { position, quaternion };
  }

  // ------------------------------------------------------------------
  // Minimap (~120 downsampled centerline points + bounds)
  // ------------------------------------------------------------------
  const step = Math.max(1, Math.floor(N / 120));
  const minimapPoints = [];
  for (let i = 0; i < N; i += step) minimapPoints.push([sx[i], sz[i]]);
  const bounds = { minX: Infinity, maxX: -Infinity, minZ: Infinity, maxZ: -Infinity };
  for (const [x, z] of minimapPoints) {
    if (x < bounds.minX) bounds.minX = x;
    if (x > bounds.maxX) bounds.maxX = x;
    if (z < bounds.minZ) bounds.minZ = z;
    if (z > bounds.maxZ) bounds.maxZ = z;
  }

  // ------------------------------------------------------------------
  // Meshes
  // ------------------------------------------------------------------
  const group = new THREE.Group();
  group.name = `track:${def.id}`;
  const disposables = []; // {geometry?, material?, texture?} registry for dispose()

  function trackMesh(geometry, material, { shadow = true, name = '' } = {}) {
    disposables.push({ geometry, material });
    const mesh = new THREE.Mesh(geometry, material);
    mesh.castShadow = shadow;
    mesh.receiveShadow = shadow;
    if (name) mesh.name = name;
    group.add(mesh);
    return mesh;
  }

  const rng = mulberry32(hashString(def.id) ^ 0x5eed);

  // --- Road ribbon ---------------------------------------------------
  const segs = Math.max(96, Math.round(length / ROAD_SEGMENT_LEN));
  {
    const pos = new Float32Array((segs + 1) * 2 * 3);
    const uv = new Float32Array((segs + 1) * 2 * 2);
    const idx = [];
    const p = new THREE.Vector3();
    const tg = new THREE.Vector3();
    const vScale = length / 10; // texture repeats every ~10 m along the road
    for (let i = 0; i <= segs; i++) {
      const u = i / segs;
      curve.getPointAt(u, p);
      curve.getTangentAt(u, tg);
      rightAt(tg, _right);
      const vAlong = u * vScale;
      const lx = p.x - _right.x * halfWidth;
      const lz = p.z - _right.z * halfWidth;
      const rx = p.x + _right.x * halfWidth;
      const rz = p.z + _right.z * halfWidth;
      const y = p.y + 0.02;
      const o6 = i * 6;
      pos[o6] = lx; pos[o6 + 1] = y; pos[o6 + 2] = lz;
      pos[o6 + 3] = rx; pos[o6 + 4] = y; pos[o6 + 5] = rz;
      const o4 = i * 4;
      uv[o4] = 0; uv[o4 + 1] = vAlong;
      uv[o4 + 2] = 1; uv[o4 + 3] = vAlong;
      if (i < segs) {
        const a = i * 2;
        idx.push(a, a + 1, a + 2, a + 1, a + 3, a + 2);
      }
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geo.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
    geo.setIndex(idx);
    geo.computeVertexNormals();
    geo.computeBoundingSphere();

    const tex = makeTexture(256, (ctx, size) => drawRoadTexture(ctx, size, theme, rng), {
      wrapS: THREE.ClampToEdgeWrapping,
      wrapT: THREE.RepeatWrapping,
    });
    const mat = new THREE.MeshLambertMaterial({ map: tex });
    disposables.push({ texture: tex });
    trackMesh(geo, mat, { shadow: false, name: 'road' });
  }

  // --- Curbs (alternating strips, merged into two colored meshes) -----
  {
    const curbSegs = Math.max(64, Math.round(length / 3));
    const geoA = []; // "A" colored quads
    const geoB = [];
    const p = new THREE.Vector3();
    const tg = new THREE.Vector3();

    // Non-indexed position+normal buffers, one per curb color.
    const positionsA = [];
    const normalsA = [];
    const positionsB = [];
    const normalsB = [];

    const pushTri = (positions, normals, v1, v2, v3, n) => {
      positions.push(v1[0], v1[1], v1[2], v2[0], v2[1], v2[2], v3[0], v3[1], v3[2]);
      for (let i = 0; i < 3; i++) normals.push(n[0], n[1], n[2]);
    };

    for (let i = 0; i < curbSegs; i++) {
      const u0 = i / curbSegs;
      const u1 = (i + 1) / curbSegs;
      curve.getPointAt(u0, p);
      curve.getTangentAt(u0, tg);
      rightAt(tg, _right);
      const r0x = _right.x, r0z = _right.z;
      const p0x = p.x, p0y = p.y, p0z = p.z;
      curve.getPointAt(u1, p);
      curve.getTangentAt(u1, tg);
      rightAt(tg, _right);
      const r1x = _right.x, r1z = _right.z;
      const p1x = p.x, p1y = p.y, p1z = p.z;

      const targets = i % 2 === 0 ? [positionsA, normalsA] : [positionsB, normalsB];

      for (const side of [-1, 1]) {
        // Skip curbs inside a water zone on this side (water laps the edge).
        let inWater = false;
        for (const z of waterZones) {
          if (zoneContains(z, u0, side * (halfWidth + CURB_WIDTH))) { inWater = true; break; }
        }
        if (inWater) continue;

        const [positions, normals] = targets;
        const e0x = p0x + r0x * side * halfWidth;
        const e0z = p0z + r0z * side * halfWidth;
        const e1x = p1x + r1x * side * halfWidth;
        const e1z = p1z + r1z * side * halfWidth;
        const o0x = e0x + r0x * side * CURB_WIDTH;
        const o0z = e0z + r0z * side * CURB_WIDTH;
        const o1x = e1x + r1x * side * CURB_WIDTH;
        const o1z = e1z + r1z * side * CURB_WIDTH;
        const yTop0 = p0y + CURB_RISE;
        const yTop1 = p1y + CURB_RISE;
        const yBase0 = p0y + 0.02;
        const yBase1 = p1y + 0.02;

        // Top face (winding chosen for +Y normal).
        if (side > 0) {
          pushTri(positions, normals, [e0x, yTop0, e0z], [o0x, yTop0, o0z], [e1x, yTop1, e1z], [0, 1, 0]);
          pushTri(positions, normals, [o0x, yTop0, o0z], [o1x, yTop1, o1z], [e1x, yTop1, e1z], [0, 1, 0]);
          // Outer skirt face.
          const nOut = [r0x * side, 0, r0z * side];
          pushTri(positions, normals, [o0x, yTop0, o0z], [o0x, yBase0, o0z], [o1x, yTop1, o1z], nOut);
          pushTri(positions, normals, [o1x, yTop1, o1z], [o0x, yBase0, o0z], [o1x, yBase1, o1z], nOut);
        } else {
          pushTri(positions, normals, [e0x, yTop0, e0z], [e1x, yTop1, e1z], [o0x, yTop0, o0z], [0, 1, 0]);
          pushTri(positions, normals, [o0x, yTop0, o0z], [e1x, yTop1, e1z], [o1x, yTop1, o1z], [0, 1, 0]);
          const nOut = [r0x * side, 0, r0z * side];
          pushTri(positions, normals, [o0x, yTop0, o0z], [o1x, yTop1, o1z], [o0x, yBase0, o0z], nOut);
          pushTri(positions, normals, [o1x, yTop1, o1z], [o1x, yBase1, o1z], [o0x, yBase0, o0z], nOut);
        }
      }
    }

    const buildCurbMesh = (positions, normals, color, name) => {
      if (positions.length === 0) return;
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(positions), 3));
      geo.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(normals), 3));
      geo.computeBoundingSphere();
      const mat = new THREE.MeshLambertMaterial({ color });
      trackMesh(geo, mat, { name });
    };
    buildCurbMesh(positionsA, normalsA, theme.curbA, 'curbA');
    buildCurbMesh(positionsB, normalsB, theme.curbB, 'curbB');
  }

  // --- Start/finish checkered line ------------------------------------
  {
    const lineLen = 2.6; // m along the track
    const du = lineLen / length;
    const posArr = [];
    const uvArr = [];
    const idxArr = [];
    const rows = 4;
    for (let i = 0; i <= rows; i++) {
      const u = (i / rows) * du;
      curve.getPointAt(u, _p);
      curve.getTangentAt(u, _tg);
      rightAt(_tg, _right);
      const lx = _p.x - _right.x * halfWidth;
      const lz = _p.z - _right.z * halfWidth;
      const rx = _p.x + _right.x * halfWidth;
      const rz = _p.z + _right.z * halfWidth;
      const y = _p.y + 0.045;
      posArr.push(lx, y, lz, rx, y, rz);
      uvArr.push(0, i / rows, 3, i / rows); // 3 checker columns across
    }
    for (let i = 0; i < rows; i++) {
      const a = i * 2;
      idxArr.push(a, a + 1, a + 2, a + 1, a + 3, a + 2);
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(posArr), 3));
    geo.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(uvArr), 2));
    geo.setIndex(idxArr);
    geo.computeVertexNormals();
    geo.computeBoundingSphere();
    const tex = makeTexture(256, (ctx, size) => drawCheckerTexture(ctx, size), {
      wrapS: THREE.RepeatWrapping,
      wrapT: THREE.ClampToEdgeWrapping,
    });
    const mat = new THREE.MeshLambertMaterial({ map: tex });
    disposables.push({ texture: tex });
    trackMesh(geo, mat, { shadow: false, name: 'startLine' });
  }

  // --- Gantry arch + banner -------------------------------------------
  {
    curve.getPointAt(0, _p);
    curve.getTangentAt(0, _tg);
    rightAt(_tg, _right);
    const yaw = Math.atan2(_tg.x, _tg.z);
    const quat = new THREE.Quaternion().setFromEuler(new THREE.Euler(0, yaw, 0));
    const scale1 = new THREE.Vector3(1, 1, 1);
    const m = new THREE.Matrix4();

    const parts = [];
    const pillarOffset = halfWidth + 1.7;
    for (const side of [-1, 1]) {
      const pillar = new THREE.BoxGeometry(0.9, 7.6, 0.9, 1, 1, 1);
      m.compose(
        new THREE.Vector3(
          _p.x + _right.x * side * pillarOffset,
          _p.y + 3.8,
          _p.z + _right.z * side * pillarOffset,
        ),
        quat,
        scale1,
      );
      pillar.applyMatrix4(m);
      parts.push(pillar);
    }
    const beam = new THREE.BoxGeometry(width + 5.2, 1.5, 1.1, 1, 1, 1);
    m.compose(new THREE.Vector3(_p.x, _p.y + 7.4, _p.z), quat, scale1);
    beam.applyMatrix4(m);
    parts.push(beam);

    const gantryGeo = mergeGeometriesCompat(parts);
    const gantryMat = new THREE.MeshLambertMaterial({ color: theme.gantry });
    trackMesh(gantryGeo, gantryMat, { name: 'gantry' });

    // Banner (double-sided, hung under the beam).
    const bannerGeo = new THREE.PlaneGeometry(width + 3.8, 2.3, 1, 1);
    const bannerTex = makeTexture(512, (ctx, size) => drawBannerTexture(ctx, size, def.name, theme), {
      wrapS: THREE.ClampToEdgeWrapping,
      wrapT: THREE.ClampToEdgeWrapping,
    });
    disposables.push({ texture: bannerTex });
    const bannerMat = new THREE.MeshLambertMaterial({
      map: bannerTex,
      side: THREE.DoubleSide,
      emissive: 0x222222,
    });
    for (const face of [0.08, -0.08]) {
      const geo = bannerGeo.clone();
      m.compose(
        new THREE.Vector3(
          _p.x + _tg.x * face,
          _p.y + 5.6,
          _p.z + _tg.z * face,
        ),
        new THREE.Quaternion().setFromEuler(new THREE.Euler(0, yaw + (face < 0 ? Math.PI : 0), 0)),
        scale1,
      );
      geo.applyMatrix4(m);
      trackMesh(geo, bannerMat, { name: 'banner', shadow: false });
    }
    bannerGeo.dispose();
  }

  // --- Boost pads (merged, additive chevron glow) ----------------------
  let padMaterial = null;
  let padTexture = null;
  if (boostPads.length > 0) {
    const parts = [];
    const m = new THREE.Matrix4();
    for (const pad of boostPads) {
      const geo = new THREE.PlaneGeometry(pad.size.w, pad.size.l, 1, 1);
      geo.rotateX(-Math.PI / 2); // lay flat, +Y normal, v+ toward -Z
      geo.rotateY(pad.yaw + Math.PI); // chevrons point along travel direction
      m.compose(pad.position, new THREE.Quaternion(), new THREE.Vector3(1, 1, 1));
      geo.applyMatrix4(m);
      parts.push(geo);
    }
    const padGeo = mergeGeometriesCompat(parts);
    padTexture = makeTexture(256, (ctx, size) => drawPadTexture(ctx, size, theme.padColor), {
      wrapS: THREE.ClampToEdgeWrapping,
      wrapT: THREE.RepeatWrapping,
    });
    padMaterial = new THREE.MeshBasicMaterial({
      map: padTexture,
      transparent: true,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      fog: false,
    });
    const mesh = trackMesh(padGeo, padMaterial, { shadow: false, name: 'boostPads' });
    mesh.renderOrder = 2;
  }

  // ------------------------------------------------------------------
  // Public API
  // ------------------------------------------------------------------
  function update(dt, elapsed) {
    if (padTexture && padMaterial) {
      // Chevrons scroll forward; glow pulses gently.
      padTexture.offset.y = wrap01(-elapsed * 0.55);
      const pulse = 0.72 + 0.28 * Math.sin(elapsed * 4.2);
      padMaterial.color.setRGB(pulse, pulse, pulse);
    }
  }

  function dispose() {
    for (const entry of disposables) {
      entry.geometry?.dispose?.();
      if (entry.material) {
        entry.material.map?.dispose?.();
        entry.material.dispose?.();
      }
      entry.texture?.dispose?.();
    }
    disposables.length = 0;
    group.clear?.();
    while (group.children.length) group.remove(group.children[0]);
  }

  return {
    // Data
    id: def.id,
    name: def.name,
    theme: def.theme,
    def,
    group,
    curve,
    length,
    width,
    boundingRadius,
    center,
    minY,
    maxY,
    checkpoints,
    spawnPoints,
    itemBoxSpots,
    boostPads,
    waterZones,
    shoulderType: theme.shoulder,
    minimap: { points: minimapPoints, bounds },
    // Queries
    project,
    surfaceAt,
    respawnPoint,
    // Lifecycle
    update,
    dispose,
  };
}

// Local merge helper — uses the vendored mergeGeometries when available and
// falls back to a manual position/normal/uv concatenation (all built-ins here
// are indexed with identical attribute sets, so the fallback is trivial).
function mergeGeometriesCompat(geometries) {
  if (typeof THREE.mergeGeometries === 'function') {
    return THREE.mergeGeometries(geometries);
  }
  // Fallback path (defensive; the vendored engine always exports it).
  let vertCount = 0;
  let idxCount = 0;
  for (const g of geometries) {
    vertCount += g.getAttribute('position').count;
    idxCount += g.index ? g.index.array.length : g.getAttribute('position').count;
  }
  const position = new Float32Array(vertCount * 3);
  const normal = new Float32Array(vertCount * 3);
  const uv = new Float32Array(vertCount * 2);
  const index = [];
  let vOff = 0;
  for (const g of geometries) {
    const p = g.getAttribute('position').array;
    const n = g.getAttribute('normal')?.array;
    const t = g.getAttribute('uv')?.array;
    position.set(p, vOff * 3);
    if (n) normal.set(n, vOff * 3);
    if (t) uv.set(t, vOff * 2);
    if (g.index) {
      const gi = g.index.array;
      for (let i = 0; i < gi.length; i++) index.push(gi[i] + vOff);
    } else {
      const count = g.getAttribute('position').count;
      for (let i = 0; i < count; i++) index.push(vOff + i);
    }
    vOff += g.getAttribute('position').count;
  }
  const merged = new THREE.BufferGeometry();
  merged.setAttribute('position', new THREE.BufferAttribute(position, 3));
  merged.setAttribute('normal', new THREE.BufferAttribute(normal, 3));
  merged.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  merged.setIndex(index);
  merged.computeBoundingSphere();
  return merged;
}