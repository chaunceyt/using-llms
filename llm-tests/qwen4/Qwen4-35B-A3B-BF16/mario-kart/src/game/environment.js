// environment.js — themed sky, lighting, fog, ground, decor and water (CONTRACT §5.3).
//
// buildEnvironment(scene, track) adds everything it creates DIRECTLY to the
// scene (the main loop only removes `group` on teardown, so dispose() also
// removes the two lights and restores the previous fog/background).
//
// Layers, back to front:
//   1. Sky dome — inverted sphere (r=900, BackSide) with a 3-stop vertical
//      gradient ShaderMaterial + a warm sun-side glow; sun disc sprite;
//      merged-sphere cloud puffs that drift in +x and wrap.
//   2. Ground disc — one big circle at minY-offset, themed color, receives
//      shadows; reaches the fog line so the horizon never shows a seam.
//   3. Apron ribbon — a shoulder band hugging the curve (inner edge tucked
//      0.3 m under the road ribbon, outer edge proximity-clamped so it never
//      overlaps another section of the track — peaks switchbacks stay clear).
//      A vertical skirt wall drops from the apron edge to the ground disc
//      wherever the road is elevated (the peaks ridge reads as a real ridge).
//   4. Water zones (lagoon) — a sand basin sloping from the road edge down
//      below the waterline + a translucent shimmering water plane exactly on
//      the zone's [t0,t1] arc span and its lateral side (side 'left' =
//      track.js lateral < 0, i.e. the corner's geometric inside).
//   5. Decor — seeded (mulberry32, never Math.random) scatter of themed
//      props on the apron at lateral width/2+2.5 .. width/2+30, rejected on
//      water via track.surfaceAt; distant ring props (mesas / snow-capped
//      peaks) and, for peaks, fence posts+rail along the outside of corners.
//      Every family is merged into ONE mesh (<= ~26 meshes total).
//
// Lights: hemisphere ~0.55 + directional ~1.6 (themed warm/cool), fixed
// relative to track.center; shadow ortho sized boundingRadius+20, mapSize
// 2048, bias -0.0005, normalBias 0.02.
//
// All canvas use is guarded by `typeof document !== 'undefined'` (Node-safe:
// the whole module imports and builds without a DOM).

import * as THREE from 'three';

// ---------------------------------------------------------------------------
// Deterministic RNG (identical to track.js — layout must be stable per track)
// ---------------------------------------------------------------------------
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

// ---------------------------------------------------------------------------
// Per-theme environment palette
// ---------------------------------------------------------------------------
const THEME_ENV = {
  sunset: {
    skyTop: 0x35245e,        // deep blue-violet zenith
    skyMid: 0xc65b7e,        // violet-pink band
    skyHorizon: 0xffb27a,    // peach horizon
    fogColor: 0xf0b489,
    hemiSky: 0xffd9b3,
    hemiGround: 0x9a6a48,
    sunColor: 0xffe3b8,      // warm low sun
    sunDir: [-0.62, 0.4, -0.42],
    sunTint: 0xffc98a,
    ground: 0xcf9161,
    apron: 0xdba46e,
    skirt: 0x9c6a44,
    cloud: 0xfff0dd,
    cloudCount: 7,
    groundDrop: 0.55,
  },
  lagoon: {
    skyTop: 0x1899b4,        // cyan zenith
    skyMid: 0x8fe3ec,
    skyHorizon: 0xeafcff,    // pale horizon
    fogColor: 0xcdf3f4,
    hemiSky: 0xcdf6fa,
    hemiGround: 0xd9b98a,
    sunColor: 0xfff6da,      // bright tropical sun
    sunDir: [0.35, 0.82, 0.45],
    sunTint: 0xfff2c9,
    ground: 0xe6c795,
    apron: 0xdcbd8c,
    skirt: 0xc4a274,
    cloud: 0xffffff,
    cloudCount: 8,
    groundDrop: 0.45,        // keep the disc just below the 0.35 waterline
  },
  peaks: {
    skyTop: 0x2e6fbb,        // crisp alpine blue
    skyMid: 0x9dc9ef,
    skyHorizon: 0xf1faee,    // white-out horizon
    fogColor: 0xddebf5,
    hemiSky: 0xd7e9f8,
    hemiGround: 0xeef4f8,
    sunColor: 0xfffdf2,      // cool high sun
    sunDir: [-0.4, 0.74, 0.55],
    sunTint: 0xeaf4ff,
    ground: 0xe8f0f5,
    apron: 0xdde7ee,
    skirt: 0x8fa3b5,
    cloud: 0xffffff,
    cloudCount: 9,
    groundDrop: 0.55,
  },
};

// Water tint (lagoon teal, matches the track's curbB).
const WATER_COLOR = 0x2ec4b6;
const WATER_EMISSIVE = 0x0e4e5c;

// ---------------------------------------------------------------------------
// Small geometry helpers
// ---------------------------------------------------------------------------

// Push one quad (a-b-c, b-c-d, CCW) with a flat normal into raw arrays.
function pushQuad(positions, normals, a, b, c, d, nx, ny, nz) {
  positions.push(
    a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2],
    b[0], b[1], b[2], d[0], d[1], d[2], c[0], c[1], c[2],
  );
  for (let i = 0; i < 6; i++) normals.push(nx, ny, nz);
}

function rawGeometry(positions, normals) {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(positions), 3));
  if (normals) geo.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(normals), 3));
  else geo.computeVertexNormals();
  return geo;
}

// Horizontal rod (thin box) from point a to point b at height y — used for
// flag ropes and fence rails. Box local +Z is the length axis; rotY(yaw)
// maps it onto the (dx, dz) direction, same yaw convention as karts.
function rodGeometry(ax, az, bx, bz, y, thickness) {
  const dx = bx - ax;
  const dz = bz - az;
  const len = Math.hypot(dx, dz);
  const geo = new THREE.BoxGeometry(thickness, thickness, Math.max(len, 1e-3));
  geo.rotateY(Math.atan2(dx, dz));
  geo.translate((ax + bx) / 2, y, (az + bz) / 2);
  return geo;
}

function pushRod(positions, normals, ax, az, bx, bz, y, thickness) {
  const dx = bx - ax;
  const dz = bz - az;
  if (Math.hypot(dx, dz) < 1e-4) return;
  const geo = rodGeometry(ax, az, bx, bz, y, thickness);
  positions.push(...geo.getAttribute('position').array);
  normals.push(...geo.getAttribute('normal').array);
  geo.dispose();
}

// Canvas-backed texture when a DOM exists; inert Texture in Node.
function makeCanvasTexture(size, draw) {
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
  texture.needsUpdate = true;
  return texture;
}

// ---------------------------------------------------------------------------
// buildEnvironment
// ---------------------------------------------------------------------------
export function buildEnvironment(scene, track) {
  const theme = THEME_ENV[track.theme] || THEME_ENV.sunset;
  const curve = track.curve;
  const length = track.length;
  const halfWidth = track.width / 2;
  const center = new THREE.Vector3().copy(track.center || { x: 0, y: 0, z: 0 });
  const groundY = track.minY - theme.groundDrop;

  const group = new THREE.Group();
  group.name = `env:${track.id}`;
  const disposables = []; // { geometry?, material?, texture? }
  const rng = mulberry32(hashString(track.id) ^ 0xe771);

  // Remember + install fog/background (dispose restores the previous values).
  const prevFog = scene.fog ?? null;
  const prevBackground = scene.background ?? null;
  scene.fog = new THREE.Fog(theme.fogColor, 120, 550);
  scene.background = new THREE.Color(theme.skyHorizon);

  // ------------------------------------------------------------------
  // Lights — fixed relative to track center (tracks are <= 400 m across).
  // ------------------------------------------------------------------
  const hemi = new THREE.HemisphereLight(theme.hemiSky, theme.hemiGround, 0.55);
  const sun = new THREE.DirectionalLight(theme.sunColor, 1.6);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  const shadowExtent = track.boundingRadius + 20;
  sun.shadow.camera.left = -shadowExtent;
  sun.shadow.camera.right = shadowExtent;
  sun.shadow.camera.top = shadowExtent;
  sun.shadow.camera.bottom = -shadowExtent;
  sun.shadow.camera.near = 50;
  sun.shadow.camera.far = 1000;
  sun.shadow.camera.updateProjectionMatrix();
  sun.shadow.bias = -0.0005;
  sun.shadow.normalBias = 0.02;
  const sunDir = new THREE.Vector3(theme.sunDir[0], theme.sunDir[1], theme.sunDir[2]).normalize();
  sun.position.copy(center).addScaledVector(sunDir, 420);
  sun.target.position.copy(center); // unparented target: renderer reads .position
  scene.add(hemi);
  scene.add(sun);

  // ------------------------------------------------------------------
  // Sky dome — inverted sphere, view-ray vertical gradient + sun glow.
  // ------------------------------------------------------------------
  {
    const geo = new THREE.SphereGeometry(900, 32, 20);
    const mat = new THREE.ShaderMaterial({
      side: THREE.BackSide,
      depthWrite: false,
      uniforms: {
        uTop: { value: new THREE.Color(theme.skyTop) },
        uMid: { value: new THREE.Color(theme.skyMid) },
        uHorizon: { value: new THREE.Color(theme.skyHorizon) },
        uSunDir: { value: sunDir.clone() },
        uSunTint: { value: new THREE.Color(theme.sunTint) },
      },
      vertexShader: /* glsl */ `
        varying vec3 vWorld;
        void main() {
          vec4 wp = modelMatrix * vec4(position, 1.0);
          vWorld = wp.xyz;
          gl_Position = projectionMatrix * viewMatrix * wp;
        }
      `,
      fragmentShader: /* glsl */ `
        varying vec3 vWorld;
        uniform vec3 uTop;
        uniform vec3 uMid;
        uniform vec3 uHorizon;
        uniform vec3 uSunDir;
        uniform vec3 uSunTint;
        void main() {
          vec3 dir = normalize(vWorld - cameraPosition);
          float h = dir.y;
          vec3 col = mix(uHorizon, uMid, smoothstep(-0.02, 0.16, h));
          col = mix(col, uTop, smoothstep(0.12, 0.55, h));
          col = mix(col, uHorizon * 0.82, smoothstep(0.0, -0.25, h));
          float glow = pow(max(dot(dir, uSunDir), 0.0), 9.0);
          col += uSunTint * glow * 0.45;
          gl_FragColor = vec4(col, 1.0);
        }
      `,
    });
    const sky = new THREE.Mesh(geo, mat);
    sky.name = 'sky';
    sky.position.copy(center);
    sky.renderOrder = -999; // first thing drawn; depthWrite off => world over it
    sky.frustumCulled = false;
    group.add(sky);
    disposables.push({ geometry: geo, material: mat });
  }

  // ------------------------------------------------------------------
  // Sun disc sprite (fog:false so it stays crisp past the fog line).
  // ------------------------------------------------------------------
  {
    const tex = makeCanvasTexture(128, (ctx, size) => {
      const g = ctx.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
      g.addColorStop(0.0, 'rgba(255,255,250,1)');
      g.addColorStop(0.28, 'rgba(255,240,200,0.95)');
      g.addColorStop(0.55, 'rgba(255,214,150,0.35)');
      g.addColorStop(1.0, 'rgba(255,200,120,0)');
      ctx.fillStyle = g;
      ctx.fillRect(0, 0, size, size);
    });
    const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthWrite: false, fog: false });
    const sprite = new THREE.Sprite(mat);
    sprite.name = 'sun-disc';
    sprite.position.copy(center).addScaledVector(sunDir, 760);
    sprite.scale.set(130, 130, 1);
    group.add(sprite);
    disposables.push({ material: mat, texture: tex });
  }

  // ------------------------------------------------------------------
  // Clouds — merged sphere puffs, flat white, slow +x drift with wrap.
  // ------------------------------------------------------------------
  const clouds = [];
  {
    const mat = new THREE.MeshLambertMaterial({ color: theme.cloud });
    disposables.push({ material: mat });
    for (let i = 0; i < theme.cloudCount; i++) {
      const puffs = [];
      const n = 3 + ((rng() * 3) | 0);
      for (let j = 0; j < n; j++) {
        const r = 6 + rng() * 9;
        const g = new THREE.SphereGeometry(r, 8, 6);
        g.scale(1, 0.55, 1);
        g.translate((rng() - 0.5) * 24, (rng() - 0.5) * 5, (rng() - 0.5) * 14);
        puffs.push(g);
      }
      const merged = THREE.mergeGeometries(puffs);
      for (const g of puffs) g.dispose();
      const mesh = new THREE.Mesh(merged, mat);
      mesh.name = `cloud:${i}`;
      const ang = rng() * Math.PI * 2;
      const rad = 240 + rng() * 420;
      mesh.position.set(
        center.x + Math.cos(ang) * rad,
        95 + rng() * 140,
        center.z + Math.sin(ang) * rad,
      );
      group.add(mesh);
      disposables.push({ geometry: merged });
      clouds.push({ mesh, speed: 0.5 + rng() * 1.0 });
    }
  }

  // ------------------------------------------------------------------
  // Ground disc — big, themed, reaches past the fog line.
  // ------------------------------------------------------------------
  {
    const geo = new THREE.CircleGeometry(track.boundingRadius + 750, 56);
    geo.rotateX(-Math.PI / 2);
    const mat = new THREE.MeshLambertMaterial({ color: theme.ground });
    const mesh = new THREE.Mesh(geo, mat);
    mesh.name = 'ground';
    mesh.position.set(center.x, groundY, center.z);
    mesh.receiveShadow = true;
    group.add(mesh);
    disposables.push({ geometry: geo, material: mat });
  }

  // ------------------------------------------------------------------
  // Apron ribbon + skirt.
  //
  // The apron hugs the curve from 0.3 m under the road edge out to a
  // proximity-clamped width (never overlaps another section of track —
  // measured against curve samples > 55 m away along the arc). Water-zone
  // samples get zero width on the water side (the basin replaces it there).
  // ------------------------------------------------------------------
  const zones = track.waterZones || [];
  const zoneSide = (z) => (z.side === 'right' ? 1 : z.side === 'both' ? 0 : -1);
  const inZone = (z, u) => wrap01(u - z.t0) <= wrap01(z.t1 - z.t0);

  // Coarse curve samples for proximity queries.
  const PC = 420;
  const pcX = new Float32Array(PC);
  const pcZ = new Float32Array(PC);
  const pcU = new Float32Array(PC);
  {
    const p = new THREE.Vector3();
    for (let i = 0; i < PC; i++) {
      const u = i / PC;
      curve.getPointAt(u, p);
      pcX[i] = p.x;
      pcZ[i] = p.z;
      pcU[i] = u;
    }
  }

  function rightXZ(u) {
    const tg = curve.getTangentAt(u);
    let rx = -tg.z;
    let rz = tg.x;
    const len = Math.hypot(rx, rz);
    if (len < 1e-6) { rx = 1; rz = 0; } else { rx /= len; rz /= len; }
    return [rx, rz];
  }

  // Minimum horizontal distance from (qx,qz) to any curve point further than
  // `minArc` meters of arc away (early-outs when already too close).
  function distToFarCurve(qx, qz, u, minArc, failBelow) {
    let min = Infinity;
    for (let i = 0; i < PC; i++) {
      let du = Math.abs(pcU[i] - u);
      du = Math.min(du, 1 - du);
      if (du * length <= minArc) continue;
      const dx = pcX[i] - qx;
      const dz = pcZ[i] - qz;
      const d = Math.hypot(dx, dz);
      if (d < min) min = d;
      if (min < failBelow) return min;
    }
    return min;
  }

  // Outer apron width for side (-1|+1) at arc param u (0 = water side).
  function apronOuterAt(u, side) {
    for (const z of zones) {
      const zs = zoneSide(z);
      if ((zs === 0 || zs === side) && inZone(z, u)) return 0;
    }
    const p = curve.getPointAt(u);
    const [rx, rz] = rightXZ(u);
    for (const c of [40, 30, 20, 12, 7]) {
      const qx = p.x + rx * side * c;
      const qz = p.z + rz * side * c;
      if (distToFarCurve(qx, qz, u, 55, 11) >= 11) return c;
    }
    return 7;
  }

  {
    const SEGS = Math.max(140, Math.round(length / 6));
    const apronPos = [];
    const apronNrm = [];
    const skirtPos = [];
    const skirtNrm = [];
    const p = new THREE.Vector3();
    const pNext = new THREE.Vector3();

    for (let i = 0; i < SEGS; i++) {
      const u0 = i / SEGS;
      const u1 = (i + 1) / SEGS;
      curve.getPointAt(u0, p);
      curve.getPointAt(wrap01(u1), pNext);
      const [rx0, rz0] = rightXZ(u0);
      const [rx1, rz1] = rightXZ(u1);
      const y0 = p.y - 0.12;
      const y1 = pNext.y - 0.12;

      for (const side of [-1, 1]) {
        const o0 = apronOuterAt(u0, side);
        const o1 = apronOuterAt(u1, side);
        // Skip quads that touch a zero-width (water) end — the basin covers
        // the shoreline there, so no gap shows.
        if (o0 < 6.5 || o1 < 6.5) continue;

        const in0 = halfWidth - 0.3;
        const ax = p.x + rx0 * side * in0, az = p.z + rz0 * side * in0;
        const bx = p.x + rx0 * side * o0, bz = p.z + rz0 * side * o0;
        const cx2 = pNext.x + rx1 * side * in0, cz2 = pNext.z + rz1 * side * in0;
        const dx = pNext.x + rx1 * side * o1, dz = pNext.z + rz1 * side * o1;

        // Apron quad. Winding must stay CCW-seen-from-above (the renderer
        // culls back faces): (a,b,c,d) faces up on side +1, so side -1 swaps
        // to (a,d,c,b). Flat normal from the cross product, flipped up.
        const e1x = bx - ax, e1z = bz - az;
        const e2x = cx2 - ax, e2y = y1 - y0, e2z = cz2 - az;
        let nx = -0 * e2z - e1z * e2y;
        let ny = e1z * e2x - e1x * e2z;
        let nz = e1x * e2y - 0 * e2x;
        const nl = Math.hypot(nx, ny, nz) || 1;
        nx /= nl; ny /= nl; nz /= nl;
        if (ny < 0) { nx = -nx; ny = -ny; nz = -nz; } // always face up
        if (side === 1) {
          pushQuad(apronPos, apronNrm,
            [ax, y0, az], [bx, y0, bz], [dx, y1, dz], [cx2, y1, cz2],
            nx, ny, nz);
        } else {
          pushQuad(apronPos, apronNrm,
            [ax, y0, az], [cx2, y1, cz2], [dx, y1, dz], [bx, y0, bz],
            nx, ny, nz);
        }

        // Skirt wall from the apron edge down to the ground disc. Winding +
        // outward normal per side: n = right*side = (-tz, tx)*side.
        if (y0 > groundY + 0.35 || y1 > groundY + 0.35) {
          const topA = [bx, y0, bz];
          const topB = [dx, y1, dz];
          const botB = [dx, groundY - 0.3, dz];
          const botA = [bx, groundY - 0.3, bz];
          let sx = topB[0] - topA[0];
          let sz = topB[2] - topA[2];
          const sl = Math.hypot(sx, sz) || 1;
          sx /= sl; sz /= sl;
          const onx = -sz * side;
          const onz = sx * side;
          if (side === 1) {
            pushQuad(skirtPos, skirtNrm, topA, botA, botB, topB, onx, 0, onz);
          } else {
            pushQuad(skirtPos, skirtNrm, topA, topB, botB, botA, onx, 0, onz);
          }
        }
      }
    }

    if (apronPos.length) {
      const geo = rawGeometry(apronPos, apronNrm);
      const mat = new THREE.MeshLambertMaterial({ color: theme.apron });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.name = 'apron';
      mesh.receiveShadow = true;
      group.add(mesh);
      disposables.push({ geometry: geo, material: mat });
    }
    if (skirtPos.length) {
      const geo = rawGeometry(skirtPos, skirtNrm);
      const mat = new THREE.MeshLambertMaterial({ color: theme.skirt });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.name = 'skirt';
      mesh.castShadow = true; // ridge walls cast long shadows (peaks drama)
      group.add(mesh);
      disposables.push({ geometry: geo, material: mat });
    }
  }

  // ------------------------------------------------------------------
  // Water zones — sand basin + translucent shimmering water plane.
  // ------------------------------------------------------------------
  const waters = []; // { geo, base:Float32Array(x,z per vertex), zoneY, count }
  {
    const basinPos = [];
    const basinNrm = [];
    const p = new THREE.Vector3();

    for (const z of zones) {
      const zs = zoneSide(z);
      const sides = zs === 0 ? [-1, 1] : [zs];
      const span = wrap01(z.t1 - z.t0);
      const segs = Math.max(10, Math.round((span * length) / 5));

      for (const side of sides) {
        // --- Basin: road edge -> shore slope -> below the waterline.
        // Extends slightly past the zone so it hides the apron's cut ends.
        const bSegs = segs + 2;
        const tStart = z.t0 - 0.006;
        const spanB = span + 0.012;
        let prev = null;
        for (let i = 0; i <= bSegs; i++) {
          const u = wrap01(tStart + (spanB * i) / bSegs);
          curve.getPointAt(u, p);
          const [rx, rz] = rightXZ(u);
          const yTop = p.y - 0.10;
          const rows = [
            [halfWidth - 0.05, yTop],
            [halfWidth + 6, z.y - 0.25],
            [halfWidth + 46, z.y - 0.55],
          ].map(([lat, y]) => [p.x + rx * side * lat, y, p.z + rz * side * lat]);
          if (prev) {
            for (let r = 0; r < 2; r++) {
              const a = prev[r], b = prev[r + 1], c = rows[r + 1], d = rows[r];
              const e1x = b[0] - a[0], e1y = b[1] - a[1], e1z = b[2] - a[2];
              const e2x = d[0] - a[0], e2y = d[1] - a[1], e2z = d[2] - a[2];
              let nx = e1y * e2z - e1z * e2y;
              let ny = e1z * e2x - e1x * e2z;
              let nz = e1x * e2y - e1y * e2x;
              const nl = Math.hypot(nx, ny, nz) || 1;
              nx /= nl; ny /= nl; nz /= nl;
              if (ny < 0) { nx = -nx; ny = -ny; nz = -nz; }
              // Same winding rule as the apron: (a,b,c,d) faces up on the
              // +right side; side -1 swaps to (a,d,c,b).
              if (side === 1) pushQuad(basinPos, basinNrm, a, b, c, d, nx, ny, nz);
              else pushQuad(basinPos, basinNrm, a, d, c, b, nx, ny, nz);
            }
          }
          prev = rows;
        }

        // --- Water plane: exactly the zone's arc span and side.
        const count = (segs + 1) * 2;
        const pos = new Float32Array(count * 3);
        const base = new Float32Array(count * 2); // x,z cached for shimmer
        const idx = [];
        for (let i = 0; i <= segs; i++) {
          const u = wrap01(z.t0 + (span * i) / segs);
          curve.getPointAt(u, p);
          const [rx, rz] = rightXZ(u);
          const ix = p.x + rx * side * (halfWidth + 0.8);
          const iz = p.z + rz * side * (halfWidth + 0.8);
          const ox = p.x + rx * side * (halfWidth + 44);
          const oz = p.z + rz * side * (halfWidth + 44);
          const o = i * 6;
          pos[o] = ix; pos[o + 1] = z.y; pos[o + 2] = iz;
          pos[o + 3] = ox; pos[o + 4] = z.y; pos[o + 5] = oz;
          base[i * 4] = ix; base[i * 4 + 1] = iz;
          base[i * 4 + 2] = ox; base[i * 4 + 3] = oz;
          if (i < segs) {
            const a = i * 2;
            // Wind CCW-seen-from-above on both sides (renderer culls back
            // faces): a=inner(i), a+1=outer(i), a+2=inner(i+1), a+3=outer(i+1).
            if (side === 1) idx.push(a, a + 1, a + 2, a + 1, a + 3, a + 2);
            else idx.push(a, a + 2, a + 1, a + 1, a + 2, a + 3);
          }
        }
        const geo = new THREE.BufferGeometry();
        geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
        geo.setIndex(idx);
        geo.computeVertexNormals();
        const mat = new THREE.MeshLambertMaterial({
          color: WATER_COLOR,
          emissive: WATER_EMISSIVE,
          transparent: true,
          opacity: 0.72,
          depthWrite: false,
        });
        const mesh = new THREE.Mesh(geo, mat);
        mesh.name = 'water';
        group.add(mesh);
        disposables.push({ geometry: geo, material: mat });
        waters.push({ geo, base, zoneY: z.y, count });
      }
    }

    if (basinPos.length) {
      const geo = rawGeometry(basinPos, basinNrm);
      const mat = new THREE.MeshLambertMaterial({ color: 0xcfae7d }); // wet sand
      const mesh = new THREE.Mesh(geo, mat);
      mesh.name = 'basin';
      mesh.receiveShadow = true;
      group.add(mesh);
      disposables.push({ geometry: geo, material: mat });
    }
  }

  // ------------------------------------------------------------------
  // Decor — seeded scatter on the apron + distant rings + theme specials.
  // Each family merges into a single mesh (<= ~26 meshes total).
  // ------------------------------------------------------------------
  const _pv = new THREE.Vector3(); // scratch for decor placement

  function addDecorMesh(name, geos, material, { cast = true, receive = true } = {}) {
    if (!geos.length) return;
    const merged = THREE.mergeGeometries(geos);
    for (const g of geos) g.dispose();
    const mesh = new THREE.Mesh(merged, material);
    mesh.name = name;
    mesh.castShadow = cast;
    mesh.receiveShadow = receive;
    group.add(mesh);
    disposables.push({ geometry: merged, material });
  }

  // Scatter n props on the apron; cb(x, y, z, u, side, rng) pushes geos.
  function scatter(n, cb) {
    const p = new THREE.Vector3();
    for (let i = 0; i < n; i++) {
      const u = rng();
      const side = rng() < 0.5 ? -1 : 1;
      const outer = apronOuterAt(u, side);
      const latMin = halfWidth + 2.5;
      const latMax = Math.min(halfWidth + 30, outer - 2.5);
      if (latMax < latMin) continue; // no room on this side here
      const lat = latMin + rng() * (latMax - latMin);
      curve.getPointAt(u, p);
      const [rx, rz] = rightXZ(u);
      const x = p.x + rx * side * lat;
      const z = p.z + rz * side * lat;
      // Never decorate water.
      if (track.surfaceAt(new THREE.Vector3(x, p.y, z)).type === 'water') continue;
      cb(x, p.y - 0.12, z, u, side);
    }
  }

  // Distant ring placement (mesas / mountains) — beyond the fog-friendly band.
  function ringSpot(radiusMin, radiusMax) {
    const ang = rng() * Math.PI * 2;
    const rad = radiusMin + rng() * (radiusMax - radiusMin);
    return [center.x + Math.cos(ang) * rad, center.z + Math.sin(ang) * rad];
  }

  if (track.theme === 'sunset') {
    // Cacti: trunk + two angled arms.
    const cacti = [];
    scatter(12, (x, y, z) => {
      const h = 2.6 + rng() * 1.6;
      const trunk = new THREE.CylinderGeometry(0.32, 0.44, h, 7);
      trunk.translate(x, y + h / 2 - 0.15, z);
      cacti.push(trunk);
      for (const s of [-1, 1]) {
        const arm = new THREE.CylinderGeometry(0.15, 0.19, 1.25, 6);
        arm.rotateZ(s * 1.15);
        arm.translate(x + s * 0.55, y + h * 0.55 + 0.35, z);
        cacti.push(arm);
      }
    });
    addDecorMesh('decor-cacti', cacti, new THREE.MeshLambertMaterial({ color: 0x55803c }));

    // Rocks.
    const rocks = [];
    scatter(10, (x, y, z) => {
      const r = 0.7 + rng() * 1.2;
      const g = new THREE.DodecahedronGeometry(r, 0);
      g.scale(1, 0.62 + rng() * 0.2, 1);
      g.rotateY(rng() * Math.PI);
      g.translate(x, y + r * 0.3, z);
      rocks.push(g);
    });
    addDecorMesh('decor-rocks', rocks, new THREE.MeshLambertMaterial({ color: 0x96705a }));

    // Canyon mesas (two color families, distant).
    const mesaA = [];
    const mesaB = [];
    for (let i = 0; i < 6; i++) {
      const [x, z] = ringSpot(track.boundingRadius + 140, track.boundingRadius + 320);
      const h = 26 + rng() * 40;
      const r = 13 + rng() * 18;
      const g = new THREE.CylinderGeometry(r * 0.78, r, h, 9);
      g.translate(x, groundY - 1 + h / 2, z);
      (i % 2 === 0 ? mesaA : mesaB).push(g);
    }
    addDecorMesh('decor-mesas-a', mesaA, new THREE.MeshLambertMaterial({ color: 0xb56a4e }), { cast: false });
    addDecorMesh('decor-mesas-b', mesaB, new THREE.MeshLambertMaterial({ color: 0xc9825e }), { cast: false });

    // String flags near the start: two roadside lines with bunting.
    {
      const poles = [];
      const ropes = [];
      const flagGeos = [[], [], []]; // three festive colors
      const flagColors = [0xff7b29, 0xfff3e0, 0xc65b7e];
      const lineUs = [0.018, 0.062];
      for (const side of [1, -1]) {
        const pts = [];
        for (const u of lineUs) {
          curve.getPointAt(u, _pv);
          const [rx, rz] = rightXZ(u);
          const lat = halfWidth + 3.2;
          const x = _pv.x + rx * side * lat;
          const z = _pv.z + rz * side * lat;
          const y = _pv.y - 0.12;
          pts.push([x, y, z]);
          const pole = new THREE.CylinderGeometry(0.07, 0.1, 3.6, 6);
          pole.translate(x, y + 1.65, z);
          poles.push(pole);
        }
        const [a, b] = pts;
        ropes.push({ a, b, y: a[1] + 3.3 });
        // Bunting: small flags hanging along the rope.
        const nFlags = 7;
        for (let f = 1; f < nFlags; f++) {
          const t = f / nFlags;
          const fx = a[0] + (b[0] - a[0]) * t;
          const fz = a[2] + (b[2] - a[2]) * t;
          const fy = a[1] + 3.3 - Math.sin(t * Math.PI) * 0.55; // slight sag
          const g = new THREE.BoxGeometry(0.44, 0.34, 0.03);
          g.translate(fx, fy - 0.2, fz);
          flagGeos[f % 3].push(g);
        }
      }
      addDecorMesh('decor-flag-poles', poles, new THREE.MeshLambertMaterial({ color: 0x6b4a32 }));
      for (let c = 0; c < 3; c++) {
        addDecorMesh(`decor-flags-${c}`, flagGeos[c],
          new THREE.MeshLambertMaterial({ color: flagColors[c] }),
          { cast: false });
      }
      // Ropes as thin rods (raw arrays -> one geometry).
      const ropePos = [];
      const ropeNrm = [];
      for (const r of ropes) pushRod(ropePos, ropeNrm, r.a[0], r.a[2], r.b[0], r.b[2], r.y, 0.05);
      if (ropePos.length) {
        const geo = rawGeometry(ropePos, ropeNrm);
        const mat = new THREE.MeshLambertMaterial({ color: 0x4a3f45 });
        const mesh = new THREE.Mesh(geo, mat);
        mesh.name = 'decor-flag-ropes';
        group.add(mesh);
        disposables.push({ geometry: geo, material: mat });
      }
    }
  } else if (track.theme === 'lagoon') {
    // Palms: tilted trunk + six drooping frond planes (DoubleSide).
    const trunks = [];
    const fronds = [];
    scatter(14, (x, y, z) => {
      const h = 4.2 + rng() * 1.4;
      const tilt = (rng() - 0.5) * 0.3;
      const trunk = new THREE.CylinderGeometry(0.16, 0.3, h, 6);
      trunk.rotateZ(tilt);
      trunk.translate(x, y + h / 2 - 0.15, z);
      trunks.push(trunk);
      const topX = x + Math.sin(-tilt) * (h / 2);
      const topY = y + h - 0.2;
      const nFronds = 6;
      for (let f = 0; f < nFronds; f++) {
        const g = new THREE.PlaneGeometry(2.7, 0.72);
        g.translate(1.35, 0, 0); // origin at the crown end
        g.rotateZ(-0.42 - rng() * 0.3); // droop
        g.rotateY((f / nFronds) * Math.PI * 2 + rng() * 0.5);
        g.translate(topX, topY, z);
        fronds.push(g);
      }
    });
    addDecorMesh('decor-palm-trunks', trunks, new THREE.MeshLambertMaterial({ color: 0x8a5f3e }));
    addDecorMesh('decor-palm-fronds', fronds,
      new THREE.MeshLambertMaterial({ color: 0x3f9e4d, side: THREE.DoubleSide }), { cast: false });

    // Beach umbrellas (poles + three canopy colors).
    {
      const poles = [];
      const canopies = [[], [], []];
      const canopyColors = [0xef476f, 0xffd166, 0x06d6a0];
      let ci = 0;
      scatter(6, (x, y, z) => {
        const pole = new THREE.CylinderGeometry(0.05, 0.05, 2.5, 5);
        pole.translate(x, y + 1.1, z);
        poles.push(pole);
        const top = new THREE.ConeGeometry(1.55, 0.6, 8);
        top.translate(x, y + 2.5, z);
        canopies[ci++ % 3].push(top);
      });
      addDecorMesh('decor-umbrella-poles', poles, new THREE.MeshLambertMaterial({ color: 0xf1faee }));
      for (let c = 0; c < 3; c++) {
        addDecorMesh(`decor-umbrellas-${c}`, canopies[c],
          new THREE.MeshLambertMaterial({ color: canopyColors[c] }), { cast: false });
      }
    }

    // Coral/starfish bits + wet rocks.
    const coral = [];
    scatter(8, (x, y, z) => {
      const r = 0.2 + rng() * 0.16;
      const g = new THREE.DodecahedronGeometry(r, 0);
      g.scale(1, 0.45, 1);
      g.translate(x, y + 0.06, z);
      coral.push(g);
    });
    addDecorMesh('decor-coral', coral, new THREE.MeshLambertMaterial({ color: 0xff8c42 }), { cast: false });

    const rocks = [];
    scatter(8, (x, y, z) => {
      const r = 0.5 + rng() * 0.8;
      const g = new THREE.DodecahedronGeometry(r, 0);
      g.scale(1, 0.6, 1);
      g.rotateY(rng() * Math.PI);
      g.translate(x, y + r * 0.25, z);
      rocks.push(g);
    });
    addDecorMesh('decor-rocks', rocks, new THREE.MeshLambertMaterial({ color: 0x8e9a96 }));

    // Dock: a short pier reaching into the first water zone.
    if (zones.length) {
      const z = zones[0];
      const side = zoneSide(z) || -1;
      const u = wrap01(z.t0 + wrap01(z.t1 - z.t0) * 0.5);
      curve.getPointAt(u, _pv);
      const [rx, rz] = rightXZ(u);
      const tg = curve.getTangentAt(u);
      const yaw = Math.atan2(tg.x, tg.z);
      const wood = [];
      const deckY = z.y + 0.42;
      for (let i = 0; i < 7; i++) {
        const lat = halfWidth + 2 + i * 1.9;
        const g = new THREE.BoxGeometry(1.7, 0.12, 2.4);
        g.rotateY(yaw);
        g.translate(_pv.x + rx * side * lat, deckY, _pv.z + rz * side * lat);
        wood.push(g);
      }
      for (const lat of [halfWidth + 3, halfWidth + 13.4]) {
        for (const along of [-0.9, 0.9]) {
          const g = new THREE.CylinderGeometry(0.09, 0.11, 1.9, 6);
          g.translate(
            _pv.x + rx * side * lat + Math.sin(yaw) * along,
            z.y - 0.1,
            _pv.z + rz * side * lat + Math.cos(yaw) * along,
          );
          wood.push(g);
        }
      }
      addDecorMesh('decor-dock', wood, new THREE.MeshLambertMaterial({ color: 0x8a5f3e }));
    }
  } else {
    // peaks
    // Pines: trunk + three stacked cones.
    const trunks = [];
    const foliage = [];
    scatter(16, (x, y, z) => {
      const s = 0.8 + rng() * 0.5;
      const trunk = new THREE.CylinderGeometry(0.13 * s, 0.2 * s, 1.1 * s, 6);
      trunk.translate(x, y + 0.55 * s - 0.1, z);
      trunks.push(trunk);
      const tiers = [[1.45, 1.7, 1.55], [1.1, 1.5, 2.45], [0.72, 1.3, 3.3]];
      for (const [r, h, cy] of tiers) {
        const g = new THREE.ConeGeometry(r * s, h * s, 7);
        g.translate(x, y + cy * s - 0.1, z);
        foliage.push(g);
      }
    });
    addDecorMesh('decor-pine-trunks', trunks, new THREE.MeshLambertMaterial({ color: 0x6b4a32 }));
    addDecorMesh('decor-pine-foliage', foliage, new THREE.MeshLambertMaterial({ color: 0x2f5d46 }));

    // Snow rocks.
    const rocks = [];
    scatter(10, (x, y, z) => {
      const r = 0.5 + rng() * 0.9;
      const g = new THREE.DodecahedronGeometry(r, 0);
      g.scale(1, 0.65, 1);
      g.rotateY(rng() * Math.PI);
      g.translate(x, y + r * 0.3, z);
      rocks.push(g);
    });
    addDecorMesh('decor-snow-rocks', rocks, new THREE.MeshLambertMaterial({ color: 0xe9f1f6 }));

    // Fence posts + rail along the outside of tight corners.
    {
      const wood = [];
      const FSEG = 260;
      const ds = length / FSEG;
      const gapIdx = Math.max(1, Math.ceil(7 / ds));
      const postUs = []; // {u, side, x, y, z}
      let lastPost = -Infinity;
      const tan = new THREE.Vector3();
      for (let i = 0; i < FSEG; i++) {
        const u0 = i / FSEG;
        const u1 = (i + 1) / FSEG;
        curve.getTangentAt(u0, tan);
        const a0 = Math.atan2(tan.x, tan.z);
        curve.getTangentAt(wrap01(u1), tan);
        const a1 = Math.atan2(tan.x, tan.z);
        let d = a1 - a0;
        d = Math.atan2(Math.sin(d), Math.cos(d));
        const kappa = Math.abs(d) / ds;
        if (kappa < 1 / 24) continue; // not a corner
        if (i - lastPost < gapIdx) continue;
        // Outside = the side farther from the track center.
        curve.getPointAt(u0, _pv);
        const [rx, rz] = rightXZ(u0);
        const lat = halfWidth + 2.4;
        const dM = Math.hypot(_pv.x + rx * lat - center.x, _pv.z + rz * lat - center.z);
        const dP = Math.hypot(_pv.x - rx * lat - center.x, _pv.z - rz * lat - center.z);
        const side = dM >= dP ? 1 : -1;
        const outer = apronOuterAt(u0, side);
        if (outer < lat + 1.0) continue; // no apron room here
        const x = _pv.x + rx * side * lat;
        const z = _pv.z + rz * side * lat;
        const y = _pv.y - 0.12;
        const post = new THREE.BoxGeometry(0.16, 1.15, 0.16);
        post.translate(x, y + 0.42, z);
        wood.push(post);
        if (postUs.length && postUs[postUs.length - 1].side === side) {
          const prev = postUs[postUs.length - 1];
          const gap = Math.hypot(x - prev.x, z - prev.z);
          if (gap > 0.5 && gap < 13) {
            wood.push(rodGeometry(prev.x, prev.z, x, z, y + 0.78, 0.09));
          }
        }
        postUs.push({ x, y, z, side });
        lastPost = i;
      }
      addDecorMesh('decor-fences', wood, new THREE.MeshLambertMaterial({ color: 0x7a5236 }));
    }

    // Distant white-capped mountains.
    {
      const bodies = [];
      const caps = [];
      for (let i = 0; i < 11; i++) {
        const [x, z] = ringSpot(track.boundingRadius + 260, track.boundingRadius + 460);
        const h = 70 + rng() * 110;
        const r = 45 + rng() * 55;
        const body = new THREE.ConeGeometry(r, h, 7);
        body.translate(x, groundY - 2 + h / 2, z);
        bodies.push(body);
        const capH = h * 0.4;
        const cap = new THREE.ConeGeometry(r * 0.44, capH, 7);
        cap.translate(x, groundY - 2 + h - capH * 0.62, z);
        caps.push(cap);
      }
      addDecorMesh('decor-mountains', bodies,
        new THREE.MeshLambertMaterial({ color: 0x7d94ad }), { cast: false, receive: false });
      addDecorMesh('decor-mountain-caps', caps,
        new THREE.MeshLambertMaterial({ color: 0xf4f9fc }), { cast: false, receive: false });
    }
  }

  // ------------------------------------------------------------------
  // update — cloud drift + water shimmer.
  // ------------------------------------------------------------------
  function update(dt, elapsed) {
    for (const c of clouds) {
      c.mesh.position.x += c.speed * dt;
      if (c.mesh.position.x > center.x + 720) c.mesh.position.x = center.x - 720;
    }
    for (const w of waters) {
      const pos = w.geo.getAttribute('position');
      const arr = pos.array;
      for (let i = 0; i < w.count; i++) {
        const x = w.base[i * 2];
        const z = w.base[i * 2 + 1];
        arr[i * 3 + 1] = w.zoneY
          + Math.sin(elapsed * 1.7 + x * 0.33 + z * 0.41) * 0.035
          + Math.sin(elapsed * 2.9 - x * 0.17 + z * 0.23) * 0.022;
      }
      pos.needsUpdate = true;
    }
  }

  // ------------------------------------------------------------------
  // dispose — remove everything we added, restore fog/background, free GPU.
  // ------------------------------------------------------------------
  let disposed = false;
  function dispose() {
    if (disposed) return;
    disposed = true;
    scene.remove(group);
    scene.remove(hemi);
    scene.remove(sun);
    scene.fog = prevFog;
    scene.background = prevBackground;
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

  scene.add(group);
  return { group, sun, hemi, update, dispose };
}