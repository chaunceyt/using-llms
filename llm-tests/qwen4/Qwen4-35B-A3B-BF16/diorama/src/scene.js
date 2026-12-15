// ---------------------------------------------------------------------------
// scene.js — builds the diorama as a pure THREE.Scene (no renderer, no DOM at
// import time) so it can be shared by the browser app and the offline preview
// rasterizer. buildScene() returns { scene, parts }; parts holds references to
// everything that animates. Animation lives in animate.js.
// ---------------------------------------------------------------------------

import * as THREE from 'three';
import { BLOCK, CUT, STREET, LEVELS, STATION, SHAFT, PALETTE, SOIL_BANDS } from './layout.js';
import { M, TEX, buildTextures } from './materials.js';
import { attachAnimation } from './animate.js';

// The station void carved out of the +X earth so the cutaway reveals it.
const VOID = { x0: 0, x1: BLOCK.hx, z0: STATION.zBack, z1: STATION.zFront, yTop: LEVELS.concourseCeil, yBot: LEVELS.trackBed - 1 };

// The deeper crossing line: a bore driven along Z through the bedrock base,
// revealed at the block faces by portal rings.
const BORE = { x: 12, halfW: LEVELS.line2Radius + 0.6 };

function box(w, h, d, material, x, y, z, parent) {
  const m = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), material);
  m.position.set(x, y, z);
  if (parent) parent.add(m);
  return m;
}
function cyl(r, len, material, x, y, z, parent, axis = 'y', seg = 10) {
  const m = new THREE.Mesh(new THREE.CylinderGeometry(r, r, len, seg), material);
  if (axis === 'x') m.rotation.z = Math.PI / 2;
  if (axis === 'z') m.rotation.x = Math.PI / 2;
  m.position.set(x, y, z);
  if (parent) parent.add(m);
  return m;
}

// ---------------------------------------------------------------------------
// Earth: kept region = block minus cut quadrant, built as stacked horizontal
// strata bands so every vertical face reads as geological layers. The +X earth
// is carved away inside VOID so the cutaway opens onto the station.
// ---------------------------------------------------------------------------
function buildEarth(scene) {
  const g = new THREE.Group(); g.name = 'earth';
  const { hx, hz, top, bottom } = BLOCK;

  for (const [y0, y1, color] of SOIL_BANDS) {
    const h = y0 - y1, yc = (y0 + y1) / 2;
    const mid = (y0 + y1) / 2;
    const m = M.soilBand(color);
    // -X half slab; the west track bore pierces the platform-level band, so
    // split that slab around the bore mouth (z ∈ [-3.8, 0]).
    if (y0 <= -16 && y1 >= -24) {
      box(hx, h, hz - 3.8, m, -hx / 2, yc, (-hz - 3.8) / 2, g);
      box(hx, h, hz, m, -hx / 2, yc, hz / 2, g);
    } else {
      box(hx, h, hz * 2, m, -hx / 2, yc, 0, g);
    }
    // +X quarter slab, carved for the station void and the entrance shaft.
    const inVoid = mid < VOID.yTop && mid > VOID.yBot;   // station box void
    const inShaft = mid < 0 && mid > VOID.yTop;           // entrance shaft (street→concourse)
    if (mid < VOID.yBot) {
      // bedrock base: solid full-depth slab, minus the line-2 bore rectangle
      const b0 = BORE.x - BORE.halfW, b1 = BORE.x + BORE.halfW;
      box(b0, h, hz * 2, m, b0 / 2, yc, 0, g);
      box(hx - b1, h, hz * 2, m, (b1 + hx) / 2, yc, 0, g);
    } else if (inVoid) {
      const d = hz + VOID.z0;                            // earth behind the station (z ∈ [-hz, z0])
      box(hx, h, d, m, hx / 2, yc, (-hz + VOID.z0) / 2, g);
    } else if (inShaft) {
      // slab minus the shaft rectangle (SHAFT x∈[x0,x1], z∈[z0,0])
      const dA = hz + SHAFT.z0;                          // z ∈ [-hz, SHAFT.z0]
      box(hx, h, dA, m, hx / 2, yc, (-hz + SHAFT.z0) / 2, g);
      const wB = hx - SHAFT.x1;                          // x ∈ [SHAFT.x1, hx], z ∈ [SHAFT.z0, 0]
      box(wB, h, -SHAFT.z0, m, (SHAFT.x1 + hx) / 2, yc, SHAFT.z0 / 2, g);
    } else {
      box(hx, h, hz, m, hx / 2, yc, -hz / 2, g);
    }
  }
  // bedrock cap
  box(hx * 2, 1.4, hz * 2, M.concreteDark(), 0, bottom + 0.7, 0, g);
  scene.add(g); return g;
}

// ---------------------------------------------------------------------------
// Street level
// ---------------------------------------------------------------------------
function buildStreet(scene, parts) {
  const g = new THREE.Group(); g.name = 'street';
  const { hx, hz } = BLOCK;
  const { roadHalf, sidewalkW, curbH, crosswalkX, crosswalkW } = STREET;

  const asphalt = M.asphalt();
  const concrete = M.concrete();
  const paintW = new THREE.MeshStandardMaterial({ color: 0xcfd6de, roughness: 0.6 });
  const paintY = new THREE.MeshStandardMaterial({ color: 0xffc23a, roughness: 0.6 });
  const curbMat = M.concreteDark();

  // carriageway (kept region, split around the entrance-shaft opening)
  box(hx, 0.12, roadHalf * 2, asphalt, -hx / 2, 0.06, 0, g);
  box(hx - SHAFT.x1, 0.12, roadHalf, asphalt, (SHAFT.x1 + hx) / 2, 0.06, -roadHalf / 2, g);

  // sidewalks / plaza (kept region, split around the shaft opening)
  const sw = sidewalkW, sy = curbH;
  box(hx, sy, sw, concrete, -hx / 2, sy / 2, -(roadHalf + sw / 2), g);
  box(hx, sy, sw, concrete, -hx / 2, sy / 2, (roadHalf + sw / 2), g);
  box(hx - SHAFT.x1, sy, sw, concrete, (SHAFT.x1 + hx) / 2, sy / 2, -(roadHalf + sw / 2), g);
  // (the shaft opening replaces the sidewalk strip at x ∈ [0, SHAFT.x1])

  // curbs
  box(hx, curbH + 0.02, 0.3, curbMat, -hx / 2, curbH / 2, -roadHalf, g);
  box(hx, curbH + 0.02, 0.3, curbMat, -hx / 2, curbH / 2, roadHalf, g);
  box(hx - SHAFT.x1, curbH + 0.02, 0.3, curbMat, (SHAFT.x1 + hx) / 2, curbH / 2, -roadHalf, g);

  // centre dashes
  for (let x = -hx + 1; x < hx - 1; x += 4.4) box(2.2, 0.02, 0.16, paintY, x + 1.1, 0.13, 0, g);
  // edge lines
  box(hx, 0.02, 0.14, paintW, -hx / 2, 0.13, -roadHalf + 0.5, g);
  box(hx - SHAFT.x1, 0.02, 0.14, paintW, (SHAFT.x1 + hx) / 2, 0.13, -roadHalf + 0.5, g);
  box(hx, 0.02, 0.14, paintW, -hx / 2, 0.13, roadHalf - 0.5, g);

  // zebra crossing near the cut (kept -Z lane) + stop line
  for (let z = -roadHalf + 0.6; z < -0.4; z += 1.0) box(crosswalkW, 0.02, 0.5, paintW, crosswalkX, 0.13, z + 0.25, g);
  box(0.4, 0.02, roadHalf - 0.6, paintW, crosswalkX - crosswalkW / 2 - 0.6, 0.13, -roadHalf / 2 - 0.2, g);

  scene.add(g); parts.street = g; return g;
}

// ---------------------------------------------------------------------------
// Street furniture: traffic lights, street lamps, shop signage glow.
// ---------------------------------------------------------------------------
function buildStreetProps(scene, parts) {
  const g = new THREE.Group(); g.name = 'props';
  const { hx } = BLOCK;
  const { roadHalf } = STREET;
  const poleMat = M.steelDark();

  // traffic-light heads (stored for animation: parts.lights = [{red,yellow,green}])
  parts.lights = [];
  function trafficLight(x, z, faceDir) {
    const grp = new THREE.Group(); grp.position.set(x, 0, z);
    cyl(0.12, 5.2, poleMat, 0, 2.6, 0, grp);
    box(0.5, 1.5, 0.4, M.concreteDark(), 0, 4.6, 0, grp);
    const lamps = {};
    const cols = [['red', PALETTE.taillight], ['yellow', 0xffc23a], ['green', PALETTE.neonGreen]];
    cols.forEach(([name, col], i) => {
      const m = new THREE.MeshStandardMaterial({ color: 0x111111, emissive: col, emissiveIntensity: 0.05, roughness: 1 });
      const s = new THREE.Mesh(new THREE.SphereGeometry(0.16, 10, 8), m);
      s.position.set(0, 5.1 - i * 0.42, faceDir * 0.22);
      grp.add(s); lamps[name] = m;
    });
    g.add(grp); parts.lights.push(lamps);
  }
  trafficLight(STREET.crosswalkX - STREET.crosswalkW / 2 - 1.2, -roadHalf - 0.6, 1);
  trafficLight(STREET.crosswalkX + STREET.crosswalkW / 2 + 1.2, -roadHalf - 0.6, 1);

  // street lamps along sidewalks (warm sodium glow + point-light anchors)
  parts.lampAnchors = [];
  for (let x = -hx + 6; x < hx; x += 12) {
    for (const zz of [-(roadHalf + 1.2), roadHalf + 1.2]) {
      if (x > CUT.x && zz > CUT.z) continue; // skip notch corner
      const lx = x, lz = zz;
      cyl(0.1, 6.0, poleMat, lx, 3.0, lz, g);
      const armZ = lz > 0 ? -1 : 1;
      cyl(0.07, 1.6, poleMat, lx, 5.9, lz + armZ * 0.8, g, 'z');
      const head = box(0.5, 0.18, 0.9, M.emissive(PALETTE.sodiumHot, 3.0), lx, 5.8, lz + armZ * 1.5, g);
      parts.lampAnchors.push(new THREE.Vector3(lx, 5.6, lz + armZ * 1.5));
    }
  }
  scene.add(g); return g;
}

// ---------------------------------------------------------------------------
// Buildings with glowing shop fronts + window grids.
// ---------------------------------------------------------------------------
function buildBuildings(scene, parts) {
  const g = new THREE.Group(); g.name = 'buildings';
  const { hx } = BLOCK;
  const { roadHalf, sidewalkW } = STREET;
  const facadeMats = [M.brick(), M.concrete(), M.concreteDark()];
  const neon = [PALETTE.neonPink, PALETTE.neonCyan, PALETTE.neonAmber, PALETTE.neonGreen];
  const lots = [];
  let x = -hx + 2, i = 0;
  while (x < hx - 6) {
    const w = 8 + (i % 3) * 3, d = 12, h = 16 + ((i * 37) % 5) * 6;
    lots.push({ x: x + w / 2, z: -(roadHalf + sidewalkW + d / 2), w, d, h });
    x += w + 1.5; i++;
  }
  x = -hx + 3;
  while (x < -2) {
    const w = 9 + (i % 2) * 4, d = 11, h = 14 + ((i * 53) % 4) * 7;
    lots.push({ x: x + w / 2, z: roadHalf + sidewalkW + d / 2, w, d, h });
    x += w + 2; i++;
  }
  const winGeo = new THREE.BoxGeometry(1, 1, 1);
  const winWarm = M.emissive(0xffd9a0, 1.1), winCold = M.emissive(0xbfe4ff, 0.8);
  lots.forEach((L, idx) => {
    const b = box(L.w, L.h, L.d, facadeMats[idx % facadeMats.length], L.x, L.h / 2, L.z, g);
    b.name = 'building';
    const faceZ = L.z > 0 ? L.z - L.d / 2 - 0.06 : L.z + L.d / 2 + 0.06;
    const shopColor = neon[idx % neon.length];
    box(L.w * 0.8, 2.6, 0.2, M.emissive(shopColor, 1.8), L.x, 1.6, faceZ, g).name = 'shopfront';
    box(L.w * 0.86, 0.25, 1.4, M.steelDark(), L.x, 3.1, faceZ + (L.z > 0 ? -0.7 : 0.7), g);
    const cols = Math.max(2, Math.floor(L.w / 2.4));
    const rows = Math.max(3, Math.floor((L.h - 5) / 2.6));
    for (let c = 0; c < cols; c++) for (let r = 0; r < rows; r++) {
      if (((c * 7 + r * 13 + idx) % 5) === 0) continue;
      const wx = L.x - L.w / 2 + (c + 0.5) * (L.w / cols);
      const wy = 5 + r * 2.6 + 1.0;
      const win = new THREE.Mesh(winGeo, (c + r + idx) % 4 === 0 ? winCold : winWarm);
      win.scale.set(L.w / cols * 0.55, 1.5, 0.12);
      win.position.set(wx, wy, faceZ + (L.z > 0 ? -0.02 : 0.02));
      g.add(win);
    }
  });
  scene.add(g); parts.buildings = g; return g;
}

// ---------------------------------------------------------------------------
// Underground: two-level station opened toward the cut (+Z), circulation,
// turnstiles, lighting, rails, and service pipes/cables in the cut walls.
// ---------------------------------------------------------------------------
function buildUnderground(scene, parts) {
  const g = new THREE.Group(); g.name = 'underground';
  const { hx } = BLOCK;
  const L = LEVELS, S = STATION;
  const tile = M.tile(), concrete = M.concrete(), concreteDark = M.concreteDark(), steel = M.steel();
  const depth = S.zFront - S.zBack, zc = (S.zFront + S.zBack) / 2;
  const lenX = hx * 2;

  // ---- Concourse / ticket hall (floor -14, ceiling -9) ----
  const cH = L.concourseCeil - L.concourseFloor, cY = (L.concourseCeil + L.concourseFloor) / 2;
  box(lenX, 0.6, depth, tile, 0, L.concourseFloor - 0.3, zc, g);          // floor
  box(lenX, 0.5, depth, concrete, 0, L.concourseCeil - 0.25, zc, g);      // ceiling lining
  box(lenX, cH, 0.5, concrete, 0, cY, S.zBack + 0.25, g);                 // back wall
  box(0.5, cH, depth, concrete, -hx + 0.25, cY, zc, g);                   // -X end (buried)
  for (let xx = -hx + 5; xx < hx; xx += 8) box(4, 0.12, 0.5, M.emissive(PALETTE.stationGlow, 2.4), xx, L.concourseCeil - 0.4, zc, g);
  // turnstiles
  for (let xx = -4; xx <= 12; xx += 2.0) {
    box(0.5, 1.0, 1.7, steel, xx, L.concourseFloor + 0.5, zc + 1.0, g);
    box(0.7, 0.1, 0.5, M.emissive(PALETTE.neonGreen, 1.6), xx, L.concourseFloor + 1.05, zc + 1.0, g);
  }
  // ticket machines along back wall
  for (let xx = -hx + 6; xx < -6; xx += 4) box(1.2, 2.0, 0.8, M.emissive(PALETTE.neonCyan, 0.5), xx, L.concourseFloor + 1.0, S.zBack + 0.9, g);

  // ---- Platform level (floor -27, ceiling -20.5), island platform ----
  const pH = L.platformCeil - L.platformFloor, pY = (L.platformCeil + L.platformFloor) / 2;
  box(lenX, 0.6, depth, tile, 0, L.platformFloor - 0.3, zc, g);
  box(lenX, 0.5, depth, concrete, 0, L.platformCeil - 0.25, zc, g);
  box(lenX, pH, 0.5, concrete, 0, pY, S.zBack + 0.25, g);
  box(0.5, pH, depth, concrete, -hx + 0.25, pY, zc, g);
  const pw = S.platformHalf * 2;
  box(lenX, 1.1, pw, tile, 0, L.platformFloor + 0.55, S.zMid, g);         // island
  box(lenX, 0.06, 0.4, M.glow(0xffc23a), 0, L.platformFloor + 1.12, S.zMid - S.platformHalf, g);
  box(lenX, 0.06, 0.4, M.glow(0xffc23a), 0, L.platformFloor + 1.12, S.zMid + S.platformHalf, g);
  for (let xx = -hx + 5; xx < hx; xx += 7) {
    box(3.4, 0.12, 0.6, M.emissive(PALETTE.stationGlow, 2.6), xx, L.platformCeil - 0.4, S.zMid, g);
    box(0.55, pH - 1.2, 0.55, concrete, xx, pY, S.zMid, g);               // column
  }
  // tracks both sides of island
  for (const zz of [S.zBack + 2.2, S.zFront - 2.2]) {
    box(lenX, 0.3, 3.4, concreteDark, 0, L.trackBed, zz, g);
    box(lenX, 0.16, 0.14, M.steelDark(), 0, L.railTop, zz - 0.72, g);
    box(lenX, 0.16, 0.14, M.steelDark(), 0, L.railTop, zz + 0.72, g);
  }

  // ---- Circulation ----
  buildCirculation(g, parts);

  // ---- Service pipes / cables in the cut walls (upper earth band) ----
  buildServices(g);

  // ---- Deeper crossing line (along Z) + west portal of the main line ----
  buildLine2(g, parts);
  buildWestBore(g);

  scene.add(g); parts.underground = g; return g;
}

// An escalator flight from (y1,z1) to (y2,z2) at fixed x. Built as a group whose
// long axis is local +Z, rotated about X to lie along the flight direction.
function escalatorFlight(parent, x, y1, z1, y2, z2, width, name) {
  const dy = y2 - y1, dz = z2 - z1;
  const len = Math.hypot(dy, dz);
  const grp = new THREE.Group(); grp.name = name || 'escalator';
  grp.position.set(x, (y1 + y2) / 2, (z1 + z2) / 2);
  grp.rotation.x = Math.atan2(-dy, dz);
  box(width, 0.45, len, M.steel(), 0, 0, 0, grp);                       // truss
  const steps = box(width * 0.82, 0.16, len * 0.99, M.steelDark(), 0, 0.3, 0, grp);
  steps.name = 'steps';
  // ribbed cleats so motion reads even without textures
  for (let i = 0; i < 14; i++) {
    const c = box(width * 0.8, 0.1, 0.12, M.steel(), 0, 0.4, -len / 2 + (i + 0.5) * (len / 14), grp);
    c.name = 'cleat';
  }
  box(0.1, 0.95, len, M.glass(), -width / 2 + 0.05, 0.72, 0, grp);       // balustrades
  box(0.1, 0.95, len, M.glass(), width / 2 - 0.05, 0.72, 0, grp);
  box(0.13, 0.09, len, M.emissive(PALETTE.stationCool, 0.7), -width / 2 + 0.05, 1.2, 0, grp);
  box(0.13, 0.09, len, M.emissive(PALETTE.stationCool, 0.7), width / 2 - 0.05, 1.2, 0, grp);
  parent.add(grp);
  return grp;
}

// A straight stair flight from (y1,z1) to (y2,z2) at fixed x (axis-aligned treads).
function stairFlight(parent, x, y1, z1, y2, z2, width) {
  const steps = Math.max(6, Math.round(Math.hypot(y2 - y1, z2 - z1) / 0.34));
  const grp = new THREE.Group(); grp.name = 'stairs';
  for (let i = 0; i < steps; i++) {
    const t = (i + 0.5) / steps;
    box(width, 0.17, Math.abs(z2 - z1) / steps + 0.06, M.concrete(),
      x, y1 + (y2 - y1) * t, z1 + (z2 - z1) * t, grp);
  }
  // stringers
  const dy = y2 - y1, dz = z2 - z1, len = Math.hypot(dy, dz);
  const s = box(0.12, 0.3, len, M.concreteDark(), x - width / 2, (y1 + y2) / 2, (z1 + z2) / 2, grp);
  s.rotation.x = Math.atan2(-dy, dz);
  const s2 = box(0.12, 0.3, len, M.concreteDark(), x + width / 2, (y1 + y2) / 2, (z1 + z2) / 2, grp);
  s2.rotation.x = Math.atan2(-dy, dz);
  parent.add(grp);
  return grp;
}

// Switchback escalator + stair bank descending from yTop (at zEdge) to yBot.
function circulationBank(parent, parts, x, yTop, yBot, zEdge, zBot, width, name) {
  const midY = (yTop + yBot) / 2;
  escalatorFlight(parent, x, yTop - 0.1, zEdge, midY, zBot, width, name + '-a');
  escalatorFlight(parent, x + width + 0.5, midY, zBot, yBot + 0.1, zEdge, width, name + '-b');
  // mid landing
  box(width * 2 + 0.5, 0.4, 1.6, M.steel(), x + (width + 0.5) / 2, midY - 0.1, zBot - 0.6, parent);
  // stairs on the far side
  stairFlight(parent, x + 2 * (width + 0.5) + 0.6, yTop, zEdge, yBot, zBot, width * 0.9);
  // collect escalator groups for animation
  parent.traverse((o) => { if (o.name && o.name.startsWith(name)) { /* grouped under parent */ } });
}

function buildCirculation(g, parts) {
  const L = LEVELS, S = STATION;
  parts.escalators = [];
  const before = parts.escalators.length;

  // street -> concourse, inside the carved shaft at the cut corner
  const zcEdge = SHAFT.z1 - 1.5, zcBot = SHAFT.z0 + 2.5;
  circulationBank(g, parts, 1.4, 0.0, L.concourseFloor, zcEdge, zcBot, 1.5, 'esc-street');
  // entrance canopy + METRO sign at street level over the shaft
  const zcMid = (SHAFT.z0 + SHAFT.z1) / 2;
  box(7.5, 0.3, 6.0, M.steelDark(), 4.0, 3.1, zcMid - 1.0, g);
  for (const dx of [-3.2, 3.2]) cyl(0.13, 3.1, M.steel(), 4.0 + dx, 1.55, SHAFT.z0 + 1.6, g);
  box(6.4, 1.0, 0.2, M.emissive(PALETTE.neonCyan, 1.8), 4.0, 3.5, SHAFT.z1 - 1.4, g); // METRO sign
  // railings around the shaft opening at street
  box(7.5, 0.9, 0.12, M.steel(), 4.0, 0.5, SHAFT.z1 + 0.1, g);
  box(0.12, 0.9, 8.0, M.steel(), 0.12, 0.5, zcMid, g);
  box(0.12, 0.9, 8.0, M.steel(), SHAFT.x1 - 0.12, 0.5, zcMid, g);
  box(SHAFT.x1, 0.9, 0.12, M.steel(), SHAFT.x1 / 2, 0.5, SHAFT.z0 + 0.1, g);

  // concourse -> platform, inside the void (seen through the cut opening)
  circulationBank(g, parts, 1.6, L.concourseFloor, L.platformFloor, -1.5, -10.2, 1.4, 'esc-low1');
  circulationBank(g, parts, -12.0, L.concourseFloor, L.platformFloor, -1.5, -10.2, 1.4, 'esc-low2');

  // register escalator step groups for animation
  g.traverse((o) => { if (o.name === 'steps' || (o.name && o.name.indexOf('esc') === 0)) { } });
  g.traverse((o) => {
    if (o.isGroup && o.name && /-a$|-b$/.test(o.name)) parts.escalators.push(o);
  });
}

function buildServices(g) {
  const { hx, hz } = BLOCK;
  const pipeMat = (c) => new THREE.MeshStandardMaterial({ color: c, roughness: 0.45, metalness: 0.7 });
  const cols = [0x8a5a3a, 0x5a6a7a, 0x7a6a4a];
  // main pipe runs just proud of the z=0 cut face (x>0), in the upper earth band
  for (let i = 0; i < 3; i++) {
    cyl(0.26 - i * 0.05, hx * 0.92, pipeMat(cols[i]), hx * 0.5, -1.4 - i * 1.5, 0.3, g, 'x', 10);
  }
  // cable tray + bundles below the pipes
  box(hx * 0.9, 0.28, 0.5, M.steelDark(), hx * 0.5, -6.0, 0.3, g);
  for (let i = 0; i < 4; i++) cyl(0.07, hx * 0.9, pipeMat(0x222226), hx * 0.5, -5.86 - (i % 2) * 0.16, 0.16 + i * 0.12, g, 'x', 6);
  // conduits on the x=0 cut face (z>0), running along Z
  for (let i = 0; i < 3; i++) cyl(0.12, hz * 0.8, pipeMat(0x2a2a2e), 0.3, -2.2 - i * 1.4, hz * 0.45, g, 'z', 6);
  // vertical conduits dropping through the shaft
  for (let i = 0; i < 3; i++) cyl(0.1, 9, pipeMat(0x3a3a40), 0.6 + i * 1.1, -4.5, -10.0, g, 'y', 6);
  // pipe runs along the station back wall (concourse + platform ceilings)
  for (const yy of [LEVELS.concourseCeil - 0.8, LEVELS.platformCeil - 0.8]) {
    cyl(0.18, hx * 1.7, pipeMat(0x6a6a72), -hx * 0.05, yy, STATION.zBack + 0.6, g, 'x', 8);
  }
}

function buildLine2(g, parts) {
  const { hz } = BLOCK;
  const L = LEVELS;
  const R = L.line2Radius, y = L.line2Center, x0 = 12;
  const concrete = M.concreteDark();
  // tunnel along Z, revealed where it crosses the notch (z>0) and carved through -Z earth
  box(2 * R + 1.0, 0.5, hz * 2, concrete, x0, y - R, 0, g);               // floor
  box(0.5, 2 * R, hz * 2, concrete, x0 - R - 0.3, y, 0, g);               // -X wall
  box(0.5, 2 * R, hz * 2, concrete, x0 + R + 0.3, y, 0, g);               // +X wall
  const seg = 6;
  for (let i = 0; i <= seg; i++) {
    const a = Math.PI * (i / seg);
    const s = box(0.6, 0.6, hz * 2, concrete, x0 + Math.cos(a) * (R + 0.15), y + Math.sin(a) * (R + 0.15), 0, g);
    s.rotation.z = a - Math.PI / 2;
  }
  for (const dx of [-1.0, 1.0]) box(0.14, 0.14, hz * 2, M.steelDark(), x0 + dx, y - R + 0.4, 0, g);
  box(0.3, 0.18, hz * 2, M.emissive(PALETTE.stationCool, 1.4), x0, y + R - 0.3, 0, g);
  // portal rings at both block faces: the only glimpse of the buried bore
  const ringGeo = new THREE.TorusGeometry(R + 0.2, 0.3, 8, 20);
  for (const zz of [hz - 0.2, -hz + 0.2]) {
    const ring = new THREE.Mesh(ringGeo, concrete);
    ring.position.set(x0, y, zz); g.add(ring);
  }
  // glow ring inside each portal so the bore reads as lit from outside
  for (const zz of [hz - 1.2, -hz + 1.2]) {
    const glow = new THREE.Mesh(
      new THREE.TorusGeometry(R - 0.1, 0.08, 6, 20),
      M.emissive(PALETTE.stationCool, 2.2),
    );
    glow.position.set(x0, y, zz); g.add(glow);
  }
  // portal headwall at the +Z face: masks the shuttle turnaround of train2
  const b0 = BORE.x - BORE.halfW, b1 = BORE.x + BORE.halfW;
  const hwD = 1.4, hwZ = hz + hwD / 2;
  const wy0 = y - R - 2.6, wy1 = y + R + 2.6;      // headwall extent
  const hy0 = y - R - 0.6, hy1 = y + R + 0.6;      // bore mouth
  box(b0 - 6.0, wy1 - wy0, hwD, concrete, (6.0 + b0) / 2, (wy0 + wy1) / 2, hwZ, g);
  box(18.0 - b1, wy1 - wy0, hwD, concrete, (b1 + 18.0) / 2, (wy0 + wy1) / 2, hwZ, g);
  box(b1 - b0, hy0 - wy0, hwD, concrete, BORE.x, (wy0 + hy0) / 2, hwZ, g);
  box(b1 - b0, wy1 - hy1, hwD, concrete, BORE.x, (hy1 + wy1) / 2, hwZ, g);
}

// West portal: ring, glow and crown light where the main line's bore breaks
// out of the -X face, so trains emerge from darkness with headlight on.
function buildWestBore(g) {
  const L = LEVELS;
  const y = L.platformFloor + 1.5, z = -1.9;
  const ring = new THREE.Mesh(new THREE.TorusGeometry(3.4, 0.3, 8, 20), M.concreteDark());
  ring.rotation.y = Math.PI / 2;
  ring.position.set(-BLOCK.hx + 0.2, y, z); g.add(ring);
  const glow = new THREE.Mesh(new THREE.TorusGeometry(3.0, 0.08, 6, 20), M.emissive(PALETTE.stationCool, 2.2));
  glow.rotation.y = Math.PI / 2;
  glow.position.set(-BLOCK.hx + 1.0, y, z); g.add(glow);
  box(38, 0.12, 0.2, M.emissive(PALETTE.stationCool, 1.6), -20, L.platformCeil - 0.4, z, g);
}

// ---------------------------------------------------------------------------
// Static placeholder trains / cars / crowd (animation repositions these).
// ---------------------------------------------------------------------------
function buildTrains(scene, parts) {
  const g = new THREE.Group(); g.name = 'trains';
  const L = LEVELS, S = STATION, T = { carLen: 9, gap: 0.6, cars: 4 };
  function makeTrain(cars) {
    const t = new THREE.Group();
    const bodyMat = new THREE.MeshStandardMaterial({ color: 0xb9c2cc, roughness: 0.35, metalness: 0.7 });
    const winMat = M.emissive(0xdff1ff, 1.2);
    for (let c = 0; c < cars; c++) {
      const cx = c * (T.carLen + T.gap);
      box(T.carLen, 3.0, 2.6, bodyMat, cx, 0, 0, t);
      box(T.carLen * 0.9, 1.0, 2.62, winMat, cx, 0.5, 0, t);             // window band
      box(T.carLen, 0.2, 2.4, M.steelDark(), cx, -1.6, 0, t);            // underframe
    }
    // lamp pairs at both ends; the animator shows the leading pair per run
    const endB = (cars - 1) * (T.carLen + T.gap) + T.carLen / 2;
    const lampA = [], lampB = [];
    for (const zz of [-0.8, 0.8]) {
      lampA.push(box(0.2, 0.4, 0.5, M.emissive(PALETTE.headlight, 4.0), -T.carLen / 2 - 0.1, -0.6, zz, t));
      lampB.push(box(0.2, 0.4, 0.5, M.emissive(PALETTE.headlight, 4.0), endB + 0.1, -0.6, zz, t));
    }
    for (const m of lampA.concat(lampB)) m.visible = false;
    t.userData.lampA = lampA;
    t.userData.lampB = lampB;
    return t;
  }
  const train = makeTrain(T.cars);
  train.position.set(6, L.railTop + 1.6, S.zFront - 2.2);
  g.add(train); parts.train = train;

  const t2 = makeTrain(2);
  t2.position.set(12, L.line2Center - LEVELS.line2Radius + 1.6, 6);
  t2.rotation.y = Math.PI / 2;
  g.add(t2); parts.train2 = t2;
  scene.add(g);
}

function buildCars(scene, parts) {
  const g = new THREE.Group(); g.name = 'cars';
  const colors = [0xd9dde3, 0x22262e, 0xb03030, 0x2a6ad0, 0xe0b040, 0x30a060];
  const { roadHalf } = STREET;
  parts.cars = [];
  for (let i = 0; i < 10; i++) {
    const dir = i % 2 === 0 ? 1 : -1;
    const x = -30 + i * 7 + (i % 3);
    const z = dir > 0 ? -STREET.laneOffset : STREET.laneOffset;
    const isBus = i % 5 === 4;
    const col = isBus ? 0xe0b040 : colors[i % colors.length];
    const car = new THREE.Group();
    const w = isBus ? 8 : 3.6, h = isBus ? 2.6 : 1.2, d = isBus ? 2.4 : 1.7;
    box(w, h, d, new THREE.MeshStandardMaterial({ color: col, roughness: 0.3, metalness: 0.6 }), 0, h / 2 + 0.2, 0, car);
    box(w * 0.8, h * 0.5, d * 0.9, M.glass(), 0, h * 0.7 + 0.2, 0, car);
    // head/tail lights
    box(0.1, 0.18, 0.3, M.emissive(PALETTE.headlight, 3), dir * w / 2, 0.5, -d / 3, car);
    box(0.1, 0.18, 0.3, M.emissive(PALETTE.headlight, 3), dir * w / 2, 0.5, d / 3, car);
    box(0.1, 0.18, 0.3, M.emissive(PALETTE.taillight, 3), -dir * w / 2, 0.5, -d / 3, car);
    box(0.1, 0.18, 0.3, M.emissive(PALETTE.taillight, 3), -dir * w / 2, 0.5, d / 3, car);
    car.position.set(x, 0.12, z);
    if (dir < 0) car.rotation.y = Math.PI;
    g.add(car);
    parts.cars.push({ grp: car, dir, baseX: x, z });
  }
  scene.add(g);
}

function buildCrowd(scene, parts) {
  const g = new THREE.Group(); g.name = 'crowd';
  const bodyGeo = new THREE.CapsuleGeometry(0.22, 0.85, 4, 8);
  const headGeo = new THREE.SphereGeometry(0.17, 8, 6);
  const N = 60;
  const bodyMat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.8 });
  const bodies = new THREE.InstancedMesh(bodyGeo, bodyMat, N);
  const heads = new THREE.InstancedMesh(headGeo, new THREE.MeshStandardMaterial({ color: 0xd9b08c, roughness: 0.7 }), N);
  const m = new THREE.Matrix4(), c = new THREE.Color();
  const palette = [0x3050a0, 0xa03030, 0x30a060, 0xd0d0d0, 0x404040, 0xd0a040, 0x8040a0];
  const data = [];
  for (let i = 0; i < N; i++) {
    // scatter on platform + concourse + sidewalks for a static scale check
    let x, y, z;
    const r = (i * 97) % 100 / 100;
    if (i % 3 === 0) { x = -20 + r * 40; y = LEVELS.platformFloor + 1.1 + 0.65; z = STATION.zMid + ((i % 5) - 2) * 0.7; }
    else if (i % 3 === 1) { x = -16 + r * 30; y = LEVELS.concourseFloor + 0.65; z = STATION.zc ?? (STATION.zBack + STATION.zFront) / 2; }
    else { x = -30 + r * 60; y = 0.18 + 0.65; z = (i % 2 ? 1 : -1) * (STREET.roadHalf + 2 + (i % 3)); }
    m.makeTranslation(x, y, z);
    bodies.setMatrixAt(i, m); heads.setMatrixAt(i, m);
    bodies.setColorAt(i, c.setHex(palette[i % palette.length]));
    data.push({ x, y, z });
  }
  bodies.instanceMatrix.needsUpdate = true; heads.instanceMatrix.needsUpdate = true;
  if (bodies.instanceColor) bodies.instanceColor.needsUpdate = true;
  g.add(bodies); g.add(heads);
  scene.add(g); parts.crowd = { bodies, heads, data };
}

// ---------------------------------------------------------------------------
export function buildScene() {
  buildTextures();
  const scene = new THREE.Scene();
  scene.name = 'diorama';
  const parts = {};
  buildEarth(scene);
  buildStreet(scene, parts);
  buildStreetProps(scene, parts);
  buildBuildings(scene, parts);
  buildUnderground(scene, parts);
  buildTrains(scene, parts);
  buildCars(scene, parts);
  buildCrowd(scene, parts);
  attachAnimation(parts);
  return { scene, parts };
}