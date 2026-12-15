// ---------------------------------------------------------------------------
// materials.js — PBR materials + fully procedural canvas textures.
// No external images: every map is drawn at runtime with 2D canvas noise.
//
// All texture creation is guarded by `hasDOM` so this module can be imported
// in Node (by the offline preview renderer) where there is no canvas — there
// the materials simply fall back to their flat base colours.
// ---------------------------------------------------------------------------

import * as THREE from 'three';
import { PALETTE, SOIL_BANDS, BLOCK } from './layout.js';

export const hasDOM = typeof document !== 'undefined';

// --- value-noise helpers ----------------------------------------------------
function hash2(x, y) {
  let h = x * 374761393 + y * 668265263;
  h = (h ^ (h >> 13)) * 1274126177;
  return ((h ^ (h >> 16)) >>> 0) / 4294967295;
}
function smooth(t) { return t * t * (3 - 2 * t); }
function valueNoise(x, y) {
  const xi = Math.floor(x), yi = Math.floor(y);
  const xf = x - xi, yf = y - yi;
  const a = hash2(xi, yi), b = hash2(xi + 1, yi);
  const c = hash2(xi, yi + 1), d = hash2(xi + 1, yi + 1);
  const u = smooth(xf), v = smooth(yf);
  return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v;
}
function fbm(x, y, oct = 4) {
  let sum = 0, amp = 0.5, freq = 1, norm = 0;
  for (let i = 0; i < oct; i++) {
    sum += amp * valueNoise(x * freq, y * freq);
    norm += amp; amp *= 0.5; freq *= 2;
  }
  return sum / norm;
}

// --- generic canvas texture factory ----------------------------------------
function genTexture(w, h, draw, { repeat = [1, 1], srgb = true } = {}) {
  if (!hasDOM) return null;
  const cv = document.createElement('canvas');
  cv.width = w; cv.height = h;
  const ctx = cv.getContext('2d');
  draw(ctx, w, h);
  const tex = new THREE.CanvasTexture(cv);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(repeat[0], repeat[1]);
  tex.anisotropy = 8;
  if (srgb) tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

function fillNoise(ctx, w, h, scale, base, variation, oct = 4) {
  const img = ctx.createImageData(w, h);
  const [br, bg, bb] = base;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const n = fbm((x / w) * scale, (y / h) * scale, oct);
      const v = (n - 0.5) * variation;
      const i = (y * w + x) * 4;
      img.data[i] = Math.max(0, Math.min(255, br + v * 255));
      img.data[i + 1] = Math.max(0, Math.min(255, bg + v * 255));
      img.data[i + 2] = Math.max(0, Math.min(255, bb + v * 255));
      img.data[i + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
}

const hex = (c) => [(c >> 16) & 255, (c >> 8) & 255, c & 255];

// --- individual textures ----------------------------------------------------
export const TEX = {};

export function buildTextures() {
  if (!hasDOM || TEX.built) return;
  TEX.built = true;

  TEX.asphalt = genTexture(512, 512, (ctx, w, h) => {
    fillNoise(ctx, w, h, 40, hex(PALETTE.asphalt), 0.5, 5);
    // scattered aggregate speckle
    for (let i = 0; i < 5000; i++) {
      const x = Math.random() * w, y = Math.random() * h;
      const g = 30 + Math.random() * 60;
      ctx.fillStyle = `rgba(${g},${g},${g + 6},${0.15 + Math.random() * 0.25})`;
      ctx.fillRect(x, y, 1 + Math.random() * 2, 1 + Math.random() * 2);
    }
  }, { repeat: [8, 8] });

  TEX.concrete = genTexture(512, 512, (ctx, w, h) => {
    fillNoise(ctx, w, h, 26, hex(PALETTE.concrete), 0.32, 5);
    // faint form-work lines + stains
    ctx.strokeStyle = 'rgba(0,0,0,0.10)'; ctx.lineWidth = 2;
    for (let i = 1; i < 4; i++) { ctx.beginPath(); ctx.moveTo(0, (h / 4) * i); ctx.lineTo(w, (h / 4) * i); ctx.stroke(); }
    for (let i = 0; i < 40; i++) {
      ctx.fillStyle = `rgba(20,22,26,${0.03 + Math.random() * 0.05})`;
      ctx.beginPath(); ctx.arc(Math.random() * w, Math.random() * h, 6 + Math.random() * 30, 0, 7); ctx.fill();
    }
  }, { repeat: [3, 3] });

  TEX.tile = genTexture(512, 512, (ctx, w, h) => {
    fillNoise(ctx, w, h, 18, hex(PALETTE.tile), 0.14, 4);
    const t = 64;
    ctx.strokeStyle = 'rgba(90,100,110,0.5)'; ctx.lineWidth = 3;
    for (let x = 0; x <= w; x += t) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke(); }
    for (let y = 0; y <= h; y += t) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke(); }
  }, { repeat: [6, 6] });

  TEX.brick = genTexture(512, 512, (ctx, w, h) => {
    ctx.fillStyle = '#241a16'; ctx.fillRect(0, 0, w, h);
    const bw = 64, bh = 28, m = 5;
    for (let row = 0, y = 0; y < h + bh; y += bh + m, row++) {
      const off = row % 2 ? (bw + m) / 2 : 0;
      for (let x = -bw; x < w + bw; x += bw + m) {
        const n = fbm((x + off) / 90, y / 90, 3);
        const r = 78 + n * 46, g = 44 + n * 26, b = 36 + n * 20;
        ctx.fillStyle = `rgb(${r | 0},${g | 0},${b | 0})`;
        ctx.fillRect(x + off, y, bw, bh);
      }
    }
  }, { repeat: [3, 3] });

  // Tall strata texture for the cut walls. v=0 at street (top), v=1 at bedrock.
  TEX.soil = genTexture(256, 1024, (ctx, w, h) => {
    const yFor = (yy) => ((BLOCK.top - yy) / (BLOCK.top - BLOCK.bottom)) * h;
    // base bands with noisy boundaries
    for (const [top, bot, col] of SOIL_BANDS) {
      const [r, g, b] = hex(col);
      const y0 = yFor(top), y1 = yFor(bot);
      const img = ctx.createImageData(w, Math.max(1, (y1 - y0) | 0));
      const hh = Math.max(1, (y1 - y0) | 0);
      for (let y = 0; y < hh; y++) {
        for (let x = 0; x < w; x++) {
          const n = fbm(x / 26, (y + y0) / 26, 5);
          const v = (n - 0.5) * 0.5;
          const i = (y * w + x) * 4;
          img.data[i] = Math.max(0, Math.min(255, r + v * 200));
          img.data[i + 1] = Math.max(0, Math.min(255, g + v * 180));
          img.data[i + 2] = Math.max(0, Math.min(255, b + v * 160));
          img.data[i + 3] = 255;
        }
      }
      ctx.putImageData(img, 0, y0 | 0);
      // wavy boundary line
      ctx.strokeStyle = 'rgba(0,0,0,0.35)'; ctx.lineWidth = 3; ctx.beginPath();
      for (let x = 0; x <= w; x += 8) {
        const yy = y0 + Math.sin(x / 22 + top) * 5 + (fbm(x / 40, top, 3) - 0.5) * 10;
        x === 0 ? ctx.moveTo(x, yy) : ctx.lineTo(x, yy);
      }
      ctx.stroke();
    }
    // pebbles / inclusions
    for (let i = 0; i < 1400; i++) {
      const x = Math.random() * w, y = Math.random() * h;
      const g = 40 + Math.random() * 90;
      ctx.fillStyle = `rgba(${g},${g - 6},${g - 12},${0.1 + Math.random() * 0.3})`;
      ctx.beginPath(); ctx.ellipse(x, y, 1 + Math.random() * 4, 1 + Math.random() * 3, Math.random() * 3, 0, 7); ctx.fill();
    }
  }, { repeat: [1, 1] });

  TEX.metal = genTexture(256, 256, (ctx, w, h) => {
    fillNoise(ctx, w, h, 60, [120, 126, 134], 0.2, 3);
    ctx.strokeStyle = 'rgba(255,255,255,0.06)';
    for (let y = 0; y < h; y += 4) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke(); }
  }, { repeat: [2, 2] });

  // Fine grain used to break up the flat strata band colours.
  TEX.grain = genTexture(256, 256, (ctx, w, h) => {
    fillNoise(ctx, w, h, 90, [128, 128, 128], 0.9, 5);
  }, { repeat: [4, 4], srgb: false });
}

// --- material library (cached) ---------------------------------------------
const cache = new Map();
function mat(key, factory) {
  if (!cache.has(key)) cache.set(key, factory());
  return cache.get(key);
}

const std = (o) => new THREE.MeshStandardMaterial(o);
// only attach a map when it actually exists (Node preview has no canvas textures)
const mapped = (o, map) => (map ? Object.assign(o, { map }) : o);

export const M = {
  asphalt: () => mat('asphalt', () => std(mapped({ color: PALETTE.asphalt, roughness: 0.55, metalness: 0.0 }, TEX.asphalt))),
  concrete: () => mat('concrete', () => std(mapped({ color: 0x8b9099, roughness: 0.9, metalness: 0.0 }, TEX.concrete))),
  concreteDark: () => mat('concreteDark', () => std(mapped({ color: PALETTE.concreteDark, roughness: 0.95, metalness: 0.0 }, TEX.concrete))),
  tile: () => mat('tile', () => std(mapped({ color: PALETTE.tile, roughness: 0.32, metalness: 0.05 }, TEX.tile))),
  brick: () => mat('brick', () => std(mapped({ color: 0x9a7264, roughness: 0.92, metalness: 0.0 }, TEX.brick))),
  // one material per soil band colour, with a shared grain for surface detail
  soilBand: (color) => mat('sb' + color, () => std(mapped({ color, roughness: 1.0, metalness: 0.0 }, TEX.grain))),
  steel: () => mat('steel', () => std(mapped({ color: PALETTE.steel, roughness: 0.4, metalness: 0.85 }, TEX.metal))),
  steelDark: () => mat('steelDark', () => std({ color: 0x4a5058, roughness: 0.5, metalness: 0.8 })),
  glass: () => mat('glass', () => new THREE.MeshPhysicalMaterial({ color: PALETTE.glass, roughness: 0.08, metalness: 0.0, reflectivity: 0.6, clearcoat: 1.0, clearcoatRoughness: 0.1 })),
  // emissive helpers -------------------------------------------------------
  emissive: (color, intensity = 1) => mat('em' + color + '_' + intensity, () => new THREE.MeshStandardMaterial({ color: 0x050505, emissive: color, emissiveIntensity: intensity, roughness: 1, metalness: 0 })),
  glow: (color) => mat('glow' + color, () => new THREE.MeshBasicMaterial({ color, toneMapped: false })),
};