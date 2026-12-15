// Tiny software rasterizer for offline preview frames.
// Input: view-space triangles with per-vertex linear-RGB colours.
// Does near-plane clipping, perspective-correct z-buffering, and supersampled
// antialiasing. Colours/lighting are computed by the caller (preview.mjs).

export class Rasterizer {
  constructor(outW, outH, { near = 0.1, fovY = Math.PI / 4, ss = 2 } = {}) {
    this.outW = outW; this.outH = outH;
    this.near = near; this.fovY = fovY; this.ss = ss;
    this.resize(outW, outH);
  }

  resize(outW, outH) {
    this.outW = outW; this.outH = outH;
    const W = (this.W = outW * this.ss);
    const H = (this.H = outH * this.ss);
    this.col = new Float32Array(W * H * 3);
    this.dep = new Float32Array(W * H); // inverse depth (1/w), larger = nearer
    this.focal = (H / 2) / Math.tan(this.fovY / 2);
    this.cx = W / 2; this.cy = H / 2;
  }

  clear(top, bottom) {
    const { W, H, col, dep } = this;
    dep.fill(0);
    for (let y = 0; y < H; y++) {
      const t = y / (H - 1);
      const r = top[0] + (bottom[0] - top[0]) * t;
      const g = top[1] + (bottom[1] - top[1]) * t;
      const b = top[2] + (bottom[2] - top[2]) * t;
      const row = y * W * 3;
      for (let x = 0; x < W; x++) {
        const i = row + x * 3;
        col[i] = r; col[i + 1] = g; col[i + 2] = b;
      }
    }
  }

  // tris: [{ v:[[x,y,z]x3], c:[[r,g,b]x3] }] in view space (camera looks -Z)
  drawTriangles(tris) {
    const { W, H, col, dep, focal, cx, cy, near } = this;
    const nv = this._nv || (this._nv = [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]]);
    const nc = this._nc || (this._nc = [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]]);

    for (let t = 0; t < tris.length; t++) {
      const tri = tris[t];
      const n = this._clipNear(tri.v, tri.c, near, nv, nc);
      if (n < 3) continue;
      // fan-triangulate the clipped polygon
      for (let k = 1; k + 1 < n; k++) {
        this._rasterTri(nv[0], nc[0], nv[k], nc[k], nv[k + 1], nc[k + 1]);
      }
    }
  }

  _clipNear(v, c, near, ov, oc) {
    // keep z <= -near  (i.e. z + near <= 0)
    let m = 0;
    for (let i = 0; i < 3; i++) {
      const a = v[i], b = v[(i + 1) % 3];
      const da = a[2] + near, db = b[2] + near;
      const aIn = da <= 0, bIn = db <= 0;
      if (aIn) { ov[m] = a; oc[m] = c[i]; m++; }
      if (aIn !== bIn) {
        const t = da / (da - db);
        const p = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, -near];
        const col = [c[i][0] + (c[(i + 1) % 3][0] - c[i][0]) * t, c[i][1] + (c[(i + 1) % 3][1] - c[i][1]) * t, c[i][2] + (c[(i + 1) % 3][2] - c[i][2]) * t];
        ov[m] = p; oc[m] = col; m++;
      }
      if (m === 6) break;
    }
    return m;
  }

  _project(p) {
    const w = -p[2];
    return [(p[0] / w) * this.focal + this.cx, this.cy - (p[1] / w) * this.focal, 1 / w];
  }

  _rasterTri(p0, c0, p1, c1, p2, c2) {
    const { W, H, col, dep } = this;
    const s0 = this._project(p0), s1 = this._project(p1), s2 = this._project(p2);
    let minX = Math.floor(Math.min(s0[0], s1[0], s2[0]));
    let maxX = Math.ceil(Math.max(s0[0], s1[0], s2[0]));
    let minY = Math.floor(Math.min(s0[1], s1[1], s2[1]));
    let maxY = Math.ceil(Math.max(s0[1], s1[1], s2[1]));
    if (minX < 0) minX = 0; if (minY < 0) minY = 0;
    if (maxX > W - 1) maxX = W - 1; if (maxY > H - 1) maxY = H - 1;
    if (minX > maxX || minY > maxY) return;

    const x0 = s0[0], y0 = s0[1], x1 = s1[0], y1 = s1[1], x2 = s2[0], y2 = s2[1];
    const denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2);
    if (Math.abs(denom) < 1e-9) return;
    const invDenom = 1 / denom;

    const iz0 = s0[2], iz1 = s1[2], iz2 = s2[2]; // 1/w per vertex
    const r0 = c0[0], g0 = c0[1], b0 = c0[2];
    const r1 = c1[0], g1 = c1[1], b1 = c1[2];
    const r2 = c2[0], g2 = c2[1], b2 = c2[2];

    for (let py = minY; py <= maxY; py++) {
      const rowBase = py * W;
      for (let px = minX; px <= maxX; px++) {
        const fx = px + 0.5, fy = py + 0.5;
        let a = ((y1 - y2) * (fx - x2) + (x2 - x1) * (fy - y2)) * invDenom;
        let b = ((y2 - y0) * (fx - x2) + (x0 - x2) * (fy - y2)) * invDenom;
        let cc = 1 - a - b;
        if (a < 0 || b < 0 || cc < 0) continue;
        // perspective-correct inverse depth
        const iz = a * iz0 + b * iz1 + cc * iz2;
        const idx = rowBase + px;
        if (iz <= dep[idx]) continue;
        dep[idx] = iz;
        // perspective-correct colour
        const w0 = (a * iz0) / iz, w1 = (b * iz1) / iz, w2 = (cc * iz2) / iz;
        const ci = idx * 3;
        col[ci] = r0 * w0 + r1 * w1 + r2 * w2;
        col[ci + 1] = g0 * w0 + g1 * w1 + g2 * w2;
        col[ci + 2] = b0 * w0 + b1 * w1 + b2 * w2;
      }
    }
  }

  // Box-downsample supersampled buffer to output resolution -> RGBA Uint8.
  toRGBA(gamma = 2.2) {
    const { outW, outH, ss, col } = this;
    const W = this.W, H = this.H;
    const out = new Uint8ClampedArray(outW * outH * 4);
    const area = ss * ss;
    const invG = 1 / gamma;
    for (let y = 0; y < outH; y++) {
      for (let x = 0; x < outW; x++) {
        let r = 0, g = 0, b = 0;
        const sy = y * ss, sx = x * ss;
        for (let j = 0; j < ss; j++) {
          const rowBase = (sy + j) * W * 3;
          for (let i = 0; i < ss; i++) {
            const ci = rowBase + (sx + i) * 3;
            r += col[ci]; g += col[ci + 1]; b += col[ci + 2];
          }
        }
        r /= area; g /= area; b /= area;
        const o = (y * outW + x) * 4;
        out[o] = 255 * Math.pow(r, invG);
        out[o + 1] = 255 * Math.pow(g, invG);
        out[o + 2] = 255 * Math.pow(b, invG);
        out[o + 3] = 255;
      }
    }
    return out;
  }
}