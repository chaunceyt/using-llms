// PolyhedronGeometry — base class for the Platonic/Archimedean solids
// (Three.js algorithm): subdivide each input triangle by `detail`, project
// every vertex onto the sphere of the given radius, generate approximate
// spherical UVs. detail 0 → flat per-face normals (non-indexed +
// computeVertexNormals); detail > 0 → smooth spherical normals.
//
// Also provides `extractConvexFaces`: a deterministic supporting-plane face
// extraction for convex polyhedra given only their vertex list. The
// Tetra/Octa/Icosa/Dodeca subclasses use it so their face lists are derived
// from geometry rather than hard-coded (and always consistently wound).

import { BufferGeometry } from './BufferGeometry.js';
import { BufferAttribute } from './BufferAttribute.js';

export class PolyhedronGeometry extends BufferGeometry {
  constructor(vertices = [], indices = [], radius = 1, detail = 0) {
    super();

    this.type = 'PolyhedronGeometry';
    this.parameters = {
      vertices: vertices.slice ? vertices.slice() : vertices,
      radius,
      detail,
    };

    detail = Math.floor(detail) < 0 ? 0 : Math.floor(detail);

    const polygonVertices = [];
    const polygonUvs = [];

    // Input vertices (flat array), projected onto the unit sphere later.
    const src = [];
    for (let i = 0; i < vertices.length; i += 3) {
      src.push({ x: vertices[i], y: vertices[i + 1], z: vertices[i + 2] });
    }

    const getVertexByIndex = (index, out) => {
      const v = src[index];
      out.x = v.x;
      out.y = v.y;
      out.z = v.z;
      return out;
    };

    const pushVertex = (v) => {
      // Project onto the sphere of the given radius.
      const len = Math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z) || 1;
      const x = (v.x / len) * radius;
      const y = (v.y / len) * radius;
      const z = (v.z / len) * radius;
      polygonVertices.push(x, y, z);

      // Approximate spherical UVs (azimuthal).
      const u = Math.atan2(z, -x) / (Math.PI * 2) + 0.5;
      const vUv = Math.atan2(-y, Math.sqrt(x * x + z * z)) / Math.PI + 0.5;
      polygonUvs.push(u, vUv);
    };

    // Seam fix-up: if a triangle's uvs straddle the u = 0/1 seam, shift the
    // "wrapped" corner(s) by +1 so the triangle stays contiguous.
    const fixSeam = () => {
      const base = polygonUvs.length - 6;
      const u0 = polygonUvs[base];
      const u1 = polygonUvs[base + 2];
      const u2 = polygonUvs[base + 4];
      const min = Math.min(u0, u1, u2);
      const max = Math.max(u0, u1, u2);
      if (max - min > 0.5) {
        for (let k = 0; k < 3; k++) {
          if (polygonUvs[base + k * 2] < 0.5) polygonUvs[base + k * 2] += 1;
        }
      }
    };

    const a = { x: 0, y: 0, z: 0 };
    const b = { x: 0, y: 0, z: 0 };
    const c = { x: 0, y: 0, z: 0 };

    // Barycentric-style triangular lattice subdivision of one face.
    const subdivideFace = (fa, fb, fc, det) => {
      const cols = det + 1;

      // rows[i][j] — row i runs from edge a→c toward vertex c.
      const rows = [];
      for (let i = 0; i <= cols; i++) {
        const row = [];
        const t = i / cols;
        const li = {
          x: fa.x + (fc.x - fa.x) * t,
          y: fa.y + (fc.y - fa.y) * t,
          z: fa.z + (fc.z - fa.z) * t,
        };
        const ri = {
          x: fb.x + (fc.x - fb.x) * t,
          y: fb.y + (fc.y - fb.y) * t,
          z: fb.z + (fc.z - fb.z) * t,
        };
        const count = cols - i;
        for (let j = 0; j <= count; j++) {
          const s = count === 0 ? 0 : j / count;
          row.push({
            x: li.x + (ri.x - li.x) * s,
            y: li.y + (ri.y - li.y) * s,
            z: li.z + (ri.z - li.z) * s,
          });
        }
        rows.push(row);
      }

      for (let i = 0; i < cols; i++) {
        for (let j = 0; j < cols - i; j++) {
          // "Down" triangle.
          pushVertex(rows[i][j]);
          pushVertex(rows[i][j + 1]);
          pushVertex(rows[i + 1][j]);
          fixSeam();

          if (j < cols - i - 1) {
            // "Up" triangle.
            pushVertex(rows[i][j + 1]);
            pushVertex(rows[i + 1][j + 1]);
            pushVertex(rows[i + 1][j]);
            fixSeam();
          }
        }
      }
    };

    // Subdivision loop over input faces.
    for (let i = 0; i < indices.length; i += 3) {
      getVertexByIndex(indices[i], a);
      getVertexByIndex(indices[i + 1], b);
      getVertexByIndex(indices[i + 2], c);
      subdivideFace(a, b, c, detail);
    }

    this.setAttribute('position', new BufferAttribute(new Float32Array(polygonVertices), 3));
    // Normal placeholder: a copy of the positions. For detail > 0 the
    // normalized positions ARE the spherical normals; for detail 0 they are
    // replaced by flat face normals below.
    this.setAttribute('normal', new BufferAttribute(new Float32Array(polygonVertices), 3));
    this.setAttribute('uv', new BufferAttribute(new Float32Array(polygonUvs), 2));

    if (detail === 0) {
      this.computeVertexNormals(); // Flat (per-face) normals.
    } else {
      this.normalizeNormals(); // Smooth spherical normals.
    }
  }
}

/**
 * extractConvexFaces — supporting-plane face extraction for a convex
 * polyhedron given as a flat vertex array.
 *
 * For every vertex triple, tests whether the plane through it supports the
 * polyhedron (all vertices on one side). Faces are the supporting planes
 * whose on-plane vertex set has exactly `faceVertexCount` members. Each face
 * is returned as an index array ordered CCW when viewed from outside.
 *
 * Deterministic; pure math; runs once at module load for the built-in
 * solids. Returns an array of index arrays.
 */
export function extractConvexFaces(vertices, faceVertexCount) {
  const n = vertices.length / 3;
  const EPS = 1e-6;
  const faces = [];
  const seen = new Set();

  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      for (let k = j + 1; k < n; k++) {
        const ax = vertices[i * 3], ay = vertices[i * 3 + 1], az = vertices[i * 3 + 2];
        const bx = vertices[j * 3], by = vertices[j * 3 + 1], bz = vertices[j * 3 + 2];
        const cx = vertices[k * 3], cy = vertices[k * 3 + 1], cz = vertices[k * 3 + 2];

        // n = (b - a) × (c - a)
        const ux = bx - ax, uy = by - ay, uz = bz - az;
        const vx = cx - ax, vy = cy - ay, vz = cz - az;
        const nx = uy * vz - uz * vy;
        const ny = uz * vx - ux * vz;
        const nz = ux * vy - uy * vx;

        if (nx * nx + ny * ny + nz * nz < 1e-12) continue; // collinear triple

        const d = nx * ax + ny * ay + nz * az;

        let allNonNeg = true;
        let allNonPos = true;
        const onPlane = [i, j, k];

        for (let m = 0; m < n; m++) {
          if (m === i || m === j || m === k) continue;
          const s = nx * vertices[m * 3] + ny * vertices[m * 3 + 1] + nz * vertices[m * 3 + 2] - d;
          if (s > EPS) allNonPos = false;
          else if (s < -EPS) allNonNeg = false;
          else onPlane.push(m);
        }

        if (!allNonNeg && !allNonPos) continue; // plane cuts the solid
        if (onPlane.length !== faceVertexCount) continue;

        const key = onPlane.slice().sort((p, q) => p - q).join(',');
        if (seen.has(key)) continue;
        seen.add(key);

        // Face centroid.
        let gx = 0, gy = 0, gz = 0;
        for (let t = 0; t < onPlane.length; t++) {
          const idx = onPlane[t];
          gx += vertices[idx * 3];
          gy += vertices[idx * 3 + 1];
          gz += vertices[idx * 3 + 2];
        }
        gx /= onPlane.length;
        gy /= onPlane.length;
        gz /= onPlane.length;

        // Order vertices by angle around the centroid in the face plane.
        // e1 from vertex i; e2 = n × e1 (so (e1, e2, n) is right-handed).
        let e1x = vertices[i * 3] - gx;
        let e1y = vertices[i * 3 + 1] - gy;
        let e1z = vertices[i * 3 + 2] - gz;
        const e1Len = Math.sqrt(e1x * e1x + e1y * e1y + e1z * e1z) || 1;
        e1x /= e1Len; e1y /= e1Len; e1z /= e1Len;

        const e2x = ny * e1z - nz * e1y;
        const e2y = nz * e1x - nx * e1z;
        const e2z = nx * e1y - ny * e1x;

        const order = onPlane.map((idx, oi) => {
          const dx = vertices[idx * 3] - gx;
          const dy = vertices[idx * 3 + 1] - gy;
          const dz = vertices[idx * 3 + 2] - gz;
          return {
            idx,
            angle: Math.atan2(dx * e2x + dy * e2y + dz * e2z, dx * e1x + dy * e1y + dz * e1z),
          };
        }).sort((p, q) => p.angle - q.angle).map((p) => p.idx);

        // Ensure CCW-outward winding (independent of the triple's orientation).
        const v0 = order[0], v1 = order[1], v2 = order[2];
        const wux = vertices[v1 * 3] - vertices[v0 * 3];
        const wuy = vertices[v1 * 3 + 1] - vertices[v0 * 3 + 1];
        const wuz = vertices[v1 * 3 + 2] - vertices[v0 * 3 + 2];
        const wvx = vertices[v2 * 3] - vertices[v0 * 3];
        const wvy = vertices[v2 * 3 + 1] - vertices[v0 * 3 + 1];
        const wvz = vertices[v2 * 3 + 2] - vertices[v0 * 3 + 2];
        const fx = wuy * wvz - wuz * wvy;
        const fy = wuz * wvx - wux * wvz;
        const fz = wux * wvy - wuy * wvx;

        if (fx * gx + fy * gy + fz * gz < 0) order.reverse();

        faces.push(order);
      }
    }
  }

  return faces;
}