// DodecahedronGeometry — regular dodecahedron (cube corners + golden-ratio
// rectangles), projected onto a sphere of the given radius. The 12 pentagonal
// faces are derived at module load via supporting-plane extraction and
// triangulated as fans (3 triangles each → 36 triangles).

import { PolyhedronGeometry, extractConvexFaces } from './PolyhedronGeometry.js';

const t = (1 + Math.sqrt(5)) / 2;
const r = 1 / t;

const VERTICES = [
  // (±1, ±1, ±1)
  -1, -1, -1,
  -1, -1, 1,
  -1, 1, -1,
  -1, 1, 1,
  1, -1, -1,
  1, -1, 1,
  1, 1, -1,
  1, 1, 1,
  // (0, ±1/φ, ±φ)
  0, -r, -t,
  0, -r, t,
  0, r, -t,
  0, r, t,
  // (±1/φ, ±φ, 0)
  -r, -t, 0,
  -r, t, 0,
  r, -t, 0,
  r, t, 0,
  // (±φ, 0, ±1/φ)
  -t, 0, -r,
  t, 0, -r,
  -t, 0, r,
  t, 0, r,
];

const INDICES = (() => {
  const indices = [];
  const faces = extractConvexFaces(VERTICES, 5);
  for (let i = 0; i < faces.length; i++) {
    const f = faces[i];
    // Fan-triangulate the pentagon (CCW-ordered around its centroid).
    indices.push(
      f[0], f[1], f[2],
      f[0], f[2], f[3],
      f[0], f[3], f[4],
    );
  }
  return indices;
})();

export class DodecahedronGeometry extends PolyhedronGeometry {
  constructor(radius = 1, detail = 0) {
    super(VERTICES, INDICES, radius, detail);
    this.type = 'DodecahedronGeometry';
  }
}