// IcosahedronGeometry — regular icosahedron (golden-ratio vertices),
// projected onto a sphere of the given radius. The 20 triangular faces are
// derived at module load via supporting-plane extraction.

import { PolyhedronGeometry, extractConvexFaces } from './PolyhedronGeometry.js';

const t = (1 + Math.sqrt(5)) / 2;

const VERTICES = [
  -1, t, 0,
  1, t, 0,
  -1, -t, 0,
  1, -t, 0,
  0, -1, t,
  0, 1, t,
  0, -1, -t,
  0, 1, -t,
  t, 0, -1,
  -t, 0, -1,
  t, 0, 1,
  -t, 0, 1,
];

const INDICES = (() => {
  const indices = [];
  const faces = extractConvexFaces(VERTICES, 3);
  for (let i = 0; i < faces.length; i++) {
    indices.push(faces[i][0], faces[i][1], faces[i][2]);
  }
  return indices;
})();

export class IcosahedronGeometry extends PolyhedronGeometry {
  constructor(radius = 1, detail = 0) {
    super(VERTICES, INDICES, radius, detail);
    this.type = 'IcosahedronGeometry';
  }
}