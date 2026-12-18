// TetrahedronGeometry — regular tetrahedron (alternate corners of a cube),
// projected onto a sphere of the given radius. Faces derived at module load.

import { PolyhedronGeometry, extractConvexFaces } from './PolyhedronGeometry.js';

// Canonical vertices: alternating corners of the cube [-1, 1]³.
const VERTICES = [
  1, 1, 1,
  -1, -1, 1,
  -1, 1, -1,
  1, -1, -1,
];

const INDICES = (() => {
  const indices = [];
  const faces = extractConvexFaces(VERTICES, 3);
  for (let i = 0; i < faces.length; i++) {
    indices.push(faces[i][0], faces[i][1], faces[i][2]);
  }
  return indices;
})();

export class TetrahedronGeometry extends PolyhedronGeometry {
  constructor(radius = 1, detail = 0) {
    super(VERTICES, INDICES, radius, detail);
    this.type = 'TetrahedronGeometry';
  }
}