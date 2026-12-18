// SphereGeometry — UV sphere (Three.js algorithm, including pole handling:
// degenerate triangles at the caps are skipped and pole uvs are inset by
// half a segment to avoid seam distortion).

import { MathUtils } from '../math/MathUtils.js';
import { BufferGeometry } from './BufferGeometry.js';
import { BufferAttribute } from './BufferAttribute.js';

export class SphereGeometry extends BufferGeometry {
  constructor(
    radius = 1,
    widthSegments = 32,
    heightSegments = 16,
    phiStart = 0,
    phiLength = Math.PI * 2,
    thetaStart = 0,
    thetaLength = Math.PI,
  ) {
    super();

    this.type = 'SphereGeometry';
    this.parameters = {
      radius, widthSegments, heightSegments, phiStart, phiLength, thetaStart, thetaLength,
    };

    widthSegments = Math.max(3, Math.floor(widthSegments));
    heightSegments = Math.max(2, Math.floor(heightSegments));

    const thetaEnd = MathUtils.clamp(thetaStart + thetaLength, 0, Math.PI);

    const indices = [];
    const vertices = [];
    const normals = [];
    const uvs = [];

    const grid = [];

    let vertexCount = 0;
    const vertex = { x: 0, y: 0, z: 0 };
    const normal = { x: 0, y: 0, z: 0 };

    // Generate vertices, normals and uvs, row by row (top pole to bottom).
    for (let iy = 0; iy <= heightSegments; iy++) {
      const verticesRow = [];

      const v = iy / heightSegments;

      // Special-case u offset at the poles (avoids uv seam distortion).
      let u = 0;
      if (iy === 0 && thetaStart === 0) {
        u = 0.5 / widthSegments;
      } else if (iy === heightSegments && thetaEnd === Math.PI) {
        u = 1 - 0.5 / widthSegments;
      }

      for (let ix = 0; ix <= widthSegments; ix++) {
        // vertex
        const phi = phiStart + (ix / widthSegments) * phiLength;
        const theta = thetaStart + v * thetaLength;

        vertex.x = -radius * Math.cos(phi) * Math.sin(theta);
        vertex.y = radius * Math.cos(theta);
        vertex.z = radius * Math.sin(phi) * Math.sin(theta);

        vertices.push(vertex.x, vertex.y, vertex.z);

        // normal — the unit direction (independent of radius, safe at poles)
        normal.x = -Math.cos(phi) * Math.sin(theta);
        normal.y = Math.cos(theta);
        normal.z = Math.sin(phi) * Math.sin(theta);
        normals.push(normal.x, normal.y, normal.z);

        // uv
        uvs.push(u + ix / widthSegments, 1 - v);

        verticesRow.push(vertexCount++);
      }

      grid.push(verticesRow);
    }

    // Generate indices (skip degenerate triangles at the poles).
    for (let iy = 0; iy < heightSegments; iy++) {
      for (let ix = 0; ix < widthSegments; ix++) {
        const a = grid[iy][ix + 1];
        const b = grid[iy][ix];
        const c = grid[iy + 1][ix];
        const d = grid[iy + 1][ix + 1];

        if (iy !== 0 || thetaStart > 0) indices.push(a, b, d);
        if (iy !== heightSegments - 1 || thetaEnd < Math.PI) indices.push(b, c, d);
      }
    }

    this.setIndex(indices);
    this.setAttribute('position', new BufferAttribute(new Float32Array(vertices), 3));
    this.setAttribute('normal', new BufferAttribute(new Float32Array(normals), 3));
    this.setAttribute('uv', new BufferAttribute(new Float32Array(uvs), 2));
  }
}