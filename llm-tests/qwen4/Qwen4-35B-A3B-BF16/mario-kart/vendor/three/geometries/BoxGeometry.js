// BoxGeometry — axis-aligned box centered at the origin, per-segment grid.
// Same layout as Three.js: six buildPlane() calls, CCW-outward winding,
// UVs (0..1) per face, 4 vertices per segment quad corner.

import { BufferGeometry } from './BufferGeometry.js';
import { BufferAttribute } from './BufferAttribute.js';

export class BoxGeometry extends BufferGeometry {
  constructor(width = 1, height = 1, depth = 1, widthSegments = 1, heightSegments = 1, depthSegments = 1) {
    super();

    this.type = 'BoxGeometry';
    this.parameters = {
      width, height, depth, widthSegments, heightSegments, depthSegments,
    };

    const indices = [];
    const vertices = [];
    const normals = [];
    const uvs = [];
    const groups = [];

    function buildPlane(u, v, w, udir, vdir, widthP, heightP, depthP, gridX, gridY, materialIndex) {
      const segmentWidth = widthP / gridX;
      const segmentHeight = heightP / gridY;

      const widthHalf = widthP / 2;
      const heightHalf = heightP / 2;
      const depthHalf = depthP / 2;

      const gridX1 = gridX + 1;
      const gridY1 = gridY + 1;

      const faceNormalSign = depthP >= 0 ? 1 : -1;

      let vertexCounter = 0;

      // Vertices, normals, uvs.
      for (let iy = 0; iy < gridY1; iy++) {
        const y = iy * segmentHeight - heightHalf;

        for (let ix = 0; ix < gridX1; ix++) {
          const x = ix * segmentWidth - widthHalf;

          const vector = { x: 0, y: 0, z: 0 };
          vector[u] = x * udir;
          vector[v] = y * vdir;
          vector[w] = depthHalf;
          vertices.push(vector.x, vector.y, vector.z);

          const normal = { x: 0, y: 0, z: 0 };
          normal[w] = faceNormalSign;
          normals.push(normal.x, normal.y, normal.z);

          uvs.push(ix / gridX, 1 - (iy / gridY));

          vertexCounter++;
        }
      }

      // Indices (CCW when viewed from outside the box).
      const groupStart = indices.length;
      for (let iy = 0; iy < gridY; iy++) {
        for (let ix = 0; ix < gridX; ix++) {
          const a = gridX1 * iy + ix;
          const b = gridX1 * (iy + 1) + ix;
          const c = gridX1 * (iy + 1) + ix + 1;
          const d = gridX1 * iy + ix + 1;

          indices.push(a, b, d);
          indices.push(b, c, d);
        }
      }

      groups.push({
        start: groupStart,
        count: gridX * gridY * 6,
        materialIndex,
      });

      return vertexCounter;
    }

    buildPlane('z', 'y', 'x', -1, -1, depth, height, width, depthSegments, heightSegments, 0); // px
    buildPlane('z', 'y', 'x', 1, -1, depth, height, -width, depthSegments, heightSegments, 1); // nx
    buildPlane('x', 'z', 'y', 1, 1, width, depth, height, widthSegments, depthSegments, 2); // py
    buildPlane('x', 'z', 'y', 1, -1, width, depth, -height, widthSegments, depthSegments, 3); // ny
    buildPlane('x', 'y', 'z', 1, -1, width, height, depth, widthSegments, heightSegments, 4); // pz
    buildPlane('x', 'y', 'z', -1, -1, width, height, -depth, widthSegments, heightSegments, 5); // nz

    this.setIndex(indices);
    this.setAttribute('position', new BufferAttribute(new Float32Array(vertices), 3));
    this.setAttribute('normal', new BufferAttribute(new Float32Array(normals), 3));
    this.setAttribute('uv', new BufferAttribute(new Float32Array(uvs), 2));

    for (let i = 0; i < groups.length; i++) {
      this.addGroup(groups[i].start, groups[i].count, groups[i].materialIndex);
    }
  }
}