// CircleGeometry — flat disc in the XY plane facing +Z, centered at the
// origin (Three.js layout: center vertex + triangle fan).

import { BufferGeometry } from './BufferGeometry.js';
import { BufferAttribute } from './BufferAttribute.js';

export class CircleGeometry extends BufferGeometry {
  constructor(radius = 1, segments = 32, thetaStart = 0, thetaLength = Math.PI * 2) {
    super();

    this.type = 'CircleGeometry';
    this.parameters = {
      radius, segments, thetaStart, thetaLength,
    };

    segments = Math.max(3, Math.floor(segments));

    const indices = [];
    const vertices = [];
    const normals = [];
    const uvs = [];

    // Center vertex.
    vertices.push(0, 0, 0);
    normals.push(0, 0, 1);
    uvs.push(0.5, 0.5);

    // Rim vertices.
    for (let s = 0, i = 3; s <= segments; s++, i += 3) {
      const segment = thetaStart + (s / segments) * thetaLength;

      const x = radius * Math.cos(segment);
      const y = radius * Math.sin(segment);

      vertices.push(x, y, 0);
      normals.push(0, 0, 1);
      uvs.push((x / radius + 1) / 2, (y / radius + 1) / 2);
    }

    // Fan indices (CCW viewed from +Z).
    for (let i = 1; i <= segments; i++) {
      indices.push(i, i + 1, 0);
    }

    this.setIndex(indices);
    this.setAttribute('position', new BufferAttribute(new Float32Array(vertices), 3));
    this.setAttribute('normal', new BufferAttribute(new Float32Array(normals), 3));
    this.setAttribute('uv', new BufferAttribute(new Float32Array(uvs), 2));
  }
}