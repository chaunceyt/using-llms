// TorusGeometry — ring in the XY plane (tube axis around Z), Three.js
// layout: rows sweep the tube cross-section, columns sweep the ring.

import { BufferGeometry } from './BufferGeometry.js';
import { BufferAttribute } from './BufferAttribute.js';

export class TorusGeometry extends BufferGeometry {
  constructor(radius = 1, tube = 0.4, radialSegments = 12, tubularSegments = 48, arc = Math.PI * 2) {
    super();

    this.type = 'TorusGeometry';
    this.parameters = {
      radius, tube, radialSegments, tubularSegments, arc,
    };

    radialSegments = Math.max(3, Math.floor(radialSegments));
    tubularSegments = Math.max(3, Math.floor(tubularSegments));

    const indices = [];
    const vertices = [];
    const normals = [];
    const uvs = [];

    const center = { x: 0, y: 0, z: 0 };
    const vertex = { x: 0, y: 0, z: 0 };

    for (let j = 0; j <= radialSegments; j++) {
      for (let i = 0; i <= tubularSegments; i++) {
        const u = (i / tubularSegments) * arc;
        const v = (j / radialSegments) * Math.PI * 2;

        // vertex
        vertex.x = (radius + tube * Math.cos(v)) * Math.cos(u);
        vertex.y = (radius + tube * Math.cos(v)) * Math.sin(u);
        vertex.z = tube * Math.sin(v);

        vertices.push(vertex.x, vertex.y, vertex.z);

        // normal — direction from the ring center-line to the vertex
        center.x = radius * Math.cos(u);
        center.y = radius * Math.sin(u);
        center.z = 0;

        let nx = vertex.x - center.x;
        let ny = vertex.y - center.y;
        let nz = vertex.z - center.z;
        const len = Math.sqrt(nx * nx + ny * ny + nz * nz) || 1;
        normals.push(nx / len, ny / len, nz / len);

        // uv
        uvs.push(i / tubularSegments, j / radialSegments);
      }
    }

    // indices — 2 triangles per quad
    for (let j = 1; j <= radialSegments; j++) {
      for (let i = 1; i <= tubularSegments; i++) {
        const a = (tubularSegments + 1) * j + i - 1;
        const b = (tubularSegments + 1) * (j - 1) + i - 1;
        const c = (tubularSegments + 1) * (j - 1) + i;
        const d = (tubularSegments + 1) * j + i;

        indices.push(a, b, d);
        indices.push(b, c, d);
      }
    }

    this.setIndex(indices);
    this.setAttribute('position', new BufferAttribute(new Float32Array(vertices), 3));
    this.setAttribute('normal', new BufferAttribute(new Float32Array(normals), 3));
    this.setAttribute('uv', new BufferAttribute(new Float32Array(uvs), 2));
  }
}