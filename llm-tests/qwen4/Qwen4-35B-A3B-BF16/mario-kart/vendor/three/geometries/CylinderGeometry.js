// CylinderGeometry — truncated cone / cylinder along the Y axis, centered at
// the origin (Three.js layout: torso + optional end caps, CCW-outward).

import { BufferGeometry } from './BufferGeometry.js';
import { BufferAttribute } from './BufferAttribute.js';

export class CylinderGeometry extends BufferGeometry {
  constructor(
    radiusTop = 1,
    radiusBottom = 1,
    height = 1,
    radialSegments = 32,
    heightSegments = 1,
    openEnded = false,
    thetaStart = 0,
    thetaLength = Math.PI * 2,
  ) {
    super();

    this.type = 'CylinderGeometry';
    this.parameters = {
      radiusTop, radiusBottom, height, radialSegments, heightSegments, openEnded, thetaStart, thetaLength,
    };

    const radialSegmentsFull = Math.max(3, Math.floor(radialSegments));
    const heightSegmentsFull = Math.max(1, Math.floor(heightSegments));

    const indices = [];
    const vertices = [];
    const normals = [];
    const uvs = [];

    let index = 0;

    // Per-row vertex index lists (for the torso index pass).
    const indexArray = [];

    const halfHeight = height / 2;

    const vertex = { x: 0, y: 0, z: 0 };
    const normal = { x: 0, y: 0, z: 0 };
    const uv = { x: 0, y: 0 };

    // ------------------------------------------------------------------
    // Torso
    // ------------------------------------------------------------------
    for (let y = 0; y <= heightSegmentsFull; y++) {
      const verticesRow = [];

      const v = y / heightSegmentsFull;

      // Radius of the current row (linear taper top → bottom).
      const rowRadius = v * (radiusBottom - radiusTop) + radiusTop;

      for (let x = 0; x <= radialSegmentsFull; x++) {
        const u = x / radialSegmentsFull;

        // vertex
        const theta = u * thetaLength + thetaStart;
        const sinTheta = Math.sin(theta);
        const cosTheta = Math.cos(theta);

        vertex.x = rowRadius * sinTheta;
        vertex.y = -v * height + halfHeight;
        vertex.z = rowRadius * cosTheta;

        vertices.push(vertex.x, vertex.y, vertex.z);

        // normal (slope-corrected for cones)
        normal.x = sinTheta;
        normal.y = (radiusBottom - radiusTop) / height;
        normal.z = cosTheta;
        const len = Math.sqrt(normal.x * normal.x + normal.y * normal.y + normal.z * normal.z) || 1;
        normals.push(normal.x / len, normal.y / len, normal.z / len);

        // uv
        uv.x = u;
        uv.y = 1 - v;
        uvs.push(uv.x, uv.y);

        verticesRow.push(index++);
      }

      indexArray.push(verticesRow);
    }

    // Torso indices.
    for (let x = 0; x < radialSegmentsFull; x++) {
      for (let y = 0; y < heightSegmentsFull; y++) {
        const a = indexArray[y][x];
        const b = indexArray[y + 1][x];
        const c = indexArray[y + 1][x + 1];
        const d = indexArray[y][x + 1];

        indices.push(a, b, d);
        indices.push(b, c, d);
      }
    }

    const torsoIndexCount = indices.length;

    // ------------------------------------------------------------------
    // Caps
    // ------------------------------------------------------------------
    function generateCap(top) {
      const groupStart = indices.length;

      const capRadius = top ? radiusTop : radiusBottom;
      if (capRadius <= 0) return null;

      const sign = top ? 1 : -1;
      const y = halfHeight * sign;

      // Center vertex.
      const centerIndex = index;
      vertices.push(0, y, 0);
      normals.push(0, sign, 0);
      uvs.push(0.5, 0.5);
      index++;

      // Ring vertices (share angles with the torso seam).
      const ringStart = index;
      for (let x = 0; x <= radialSegmentsFull; x++) {
        const u = x / radialSegmentsFull;
        const theta = u * thetaLength + thetaStart;
        const cosTheta = Math.cos(theta);
        const sinTheta = Math.sin(theta);

        vertex.x = capRadius * sinTheta;
        vertex.y = y;
        vertex.z = capRadius * cosTheta;
        vertices.push(vertex.x, vertex.y, vertex.z);

        normals.push(0, sign, 0);

        uv.x = (cosTheta * 0.5) + 0.5;
        uv.y = (sinTheta * 0.5 * sign) + 0.5;
        uvs.push(uv.x, uv.y);

        index++;
      }

      // Fan indices (CCW viewed from outside the cap).
      for (let x = 0; x < radialSegmentsFull; x++) {
        const i0 = ringStart + x;
        const i1 = ringStart + x + 1;

        if (top) {
          indices.push(centerIndex, i1, i0);
        } else {
          indices.push(centerIndex, i0, i1);
        }
      }

      return { start: groupStart, count: indices.length - groupStart };
    }

    // Generate caps before committing indices (groups: 0 = torso,
    // 1 = top cap, 2 = bottom cap — Three.js convention).
    const capGroups = [];
    if (!openEnded) {
      if (radiusTop > 0) {
        const g = generateCap(true);
        if (g) capGroups.push({ ...g, materialIndex: 1 });
      }
      if (radiusBottom > 0) {
        const g = generateCap(false);
        if (g) capGroups.push({ ...g, materialIndex: 2 });
      }
    }

    this.setIndex(indices);
    this.setAttribute('position', new BufferAttribute(new Float32Array(vertices), 3));
    this.setAttribute('normal', new BufferAttribute(new Float32Array(normals), 3));
    this.setAttribute('uv', new BufferAttribute(new Float32Array(uvs), 2));

    this.addGroup(0, torsoIndexCount, 0);
    for (let i = 0; i < capGroups.length; i++) {
      this.addGroup(capGroups[i].start, capGroups[i].count, capGroups[i].materialIndex);
    }
  }
}