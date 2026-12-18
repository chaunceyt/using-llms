// RingGeometry — flat annulus in the XY plane, facing +Z (Three.js layout).
// UVs map radially: u = 0 at the inner radius, u = 1 at the outer (handy for
// curb/ribbon stripes along the ring).

import { BufferGeometry } from './BufferGeometry.js';
import { BufferAttribute } from './BufferAttribute.js';

export class RingGeometry extends BufferGeometry {
  constructor(
    innerRadius = 0.5,
    outerRadius = 1,
    thetaSegments = 32,
    phiSegments = 1,
    thetaStart = 0,
    thetaLength = Math.PI * 2,
  ) {
    super();

    this.type = 'RingGeometry';
    this.parameters = {
      innerRadius, outerRadius, thetaSegments, phiSegments, thetaStart, thetaLength,
    };

    thetaSegments = Math.max(3, Math.floor(thetaSegments));
    phiSegments = Math.max(1, Math.floor(phiSegments));

    const indices = [];
    const vertices = [];
    const normals = [];
    const uvs = [];

    const radiusSpan = outerRadius - innerRadius;

    // Vertices: rows sweep inner → outer, columns sweep theta.
    for (let j = 0; j <= phiSegments; j++) {
      const radius = innerRadius + (j / phiSegments) * radiusSpan;

      for (let i = 0; i <= thetaSegments; i++) {
        const theta = thetaStart + (i / thetaSegments) * thetaLength;

        vertices.push(radius * Math.cos(theta), radius * Math.sin(theta), 0);
        normals.push(0, 0, 1);
        uvs.push(radiusSpan > 0 ? (radius - innerRadius) / radiusSpan : 0, i / thetaSegments);
      }
    }

    // Indices.
    for (let j = 0; j < phiSegments; j++) {
      const thetaSegmentLevel = j * (thetaSegments + 1);

      for (let i = 0; i < thetaSegments; i++) {
        const segment = i + thetaSegmentLevel;

        const a = segment;
        const b = segment + thetaSegments + 1;
        const c = segment + thetaSegments + 2;
        const d = segment + 1;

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