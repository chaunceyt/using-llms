// TubeGeometry — tube of circular cross-section swept along a Curve, using
// rotation-minimizing (parallel-transport) frames. Closed curves get a
// twist correction so the last ring matches the first exactly.
//
// computeFrenetFrames is a private module helper (per mission: not attached
// to Curve). Frame convention matches Three.js: B = T × N, ring vertex at
// angle v uses cos = -cos(v), sin = sin(v) — outward CCW winding verified.

import { Quaternion } from '../math/Quaternion.js';
import { Vector3 } from '../math/Vector3.js';
import { BufferGeometry } from './BufferGeometry.js';
import { BufferAttribute } from './BufferAttribute.js';

const _q = new Quaternion();

function computeFrenetFrames(path, segments, closed) {
  const tangents = [];
  const normals = [];
  const binormals = [];

  const vec = new Vector3();
  const axis = new Vector3();
  const prevTangent = new Vector3();

  // Tangent at every sample point.
  for (let i = 0; i <= segments; i++) {
    const t = path.getTangentAt(i / segments, new Vector3());
    // Guard against cusps (zero-length derivative): reuse the previous one.
    if (t.lengthSq() < 1e-12 && i > 0) {
      t.copy(prevTangent);
    } else {
      prevTangent.copy(t);
    }
    tangents.push(t);
  }

  // Initial normal: cross the tangent with the world axis its tangent is
  // least aligned with (Three.js convention), then N = T × (T × axis).
  const t0 = tangents[0];
  const ax = Math.abs(t0.x);
  const ay = Math.abs(t0.y);
  const az = Math.abs(t0.z);

  if (ax <= ay && ax <= az) axis.set(1, 0, 0);
  else if (ay <= az) axis.set(0, 1, 0);
  else axis.set(0, 0, 1);

  vec.crossVectors(t0, axis).normalize();
  const n0 = new Vector3().crossVectors(t0, vec).normalize();
  normals.push(n0);
  binormals.push(new Vector3().crossVectors(t0, n0));

  // Parallel transport: rotate the previous normal by the minimal rotation
  // between successive tangents, then re-orthogonalize against float drift.
  for (let i = 1; i <= segments; i++) {
    const n = normals[i - 1].clone();
    _q.setFromUnitVectors(tangents[i - 1], tangents[i]);
    n.applyQuaternion(_q);
    n.addScaledVector(tangents[i], -n.dot(tangents[i]));
    const len = n.length();
    if (len < 1e-12) {
      // Degenerate: fall back to any perpendicular direction.
      n.copy(vec);
      n.addScaledVector(tangents[i], -n.dot(tangents[i]));
      n.normalize();
    } else {
      n.multiplyScalar(1 / len);
    }
    normals.push(n);
    binormals.push(new Vector3().crossVectors(tangents[i], n));
  }

  // Closed curves: remove the residual twist so normals[segments] matches
  // normals[0] (distributed linearly along the tube).
  if (closed) {
    const nSeg = normals[segments];
    const nZero = normals[0];
    vec.crossVectors(nSeg, nZero);
    const sinAngle = vec.dot(tangents[segments]);
    const cosAngle = nSeg.dot(nZero);
    const residual = Math.atan2(sinAngle, cosAngle);

    if (Math.abs(residual) > 1e-10) {
      for (let i = 1; i <= segments; i++) {
        _q.setFromAxisAngle(tangents[i], residual * (i / segments));
        normals[i].applyQuaternion(_q);
        binormals[i].crossVectors(tangents[i], normals[i]).normalize();
      }
    }
  }

  return { tangents, normals, binormals };
}

export class TubeGeometry extends BufferGeometry {
  constructor(path, tubularSegments = 64, radius = 1, radialSegments = 8, closed = false) {
    super();

    this.type = 'TubeGeometry';
    this.parameters = {
      path, tubularSegments, radius, radialSegments, closed,
    };

    // Remembered for clone() (the generic BufferGeometry.clone cannot work:
    // the constructor requires a path).
    this.path = path;
    this.tubularSegments = tubularSegments;
    this.radius = radius;
    this.radialSegments = radialSegments;
    this.closed = closed;

    tubularSegments = Math.max(1, Math.floor(tubularSegments));
    radialSegments = Math.max(3, Math.floor(radialSegments));

    const frames = computeFrenetFrames(path, tubularSegments, closed);

    const indices = [];
    const vertices = [];
    const normals = [];
    const uvs = [];

    const P = new Vector3();
    const vertex = new Vector3();

    const generateSegment = (i) => {
      // Center of the ring.
      path.getPointAt(i / tubularSegments, P);

      const N = frames.normals[i];
      const B = frames.binormals[i];

      for (let j = 0; j <= radialSegments; j++) {
        const v = (j / radialSegments) * Math.PI * 2;
        const sin = Math.sin(v);
        const cos = -Math.cos(v);

        vertex.set(
          P.x + radius * (cos * N.x + sin * B.x),
          P.y + radius * (cos * N.y + sin * B.y),
          P.z + radius * (cos * N.z + sin * B.z),
        );
        vertices.push(vertex.x, vertex.y, vertex.z);

        // Normal: radially outward from the tube center-line.
        normals.push(vertex.x - P.x, vertex.y - P.y, vertex.z - P.z);

        uvs.push(i / tubularSegments, j / radialSegments);
      }
    };

    for (let i = 0; i <= tubularSegments; i++) {
      generateSegment(i);
    }

    // Normalize the radial normals (vertex - P is exactly radius long, but
    // be safe against float drift).
    const nArr = normals;
    for (let i = 0; i < nArr.length; i += 3) {
      const len = Math.sqrt(nArr[i] * nArr[i] + nArr[i + 1] * nArr[i + 1] + nArr[i + 2] * nArr[i + 2]) || 1;
      nArr[i] /= len;
      nArr[i + 1] /= len;
      nArr[i + 2] /= len;
    }

    // Indices — 2 triangles per quad between consecutive rings.
    for (let j = 1; j <= tubularSegments; j++) {
      for (let i = 1; i <= radialSegments; i++) {
        const a = (radialSegments + 1) * (j - 1) + (i - 1);
        const b = (radialSegments + 1) * j + (i - 1);
        const c = (radialSegments + 1) * j + i;
        const d = (radialSegments + 1) * (j - 1) + i;

        indices.push(a, b, d);
        indices.push(b, c, d);
      }
    }

    this.setIndex(indices);
    this.setAttribute('position', new BufferAttribute(new Float32Array(vertices), 3));
    this.setAttribute('normal', new BufferAttribute(new Float32Array(normals), 3));
    this.setAttribute('uv', new BufferAttribute(new Float32Array(uvs), 2));
  }

  clone() {
    const geometry = new TubeGeometry(
      this.path, this.tubularSegments, this.radius, this.radialSegments, this.closed,
    );
    // Pick up any post-construction transforms (translate/rotate/scale).
    BufferGeometry.prototype.copy.call(geometry, this);
    return geometry;
  }
}