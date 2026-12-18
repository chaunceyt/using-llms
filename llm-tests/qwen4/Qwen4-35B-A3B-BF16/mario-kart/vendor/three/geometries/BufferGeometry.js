// BufferGeometry — the universal geometry container (Three.js-compatible).
//
// Holds named BufferAttributes ('position', 'normal', 'uv', 'color', ...) plus
// an optional index, draw groups, and lazily-computed bounding volumes.
// No GPU bookkeeping: disposal is a no-op flag (the vendored renderer keeps
// its own caches keyed by geometry object identity).

import { Box3 } from '../math/Box3.js';
import { Matrix3 } from '../math/Matrix3.js';
import { Matrix4 } from '../math/Matrix4.js';
import { Sphere } from '../math/Sphere.js';
import { Vector3 } from '../math/Vector3.js';
import { BufferAttribute } from './BufferAttribute.js';

const _m4 = new Matrix4();
const _m3 = new Matrix3();
const _axisX = new Vector3(1, 0, 0);
const _axisY = new Vector3(0, 1, 0);
const _axisZ = new Vector3(0, 0, 1);
const _center = new Vector3();

let _nextId = 1;

export class BufferGeometry {
  constructor() {
    this.isBufferGeometry = true;
    this.id = _nextId++;
    this.type = 'BufferGeometry';

    this.attributes = {};
    this.index = null;
    this.groups = [];
    this.drawRange = { start: 0, count: Infinity };

    this.boundingBox = null;
    this.boundingSphere = null;

    this.disposed = false;
  }

  // Three.js semantics: `index` is always a BufferAttribute (itemSize 1) or
  // null. Plain arrays / typed arrays are wrapped; Uint16→Uint32 promotion
  // happens automatically for arrays whose max exceeds 65535.
  setIndex(index) {
    if (index === null || index === undefined) {
      this.index = null;
      return this;
    }

    if (!index.isBufferAttribute) {
      let array = index;
      if (Array.isArray(array)) {
        let max = 0;
        for (let i = 0; i < array.length; i++) {
          if (array[i] > max) max = array[i];
        }
        array = (max > 65535) ? new Uint32Array(array) : new Uint16Array(array);
      }
      index = new BufferAttribute(array, 1);
    }

    this.index = index;
    return this;
  }

  getIndex() {
    return this.index;
  }

  setAttribute(name, attribute) {
    this.attributes[name] = attribute;
    return this;
  }

  getAttribute(name) {
    return this.attributes[name];
  }

  hasAttribute(name) {
    return this.attributes[name] !== undefined;
  }

  deleteAttribute(name) {
    delete this.attributes[name];
    return this;
  }

  addGroup(start, count, materialIndex = 0) {
    this.groups.push({ start, count, materialIndex });
  }

  clearGroups() {
    this.groups = [];
    return this;
  }

  setDrawRange(start, count) {
    this.drawRange.start = start;
    this.drawRange.count = count;
    return this;
  }

  // ---------------------------------------------------------------------------
  // Transforms (all operate in place on the position/normal attributes).
  // ---------------------------------------------------------------------------

  applyMatrix4(matrix) {
    const position = this.attributes.position;
    if (position !== undefined) {
      position.applyMatrix4(matrix);
      position.needsUpdate = true;
    }

    const normal = this.attributes.normal;
    if (normal !== undefined) {
      _m3.getNormalMatrix(matrix);
      normal.applyNormalMatrix(_m3);
      normal.needsUpdate = true;
    }

    if (this.boundingBox !== null) this.computeBoundingBox();
    if (this.boundingSphere !== null) this.computeBoundingSphere();

    return this;
  }

  rotateX(angle) {
    if (angle === 0) return this;
    _m4.makeRotationFromAxisAngle(_axisX, angle);
    return this.applyMatrix4(_m4);
  }

  rotateY(angle) {
    if (angle === 0) return this;
    _m4.makeRotationFromAxisAngle(_axisY, angle);
    return this.applyMatrix4(_m4);
  }

  rotateZ(angle) {
    if (angle === 0) return this;
    _m4.makeRotationFromAxisAngle(_axisZ, angle);
    return this.applyMatrix4(_m4);
  }

  translate(x, y, z) {
    _m4.makeTranslation(x, y, z);
    return this.applyMatrix4(_m4);
  }

  // scale(x, y, z) or scale(vector3Like)
  scale(x, y, z) {
    if (x !== null && typeof x === 'object') {
      _m4.makeScaleFromVector(x);
    } else {
      _m4.makeScale(x, y, z);
    }
    return this.applyMatrix4(_m4);
  }

  center() {
    this.computeBoundingBox();
    this.boundingBox.getCenter(_center);
    return this.translate(-_center.x, -_center.y, -_center.z);
  }

  // ---------------------------------------------------------------------------
  // Derived data
  // ---------------------------------------------------------------------------

  computeBoundingBox() {
    if (this.boundingBox === null) this.boundingBox = new Box3();

    const position = this.attributes.position;
    if (position !== undefined) {
      this.boundingBox.makeEmpty();
      for (let i = 0; i < position.count; i++) {
        _v3tmp.set(position.getX(i), position.getY(i), position.getZ(i));
        this.boundingBox.expandByPoint(_v3tmp);
      }
    } else {
      this.boundingBox.makeEmpty();
    }

    return this.boundingBox;
  }

  computeBoundingSphere() {
    if (this.boundingSphere === null) this.boundingSphere = new Sphere();

    const position = this.attributes.position;
    if (position === undefined || position.count === 0) {
      this.boundingSphere.center.set(0, 0, 0);
      this.boundingSphere.radius = 0;
      return this.boundingSphere;
    }

    if (this.boundingBox === null) this.computeBoundingBox();
    this.boundingBox.getCenter(this.boundingSphere.center);

    // Max squared distance from the center over all vertices.
    const center = this.boundingSphere.center;
    let maxSqDist = 0;
    for (let i = 0; i < position.count; i++) {
      const dx = position.getX(i) - center.x;
      const dy = position.getY(i) - center.y;
      const dz = position.getZ(i) - center.z;
      const sqDist = dx * dx + dy * dy + dz * dz;
      if (sqDist > maxSqDist) maxSqDist = sqDist;
    }
    this.boundingSphere.radius = Math.sqrt(maxSqDist);

    // Guard against degenerate/NaN data.
    if (!Number.isFinite(this.boundingSphere.radius)) {
      this.boundingSphere.radius = 0;
    }

    return this.boundingSphere;
  }

  // Area-weighted vertex normals accumulated from triangle faces (Three's
  // algorithm). Creates or zeroes the 'normal' attribute as needed.
  computeVertexNormals() {
    const positionAttribute = this.attributes.position;
    if (positionAttribute === undefined) return;

    let normalAttribute = this.attributes.normal;
    if (normalAttribute === undefined || normalAttribute.count !== positionAttribute.count) {
      normalAttribute = new BufferAttribute(
        new Float32Array(positionAttribute.count * 3), 3,
      );
      this.setAttribute('normal', normalAttribute);
    } else {
      // Zero out in case normals were only partially written before.
      normalAttribute.array.fill(0);
    }

    const pArray = positionAttribute.array;
    const nArray = normalAttribute.array;
    const index = this.index;
    const vertexCount = positionAttribute.count;

    const pA = _pA;
    const pB = _pB;
    const pC = _pC;
    const cb = _cb;
    const ab = _ab;

    if (index !== null) {
      const indices = index.array;
      for (let i = 0; i < indices.length; i += 3) {
        const vA = indices[i + 0] * 3;
        const vB = indices[i + 1] * 3;
        const vC = indices[i + 2] * 3;

        pA.set(pArray[vA], pArray[vA + 1], pArray[vA + 2]);
        pB.set(pArray[vB], pArray[vB + 1], pArray[vB + 2]);
        pC.set(pArray[vC], pArray[vC + 1], pArray[vC + 2]);

        cb.subVectors(pC, pB);
        ab.subVectors(pA, pB);
        cb.cross(ab); // face normal, area-weighted

        nArray[vA] += cb.x; nArray[vA + 1] += cb.y; nArray[vA + 2] += cb.z;
        nArray[vB] += cb.x; nArray[vB + 1] += cb.y; nArray[vB + 2] += cb.z;
        nArray[vC] += cb.x; nArray[vC + 1] += cb.y; nArray[vC + 2] += cb.z;
      }
    } else {
      for (let i = 0; i < vertexCount; i += 3) {
        const vA = i * 3;
        const vB = (i + 1) * 3;
        const vC = (i + 2) * 3;

        pA.set(pArray[vA], pArray[vA + 1], pArray[vA + 2]);
        pB.set(pArray[vB], pArray[vB + 1], pArray[vB + 2]);
        pC.set(pArray[vC], pArray[vC + 1], pArray[vC + 2]);

        cb.subVectors(pC, pB);
        ab.subVectors(pA, pB);
        cb.cross(ab);

        nArray[vA] += cb.x; nArray[vA + 1] += cb.y; nArray[vA + 2] += cb.z;
        nArray[vB] += cb.x; nArray[vB + 1] += cb.y; nArray[vB + 2] += cb.z;
        nArray[vC] += cb.x; nArray[vC + 1] += cb.y; nArray[vC + 2] += cb.z;
      }
    }

    this.normalizeNormals();
    normalAttribute.needsUpdate = true;
  }

  normalizeNormals() {
    const normalAttribute = this.attributes.normal;
    if (normalAttribute === undefined) return;
    const n = normalAttribute.array;
    for (let i = 0; i < n.length; i += 3) {
      const x = n[i];
      const y = n[i + 1];
      const z = n[i + 2];
      const len = Math.sqrt(x * x + y * y + z * z) || 1;
      n[i] = x / len;
      n[i + 1] = y / len;
      n[i + 2] = z / len;
    }
    normalAttribute.needsUpdate = true;
  }

  // ---------------------------------------------------------------------------
  // Copy / clone / dispose
  // ---------------------------------------------------------------------------

  copy(source) {
    this.index = null;
    this.attributes = {};
    this.groups = [];
    this.boundingBox = null;
    this.boundingSphere = null;
    this.drawRange = { start: 0, count: Infinity };

    if (source.index !== null) {
      this.setIndex(source.index.clone ? source.index.clone() : Array.from(source.index));
    }

    for (const name in source.attributes) {
      this.setAttribute(name, source.attributes[name].clone());
    }

    for (let i = 0; i < source.groups.length; i++) {
      const g = source.groups[i];
      this.addGroup(g.start, g.count, g.materialIndex);
    }

    return this;
  }

  clone() {
    return new this.constructor().copy(this);
  }

  dispose() {
    this.disposed = true;
  }

  toJSON() {
    return {
      data: {
        attributes: Object.fromEntries(
          Object.entries(this.attributes).map(([name, attr]) => [name, attr.toJSON()]),
        ),
        index: this.index
          ? { type: this.index.array.constructor.name, array: Array.from(this.index.array) }
          : null,
      },
    };
  }
}

// Shared temporaries for computeVertexNormals / computeBoundingBox.
const _v3tmp = new Vector3();
const _pA = new Vector3();
const _pB = new Vector3();
const _pC = new Vector3();
const _cb = new Vector3();
const _ab = new Vector3();