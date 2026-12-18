// BufferAttribute — typed-array-backed vertex attribute.
//
// Attributes are plain data holders: { array, itemSize, count, needsUpdate }
// (CONTRACT §2.2). `needsUpdate` is a plain boolean the renderer polls and
// clears after uploading.

import { Vector3 } from '../math/Vector3.js';

const _v = new Vector3();

export class BufferAttribute {
  constructor(array, itemSize, normalized = false) {
    this.isBufferAttribute = true;

    if (Array.isArray(array)) {
      array = new Float32Array(array);
    }

    this.array = array;
    this.itemSize = itemSize;
    this.count = array !== undefined ? array.length / itemSize : 0;
    this.normalized = normalized;
    this.usage = 'StaticDrawUsage';
    this.version = 0;
    this.needsUpdate = false;
  }

  getX(index) {
    return this.array[index * this.itemSize];
  }

  getY(index) {
    return this.array[index * this.itemSize + 1];
  }

  getZ(index) {
    return this.array[index * this.itemSize + 2];
  }

  getW(index) {
    return this.array[index * this.itemSize + 3];
  }

  setX(index, x) {
    this.array[index * this.itemSize] = x;
    return this;
  }

  setY(index, y) {
    this.array[index * this.itemSize + 1] = y;
    return this;
  }

  setZ(index, z) {
    this.array[index * this.itemSize + 2] = z;
    return this;
  }

  setW(index, w) {
    this.array[index * this.itemSize + 3] = w;
    return this;
  }

  setXY(index, x, y) {
    index *= this.itemSize;
    this.array[index] = x;
    this.array[index + 1] = y;
    return this;
  }

  setXYZ(index, x, y, z) {
    index *= this.itemSize;
    this.array[index] = x;
    this.array[index + 1] = y;
    this.array[index + 2] = z;
    return this;
  }

  setXYZW(index, x, y, z, w) {
    index *= this.itemSize;
    this.array[index] = x;
    this.array[index + 1] = y;
    this.array[index + 2] = z;
    this.array[index + 3] = w;
    return this;
  }

  onUpload(callback) {
    // Compatibility no-op (no WebGL binding bookkeeping needed here).
    return this;
  }

  setUsage(usage) {
    this.usage = usage;
    return this;
  }

  // Transform every element as a point (requires itemSize >= 3; the w slot,
  // if present, is carried through unchanged).
  applyMatrix4(matrix) {
    if (this.itemSize < 3) return this;
    const e = matrix.elements;
    const array = this.array;
    const stride = this.itemSize;

    for (let i = 0; i < this.count; i++) {
      const o = i * stride;
      const x = array[o];
      const y = array[o + 1];
      const z = array[o + 2];
      array[o] = e[0] * x + e[4] * y + e[8] * z + e[12];
      array[o + 1] = e[1] * x + e[5] * y + e[9] * z + e[13];
      array[o + 2] = e[2] * x + e[6] * y + e[10] * z + e[14];
    }
    return this;
  }

  // Transform every element as a direction (normal): apply the matrix and
  // renormalize. Expects a Matrix3 (9 elements, column-major) — pass the
  // output of Matrix3.getNormalMatrix().
  applyNormalMatrix(matrix) {
    if (this.itemSize < 3) return this;
    const e = matrix.elements;
    const array = this.array;
    const stride = this.itemSize;

    for (let i = 0; i < this.count; i++) {
      const o = i * stride;
      const x = array[o];
      const y = array[o + 1];
      const z = array[o + 2];
      let nx = e[0] * x + e[3] * y + e[6] * z;
      let ny = e[1] * x + e[4] * y + e[7] * z;
      let nz = e[2] * x + e[5] * y + e[8] * z;
      const inv = 1 / (Math.sqrt(nx * nx + ny * ny + nz * nz) || 1);
      array[o] = nx * inv;
      array[o + 1] = ny * inv;
      array[o + 2] = nz * inv;
    }
    return this;
  }

  applyQuaternion(q) {
    if (this.itemSize < 3) return this;
    const array = this.array;
    const stride = this.itemSize;
    for (let i = 0; i < this.count; i++) {
      const o = i * stride;
      _v.set(array[o], array[o + 1], array[o + 2]).applyQuaternion(q);
      array[o] = _v.x;
      array[o + 1] = _v.y;
      array[o + 2] = _v.z;
    }
    return this;
  }

  clone() {
    const b = new BufferAttribute(this.array.slice(), this.itemSize, this.normalized);
    b.usage = this.usage;
    return b;
  }

  copy(source) {
    this.array = new source.array.constructor(source.array);
    this.itemSize = source.itemSize;
    this.count = source.count;
    this.normalized = source.normalized;
    this.usage = source.usage;
    return this;
  }

  copyArray(array) {
    this.array.set(array);
    return this;
  }

  toJSON() {
    return {
      itemSize: this.itemSize,
      type: this.array.constructor.name,
      array: Array.from(this.array),
      normalized: this.normalized,
    };
  }
}