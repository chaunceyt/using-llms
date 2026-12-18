// Box3 — axis-aligned bounding box.

import { Vector3 } from './Vector3.js';

export class Box3 {
  constructor(min, max) {
    this.min = min ? min.clone() : new Vector3(+Infinity, +Infinity, +Infinity);
    this.max = max ? max.clone() : new Vector3(-Infinity, -Infinity, -Infinity);
  }

  clone() {
    return new Box3(this.min, this.max);
  }

  copy(box) {
    this.min.copy(box.min);
    this.max.copy(box.max);
    return this;
  }

  makeEmpty() {
    this.min.x = this.min.y = this.min.z = +Infinity;
    this.max.x = this.max.y = this.max.z = -Infinity;
    return this;
  }

  isEmpty() {
    return this.max.x < this.min.x || this.max.y < this.min.y || this.max.z < this.min.z;
  }

  set(min, max) {
    this.min.copy(min);
    this.max.copy(max);
    return this;
  }

  setFromPoints(points) {
    this.makeEmpty();
    for (let i = 0; i < points.length; i++) {
      this.expandByPoint(points[i]);
    }
    return this;
  }

  expandByPoint(point) {
    this.min.min(point);
    this.max.max(point);
    return this;
  }

  expandByVector(v) {
    this.min.sub(v);
    this.max.add(v);
    return this;
  }

  expandByScalar(scalar) {
    this.min.addScalar(-scalar);
    this.max.addScalar(scalar);
    return this;
  }

  expandByObject(object) {
    object.updateWorldMatrix(true, false);
    const geometry = object.geometry;
    if (geometry !== undefined) {
      const position = geometry.getAttribute('position');
      if (position !== undefined) {
        geometry.computeBoundingBox();
        const box = geometry.boundingBox;
        if (box.isEmpty() === false) {
          // Transform the 8 corners.
          for (let i = 0; i < 8; i++) {
            _corner.set(
              i & 1 ? box.max.x : box.min.x,
              i & 2 ? box.max.y : box.min.y,
              i & 4 ? box.max.z : box.min.z,
            ).applyMatrix4(object.matrixWorld);
            this.expandByPoint(_corner);
          }
        }
      }
    }
    const children = object.children;
    for (let i = 0; i < children.length; i++) {
      this.expandByObject(children[i]);
    }
    return this;
  }

  getCenter(target) {
    const result = target || new Vector3();
    return this.isEmpty() ? result.set(0, 0, 0) : result.addVectors(this.min, this.max).multiplyScalar(0.5);
  }

  getSize(target) {
    const result = target || new Vector3();
    return this.isEmpty() ? result.set(0, 0, 0) : result.subVectors(this.max, this.min);
  }

  getBoundingSphere(target) {
    const center = target || { center: new Vector3(), radius: -1 };
    this.getCenter(center.center);
    center.radius = this.getSize(_size).length() * 0.5;
    return center;
  }

  containsPoint(point) {
    return !(
      point.x < this.min.x || point.x > this.max.x ||
      point.y < this.min.y || point.y > this.max.y ||
      point.z < this.min.z || point.z > this.max.z
    );
  }

  containsBox(box) {
    return this.min.x <= box.min.x && box.max.x <= this.max.x &&
      this.min.y <= box.min.y && box.max.y <= this.max.y &&
      this.min.z <= box.min.z && box.max.z <= this.max.z;
  }

  intersectsBox(box) {
    return !(
      box.max.x < this.min.x || box.min.x > this.max.x ||
      box.max.y < this.min.y || box.min.y > this.max.y ||
      box.max.z < this.min.z || box.min.z > this.max.z
    );
  }

  clampPoint(point, target) {
    const result = target || point.clone();
    result.x = Math.max(this.min.x, Math.min(this.max.x, point.x));
    result.y = Math.max(this.min.y, Math.min(this.max.y, point.y));
    result.z = Math.max(this.min.z, Math.min(this.max.z, point.z));
    return result;
  }

  union(box) {
    this.min.min(box.min);
    this.max.max(box.max);
    return this;
  }

  intersect(box) {
    this.min.max(box.min);
    this.max.min(box.max);
    return this;
  }

  applyMatrix4(matrix) {
    if (this.isEmpty()) return this;
    // Transform all 8 corners and re-fit.
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    for (let i = 0; i < 8; i++) {
      _corner.set(
        i & 1 ? this.max.x : this.min.x,
        i & 2 ? this.max.y : this.min.y,
        i & 4 ? this.max.z : this.min.z,
      ).applyMatrix4(matrix);
      minX = Math.min(minX, _corner.x); minY = Math.min(minY, _corner.y); minZ = Math.min(minZ, _corner.z);
      maxX = Math.max(maxX, _corner.x); maxY = Math.max(maxY, _corner.y); maxZ = Math.max(maxZ, _corner.z);
    }
    this.min.set(minX, minY, minZ);
    this.max.set(maxX, maxY, maxZ);
    return this;
  }

  translate(offset) {
    this.min.add(offset);
    this.max.add(offset);
    return this;
  }

  equals(box) {
    return box.min.equals(this.min) && box.max.equals(this.max);
  }
}

const _corner = new Vector3();
const _size = new Vector3();