// Euler — Three.js-compatible Euler angles.
// Convention: order 'ABC' means the rotation matrix R = RA · RB · RC
// (matches Three.js makeRotationFromEuler). 'XYZ' (default) and 'YXZ'
// (used by camera lookAt conventions) are the orders this game relies on;
// both round-trip exactly with Quaternion.setFromEuler / Euler.setFromQuaternion.

import { MathUtils } from './MathUtils.js';
import { Quaternion } from './Quaternion.js';

const _tmpQuat = new Quaternion();

const VALID_ORDERS = ['XYZ', 'YXZ', 'ZXY', 'ZYX', 'YZX', 'XZY'];

function normalizeOrder(order) {
  if (typeof order === 'string' && VALID_ORDERS.includes(order)) return order;
  if (typeof order === 'string') {
    const up = order.toUpperCase();
    if (VALID_ORDERS.includes(up)) return up;
  }
  return 'XYZ';
}

export class Euler {
  constructor(x = 0, y = 0, z = 0, order = 'XYZ') {
    this.isEuler = true;
    this._x = x;
    this._y = y;
    this._z = z;
    this._order = normalizeOrder(order);
    this._onChangeCallback = () => {};
  }

  get x() { return this._x; }
  get y() { return this._y; }
  get z() { return this._z; }
  get order() { return this._order; }

  set x(v) { this._x = v; }
  set y(v) { this._y = v; }
  set z(v) { this._z = v; }

  set order(v) { this._order = normalizeOrder(v); }

  set(x, y, z, order = this._order) {
    this._x = x;
    this._y = y;
    this._z = z;
    this._order = normalizeOrder(order);
    return this;
  }

  clone() {
    return new Euler(this._x, this._y, this._z, this._order);
  }

  copy(euler) {
    this._x = euler._x;
    this._y = euler._y;
    this._z = euler._z;
    this._order = euler._order;
    return this;
  }

  equals(euler) {
    return (euler._x === this._x && euler._y === this._y &&
      euler._z === this._z && euler._order === this._order);
  }

  fromArray(array) {
    this._x = array[0];
    this._y = array[1];
    this._z = array[2];
    if (array[3] !== undefined) this._order = normalizeOrder(array[3]);
    return this;
  }

  toArray(array = [], offset = 0) {
    array[offset] = this._x;
    array[offset + 1] = this._y;
    array[offset + 2] = this._z;
    array[offset + 3] = this._order;
    return array;
  }

  // Extract Euler angles from a pure-rotation (upper 3x3 of) Matrix4.
  // Convention: order 'ABC' means R = RA·RB·RC. Components below are derived
  // from that composition and read from column-major elements (te[col*4+row]).
  setFromRotationMatrix(m, order = this._order) {
    const te = m.elements;

    switch (normalizeOrder(order)) {
      // R = Rx·Ry·Rz: m13 = sy, m23 = -sx·cy, m33 = cx·cy, m12 = -cy·sz, m11 = cy·cz
      case 'XYZ':
        this._x = Math.atan2(-te[9], te[10]);
        this._y = Math.asin(MathUtils.clamp(te[8], -1, 1));
        this._z = Math.atan2(-te[4], te[0]);
        break;

      // R = Ry·Rx·Rz: m23 = -sx, m13 = sy·cx, m33 = cy·cx, m21 = cx·sz, m22 = cx·cz
      case 'YXZ':
        this._x = Math.asin(MathUtils.clamp(-te[9], -1, 1));
        this._y = Math.atan2(te[8], te[10]);
        this._z = Math.atan2(te[1], te[5]);
        break;

      // R = Rz·Ry·Rx: m32 = cy·sx, m33 = cy·cx, m31 = -sy, m21 = cy·sz, m11 = cy·cz
      case 'ZYX':
        this._x = Math.atan2(te[6], te[10]);
        this._y = Math.asin(MathUtils.clamp(-te[2], -1, 1));
        this._z = Math.atan2(te[1], te[0]);
        break;

      // R = Rz·Rx·Ry: m32 = +sx, m31 = -cx·sy, m33 = cx·cy, m12 = -sz·cx, m22 = cz·cx
      case 'ZXY':
        this._x = Math.asin(MathUtils.clamp(te[6], -1, 1));
        this._y = Math.atan2(-te[2], te[10]);
        this._z = Math.atan2(-te[4], te[5]);
        break;

      // R = Ry·Rz·Rx: m23 = -cz·sx, m22 = cz·cx, m31 = -sy·cz, m11 = cy·cz, m21 = sz
      case 'YZX': {
        this._x = Math.atan2(-te[9], te[5]);
        this._y = Math.atan2(-te[2], te[0]);
        this._z = Math.atan2(te[1] * Math.cos(this._x), te[5]);
        break;
      }

      // R = Rx·Rz·Ry: m32 = sx·cz, m22 = cx·cz, m12 = -sz, m13 = sy·cz, m11 = cy·cz
      case 'XZY':
        this._x = Math.atan2(te[6], te[5]);
        this._z = Math.asin(MathUtils.clamp(-te[4], -1, 1));
        this._y = Math.atan2(te[8], te[0]);
        break;

      default:
        throw new Error('THREE.Euler: unsupported order ' + order);
    }

    this._order = normalizeOrder(order);
    return this;
  }

  // Exact inverse of Quaternion.setFromEuler for each order (derived from
  // q = qA(x)⊗qB(y)⊗qC(z) and the standard quaternion→rotation-matrix table).
  setFromQuaternion(q, order = this._order) {
    const x = q.x, y = q.y, z = q.z, w = q.w;

    switch (normalizeOrder(order)) {
      case 'XYZ':
        this._x = Math.atan2(2 * (w * x - y * z), 1 - 2 * (x * x + y * y));
        this._y = Math.asin(MathUtils.clamp(2 * (x * z + w * y), -1, 1));
        this._z = Math.atan2(2 * (w * z - x * y), 1 - 2 * (y * y + z * z));
        break;

      case 'YXZ':
        this._x = Math.asin(MathUtils.clamp(2 * (w * x - y * z), -1, 1));
        this._y = Math.atan2(2 * (x * z + w * y), 1 - 2 * (x * x + y * y));
        this._z = Math.atan2(2 * (x * y + w * z), 1 - 2 * (x * x + z * z));
        break;

      case 'ZXY':
        this._x = Math.asin(MathUtils.clamp(2 * (y * z + w * x), -1, 1));
        this._y = Math.atan2(-2 * (x * z - w * y), 1 - 2 * (x * x + y * y));
        this._z = Math.atan2(-2 * (x * y - w * z), 1 - 2 * (x * x + z * z));
        break;

      case 'ZYX':
        this._x = Math.atan2(2 * (y * z + w * x), 1 - 2 * (x * x + y * y));
        this._y = Math.asin(MathUtils.clamp(2 * (w * y - x * z), -1, 1));
        this._z = Math.atan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z));
        break;

      case 'YZX': {
        this._x = Math.atan2(-2 * (y * z - w * x), 1 - 2 * (x * x + z * z));
        this._y = Math.atan2(-2 * (x * z - w * y), 1 - 2 * (y * y + z * z));
        this._z = Math.atan2(2 * (x * y + w * z) * Math.cos(this._x), 1 - 2 * (x * x + z * z));
        break;
      }

      case 'XZY':
        this._x = Math.atan2(2 * (y * z + w * x), 1 - 2 * (x * x + z * z));
        this._z = Math.asin(MathUtils.clamp(-2 * (x * y - w * z), -1, 1));
        this._y = Math.atan2(2 * (x * z + w * y), 1 -  2 * (y * y + z * z));
        break;

      default:
        throw new Error('THREE.Euler: unsupported order ' + order);
    }

    this._order = normalizeOrder(order);
    return this;
  }

  setFromEuler(euler) {
    this._x = euler._x;
    this._y = euler._y;
    this._z = euler._z;
    this._order = euler._order;
    return this;
  }

  // Note: like Three.js, rotateX/Y/Z only behave as world-axis pre-multiplication
  // for the matching order ('XYZ' → rotateX adds to x, etc.); this game uses
  // quaternion math directly, so these are convenience only.
  rotateX(angle) {
    if (angle !== 0) this._x += angle;
    return this;
  }

  rotateY(angle) {
    if (angle !== 0) this._y += angle;
    return this;
  }

  rotateZ(angle) {
    if (angle !== 0) this._z += angle;
    return this;
  }

  reorder(newOrder) {
    // Convert through a quaternion so angles remain equivalent.
    const q = _tmpQuat.setFromEuler(this);
    this.setFromQuaternion(q, newOrder);
    return this;
  }

  _onChange(callback) {
    this._onChangeCallback = callback;
    return this;
  }

  _onChangeCallback() {}
}