// Matrix4 — Three.js-compatible 4x4 matrix. COLUMN-MAJOR storage:
// element index = col * 4 + row, so te[12..14] is the translation.

import { Quaternion } from './Quaternion.js';

// Lazy temporaries (Quaternion is imported above; Vector3 would be circular,
// so position/scale targets are handled structurally).
let _quat = null;
let _tmp = null;

function getQuat() {
  if (!_quat) _quat = new Quaternion();
  return _quat;
}

export class Matrix4 {
  constructor() {
    this.elements = [
      1, 0, 0, 0,
      0, 1, 0, 0,
      0, 0, 1, 0,
      0, 0, 0, 1,
    ];
    this.isMatrix4 = true;
  }

  set(n11, n12, n13, n14, n21, n22, n23, n24, n31, n32, n33, n34, n41, n42, n43, n44) {
    const te = this.elements;
    te[0] = n11; te[4] = n12; te[8] = n13; te[12] = n14;
    te[1] = n21; te[5] = n22; te[9] = n23; te[13] = n24;
    te[2] = n31; te[6] = n32; te[10] = n33; te[14] = n34;
    te[3] = n41; te[7] = n42; te[11] = n43; te[15] = n44;
    return this;
  }

  identity() {
    this.set(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1);
    return this;
  }

  clone() {
    return new Matrix4().fromArray(this.elements);
  }

  copy(m) {
    const te = this.elements;
    const me = m.elements;
    for (let i = 0; i < 16; i++) te[i] = me[i];
    return this;
  }

  extractBasis(xAxis, yAxis, zAxis) {
    xAxis.setFromMatrixColumn(this, 0);
    yAxis.setFromMatrixColumn(this, 1);
    zAxis.setFromMatrixColumn(this, 2);
    return this;
  }

  makeRotationFromEuler(euler) {
    // Consistent with Quaternion.setFromEuler for every order:
    // R = Quaternion→matrix of q = qA(x)⊗qB(y)⊗qC(z).
    const q = getQuat().setFromEuler(euler);
    return this.makeRotationFromQuaternion(q);
  }

  makeRotationFromAxisAngle(axis, angle) {
    const q = getQuat().setFromAxisAngle(axis, angle);
    return this.makeRotationFromQuaternion(q);
  }

  makeRotationFromQuaternion(q) {
    const te = this.elements;
    const x = q.x, y = q.y, z = q.z, w = q.w;
    const x2 = x + x, y2 = y + y, z2 = z + z;
    const xx = x * x2, xy = x * y2, xz = x * z2;
    const yy = y * y2, yz = y * z2, zz = z * z2;
    const wx = w * x2, wy = w * y2, wz = w * z2;

    te[0] = (1 - (yy + zz));
    te[1] = (xy + wz);
    te[2] = (xz - wy);
    te[3] = 0;

    te[4] = (xy - wz);
    te[5] = (1 - (xx + zz));
    te[6] = (yz + wx);
    te[7] = 0;

    te[8] = (xz + wy);
    te[9] = (yz - wx);
    te[10] = (1 - (xx + yy));
    te[11] = 0;

    te[12] = 0;
    te[13] = 0;
    te[14] = 0;
    te[15] = 1;

    return this;
  }

  makeTranslation(x, y, z) {
    if (x && x.isVector3) {
      this.set(
        1, 0, 0, x.x,
        0, 1, 0, x.y,
        0, 0, 1, x.z,
        0, 0, 0, 1,
      );
      return this;
    }
    this.set(
      1, 0, 0, x,
      0, 1, 0, y,
      0, 0, 1, z,
      0, 0, 0, 1,
    );
    return this;
  }

  makeScale(x, y, z) {
    this.set(
      x, 0, 0, 0,
      0, y, 0, 0,
      0, 0, z, 0,
      0, 0, 0, 1,
    );
    return this;
  }

  makeScaleFromVector(v) {
    return this.makeScale(v.x, v.y, v.z);
  }

  setPosition(x, y, z) {
    const te = this.elements;
    if (x && x.isVector3) {
      te[12] = x.x;
      te[13] = x.y;
      te[14] = x.z;
      return this;
    }
    te[12] = x;
    te[13] = y;
    te[14] = z;
    return this;
  }

  multiply(m) {
    return this.multiplyMatrices(this, m);
  }

  premultiply(m) {
    return this.multiplyMatrices(m, this);
  }

  multiplyMatrices(a, b) {
    const ae = a.elements;
    const be = b.elements;
    const te = this.elements;

    const a11 = ae[0], a12 = ae[4], a13 = ae[8], a14 = ae[12];
    const a21 = ae[1], a22 = ae[5], a23 = ae[9], a24 = ae[13];
    const a31 = ae[2], a32 = ae[6], a33 = ae[10], a34 = ae[14];
    const a41 = ae[3], a42 = ae[7], a43 = ae[11], a44 = ae[15];

    const b11 = be[0], b12 = be[4], b13 = be[8], b14 = be[12];
    const b21 = be[1], b22 = be[5], b23 = be[9], b24 = be[13];
    const b31 = be[2], b32 = be[6], b33 = be[10], b34 = be[14];
    const b41 = be[3], b42 = be[7], b43 = be[11], b44 = be[15];

    te[0] = a11 * b11 + a12 * b21 + a13 * b31 + a14 * b41;
    te[4] = a11 * b12 + a12 * b22 + a13 * b32 + a14 * b42;
    te[8] = a11 * b13 + a12 * b23 + a13 * b33 + a14 * b43;
    te[12] = a11 * b14 + a12 * b24 + a13 * b34 + a14 * b44;

    te[1] = a21 * b11 + a22 * b21 + a23 * b31 + a24 * b41;
    te[5] = a21 * b12 + a22 * b22 + a23 * b32 + a24 * b42;
    te[9] = a21 * b13 + a22 * b23 + a23 * b33 + a24 * b43;
    te[13] = a21 * b14 + a22 * b24 + a23 * b34 + a24 * b44;

    te[2] = a31 * b11 + a32 * b21 + a33 * b31 + a34 * b41;
    te[6] = a31 * b12 + a32 * b22 + a33 * b32 + a34 * b42;
    te[10] = a31 * b13 + a32 * b23 + a33 * b33 + a34 * b43;
    te[14] = a31 * b14 + a32 * b24 + a33 * b34 + a34 * b44;

    te[3] = a41 * b11 + a42 * b21 + a43 * b31 + a44 * b41;
    te[7] = a41 * b12 + a42 * b22 + a43 * b32 + a44 * b42;
    te[11] = a41 * b13 + a42 * b23 + a43 * b33 + a44 * b43;
    te[15] = a41 * b14 + a42 * b24 + a43 * b34 + a44 * b44;

    return this;
  }

  compose(position, quaternion, scale) {
    const te = this.elements;
    const x = quaternion.x, y = quaternion.y, z = quaternion.z, w = quaternion.w;
    const x2 = x + x, y2 = y + y, z2 = z + z;
    const xx = x * x2, xy = x * y2, xz = x * z2;
    const yy = y * y2, yz = y * z2, zz = z * z2;
    const wx = w * x2, wy = w * y2, wz = w * z2;
    const sx = scale.x, sy = scale.y, sz = scale.z;

    te[0] = (1 - (yy + zz)) * sx;
    te[1] = (xy + wz) * sx;
    te[2] = (xz - wy) * sx;
    te[3] = 0;

    te[4] = (xy - wz) * sy;
    te[5] = (1 - (xx + zz)) * sy;
    te[6] = (yz + wx) * sy;
    te[7] = 0;

    te[8] = (xz + wy) * sz;
    te[9] = (yz - wx) * sz;
    te[10] = (1 - (xx + yy)) * sz;
    te[11] = 0;

    te[12] = position.x;
    te[13] = position.y;
    te[14] = position.z;
    te[15] = 1;

    return this;
  }

  decompose(position, quaternion, scale) {
    const te = this.elements;

    let sx = _vlen(te[0], te[1], te[2]);
    const sy = _vlen(te[4], te[5], te[6]);
    const sz = _vlen(te[8], te[9], te[10]);

    const det = this.determinant();
    if (det < 0) sx = -sx;

    position.x = te[12];
    position.y = te[13];
    position.z = te[14];

    scale.x = sx;
    scale.y = sy;
    scale.z = sz;

    // Build a pure rotation copy (columns divided by their scales).
    if (!_tmp) _tmp = new Matrix4();
    const t = _tmp;
    t.copy(this);
    if (sx !== 0) { t.elements[0] /= sx; t.elements[1] /= sx; t.elements[2] /= sx; }
    if (sy !== 0) { t.elements[4] /= sy; t.elements[5] /= sy; t.elements[6] /= sy; }
    if (sz !== 0) { t.elements[8] /= sz; t.elements[9] /= sz; t.elements[10] /= sz; }

    quaternion.setFromRotationMatrix(t);

    return this;
  }

  determinant() {
    const te = this.elements;
    // Row-major view: a(row, col) = te[col * 4 + row]. Cofactor expansion.
    const a00 = te[0], a01 = te[4], a02 = te[8], a03 = te[12];
    const a10 = te[1], a11 = te[5], a12 = te[9], a13 = te[13];
    const a20 = te[2], a21 = te[6], a22 = te[10], a23 = te[14];
    const a30 = te[3], a31 = te[7], a32 = te[11], a33 = te[15];

    return (
      a00 * (a11 * (a22 * a33 - a23 * a32) - a12 * (a21 * a33 - a23 * a31) + a13 * (a21 * a32 - a22 * a31)) -
      a01 * (a10 * (a22 * a33 - a23 * a32) - a12 * (a20 * a33 - a23 * a30) + a13 * (a20 * a32 - a22 * a30)) +
      a02 * (a10 * (a21 * a33 - a23 * a31) - a11 * (a20 * a33 - a23 * a30) + a13 * (a20 * a31 - a21 * a30)) -
      a03 * (a10 * (a21 * a32 - a22 * a31) - a11 * (a20 * a32 - a22 * a30) + a12 * (a20 * a31 - a21 * a30))
    );
  }

  // In-place inverse (Three.js algorithm). Singular → zero matrix.
  invert() {
    const te = this.elements;

    const n11 = te[0], n21 = te[1], n31 = te[2], n41 = te[3];
    const n12 = te[4], n22 = te[5], n32 = te[6], n42 = te[7];
    const n13 = te[8], n23 = te[9], n33 = te[10], n43 = te[11];
    const n14 = te[12], n24 = te[13], n34 = te[14], n44 = te[15];

    const t11 = n23 * n34 * n42 - n24 * n33 * n42 + n24 * n32 * n43 - n22 * n34 * n43 - n23 * n32 * n44 + n22 * n33 * n44;
    const t12 = n14 * n33 * n42 - n13 * n34 * n42 - n14 * n32 * n43 + n12 * n34 * n43 + n13 * n32 * n44 - n12 * n33 * n44;
    const t13 = n13 * n24 * n42 - n14 * n23 * n42 + n14 * n22 * n43 - n12 * n24 * n43 - n13 * n22 * n44 + n12 * n23 * n44;
    const t14 = n14 * n23 * n32 - n13 * n24 * n32 - n14 * n22 * n33 + n12 * n24 * n33 + n13 * n22 * n34 - n12 * n23 * n34;

    const det = n11 * t11 + n21 * t12 + n31 * t13 + n41 * t14;

    if (det === 0) {
      return this.set(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    }

    const detInv = 1 / det;

    te[0] = t11 * detInv;
    te[1] = (n24 * n33 * n41 - n23 * n34 * n41 - n24 * n31 * n43 + n21 * n34 * n43 + n23 * n31 * n44 - n21 * n33 * n44) * detInv;
    te[2] = (n22 * n34 * n41 - n24 * n32 * n41 + n24 * n31 * n42 - n21 * n34 * n42 - n22 * n31 * n44 + n21 * n32 * n44) * detInv;
    te[3] = (n23 * n32 * n41 - n22 * n33 * n41 - n23 * n31 * n42 + n21 * n33 * n42 + n22 * n31 * n43 - n21 * n32 * n43) * detInv;

    te[4] = t12 * detInv;
    te[5] = (n13 * n34 * n41 - n14 * n33 * n41 + n14 * n31 * n43 - n11 * n34 * n43 - n13 * n31 * n44 + n11 * n33 * n44) * detInv;
    te[6] = (n14 * n32 * n41 - n12 * n34 * n41 - n14 * n31 * n42 + n11 * n34 * n42 + n12 * n31 * n44 - n11 * n32 * n44) * detInv;
    te[7] = (n12 * n33 * n41 - n13 * n32 * n41 + n13 * n31 * n42 - n11 * n33 * n42 - n12 * n31 * n43 + n11 * n32 * n43) * detInv;

    te[8] = t13 * detInv;
    te[9] = (n14 * n23 * n41 - n13 * n24 * n41 - n14 * n21 * n43 + n11 * n24 * n43 + n13 * n21 * n44 - n11 * n23 * n44) * detInv;
    te[10] = (n12 * n24 * n41 - n14 * n22 * n41 + n14 * n21 * n42 - n11 * n24 * n42 - n12 * n21 * n44 + n11 * n22 * n44) * detInv;
    te[11] = (n13 * n22 * n41 - n12 * n23 * n41 - n13 * n21 * n42 + n11 * n23 * n42 + n12 * n21 * n43 - n11 * n22 * n43) * detInv;

    te[12] = t14 * detInv;
    te[13] = (n13 * n24 * n31 - n14 * n23 * n31 + n14 * n21 * n33 - n11 * n24 * n33 - n13 * n21 * n34 + n11 * n23 * n34) * detInv;
    te[14] = (n14 * n22 * n31 - n12 * n24 * n31 - n14 * n21 * n32 + n11 * n24 * n32 + n12 * n21 * n34 - n11 * n22 * n34) * detInv;
    te[15] = (n12 * n23 * n31 - n13 * n22 * n31 + n13 * n21 * n32 - n11 * n23 * n32 - n12 * n21 * n33 + n11 * n22 * n33) * detInv;

    return this;
  }

  transpose() {
    const te = this.elements;
    let tmp;
    tmp = te[1]; te[1] = te[4]; te[4] = tmp;
    tmp = te[2]; te[2] = te[8]; te[8] = tmp;
    tmp = te[6]; te[6] = te[9]; te[9] = tmp;
    tmp = te[3]; te[3] = te[12]; te[12] = tmp;
    tmp = te[7]; te[7] = te[13]; te[13] = tmp;
    tmp = te[11]; te[11] = te[14]; te[14] = tmp;
    return this;
  }

  makePerspective(left, right, top, bottom, near, far, coordinateSystem = -1) {
    const te = this.elements;
    const x = (2 * near) / (right - left);
    const y = (2 * near) / (top - bottom);

    const a = (right + left) / (right - left);
    const b = (top + bottom) / (top - bottom);
    const c = -(far + near) / (far - near);
    let d, w;

    if (coordinateSystem === -1) {
      // WebGL clip space (z in [-1, 1])
      d = (-2 * far * near) / (far - near);
      w = -1;
    } else {
      // WebGL2/Vulkan style (z in [0, 1])
      d = (-far * near) / (far - near);
      w = -1;
    }

    te[0] = x; te[4] = 0; te[8] = a; te[12] = 0;
    te[1] = 0; te[5] = y; te[9] = b; te[13] = 0;
    te[2] = 0; te[6] = 0; te[10] = c; te[14] = d;
    te[3] = 0; te[7] = 0; te[11] = w; te[15] = 0;

    return this;
  }

  makeOrthographic(left, right, top, bottom, near, far) {
    const te = this.elements;
    const w = 1.0 / (right - left);
    const h = 1.0 / (top - bottom);
    const p = 1.0 / (far - near);

    const x = (right + left) * w;
    const y = (top + bottom) * h;
    const z = (far + near) * p;

    te[0] = 2 * w; te[4] = 0; te[8] = 0; te[12] = -x;
    te[1] = 0; te[5] = 2 * h; te[9] = 0; te[13] = -y;
    te[2] = 0; te[6] = 0; te[10] = -2 * p; te[14] = -z;
    te[3] = 0; te[7] = 0; te[11] = 0; te[15] = 1;

    return this;
  }

  // Builds a look-at rotation matrix (camera-style: -Z toward target).
  lookAt(eye, target, up) {
    const te = this.elements;

    _zV.subVectors(eye, target);
    if (_zV.lengthSq() === 0) {
      _zV.z = 1;
    }
    _zV.normalize();
    _xV.crossVectors(up, _zV);
    if (_xV.lengthSq() === 0) {
      // up is parallel to the view direction — nudge it.
      if (Math.abs(up.z) === 1) {
        _zV.x += 0.0001;
      } else {
        _zV.z += 0.0001;
      }
      _zV.normalize();
      _xV.crossVectors(up, _zV);
    }
    _xV.normalize();
    _yV.crossVectors(_zV, _xV);

    te[0] = _xV.x; te[4] = _yV.x; te[8] = _zV.x;
    te[1] = _xV.y; te[5] = _yV.y; te[9] = _zV.y;
    te[2] = _xV.z; te[6] = _yV.z; te[10] = _zV.z;

    return this;
  }

  // Remove scale, keep rotation (normalized basis columns).
  extractRotation() {
    const te = this.elements;

    const sx = _vlen(te[0], te[1], te[2]);
    const sy = _vlen(te[4], te[5], te[6]);
    const sz = _vlen(te[8], te[9], te[10]);

    const det = this.determinant();
    if (det < 0) {
      te[0] /= -sx; te[1] /= -sx; te[2] /= -sx;
    } else {
      te[0] /= sx; te[1] /= sx; te[2] /= sx;
    }
    te[4] /= sy; te[5] /= sy; te[6] /= sy;
    te[8] /= sz; te[9] /= sz; te[10] /= sz;

    return this;
  }

  // Scale the basis columns by (x, y, z).
  scale(v) {
    const te = this.elements;
    const x = v.x, y = v.y, z = v.z;
    te[0] *= x; te[1] *= x; te[2] *= x; te[3] *= x;
    te[4] *= y; te[5] *= y; te[6] *= y; te[7] *= y;
    te[8] *= z; te[9] *= z; te[10] *= z; te[11] *= z;
    return this;
  }

  getMaxScaleOnAxis() {
    const te = this.elements;
    const scaleXSq = te[0] * te[0] + te[1] * te[1] + te[2] * te[2];
    const scaleYSq = te[4] * te[4] + te[5] * te[5] + te[6] * te[6];
    const scaleZSq = te[8] * te[8] + te[9] * te[9] + te[10] * te[10];
    return Math.sqrt(Math.max(scaleXSq, scaleYSq, scaleZSq));
  }

  equals(matrix) {
    const te = this.elements;
    for (let i = 0; i < 16; i++) {
      if (te[i] !== matrix.elements[i]) return false;
    }
    return true;
  }

  fromArray(array, offset = 0) {
    for (let i = 0; i < 16; i++) this.elements[i] = array[i + offset];
    return this;
  }

  toArray(array = [], offset = 0) {
    for (let i = 0; i < 16; i++) array[offset + i] = this.elements[i];
    return array;
  }
}

// Minimal inline vector helpers for lookAt (avoids importing Vector3 — circular).
function makeVec() {
  return {
    x: 0, y: 0, z: 0,
    subVectors(a, b) {
      this.x = a.x - b.x;
      this.y = a.y - b.y;
      this.z = a.z - b.z;
      return this;
    },
    lengthSq() {
      return this.x * this.x + this.y * this.y + this.z * this.z;
    },
    normalize() {
      const l = Math.sqrt(this.lengthSq()) || 1;
      this.x /= l; this.y /= l; this.z /= l;
      return this;
    },
    crossVectors(a, b) {
      const ax = a.x, ay = a.y, az = a.z;
      const bx = b.x, by = b.y, bz = b.z;
      this.x = ay * bz - az * by;
      this.y = az * bx - ax * bz;
      this.z = ax * by - ay * bx;
      return this;
    },
  };
}
const _xV = makeVec();
const _yV = makeVec();
const _zV = makeVec();

function _vlen(x, y, z) {
  return Math.sqrt(x * x + y * y + z * z);
}