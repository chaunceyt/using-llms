// Matrix3 — Three.js-compatible 3x3 matrix, stored column-major
// (element index = col * 3 + row).

export class Matrix3 {
  constructor() {
    this.elements = [
      1, 0, 0,
      0, 1, 0,
      0, 0, 1,
    ];
    this.isMatrix3 = true;
  }

  set(n11, n12, n13, n21, n22, n23, n31, n32, n33) {
    const te = this.elements;
    te[0] = n11; te[3] = n12; te[6] = n13;
    te[1] = n21; te[4] = n22; te[7] = n23;
    te[2] = n31; te[5] = n32; te[8] = n33;
    return this;
  }

  identity() {
    this.set(1, 0, 0, 0, 1, 0, 0, 0, 1);
    return this;
  }

  copy(m) {
    const te = this.elements;
    const me = m.elements;
    for (let i = 0; i < 9; i++) te[i] = me[i];
    return this;
  }

  clone() {
    return new Matrix3().copy(this);
  }

  // Build from the upper-left 3x3 of a Matrix4.
  setFromMatrix4(m4) {
    const te = this.elements;
    const me = m4.elements;
    te[0] = me[0]; te[1] = me[1]; te[2] = me[2];
    te[3] = me[4]; te[4] = me[5]; te[5] = me[6];
    te[6] = me[8]; te[7] = me[9]; te[8] = me[10];
    return this;
  }

  // Normal matrix = transpose(inverse(upper 3x3 of m4)) — used for normals.
  getNormalMatrix(m4) {
    this.setFromMatrix4(m4);
    return this.invert().transpose();
  }

  // UV transform matrix used by Texture.updateMatrix: rotate about (cx,cy),
  // scale by (sx,sy), translate by (tx,ty). Three.js formula, verbatim.
  setUvTransform(tx, ty, sx, sy, rotation, cx, cy) {
    const c = Math.cos(rotation);
    const s = Math.sin(rotation);
    this.set(
      sx * c, sx * s, -sx * (c * cx + s * cy) + cx + tx,
      -sy * s, sy * c, -sy * (-s * cx + c * cy) + cy + ty,
      0, 0, 1,
    );
    return this;
  }

  transpose() {
    const te = this.elements;
    let tmp;
    tmp = te[1]; te[1] = te[3]; te[3] = tmp;
    tmp = te[2]; te[2] = te[6]; te[6] = tmp;
    tmp = te[5]; te[5] = te[7]; te[7] = tmp;
    return this;
  }

  determinant() {
    const te = this.elements;
    const n11 = te[0], n12 = te[3], n13 = te[6];
    const n21 = te[1], n22 = te[4], n23 = te[7];
    const n31 = te[2], n32 = te[5], n33 = te[8];
    return (
      n11 * (n22 * n33 - n23 * n32) -
      n12 * (n21 * n33 - n23 * n31) +
      n13 * (n21 * n32 - n22 * n31)
    );
  }

  invert() {
    const te = this.elements;

    const n11 = te[0], n21 = te[1], n31 = te[2];
    const n12 = te[3], n22 = te[4], n32 = te[5];
    const n13 = te[6], n23 = te[7], n33 = te[8];

    const t11 = n33 * n22 - n32 * n23;
    const t12 = n32 * n13 - n33 * n12;
    const t13 = n23 * n12 - n22 * n13;

    const det = n11 * t11 + n21 * t12 + n31 * t13;

    if (det === 0) {
      // Singular: return zero matrix (matches Three's behavior of setting 0s).
      this.elements = [0, 0, 0, 0, 0, 0, 0, 0, 0];
      return this;
    }

    const detInv = 1 / det;

    te[0] = t11 * detInv;
    te[1] = (n31 * n23 - n33 * n21) * detInv;
    te[2] = (n32 * n21 - n31 * n22) * detInv;
    te[3] = t12 * detInv;
    te[4] = (n33 * n11 - n31 * n13) * detInv;
    te[5] = (n31 * n12 - n32 * n11) * detInv;
    te[6] = t13 * detInv;
    te[7] = (n21 * n13 - n23 * n11) * detInv;
    te[8] = (n22 * n11 - n21 * n12) * detInv;

    return this;
  }

  multiply(m) {
    return this.multiplyMatrices(this, m);
  }

  multiplyMatrices(a, b) {
    const ae = a.elements;
    const be = b.elements;
    const te = this.elements;

    const a11 = ae[0], a12 = ae[3], a13 = ae[6];
    const a21 = ae[1], a22 = ae[4], a23 = ae[7];
    const a31 = ae[2], a32 = ae[5], a33 = ae[8];

    const b11 = be[0], b12 = be[3], b13 = be[6];
    const b21 = be[1], b22 = be[4], b23 = be[7];
    const b31 = be[2], b32 = be[5], b33 = be[8];

    te[0] = a11 * b11 + a12 * b21 + a13 * b31;
    te[3] = a11 * b12 + a12 * b22 + a13 * b32;
    te[6] = a11 * b13 + a12 * b23 + a13 * b33;
    te[1] = a21 * b11 + a22 * b21 + a23 * b31;
    te[4] = a21 * b12 + a22 * b22 + a23 * b32;
    te[7] = a21 * b13 + a22 * b23 + a23 * b33;
    te[2] = a31 * b11 + a32 * b21 + a33 * b31;
    te[5] = a31 * b12 + a32 * b22 + a33 * b32;
    te[8] = a31 * b13 + a32 * b23 + a33 * b33;

    return this;
  }

  equals(matrix) {
    const te = this.elements;
    for (let i = 0; i < 9; i++) {
      if (te[i] !== matrix.elements[i]) return false;
    }
    return true;
  }

  fromArray(array, offset = 0) {
    for (let i = 0; i < 9; i++) this.elements[i] = array[i + offset];
    return this;
  }

  toArray(array = [], offset = 0) {
    for (let i = 0; i < 9; i++) array[offset + i] = this.elements[i];
    return array;
  }
}