// PerspectiveCamera — pinhole camera. Maintains projectionMatrix and
// projectionMatrixInverse itself; the renderer maintains matrixWorldInverse
// each render() (Vector3.project/unproject rely on both, per CONTRACT §2.1).
//
// The projection matrix is built element-wise here (column-major, exactly
// like Three.js Matrix4.makePerspective for a symmetric frustum) so this file
// does not depend on A1's makePerspective parameter convention.

import { Object3D } from './Object3D.js';
import { Matrix4 } from '../math/Matrix4.js';

const DEG2RAD = Math.PI / 180;

export class PerspectiveCamera extends Object3D {
  constructor(fov = 50, aspect = 1, near = 0.1, far = 2000) {
    super();
    this.isCamera = true;
    this.type = 'PerspectiveCamera';

    this.fov = fov;
    this.aspect = aspect;
    this.near = near;
    this.far = far;
    this.zoom = 1;

    this.projectionMatrix = new Matrix4();
    this.projectionMatrixInverse = new Matrix4();
    this.matrixWorldInverse = new Matrix4();

    // Film offset / gauge not required by the contract.
    this.filmGauge = 35;
    this.filmOffset = 0;
    this.view = null;

    this.updateProjectionMatrix();
  }

  updateProjectionMatrix() {
    const near = Math.max(this.near, 1e-6);
    const far = Math.max(this.far, near + 1e-6);
    const aspect = this.aspect > 0 ? this.aspect : 1;
    const zoom = this.zoom !== 0 ? this.zoom : 1;

    // Symmetric frustum (same construction as Three.js):
    const top = near * Math.tan(DEG2RAD * 0.5 * this.fov) / zoom;
    const height = 2 * top;
    const width = aspect * height;
    const left = -0.5 * width;
    const right = left + width;

    const e = this.projectionMatrix.elements;
    // Column-major; all other elements zero.
    e[0] = (2 * near) / (right - left);
    e[1] = 0;
    e[2] = 0;
    e[3] = 0;
    e[4] = 0;
    e[5] = (2 * near) / height;
    e[6] = 0;
    e[7] = 0;
    e[8] = (right + left) / (right - left); // 0 for a symmetric frustum
    e[9] = 0;
    e[10] = -(far + near) / (far - near);
    e[11] = -1;
    e[12] = 0;
    e[13] = 0;
    e[14] = (-2 * far * near) / (far - near);
    e[15] = 0;

    this.projectionMatrixInverse.copy(this.projectionMatrix).invert();
  }

  toJSON() {
    return {
      type: 'PerspectiveCamera',
      fov: this.fov,
      aspect: this.aspect,
      near: this.near,
      far: this.far,
      zoom: this.zoom,
    };
  }
}