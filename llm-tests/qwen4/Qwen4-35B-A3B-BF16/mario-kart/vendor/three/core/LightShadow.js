// LightShadow — shadow configuration attached to shadow-casting lights.
//
// Shape exactly per CONTRACT §2.4:
//   { mapSize: Vector2(512,512),
//     camera: { left:-5, right:5, top:5, bottom:-5, near:0.5, far:500,
//               updateProjectionMatrix() },
//     bias: 0, normalBias: 0, radius: 1 }
//
// The shadow camera is an orthographic frustum. Its projection matrix is
// built element-wise here (column-major, standard GL ortho) so we do not
// depend on A1's Matrix4.makeOrthographic parameter convention. The renderer
// positions/orients this camera at the light each shadow pass and calls
// updateProjectionMatrix() defensively every frame, so user code may change
// left/right/top/bottom/near/far at any time.

import { Vector2 } from '../math/Vector2.js';
import { Matrix4 } from '../math/Matrix4.js';

export class LightShadow {
  constructor() {
    this.mapSize = new Vector2(512, 512);
    this.camera = new ShadowCamera();
    this.bias = 0;
    this.normalBias = 0;
    this.radius = 1;
  }

  updateMatrices() {
    // Placeholder for API parity; the renderer computes shadow matrices.
    this.camera.updateProjectionMatrix();
  }

  dispose() {
    // GPU shadow map resources live in the renderer; nothing to release here.
  }
}

class ShadowCamera {
  constructor() {
    this.left = -5;
    this.right = 5;
    this.top = 5;
    this.bottom = -5;
    this.near = 0.5;
    this.far = 500;
    this.projectionMatrix = new Matrix4();
    this.updateProjectionMatrix();
  }

  updateProjectionMatrix() {
    const { left, right, top, bottom, near, far } = this;
    const l = Math.min(left, right);
    const r = Math.max(left, right);
    const b = Math.min(bottom, top);
    const t = Math.max(bottom, top);
    const n = Math.max(near, 1e-6);
    const f = Math.max(far, n + 1e-6);

    const e = this.projectionMatrix.elements;
    e[0] = 2 / (r - l);
    e[1] = 0;
    e[2] = 0;
    e[3] = 0;
    e[4] = 0;
    e[5] = 2 / (t - b);
    e[6] = 0;
    e[7] = 0;
    e[8] = 0;
    e[9] = 0;
    e[10] = -2 / (f - n);
    e[11] = 0;
    e[12] = -(r + l) / (r - l);
    e[13] = -(t + b) / (t - b);
    e[14] = -(f + n) / (f - n);
    e[15] = 1;
    return this;
  }
}