// Sprite — a camera-facing quad rendered in the transparent pass.
// The renderer billboards it in the vertex shader (camera right/up in world
// space); `scale` determines on-screen size and `center` (default 0.5, 0.5)
// picks the anchor point within the quad, matching Three.js.

import { Object3D } from './Object3D.js';
import { Vector2 } from '../math/Vector2.js';

export class Sprite extends Object3D {
  constructor(material = null) {
    super();
    this.isSprite = true;
    this.type = 'Sprite';
    this.material = material;
    this.center = new Vector2(0.5, 0.5);
  }
}