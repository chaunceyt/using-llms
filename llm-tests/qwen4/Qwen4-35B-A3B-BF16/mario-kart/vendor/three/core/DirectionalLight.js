// DirectionalLight — sun-like light. Light direction = light world position
// -> light.target world position (i.e. the shader receives the normalized
// direction TO the light).
//
// `target` is a light-owned Object3D at the origin, exactly like Three.js:
// to move where the light points, add `light.target` to the scene and move
// it (the renderer updates an unparented target's matrix from its position
// each frame, so a moved-but-unparented target also works).
//
// Shadows: `castShadow = true` + `renderer.shadowMap.enabled = true` enables
// the orthographic shadow pass configured by `shadow` (see LightShadow).

import { Light } from './Light.js';
import { Object3D } from './Object3D.js';
import { LightShadow } from './LightShadow.js';

export class DirectionalLight extends Light {
  constructor(color = 0xffffff, intensity = 1) {
    super(color, intensity);
    this.isDirectionalLight = true;
    this.type = 'DirectionalLight';

    this.position.set(0, 1, 0);
    this.target = new Object3D();
    this.castShadow = false;
    this.shadow = new LightShadow();
  }
}