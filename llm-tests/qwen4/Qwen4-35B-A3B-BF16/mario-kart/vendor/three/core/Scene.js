// Scene — root of the scene graph. Carries the background (Color | Texture |
// null) and optional fog (Fog | FogExp2 | null) consumed by the renderer.
//
// Background semantics (per CONTRACT.md §2.5):
//   - Color  -> used as the framebuffer clear color.
//   - Texture -> ignored by the renderer (sky domes are scene meshes); the
//     previous clear color is kept.
//   - null   -> clears to black (or transparent black if the renderer was
//     created with alpha: true).

import { Object3D } from './Object3D.js';

export class Scene extends Object3D {
  constructor() {
    super();
    this.isScene = true;
    this.type = 'Scene';
    this.background = null;
    this.fog = null;
    this.environment = null; // accepted for compatibility; unused
  }
}