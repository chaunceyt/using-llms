// Mesh — a geometry + material pair placed in the scene graph.
// Single material only (material arrays are not part of the contract subset).

import { Object3D } from './Object3D.js';

export class Mesh extends Object3D {
  constructor(geometry = null, material = null) {
    super();
    this.isMesh = true;
    this.type = 'Mesh';
    this.geometry = geometry;
    this.material = material;
  }
}