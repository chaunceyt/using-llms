// Group — a plain Object3D used as a transform container for children.

import { Object3D } from './Object3D.js';

export class Group extends Object3D {
  constructor() {
    super();
    this.isGroup = true;
    this.type = 'Group';
  }
}