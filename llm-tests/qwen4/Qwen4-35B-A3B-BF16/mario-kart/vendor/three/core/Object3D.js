// Object3D — canonical Three.js-compatible scene graph node.
//
// Transform model (identical to Three.js):
//   - position / quaternion / scale are the authoritative local transform.
//   - rotation (Euler) is kept in two-way sync with quaternion by
//     core/rotationSync.js (setting rotation.y updates the quaternion and
//     vice versa, immediately).
//   - matrix = compose(position, quaternion, scale) via updateMatrix().
//   - matrixWorld = parent.matrixWorld * matrix, recomputed in
//     updateMatrixWorld(force) when matrixAutoUpdate is on or the node was
//     flagged (matrixWorldNeedsUpdate).
//
// lookAt matches Three.js: cameras and lights orient their -Z axis toward the
// target; every other object orients its +Z axis toward the target. Parent
// world rotation is compensated so the node faces the target in world space.

import { Vector3 } from '../math/Vector3.js';
import { Quaternion } from '../math/Quaternion.js';
import { Matrix4 } from '../math/Matrix4.js';
import { createSyncedRotationPair } from './rotationSync.js';

const _target = new Vector3();
const _position = new Vector3();
const _quaternion = new Quaternion();
const _scale = new Vector3();
const _lookMatrix = new Matrix4();
const _tmpMatrix = new Matrix4();

let _object3DIdCounter = 0;

export class Object3D {
  constructor() {
    this.isObject3D = true;
    this.type = 'Object3D';
    this.id = ++_object3DIdCounter;

    this.parent = null;
    this.children = [];

    this.up = new Vector3(0, 1, 0);
    this.position = new Vector3();
    this.scale = new Vector3(1, 1, 1);

    // Rotation <-> quaternion, kept in sync in both directions.
    const { rotation, quaternion } = createSyncedRotationPair();
    Object.defineProperty(this, 'rotation', {
      enumerable: true,
      configurable: true,
      get() { return rotation; },
      set(value) {
        if (value && value !== rotation) {
          rotation.set(value.x || 0, value.y || 0, value.z || 0, value.order);
        }
      },
    });
    Object.defineProperty(this, 'quaternion', {
      enumerable: true,
      configurable: true,
      get() { return quaternion; },
      set(value) {
        if (value && value !== quaternion) {
          quaternion.copy(value);
        }
      },
    });

    this.matrix = new Matrix4();
    this.matrixWorld = new Matrix4();
    this.matrixAutoUpdate = true;
    this.matrixWorldNeedsUpdate = true;

    this.name = '';
    this.userData = {};
    this.visible = true;
    this.renderOrder = 0;
    this.castShadow = false;
    this.receiveShadow = false;
    this.frustumCulled = true; // accepted for compatibility; culling is optional per contract
    this.layers = { mask: 1 }; // harmless stub, unused
  }

  add(...objects) {
    for (let i = 0; i < objects.length; i++) {
      const object = objects[i];
      if (object === undefined || object === null || object === this) continue;
      if (object.parent) object.parent.remove(object);
      object.parent = this;
      this.children.push(object);
    }
    return this;
  }

  remove(object) {
    const index = this.children.indexOf(object);
    if (index !== -1) {
      object.parent = null;
      this.children.splice(index, 1);
    }
    return this;
  }

  removeFromParent() {
    if (this.parent) this.parent.remove(this);
    return this;
  }

  clear() {
    for (let i = this.children.length - 1; i >= 0; i--) {
      this.children[i].parent = null;
    }
    this.children.length = 0;
    return this;
  }

  traverse(callback) {
    callback(this);
    const children = this.children;
    for (let i = 0; i < children.length; i++) {
      children[i].traverse(callback);
    }
  }

  traverseVisible(callback) {
    if (this.visible === false) return;
    callback(this);
    const children = this.children;
    for (let i = 0; i < children.length; i++) {
      children[i].traverseVisible(callback);
    }
  }

  /**
   * Orient this object toward a world-space point (x,y,z or Vector3).
   * Cameras/lights face -Z toward the target; other objects face +Z.
   */
  lookAt(x, y, z) {
    if (x !== null && x !== undefined && x.isVector3) {
      _target.copy(x);
    } else {
      _target.set(x, y, z);
    }

    this.updateWorldMatrix(true, false);
    _position.setFromMatrixPosition(this.matrixWorld);

    if (this.isCamera || this.isLight) {
      // Camera/light convention: -Z points at the target.
      _lookMatrix.lookAt(_position, _target, this.up);
    } else {
      // Object convention: +Z points at the target (Three.js swaps eye/target).
      _lookMatrix.lookAt(_target, _position, this.up);
    }
    this.quaternion.setFromRotationMatrix(_lookMatrix);

    if (this.parent) {
      // Compensate for the parent's world rotation so the result faces the
      // target in world space (matches Three.js Object3D.lookAt).
      this.parent.getWorldQuaternion(_quaternion);
      this.quaternion.premultiply(_quaternion.invert());
    }
  }

  updateMatrix() {
    this.matrix.compose(this.position, this.quaternion, this.scale);
    return this;
  }

  updateMatrixWorld(force) {
    if (this.matrixAutoUpdate) this.updateMatrix();

    if (this.matrixWorldNeedsUpdate || force) {
      if (this.parent === null) {
        this.matrixWorld.copy(this.matrix);
      } else {
        this.matrixWorld.multiplyMatrices(this.parent.matrixWorld, this.matrix);
      }
      this.matrixWorldNeedsUpdate = false;
      force = true;
    }

    const children = this.children;
    for (let i = 0; i < children.length; i++) {
      children[i].updateMatrixWorld(force);
    }
  }

  updateWorldMatrix(updateParents, updateChildren) {
    const parent = this.parent;
    if (updateParents === true && parent !== null) {
      parent.updateWorldMatrix(true, false);
    }

    if (this.matrixAutoUpdate) this.updateMatrix();

    if (parent === null) {
      this.matrixWorld.copy(this.matrix);
    } else {
      this.matrixWorld.multiplyMatrices(parent.matrixWorld, this.matrix);
    }
    this.matrixWorldNeedsUpdate = false;

    if (updateChildren === true) {
      const children = this.children;
      for (let i = 0; i < children.length; i++) {
        children[i].updateWorldMatrix(false, true);
      }
    }
  }

  getWorldPosition(target) {
    this.updateWorldMatrix(true, false);
    return target.setFromMatrixPosition(this.matrixWorld);
  }

  getWorldQuaternion(target) {
    this.updateWorldMatrix(true, false);
    this.matrixWorld.decompose(_position, target, _scale);
    return target;
  }

  getWorldScale(target) {
    this.updateWorldMatrix(true, false);
    this.matrixWorld.decompose(_position, _quaternion, target);
    return target;
  }

  localToWorld(vector) {
    this.updateWorldMatrix(true, false);
    return vector.applyMatrix4(this.matrixWorld);
  }

  worldToLocal(vector) {
    this.updateWorldMatrix(true, false);
    return vector.applyMatrix4(_tmpMatrix.copy(this.matrixWorld).invert());
  }

  // Convenience rotations (world-axis pre-multiplication, Three.js semantics).
  rotateOnWorldAxis(axis, angle) {
    _quaternion.setFromAxisAngle(axis, angle);
    this.quaternion.premultiply(_quaternion);
    return this;
  }

  rotateX(angle) {
    _quaternion.setFromAxisAngle(AXIS_X, angle);
    this.quaternion.multiply(_quaternion);
    return this;
  }

  rotateY(angle) {
    _quaternion.setFromAxisAngle(AXIS_Y, angle);
    this.quaternion.multiply(_quaternion);
    return this;
  }

  rotateZ(angle) {
    _quaternion.setFromAxisAngle(AXIS_Z, angle);
    this.quaternion.multiply(_quaternion);
    return this;
  }

  toJSON() {
    // Minimal serialization; the game never serializes the scene graph.
    return {
      name: this.name,
      type: this.type,
      position: this.position.toArray(),
      rotation: this.rotation.toArray(),
      scale: this.scale.toArray(),
    };
  }
}

const AXIS_X = new Vector3(1, 0, 0);
const AXIS_Y = new Vector3(0, 1, 0);
const AXIS_Z = new Vector3(0, 0, 1);