// rotationSync — two-way rotation (Euler) <-> quaternion synchronization for Object3D.
//
// A1's Euler/Quaternion store components in private `_x/_y/_z(/_w)` fields and
// their mutating methods write those fields directly, so component-level change
// callbacks never fire. To get Three.js semantics ("setting rotation.y updates
// the quaternion and vice versa") we subclass both classes and override every
// mutating entry point: field accessors AND methods. Each override runs the
// parent implementation first, then syncs the partner object exactly once.
//
// Re-entrancy is prevented with a `_syncing` flag on each side: while object A
// is syncing B, B's own sync attempt is skipped (A is already the source of
// truth for that update). Round-trips (euler -> quaternion -> euler) may drift
// by ~1e-16 due to asin/atan2, which is harmless and matches Three.js behavior.

import { Euler } from '../math/Euler.js';
import { Quaternion } from '../math/Quaternion.js';

class SyncedEuler extends Euler {
  constructor(quaternion) {
    super(0, 0, 0, 'XYZ');
    // Back-reference to the paired quaternion (set by createSyncedPair).
    this._linkedQuaternion = null;
  }

  _sync() {
    const q = this._linkedQuaternion;
    if (!q || q._syncing) return;
    q._syncing = true;
    try {
      q.setFromEuler(this);
    } finally {
      q._syncing = false;
    }
  }

  get x() { return this._x; }
  set x(v) { this._x = v; this._sync(); }

  get y() { return this._y; }
  set y(v) { this._y = v; this._sync(); }

  get z() { return this._z; }
  set z(v) { this._z = v; this._sync(); }

  get order() { return this._order; }
  set order(v) { this.set(this._x, this._y, this._z, v); }

  set(x, y, z, order = this._order) {
    super.set(x, y, z, order);
    this._sync();
    return this;
  }

  copy(euler) {
    super.copy(euler);
    this._sync();
    return this;
  }

  setFromQuaternion(q, order = this._order) {
    super.setFromQuaternion(q, order);
    this._sync();
    return this;
  }

  setFromRotationMatrix(m, order = this._order) {
    super.setFromRotationMatrix(m, order);
    this._sync();
    return this;
  }

  setFromEuler(euler) {
    super.setFromEuler(euler);
    this._sync();
    return this;
  }

  rotateX(angle) {
    super.rotateX(angle);
    this._sync();
    return this;
  }

  rotateY(angle) {
    super.rotateY(angle);
    this._sync();
    return this;
  }

  rotateZ(angle) {
    super.rotateZ(angle);
    this._sync();
    return this;
  }

  reorder(newOrder) {
    super.reorder(newOrder);
    this._sync();
    return this;
  }

  fromArray(array, offset = 0) {
    super.fromArray(array, offset);
    this._sync();
    return this;
  }
}

class SyncedQuaternion extends Quaternion {
  constructor() {
    super(0, 0, 0, 1);
    this._syncing = false;
    // Back-reference to the paired euler (set by createSyncedPair).
    this._linkedEuler = null;
  }

  _sync() {
    const e = this._linkedEuler;
    if (!e || e._syncing || this._syncing) return;
    this._syncing = true;
    try {
      e.setFromQuaternion(this, e.order);
    } finally {
      this._syncing = false;
    }
  }

  get x() { return this._x; }
  set x(v) { this._x = v; this._sync(); }

  get y() { return this._y; }
  set y(v) { this._y = v; this._sync(); }

  get z() { return this._z; }
  set z(v) { this._z = v; this._sync(); }

  get w() { return this._w; }
  set w(v) { this._w = v; this._sync(); }

  set(x, y, z, w) {
    super.set(x, y, z, w);
    this._sync();
    return this;
  }

  copy(q) {
    super.copy(q);
    this._sync();
    return this;
  }

  identity() {
    super.identity();
    this._sync();
    return this;
  }

  setFromEuler(euler, update = true) {
    super.setFromEuler(euler, update);
    this._sync();
    return this;
  }

  setFromAxisAngle(axis, angle) {
    super.setFromAxisAngle(axis, angle);
    this._sync();
    return this;
  }

  setFromRotationMatrix(m) {
    super.setFromRotationMatrix(m);
    this._sync();
    return this;
  }

  setFromUnitVectors(vFrom, vTo) {
    super.setFromUnitVectors(vFrom, vTo);
    this._sync();
    return this;
  }

  multiply(q) {
    super.multiply(q);
    this._sync();
    return this;
  }

  premultiply(q) {
    super.premultiply(q);
    this._sync();
    return this;
  }

  multiplyQuaternions(a, b) {
    super.multiplyQuaternions(a, b);
    this._sync();
    return this;
  }

  slerp(qb, t) {
    super.slerp(qb, t);
    this._sync();
    return this;
  }

  slerpQuaternions(qa, qb, t) {
    super.slerpQuaternions(qa, qb, t);
    this._sync();
    return this;
  }

  rotateTowards(q, step) {
    super.rotateTowards(q, step);
    this._sync();
    return this;
  }

  invert() {
    super.invert();
    this._sync();
    return this;
  }

  conjugate() {
    super.conjugate();
    this._sync();
    return this;
  }

  normalize() {
    super.normalize();
    this._sync();
    return this;
  }

  fromArray(array, offset = 0) {
    super.fromArray(array, offset);
    this._sync();
    return this;
  }
}

/**
 * Create a linked (Euler, Quaternion) pair that stay in sync in both
 * directions. The quaternion is the authoritative rotation used for matrix
 * composition; the euler mirrors it for convenience.
 * @returns {{ rotation: Euler, quaternion: Quaternion }}
 */
export function createSyncedRotationPair() {
  const quaternion = new SyncedQuaternion();
  const rotation = new SyncedEuler(quaternion);
  quaternion._linkedEuler = rotation;
  rotation._linkedQuaternion = quaternion;
  // Seed a consistent identity state (no sync needed — both already identity).
  return { rotation, quaternion };
}