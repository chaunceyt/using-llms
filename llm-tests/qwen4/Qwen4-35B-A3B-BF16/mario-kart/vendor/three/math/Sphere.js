// Sphere — bounding sphere (center + radius).

import { Vector3 } from './Vector3.js';

export class Sphere {
  constructor(center, radius = -1) {
    this.center = center ? center.clone() : new Vector3();
    this.radius = radius;
  }

  set(center, radius) {
    this.center.copy(center);
    this.radius = radius;
    return this;
  }

  copy(sphere) {
    this.center.copy(sphere.center);
    this.radius = sphere.radius;
    return this;
  }

  clone() {
    return new Sphere(this.center, this.radius);
  }

  isEmpty() {
    return this.radius < 0;
  }

  makeEmpty() {
    this.center.set(0, 0, 0);
    this.radius = -1;
    return this;
  }

  containsPoint(point, tolerance = 0) {
    return point.distanceToSquared(this.center) <= (this.radius + tolerance) * (this.radius + tolerance);
  }

  distanceToPoint(point) {
    return point.distanceTo(this.center) - this.radius;
  }

  intersectsSphere(sphere) {
    const radiusSum = this.radius + sphere.radius;
    return sphere.center.distanceToSquared(this.center) <= radiusSum * radiusSum;
  }
}