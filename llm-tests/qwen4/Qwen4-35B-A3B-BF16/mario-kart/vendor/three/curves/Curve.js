// Curve — base class for 3D curves (Three.js-compatible subset).
//
// Parameter t is the raw curve parameter in [0, 1]; getPoint(t) evaluates the
// curve. Arc-length parameterization is handled via getLengths()/getUtoTmapping
// so that getPointAt(u)/getTangentAt(u) advance at uniform speed.

export class Curve {
  constructor() {
    this.type = 'Curve';
    this.arcLengthDivisions = 200;
    this.needsUpdate = true;
    this.cacheArcLengths = null;
    // Subclasses with a closed seam (e.g. CatmullRomCurve3 closed) set this;
    // it switches tangent estimation to wrap-around central differences.
    this.closed = false;
  }

  // Subclasses must implement: getPoint(t, optionalTarget).
  getPoint(/* t, optionalTarget */) {
    throw new Error('THREE.Curve: .getPoint() not implemented.');
  }

  // Base tangent: central differences of getPoint. Closed curves wrap the
  // difference window across the seam; open curves clamp it to [0, 1].
  getTangent(t, optionalTarget) {
    const point = this.getPoint(t);
    const tangent = optionalTarget || new point.constructor();

    const h = 1e-4;
    let t0 = t - h;
    let t1 = t + h;

    if (this.closed) {
      t0 = ((t0 % 1) + 1) % 1;
      t1 = ((t1 % 1) + 1) % 1;
    } else {
      if (t0 < 0) t0 = 0;
      if (t1 > 1) t1 = 1;
    }

    const start = this.getPoint(t0);
    const end = this.getPoint(t1);

    tangent.copy(end).sub(start).normalize();
    return tangent;
  }

  getTangentAt(u, optionalTarget) {
    const t = this.getUtoTmapping(u);
    return this.getTangent(t, optionalTarget);
  }

  // Cached arc-length table: lengths[i] = distance along the curve at
  // t = i / arcLengthDivisions. Invalidated by setting needsUpdate.
  getLengths(divisions = this.arcLengthDivisions) {
    if (this.cacheArcLengths !== null &&
        this.cacheArcLengths.length === divisions + 1 &&
        this.needsUpdate === false) {
      return this.cacheArcLengths;
    }

    const cacheLengths = [];
    let current;
    let last = this.getPoint(0);
    let sum = 0;
    cacheLengths.push(0);

    for (let i = 1; i <= divisions; i++) {
      current = this.getPoint(i / divisions);
      sum += current.distanceTo(last);
      cacheLengths.push(sum);
      last = current;
    }

    this.cacheArcLengths = cacheLengths;
    this.needsUpdate = false;
    return cacheLengths;
  }

  updateArcLengths() {
    this.needsUpdate = true;
    this.getLengths();
  }

  getLength() {
    const lengths = this.getLengths();
    return lengths[lengths.length - 1];
  }

  // Maps uniform arc-length u in [0, 1] back to the raw curve parameter t
  // via binary search + linear interpolation over the arc-length table.
  getUtoTmapping(u, distance) {
    const arcLengths = this.getLengths();
    const total = arcLengths[arcLengths.length - 1];
    const targetArcLength = (distance !== undefined) ? distance : u * total;
    const il = arcLengths.length - 1; // number of divisions

    if (targetArcLength <= 0) return 0;
    if (targetArcLength >= total) return 1;

    let low = 0;
    let high = il;
    let comparison;

    while (low <= high) {
      const i = Math.floor(low + (high - low) / 2);
      comparison = arcLengths[i] - targetArcLength;
      if (comparison < 0) {
        low = i + 1;
      } else if (comparison > 0) {
        high = i - 1;
      } else {
        return il > 0 ? i / il : 0;
      }
    }

    // Now arcLengths[high] < target < arcLengths[high + 1].
    const lengthBefore = arcLengths[high];
    const lengthAfter = arcLengths[high + 1];
    const segmentFraction = (targetArcLength - lengthBefore) / (lengthAfter - lengthBefore);
    return (high + segmentFraction) / il;
  }

  getPointAt(u, optionalTarget) {
    const t = this.getUtoTmapping(u);
    return this.getPoint(t, optionalTarget);
  }

  getPoints(divisions = 5) {
    const points = [];
    for (let d = 0; d <= divisions; d++) {
      points.push(this.getPoint(d / divisions));
    }
    return points;
  }

  getSpacedPoints(divisions = 5) {
    const points = [];
    for (let d = 0; d <= divisions; d++) {
      points.push(this.getPointAt(d / divisions));
    }
    return points;
  }

  equals(curve) {
    return curve === this;
  }

  clone() {
    return new this.constructor().copy(this);
  }

  copy(curve) {
    this.arcLengthDivisions = curve.arcLengthDivisions;
    return this;
  }

  toJSON() {
    return {
      metadata: { version: 4.5, type: 'Curve', generator: 'Curve.toJSON' },
    };
  }
}

Curve.prototype.constructor = Curve;