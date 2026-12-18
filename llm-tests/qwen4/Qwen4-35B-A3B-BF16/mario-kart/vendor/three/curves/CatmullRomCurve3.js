// CatmullRomCurve3 — Catmull-Rom spline through a list of Vector3 points.
//
// curveType:
//   'centripetal' (default) — knot spacing |Δp|^0.5; the Three.js default.
//   'chordal'               — knot spacing |Δp|^1.
//   'catmullrom'            — uniform spacing; tangents scaled by `tension`
//                             (0.5 = standard Catmull-Rom, Cardinal spline).
//
// centripetal/chordal use the Barry–Goldman pyramidal recursion (exact cubic
// interpolation with non-uniform knots). Closed curves index points cyclically
// so getPoint(1) === getPoint(0) and the spline is C1 across the seam.

import { Vector3 } from '../math/Vector3.js';
import { Curve } from './Curve.js';

// Module-level temporaries (getPoint/getTangent are hot; avoid per-call allocs
// beyond the caller-provided target).
const _a1 = new Vector3();
const _a2 = new Vector3();
const _a3 = new Vector3();
const _b1 = new Vector3();
const _b2 = new Vector3();
const _extrapFront = new Vector3();
const _extrapBack = new Vector3();
const _tanStart = new Vector3();
const _tanEnd = new Vector3();

const EPS = 1e-6;

export class CatmullRomCurve3 extends Curve {
  constructor(points = [], closed = false, curveType = 'centripetal', tension = 0.5) {
    super();
    this.type = 'CatmullRomCurve3';
    this.points = points;
    this.closed = closed;
    this.curveType = curveType;
    this.tension = tension;
  }

  getPoint(t, optionalTarget = new Vector3()) {
    const point = optionalTarget;
    const points = this.points;
    const l = points.length;

    if (l < 2) {
      throw new Error('THREE.CatmullRomCurve3: requires at least 2 points.');
    }

    if (this.closed) {
      t = t - Math.floor(t); // periodic in t
    } else {
      t = Math.max(0, Math.min(1, t));
    }

    const p = (l - (this.closed ? 0 : 1)) * t;
    let intPoint = Math.floor(p);
    let weight = p - intPoint;

    if (!this.closed && intPoint > l - 2) {
      // t === 1 exactly (or float overshoot): land on the last point.
      intPoint = l - 2;
      weight = 1;
    }

    let p0, p1, p2, p3;

    if (this.closed) {
      p0 = points[(((intPoint - 1) % l) + l) % l];
      p1 = points[intPoint % l];
      p2 = points[(intPoint + 1) % l];
      p3 = points[(intPoint + 2) % l];
    } else {
      p1 = points[intPoint];
      p2 = points[intPoint + 1];
      if (intPoint > 0) {
        p0 = points[intPoint - 1];
      } else {
        // Mirror-extrapolate a phantom point before the first control point.
        p0 = _extrapFront.copy(points[0]).multiplyScalar(2).sub(points[1]);
      }
      if (intPoint + 2 < l) {
        p3 = points[intPoint + 2];
      } else {
        // Mirror-extrapolate a phantom point after the last control point.
        p3 = _extrapBack.copy(points[l - 1]).multiplyScalar(2).sub(points[l - 2]);
      }
    }

    if (this.curveType === 'centripetal' || this.curveType === 'chordal') {
      const alpha = this.curveType === 'chordal' ? 1 : 0.5;
      let d01 = Math.pow(p0.distanceTo(p1), alpha);
      let d12 = Math.pow(p1.distanceTo(p2), alpha);
      let d23 = Math.pow(p2.distanceTo(p3), alpha);

      // Guard against repeated control points (zero-length knot intervals).
      if (d12 <= EPS) d12 = EPS;
      if (d01 <= EPS) d01 = d12;
      if (d23 <= EPS) d23 = d12;

      // Knots: T0 = 0, T1 = d01, T2 = d01 + d12, T3 = d01 + d12 + d23.
      // Curve time for weight w in [0, 1]: tau = T1 + w * d12.
      const tau1 = d01;
      const tau2 = d01 + d12;
      const tau3 = tau2 + d23;
      const tau = tau1 + weight * d12;

      // Barry–Goldman pyramidal recursion.
      _a1.lerpVectors(p0, p1, tau / tau1);
      _a2.lerpVectors(p1, p2, weight);
      _a3.lerpVectors(p2, p3, (tau - tau2) / d23);
      _b1.lerpVectors(_a1, _a2, tau / tau2);
      _b2.lerpVectors(_a2, _a3, (tau - tau1) / (tau3 - tau1));
      point.lerpVectors(_b1, _b2, weight);
    } else {
      // 'catmullrom': uniform Cardinal spline. Tangent at each interior
      // control point is tension * (next - prev); tension 0.5 gives the
      // standard Catmull-Rom spline.
      const u = weight;
      const u2 = u * u;
      const u3 = u2 * u;
      const h00 = 2 * u3 - 3 * u2 + 1;
      const h10 = u3 - 2 * u2 + u;
      const h01 = -2 * u3 + 3 * u2;
      const h11 = u3 - u2;
      const k = this.tension;

      point.set(
        h00 * p1.x + h10 * k * (p2.x - p0.x) + h01 * p2.x + h11 * k * (p3.x - p1.x),
        h00 * p1.y + h10 * k * (p2.y - p0.y) + h01 * p2.y + h11 * k * (p3.y - p1.y),
        h00 * p1.z + h10 * k * (p2.z - p0.z) + h01 * p2.z + h11 * k * (p3.z - p1.z),
      );
    }

    return point;
  }

  // Allocation-free central-difference tangent (see Curve.getTangent).
  getTangent(t, optionalTarget) {
    const tangent = optionalTarget || new Vector3();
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

    this.getPoint(t0, _tanStart);
    this.getPoint(t1, _tanEnd);
    tangent.copy(_tanEnd).sub(_tanStart).normalize();
    return tangent;
  }

  copy(curve) {
    super.copy(curve);
    this.points = [];
    for (let i = 0; i < curve.points.length; i++) {
      this.points.push(curve.points[i].clone());
    }
    this.closed = curve.closed;
    this.curveType = curve.curveType;
    this.tension = curve.tension;
    return this;
  }

  toJSON() {
    const data = super.toJSON();
    data.points = this.points.map((p) => p.toArray());
    data.closed = this.closed;
    data.curveType = this.curveType;
    data.tension = this.tension;
    return data;
  }
}