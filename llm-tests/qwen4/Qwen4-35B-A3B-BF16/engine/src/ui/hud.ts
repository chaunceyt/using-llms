// Top HUD: live stats, firing-order strip, and the 8-cylinder stroke
// schematic (each cell is a mini bore with a piston bar that tracks the
// real kinematic position, color-coded by stroke).

import { SPEC, STROKE_COLOR, STROKE_LABEL_KO, cylinderById } from '../core/spec.ts';
import type { Stroke } from '../core/kinematics.ts';

export interface HudCylinderFrame {
  id: number;
  stroke: Stroke;
  fromTdc: number; // cm below TDC
  velMs: number; // m/s (signed, + = descending)
}

export interface HudFrame {
  rpm: number;
  crankDeg: number; // 0..720 cycle angle
  camDeg: number; // 0..360
  firingCyl: number;
  fps: number;
  focusCyl: number | null;
  cylinders: HudCylinderFrame[];
}

function el<K extends keyof HTMLElementTagNameMap>(tag: K, cls?: string): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  return e;
}

export class Hud {
  private rpmV!: HTMLElement;
  private thetaV!: HTMLElement;
  private camV!: HTMLElement;
  private fireV!: HTMLElement;
  private fpsV!: HTMLElement;
  private orderEls: HTMLElement[] = [];
  private cells: { root: HTMLElement; pip: HTMLElement; st: HTMLElement; cid: HTMLElement }[] = [];
  private pistonLine!: HTMLElement;

  constructor(root: HTMLElement) {
    const chips = el('div', 'hud-chips');
    const mkStat = (label: string): HTMLElement => {
      const s = el('div', 'hud-stat');
      const k = el('span', 'k');
      k.textContent = label;
      const v = el('span', 'v');
      v.textContent = '–';
      s.append(k, v);
      chips.append(s);
      return v;
    };
    this.rpmV = mkStat('RPM');
    this.thetaV = mkStat('크랭크 θ');
    this.camV = mkStat('캠각');
    this.fireV = mkStat('발화 실린더');
    this.fpsV = mkStat('FPS');

    const order = el('div', 'hud-order');
    const lbl = el('span');
    lbl.textContent = '발화순서';
    order.append(lbl);
    SPEC.firingOrder.forEach((id, i) => {
      if (i > 0) {
        const arrow = el('span');
        arrow.textContent = '→';
        arrow.style.opacity = '0.5';
        order.append(arrow);
      }
      const o = el('span', 'ord');
      o.textContent = String(id);
      order.append(o);
      this.orderEls.push(o);
    });

    const cyls = el('div', 'hud-cyls');
    for (let id = 1; id <= 8; id++) {
      const cell = el('div', 'cyl-cell');
      const cid = el('span', 'cid');
      cid.textContent = String(id);
      const tube = el('div', 'tube');
      const pip = el('div', 'pip');
      tube.append(pip);
      const st = el('span', 'st');
      st.textContent = '–';
      cell.append(cid, tube, st);
      cyls.append(cell);
      this.cells.push({ root: cell, pip, st, cid });
    }

    this.pistonLine = el('div', 'hud-piston-line');
    this.pistonLine.textContent = '–';

    root.append(chips, order, cyls, this.pistonLine);
  }

  update(f: HudFrame): void {
    this.rpmV.textContent = String(Math.round(f.rpm));
    this.thetaV.textContent = `${f.crankDeg.toFixed(0)}°`;
    this.camV.textContent = `${f.camDeg.toFixed(0)}°`;
    this.fireV.textContent = `#${f.firingCyl}`;
    this.fpsV.textContent = String(Math.round(f.fps));

    for (const o of this.orderEls) o.classList.remove('fire');
    const ordIdx = SPEC.firingOrder.indexOf(f.firingCyl);
    if (ordIdx >= 0) this.orderEls[ordIdx].classList.add('fire');

    for (const cf of f.cylinders) {
      const cell = this.cells[cf.id - 1];
      const color = STROKE_COLOR[cf.stroke];
      cell.root.style.setProperty('--c', color);
      cell.root.classList.toggle('focus', f.focusCyl === cf.id);
      cell.st.textContent = STROKE_LABEL_KO[cf.stroke];
      const travel = 2 * SPEC.crankRadius;
      const frac = 1 - cf.fromTdc / travel; // 1 at TDC (top)
      cell.pip.style.bottom = `${(frac * 100).toFixed(1)}%`;
      cell.pip.style.transform = 'translateY(50%)';
    }

    const pid = f.focusCyl ?? f.firingCyl;
    const pc = f.cylinders.find((c) => c.id === pid)!;
    const cyl = cylinderById(pid);
    this.pistonLine.textContent =
      `#${pid} (${cyl.bank === 'L' ? '좌' : '우'}뱅크) 피스톤 — TDC에서 ` +
      `${pc.fromTdc.toFixed(2)} cm · ${Math.abs(pc.velMs).toFixed(2)} m/s ` +
      `${pc.velMs >= 0 ? '하행' : '상행'}`;
  }
}