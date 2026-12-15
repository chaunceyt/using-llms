// ---------------------------------------------------------------------------
// camera.js — interactive rig on top of OrbitControls.
//
// Slow automatic orbit by default; any drag / scroll / pinch pauses it and it
// resumes a few seconds after the last input. Touch works via OrbitControls'
// built-in one-finger orbit and two-finger dolly.
// ---------------------------------------------------------------------------

import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const RESUME_AFTER = 4.0;   // seconds of idle before auto-orbit resumes

export function createCameraRig(camera, dom, target) {
  const controls = new OrbitControls(camera, dom);
  controls.target.set(...target);
  controls.enableDamping = true;
  controls.dampingFactor = 0.06;
  controls.enablePan = false;
  controls.minDistance = 34;
  controls.maxDistance = 240;
  controls.minPolarAngle = 0.22;
  controls.maxPolarAngle = 1.42;      // never dip under the block
  controls.autoRotate = true;
  controls.autoRotateSpeed = 0.55;    // one slow revolution per ~2 min

  let idleFor = RESUME_AFTER;
  const pause = () => { controls.autoRotate = false; idleFor = 0; };
  controls.addEventListener('start', pause);
  dom.addEventListener('wheel', pause, { passive: true });

  return {
    controls,
    update(dt) {
      if (!controls.autoRotate) {
        idleFor += dt;
        if (idleFor >= RESUME_AFTER) controls.autoRotate = true;
      }
      controls.update();
    },
  };
}