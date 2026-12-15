// ---------------------------------------------------------------------------
// main.js — browser entry: renderer, night lighting, post-processing and the
// animation loop. Everything geometric comes from scene.js; everything moving
// comes from animate.js via parts.update(t).
// ---------------------------------------------------------------------------

import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { buildScene } from './scene.js';
import { createCameraRig } from './camera.js';
import { LOOP, PALETTE, LEVELS, STREET } from './layout.js';

const canvas = document.getElementById('app');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.12;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;

const { scene, parts } = buildScene();
scene.background = new THREE.Color(PALETTE.bg);
scene.fog = new THREE.FogExp2(PALETTE.fog, 0.0026);

// --- environment reflections (subtle, keeps metals/glass from going dead) ---
const pmrem = new THREE.PMREMGenerator(renderer);
scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.06).texture;
scene.environmentIntensity = 0.16;

// --- camera + rig -------------------------------------------------------------
const camera = new THREE.PerspectiveCamera(42, window.innerWidth / window.innerHeight, 0.5, 900);
camera.position.set(78, 58, 78);
const rig = createCameraRig(camera, canvas, [0, -11, 0]);

// --- lighting: warm street world vs cold sub-surface world -------------------
scene.add(new THREE.HemisphereLight(0x2a3550, 0x140f0a, 0.55));

const moon = new THREE.DirectionalLight(0x9fb6ff, 0.5);
moon.position.set(-60, 120, 40);
moon.castShadow = true;
moon.shadow.mapSize.set(2048, 2048);
moon.shadow.camera.left = -70; moon.shadow.camera.right = 70;
moon.shadow.camera.top = 70; moon.shadow.camera.bottom = -70;
moon.shadow.camera.far = 320;
moon.shadow.bias = -0.0006;
scene.add(moon);

// sodium street lamps on the sidewalk anchors
for (let i = 0; i < parts.lampAnchors.length; i += 2) {
  const p = parts.lampAnchors[i];
  const l = new THREE.PointLight(PALETTE.sodium, 26, 34, 1.9);
  l.position.copy(p);
  scene.add(l);
}
// shop-front wash: a few warm/pink pools along the building line
for (let i = 0; i < 4; i++) {
  const l = new THREE.PointLight(i % 2 ? PALETTE.neonPink : PALETTE.neonAmber, 14, 26, 1.8);
  l.position.set(-30 + i * 20, 3.2, -STREET.roadHalf - 4.5);
  scene.add(l);
}

// cold station light: concourse strip + platform + tunnel mouths
const concourse = new THREE.PointLight(PALETTE.stationWhite, 60, 40, 1.7);
concourse.position.set(-6, LEVELS.concourseCeil - 1.5, -6);
scene.add(concourse);
const platform = new THREE.PointLight(PALETTE.stationCool, 55, 38, 1.7);
platform.position.set(4, LEVELS.platformCeil - 1.5, -6);
scene.add(platform);
const westMouth = new THREE.PointLight(PALETTE.stationCool, 30, 26, 1.8);
westMouth.position.set(-36, LEVELS.platformFloor + 2, -2);
scene.add(westMouth);
const line2Glow = new THREE.PointLight(PALETTE.stationCool, 22, 22, 1.8);
line2Glow.position.set(12, LEVELS.line2Center + 1.5, 26);
scene.add(line2Glow);

// --- post: bloom for every emissive, then tone-map out ------------------------
const composer = new EffectComposer(renderer);
composer.addPass(new RenderPass(scene, camera));
const bloom = new UnrealBloomPass(
  new THREE.Vector2(window.innerWidth, window.innerHeight), 0.62, 0.42, 0.80);
composer.addPass(bloom);
composer.addPass(new OutputPass());

// shadows: only the big static masses cast/receive, keeps the frame cheap
scene.traverse((o) => {
  if (o.isMesh || o.isInstancedMesh) {
    const n = (o.parent && o.parent.name) || '';
    const cast = n === 'buildings' || n === 'earth' || n === 'street';
    o.castShadow = cast;
    o.receiveShadow = cast || n === 'underground' || n === 'props';
  }
});

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
  composer.setSize(window.innerWidth, window.innerHeight);
});

// --- loop ----------------------------------------------------------------------
const clock = new THREE.Clock();
let t = 0;
renderer.setAnimationLoop(() => {
  const dt = Math.min(clock.getDelta(), 0.1);
  t = (t + dt) % LOOP;
  parts.update(t);
  rig.update(dt);
  composer.render();
});

document.getElementById('loading').classList.add('done');
setTimeout(() => document.getElementById('hint').classList.add('fade'), 9000);