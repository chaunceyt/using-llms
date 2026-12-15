// App entry: renderer + IBL lighting, engine assembly, camera rig, Korean UI
// wiring, HUD refresh, synthesized audio, and PNG/WebM capture.
//
// Frame loop: EngineState integrates the crank angle in fixed 1/240 s steps
// (frame-rate independent); every visual is then a pure function of θ.

import * as THREE from 'three';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { EngineState } from './core/EngineState.ts';
import {
  CYLINDERS,
  SPEC,
  STROKE_COLOR,
  STROKE_LABEL_KO,
  cylinderById,
  displacementCc,
} from './core/spec.ts';
import {
  cycleAngle,
  pistonState,
  pistonVelocityMs,
  strokeOf,
  valveLiftFractions,
} from './core/kinematics.ts';
import { EngineAssembly, type VisibilityKey } from './engine/EngineAssembly.ts';
import { CameraRig, firingCylinderAt, type CameraPresetName } from './engine/CameraRig.ts';
import { EngineAudio } from './audio/EngineAudio.ts';
import { Hud } from './ui/hud.ts';

// ---------------------------------------------------------------- DOM utils

const $ = <T extends HTMLElement = HTMLElement>(sel: string): T =>
  document.querySelector(sel) as T;

let toastTimer = 0;
function toast(msg: string, ms = 2800): void {
  const t = $('#toast');
  t.textContent = msg;
  t.classList.remove('hidden');
  window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => t.classList.add('hidden'), ms);
}

function downloadBlob(blob: Blob, name: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = name;
  a.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 5000);
}

// ------------------------------------------------------------------- scene

const viewport = $('#viewport');
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(viewport.clientWidth, viewport.clientHeight);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;
renderer.localClippingEnabled = true; // section view
viewport.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0c1016);

// image-based lighting from a procedural room (no external assets)
const pmrem = new THREE.PMREMGenerator(renderer);
scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
scene.environmentIntensity = 0.5;
pmrem.dispose();

const key = new THREE.DirectionalLight(0xffffff, 2.3);
key.position.set(46, 64, -34);
key.castShadow = true;
key.shadow.mapSize.set(2048, 2048);
key.shadow.camera.left = -60;
key.shadow.camera.right = 60;
key.shadow.camera.top = 60;
key.shadow.camera.bottom = -60;
key.shadow.camera.near = 10;
key.shadow.camera.far = 220;
key.shadow.bias = -0.0004;
scene.add(key);

const fill = new THREE.DirectionalLight(0xbfd4ff, 0.5);
fill.position.set(-52, 18, 44);
scene.add(fill);

const rim = new THREE.DirectionalLight(0xffd9b0, 0.35);
rim.position.set(12, 24, 62);
scene.add(rim);

// ------------------------------------------------------------- simulation

const state = new EngineState();
const assembly = new EngineAssembly();
scene.add(assembly.root);
const rig = new CameraRig(renderer.domElement, viewport.clientWidth / viewport.clientHeight);
const audio = new EngineAudio();
const hud = new Hud($('#hud-top'));

$('#spec-displacement').textContent = `${displacementCc().toFixed(0)} cc`;

const ro = new ResizeObserver(() => {
  const w = viewport.clientWidth;
  const h = viewport.clientHeight;
  if (w === 0 || h === 0) return;
  renderer.setSize(w, h);
  rig.resize(w / h);
});
ro.observe(viewport);

// ------------------------------------------------------------------- UI

let focusCyl: number | null = null;
let exploded = false;
let xrayOn = false;
let sectionOn = false;
let autoRotating = false;

const btnRun = $<HTMLButtonElement>('#btn-run');
const btnDir = $<HTMLButtonElement>('#btn-dir');
const rpmSlider = $<HTMLInputElement>('#rpm-slider');
const rpmVal = $('#rpm-val');
const btnAngleCtrl = $<HTMLButtonElement>('#btn-angle-ctrl');
const btnAngleMinus = $<HTMLButtonElement>('#btn-angle-minus');
const btnAnglePlus = $<HTMLButtonElement>('#btn-angle-plus');
const angleSlider = $<HTMLInputElement>('#angle-slider');
const angleVal = $('#angle-val');
const opSlider = $<HTMLInputElement>('#op-slider');
const opVal = $('#op-val');
const btnExplode = $<HTMLButtonElement>('#btn-explode');
const btnXray = $<HTMLButtonElement>('#btn-xray');
const btnSection = $<HTMLButtonElement>('#btn-section');
const camBtns = [...document.querySelectorAll<HTMLButtonElement>('.cam-btn')];
const focusBtns = [...document.querySelectorAll<HTMLButtonElement>('.focus-btn')];
const btnAutorotate = $<HTMLButtonElement>('#btn-autorotate');
const btnAudio = $<HTMLButtonElement>('#btn-audio');
const volSlider = $<HTMLInputElement>('#vol-slider');
const btnShot = $<HTMLButtonElement>('#btn-shot');
const btnRecord = $<HTMLButtonElement>('#btn-record');
const cylInfo = $('#cyl-info');

function refreshRunBtn(): void {
  btnRun.textContent = state.running ? '정지' : '시동';
  btnRun.classList.toggle('running', state.running);
}

function refreshAngleMode(): void {
  btnAngleCtrl.classList.toggle('active', state.angleControl);
  angleSlider.disabled = !state.angleControl;
}

function setCamActive(name: CameraPresetName): void {
  for (const b of camBtns) b.classList.toggle('active', b.dataset.cam === name);
}

btnRun.addEventListener('click', () => {
  if (state.running) state.stop();
  else state.start(); // also releases angle control if engaged
  refreshRunBtn();
  refreshAngleMode();
});

btnDir.addEventListener('click', () => {
  state.direction = state.direction === 1 ? -1 : 1;
  btnDir.textContent = state.direction === 1 ? '↻ 정방향' : '↺ 역방향';
});

rpmSlider.addEventListener('input', () => {
  state.rpmTarget = Number(rpmSlider.value);
  rpmVal.textContent = rpmSlider.value;
});

for (const b of document.querySelectorAll<HTMLButtonElement>('.ts-btn')) {
  b.addEventListener('click', () => {
    state.timeScale = Number(b.dataset.ts);
    for (const x of document.querySelectorAll('.ts-btn')) x.classList.toggle('active', x === b);
  });
}

function setAngleControl(on: boolean): void {
  if (on === state.angleControl) return;
  if (on) state.setManualAngle(state.cycleAngleDeg);
  else state.releaseAngleControl();
  refreshAngleMode();
}

btnAngleCtrl.addEventListener('click', () => setAngleControl(!state.angleControl));

angleSlider.addEventListener('input', () => {
  setAngleControl(true);
  state.setManualAngle(Number(angleSlider.value));
});

btnAngleMinus.addEventListener('click', () => {
  setAngleControl(true);
  state.stepAngle(-1);
});

btnAnglePlus.addEventListener('click', () => {
  setAngleControl(true);
  state.stepAngle(1);
});

for (const cb of document.querySelectorAll<HTMLInputElement>('input[data-vis]')) {
  cb.addEventListener('change', () => {
    assembly.setVisibility(cb.dataset.vis as VisibilityKey, cb.checked);
  });
}

opSlider.addEventListener('input', () => {
  assembly.setExteriorOpacity(Number(opSlider.value) / 100);
  opVal.textContent = `${opSlider.value}%`;
});

btnExplode.addEventListener('click', () => {
  exploded = !exploded;
  assembly.setExploded(exploded);
  btnExplode.classList.toggle('active', exploded);
  // pull the camera back for the tall exploded stack, restore on return
  const preset: CameraPresetName = exploded ? 'exploded' : 'full';
  rig.goTo(preset, state.cycleAngleDeg);
  setCamActive(preset);
});

btnXray.addEventListener('click', () => {
  xrayOn = !xrayOn;
  assembly.setXray(xrayOn);
  btnXray.classList.toggle('active', xrayOn);
});

btnSection.addEventListener('click', () => {
  sectionOn = !sectionOn;
  assembly.setSection(sectionOn);
  btnSection.classList.toggle('active', sectionOn);
});

for (const b of focusBtns) {
  b.addEventListener('click', () => {
    const id = Number(b.dataset.cyl);
    focusCyl = id === 0 ? null : id;
    assembly.setFocus(focusCyl);
    for (const x of focusBtns) x.classList.toggle('active', x === b);
    if (rig.preset === 'track') {
      rig.goTo('track', state.cycleAngleDeg, focusCyl ?? firingCylinderAt(state.cycleAngleDeg));
    }
  });
}

for (const b of camBtns) {
  b.addEventListener('click', () => {
    const name = b.dataset.cam as CameraPresetName;
    rig.goTo(name, state.cycleAngleDeg, focusCyl ?? undefined);
    setCamActive(name);
  });
}

btnAutorotate.addEventListener('click', () => {
  autoRotating = !autoRotating;
  rig.setAutoRotate(autoRotating);
  btnAutorotate.classList.toggle('active', autoRotating);
});

btnAudio.addEventListener('click', () => {
  const on = !btnAudio.classList.contains('active');
  audio.setEnabled(on);
  btnAudio.textContent = on ? '합성 사운드 끄기' : '합성 사운드 켜기';
  btnAudio.classList.toggle('active', on);
  if (on) toast('엔진음은 WebAudio로 실시간 합성한 소리입니다 (실제 녹음 아님).');
});

volSlider.addEventListener('input', () => audio.setVolume(Number(volSlider.value) / 100));

btnShot.addEventListener('click', () => {
  renderer.render(scene, rig.camera); // same tick → buffer still valid
  renderer.domElement.toBlob((blob) => {
    if (!blob) return;
    downloadBlob(blob, `v8-engine-${Math.round(state.cycleAngleDeg)}deg.png`);
    toast('PNG 스크린샷을 저장했습니다.');
  }, 'image/png');
});

let recorder: MediaRecorder | null = null;
btnRecord.addEventListener('click', () => {
  if (recorder) {
    recorder.stop();
    return;
  }
  const mime = ['video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm'].find((m) =>
    MediaRecorder.isTypeSupported(m),
  );
  if (!mime) {
    toast('이 브라우저는 WebM 녹화를 지원하지 않습니다.');
    return;
  }
  const stream = renderer.domElement.captureStream(60);
  const chunks: Blob[] = [];
  recorder = new MediaRecorder(stream, { mimeType: mime, videoBitsPerSecond: 12_000_000 });
  recorder.ondataavailable = (e) => {
    if (e.data.size > 0) chunks.push(e.data);
  };
  recorder.onstop = () => {
    downloadBlob(new Blob(chunks, { type: mime }), `v8-engine-${Date.now()}.webm`);
    recorder = null;
    btnRecord.textContent = '녹화 시작';
    btnRecord.classList.remove('active');
    toast('녹화 영상(webm)을 저장했습니다.');
  };
  recorder.start();
  btnRecord.textContent = '녹화 중지';
  btnRecord.classList.add('active');
  toast('녹화 시작 — 60 fps canvas 스트림.');
});

// ------------------------------------------------------------ HUD / info

function updateCylInfo(firing: number): void {
  const id = focusCyl ?? firing;
  const c = cylinderById(id);
  const g = cycleAngle(c, state.cycleAngleDeg);
  const stroke = strokeOf(g);
  const st = pistonState(state.crankAngleDeg, c, SPEC.crankRadius, SPEC.rodLength);
  const vel = pistonVelocityMs(st, state.rpmActual);
  const lifts = valveLiftFractions(g);
  cylInfo.innerHTML =
    `<span class="k">실린더</span> #${id} · ${c.bank === 'L' ? '좌' : '우'}뱅크<br>` +
    `<span class="k">행정</span> <b style="color:${STROKE_COLOR[stroke]}">${STROKE_LABEL_KO[stroke]}</b>` +
    ` <span class="k">(사이클각 γ=${g.toFixed(0)}°)</span><br>` +
    `<span class="k">피스톤</span> TDC에서 ${st.fromTdc.toFixed(2)} cm · ` +
    `${Math.abs(vel).toFixed(2)} m/s ${vel >= 0 ? '하행' : '상행'}<br>` +
    `<span class="k">밸브 리프트</span> 흡기 ${(lifts.intake * 100).toFixed(0)}% · ` +
    `배기 ${(lifts.exhaust * 100).toFixed(0)}%`;
}

// ------------------------------------------------------------------- loop

let last = performance.now();
let fps = 60;

renderer.setAnimationLoop((now: number) => {
  const dt = Math.min((now - last) / 1000, 0.25);
  last = now;
  if (dt > 0) fps += (1 / dt - fps) * 0.06;

  state.update(dt);
  assembly.update(state, dt);
  rig.update(dt, state);
  audio.update(state.rpmActual);

  if (!state.angleControl) {
    angleSlider.value = String(Math.round(state.cycleAngleDeg));
  }
  angleVal.textContent = `${Math.round(
    state.angleControl ? state.manualAngleDeg : state.cycleAngleDeg,
  )}°`;

  const firing = firingCylinderAt(state.crankAngleDeg);
  hud.update({
    rpm: state.rpmActual,
    crankDeg: state.cycleAngleDeg,
    camDeg: state.camAngleDeg,
    firingCyl: firing,
    fps,
    focusCyl,
    cylinders: CYLINDERS.map((c) => {
      const st = pistonState(state.crankAngleDeg, c, SPEC.crankRadius, SPEC.rodLength);
      return {
        id: c.id,
        stroke: strokeOf(cycleAngle(c, state.cycleAngleDeg)),
        fromTdc: st.fromTdc,
        velMs: pistonVelocityMs(st, state.rpmActual),
      };
    }),
  });
  updateCylInfo(firing);

  renderer.render(scene, rig.camera);
});

refreshRunBtn();
refreshAngleMode();
toast('시동을 눌러 엔진을 가동하세요 — 좌측 패널에서 실린더를, 우측에서 도구를 선택할 수 있습니다.', 4200);