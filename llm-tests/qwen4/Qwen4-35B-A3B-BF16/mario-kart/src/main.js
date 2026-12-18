// Turbo Kart — main entry & orchestrator.
// Wires every subsystem together per CONTRACT.md. Owned by the orchestrator;
// sub-agents implement the modules this file imports.

import * as THREE from 'three';
import { events } from './core/events.js';
import { Input } from './core/input.js';
import { CHARACTERS, characterById } from './game/characters.js';
import { createKart } from './game/kart.js';
import { createChaseCamera } from './game/camera.js';
import { createRace } from './game/race.js';
import { createAI, DIFFICULTY } from './game/ai.js';
import { createTrack } from './game/track.js';
import { TRACKS } from './game/tracks/index.js';
import { buildEnvironment } from './game/environment.js';
import { createItemSystem } from './game/items.js';
import { createParticles } from './fx/particles.js';
import { createHUD } from './ui/hud.js';
import { createMenus } from './ui/menus.js';
import { createAudio } from './audio/audio.js';

// ---------------------------------------------------------------------------
// Boot
// ---------------------------------------------------------------------------

const canvas = document.getElementById('game-canvas');
const uiRoot = document.getElementById('ui-root');

// Inject UI stylesheet (styles.css is owned by the UI agent).
const link = document.createElement('link');
link.rel = 'stylesheet';
link.href = './src/ui/styles.css';
document.head.appendChild(link);

let renderer;
try {
  renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
} catch (err) {
  const el = document.getElementById('boot-error');
  el.style.display = 'flex';
  el.innerHTML = '<div><h1>WebGL2 required</h1><p>' + (err?.message || err) + '</p></div>';
  throw err;
}
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.outputColorSpace = THREE.SRGBColorSpace;

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(68, window.innerWidth / window.innerHeight, 0.1, 2500);
camera.position.set(0, 30, 40);

const input = new Input();
const audio = createAudio();
const particles = createParticles(scene);
const chaseCam = createChaseCamera(camera);
const hud = createHUD();
uiRoot.appendChild(hud.element);
hud.hide();

// ---------------------------------------------------------------------------
// App state
// ---------------------------------------------------------------------------

const app = {
  state: 'title', // 'title' | 'racing' | 'paused' | 'results'
  config: { trackId: TRACKS[0].id, characterId: CHARACTERS[0].id, laps: 3, difficulty: 'normal' },
  world: null, // { track, environment, karts, ais, items, race, playerKart, def }
  elapsed: 0,
  resultsTimer: -1,
  audioUnlocked: false,
  cameraMode: null,
  playerWrongWay: false,
};

const menus = createMenus({
  audio,
  callbacks: {
    onStartRace: (config) => startRace(config),
    onResume: () => resumeFromPause(),
    onRestart: () => startRace(app.config),
    onQuitToTitle: () => quitToTitle(),
  },
});
uiRoot.appendChild(menus.element);

// ---------------------------------------------------------------------------
// Audio unlock on first gesture
// ---------------------------------------------------------------------------

function tryUnlockAudio() {
  if (app.audioUnlocked) return;
  if (input.anyInputSeen) {
    app.audioUnlocked = true;
    audio.unlock();
    if (menus.current === 'title') audio.music('menu');
  }
}

// ---------------------------------------------------------------------------
// World lifecycle
// ---------------------------------------------------------------------------

function disposeWorld() {
  const w = app.world;
  if (!w) return;
  audio.engine.stopAll();
  scene.remove(w.track.group);
  scene.remove(w.items.group);
  if (w.environment?.group) scene.remove(w.environment.group);
  for (const k of w.karts) scene.remove(k.group);
  w.track.dispose?.();
  w.items.dispose?.();
  w.environment?.dispose?.();
  padCooldowns.clear();
  waterTimers.clear();
  rouletteMap.clear();
  app.world = null;
  // particles persist across races (pooled) — intentionally not disposed here
}

function buildWorld(config) {
  const def = TRACKS.find((t) => t.id === config.trackId) || TRACKS[0];
  const track = createTrack(def);
  scene.add(track.group);

  const environment = buildEnvironment(scene, track);

  const playerChar = characterById(config.characterId) || CHARACTERS[0];
  const karts = [];
  const playerKart = createKart({ character: playerChar, isPlayer: true, name: playerChar.name });
  karts.push(playerKart);

  // 7 AI opponents with distinct characters
  const others = CHARACTERS.filter((c) => c.id !== playerChar.id);
  for (let i = 0; i < 7; i++) {
    const c = others[i % others.length];
    karts.push(createKart({ character: c, isPlayer: false, name: c.name }));
  }

  // grid placement: player at slot 4 (mid-pack), AI fill the rest
  const slotOrder = [4, 0, 1, 2, 3, 5, 6, 7].slice(0, karts.length);
  slotOrder.forEach((slotIdx, kartIdx) => {
    const sp = track.spawnPoints[slotIdx % track.spawnPoints.length];
    karts[kartIdx].respawn(sp.position, sp.quaternion);
  });
  for (const k of karts) scene.add(k.group);

  const race = createRace({ track, karts, laps: config.laps });

  const difficulty = DIFFICULTY[config.difficulty] || DIFFICULTY.normal;
  const [skillMin, skillMax] = difficulty.skill;
  const ais = [];
  for (let i = 1; i < karts.length; i++) {
    const lane = (((i - 1) % 4) - 1.5) * 0.42; // spread lanes across the road
    const skill = skillMin + (skillMax - skillMin) * ((i - 1) / 6) + (Math.random() - 0.5) * 0.04;
    ais.push(createAI({
      kart: karts[i],
      track,
      race,
      skill: Math.max(0.15, Math.min(1, skill)),
      lane,
    }));
  }

  const items = createItemSystem({
    track,
    karts,
    getPlace: (kart) => race.placeOf(kart),
  });
  scene.add(items.group);

  return { track, environment, karts, ais, items, race, playerKart, def };
}

function startRace(config) {
  app.config = { ...config };
  menus.show('loading');
  // Let the loading screen paint before the synchronous world build.
  requestAnimationFrame(() => setTimeout(() => {
    try {
      disposeWorld();
      hud.hide();
      app.world = buildWorld(app.config);
      app.state = 'racing';
      app.resultsTimer = -1;
      app.cameraMode = null;
      app.playerWrongWay = false;
      setCameraMode('countdown');
      chaseCam.snapTo(app.world.playerKart);
      hud.setMinimapTrack(app.world.track);
      menus.hide();
      app.world.race.start();
      audio.music(app.world.def.theme);
    } catch (err) {
      console.error('[main] world build failed:', err);
      const el = document.getElementById('boot-error');
      el.style.display = 'flex';
      el.innerHTML = '<div><h1>Race start failed</h1><p><code>' + (err?.message || err) + '</code></p></div>';
    }
  }, 30));
}

function setCameraMode(mode) {
  if (app.cameraMode === mode) return;
  app.cameraMode = mode;
  chaseCam.setMode(mode, app.world?.playerKart);
}

function quitToTitle() {
  disposeWorld();
  hud.hide();
  app.state = 'title';
  app.cameraMode = null;
  menus.show('title');
  audio.music('menu');
}

function pauseGame() {
  if (app.state !== 'racing') return;
  app.state = 'paused';
  audio.engine.stop('player');
  menus.show('pause');
}

function resumeFromPause() {
  if (app.state !== 'paused') return;
  app.state = 'racing';
  menus.hide();
}

// ---------------------------------------------------------------------------
// Event wiring: sfx, particles, shake, HUD responses
// ---------------------------------------------------------------------------

const waterTimers = new Map();   // kart -> seconds until respawn
const rouletteMap = new Map();  // kart -> spin count (null-ish while rolling)

function wireEvents() {
  events.on('race:countdown', ({ n }) => {
    audio.sfx('countdown');
    hud.showCountdown(n);
  });

  events.on('race:go', () => {
    audio.sfx('go');
    hud.showGo();
    audio.engine.start('player');
  });

  events.on('race:lap', ({ kart }) => {
    if (kart.isPlayer) audio.sfx('lap');
  });

  events.on('race:wrongway', ({ kart, on }) => {
    if (kart.isPlayer) {
      app.playerWrongWay = on;
      hud.showWrongWay(on);
    }
  });

  events.on('kart:hop', ({ kart }) => {
    if (kart.isPlayer) audio.sfx('hop');
  });

  events.on('kart:mini-turbo', ({ kart, tier }) => {
    if (!kart.isPlayer) return;
    audio.sfx('boost', { pitch: 1 + tier * 0.12 });
    particles.sparks(kart.position, tier >= 3 ? 0xff9f1c : tier >= 2 ? 0x4cc9f0 : 0xffffff, 14 + tier * 6, 1.2);
    chaseCam.shake(0.12 + tier * 0.05, 0.25);
  });

  events.on('kart:boost', ({ kart, source }) => {
    if (!kart.isPlayer) return;
    if (source !== 'mini-turbo') audio.sfx('boost');
    particles.boost(kart.position, kart.velocity.lengthSq() > 0.01 ? kart.velocity.clone().normalize() : new THREE.Vector3(0, 0, 1));
  });

  events.on('kart:land', ({ kart, impact }) => {
    if (!kart.isPlayer || impact <= 7) return;
    particles.dust(kart.position, new THREE.Vector3(0, 0, 0));
    chaseCam.shake(Math.min(0.5, impact * 0.03), 0.3);
    audio.sfx('thud', { volume: Math.min(1, impact / 20) });
  });

  events.on('kart:offroad', ({ kart, speed }) => {
    if (!kart.isPlayer || speed < 6) return;
    if (Math.random() < 0.3) particles.dust(kart.position, kart.velocity);
  });

  events.on('kart:water', ({ kart }) => {
    if (waterTimers.has(kart)) return;
    particles.splash(kart.position);
    audio.sfx('splash', { volume: kart.isPlayer ? 1 : 0.5 });
    waterTimers.set(kart, 0.9);
  });

  events.on('kart:spinout', ({ kart }) => {
    audio.sfx('spinout', { volume: kart.isPlayer ? 1 : 0.55 });
    particles.hit(kart.position, 0xffd166);
    if (kart.isPlayer) chaseCam.shake(0.55, 0.45);
  });

  events.on('item:pickup', ({ kart }) => {
    audio.sfx('pickup', { volume: kart.isPlayer ? 1 : 0.4 });
  });

  events.on('item:roulette', ({ kart, spin }) => {
    rouletteMap.set(kart, spin);
    if (kart.isPlayer) audio.sfx('roulette', { volume: 0.5 });
  });

  events.on('item:granted', ({ kart, item }) => {
    rouletteMap.delete(kart);
    if (kart.isPlayer) audio.sfx('pickup', { volume: 0.6, pitch: 1.3 });
  });

  events.on('item:used', ({ kart, item }) => {
    const vol = kart.isPlayer ? 1 : 0.5;
    if (item === 'mushroom') audio.sfx('mushroom', { volume: vol });
    else if (item === 'shell-green' || item === 'shell-red') audio.sfx('shell', { volume: vol });
    else if (item === 'banana') audio.sfx('banana', { volume: vol });
    else if (item === 'star') audio.sfx('star', { volume: vol });
    else if (item === 'lightning') audio.sfx('lightning', { volume: vol });
  });

  events.on('item:hit', ({ victim, item }) => {
    audio.sfx('hit', { volume: victim.isPlayer ? 1 : 0.6 });
    particles.hit(victim.position, item === 'star' ? 0xfff3b0 : 0xef233c);
    if (victim.isPlayer) chaseCam.shake(0.6, 0.5);
  });

  events.on('item:lightning-flash', () => {
    hud.showItemFlash();
  });

  events.on('item:trail', ({ position, color }) => {
    particles.sparks(position, color, 1, 0.25);
  });

  events.on('race:finish', ({ order }) => {
    const w = app.world;
    if (!w) return;
    const playerEntry = order.find((e) => e.kart.isPlayer);
    const place = playerEntry ? playerEntry.place : order.length;
    hud.showFinishBanner(place === 1 ? 'FINISH! 1st Place!' : `FINISH! ${ordinal(place)} Place!`);
    audio.engine.stop('player');
    audio.sfx(place <= 3 ? 'win' : 'lose');
    if (place === 1) {
      for (let i = 0; i < 5; i++) {
        setTimeout(() => particles.confetti(w.playerKart.position, 40), i * 250);
      }
    }
    app.resultsTimer = 3.2;
  });
}

function ordinal(n) {
  const s = ['th', 'st', 'nd', 'rd'];
  const v = n % 100;
  return n + (s[(v - 20) % 10] || s[v] || s[0]);
}

wireEvents();

// ---------------------------------------------------------------------------
// Per-frame systems
// ---------------------------------------------------------------------------

const _tmpVec = new THREE.Vector3();
const padCooldowns = new Map(); // kart -> Map(padIndex -> cooldown seconds)
const _padFwd = new Map();
const _padRight = new Map();

function padForward(pad) {
  let v = _padFwd.get(pad);
  if (!v) {
    v = new THREE.Vector3(Math.sin(pad.yaw), 0, Math.cos(pad.yaw));
    _padFwd.set(pad, v);
  }
  return v;
}
function padRightVec(pad) {
  let v = _padRight.get(pad);
  if (!v) {
    v = new THREE.Vector3(Math.cos(pad.yaw), 0, -Math.sin(pad.yaw));
    _padRight.set(pad, v);
  }
  return v;
}

function updateBoostPads(dt) {
  const w = app.world;
  for (const kart of w.karts) {
    let cd = padCooldowns.get(kart);
    if (!cd) { cd = new Map(); padCooldowns.set(kart, cd); }
    for (let i = 0; i < w.track.boostPads.length; i++) {
      const pad = w.track.boostPads[i];
      const left = (cd.get(i) || 0) - dt;
      cd.set(i, left);
      if (left > 0 || kart.airborne) continue;
      _tmpVec.copy(kart.position).sub(pad.position);
      _tmpVec.y = 0;
      const along = _tmpVec.dot(padForward(pad));
      const across = Math.abs(_tmpVec.dot(padRightVec(pad)));
      if (Math.abs(along) < pad.size.l / 2 + 0.8 && across < pad.size.w / 2 + 0.4) {
        kart.addBoost(1.55, 1.15);
        cd.set(i, 1.5);
        if (kart.isPlayer) {
          audio.sfx('boost');
          chaseCam.shake(0.25, 0.3);
          particles.boost(kart.position, padForward(pad));
        }
      }
    }
  }
}

// Pairwise kart push-out so karts never stack inside each other.
const MIN_SEP = 1.7; // m
function separateKarts(karts) {
  for (let i = 0; i < karts.length; i++) {
    for (let j = i + 1; j < karts.length; j++) {
      const a = karts[i], b = karts[j];
      const dx = b.position.x - a.position.x;
      const dz = b.position.z - a.position.z;
      const d2 = dx * dx + dz * dz;
      if (d2 > 0.0001 && d2 < MIN_SEP * MIN_SEP) {
        const d = Math.sqrt(d2);
        const push = (MIN_SEP - d) / 2;
        const nx = dx / d, nz = dz / d;
        a.position.x -= nx * push; a.position.z -= nz * push;
        b.position.x += nx * push; b.position.z += nz * push;
      }
    }
  }
}

function updateWaterRespawns(dt) {
  const w = app.world;
  if (!w) return;
  for (const [kart, t] of [...waterTimers]) {
    const nt = t - dt;
    if (nt <= 0) {
      waterTimers.delete(kart);
      const rp = w.track.respawnPoint(kart.position);
      kart.respawn(rp.position, rp.quaternion);
    } else {
      waterTimers.set(kart, nt);
    }
  }
}

function buildHUDFrame() {
  const w = app.world;
  const race = w.race;
  const player = w.playerKart;
  const finishedSet = new Set(race.finishOrder.map((e) => e.kart));
  const timeByKart = new Map(race.finishOrder.map((e) => [e.kart, e.time]));
  const standings = race.standings.map((k) => ({
    name: k.name,
    color: k.character.color,
    isPlayer: k.isPlayer,
    place: race.placeOf(k),
    lap: race.lapOf(k),
    progress: race.progress(k),
    finished: finishedSet.has(k),
    time: timeByKart.get(k) ?? null,
  }));
  return {
    speed: Math.abs(player.speed),
    maxSpeed: 40,
    lap: race.lapOf(player),
    laps: app.config.laps,
    place: race.placeOf(player),
    racers: w.karts.length,
    item: player.item,
    roulette: rouletteMap.has(player) ? { spin: rouletteMap.get(player) } : null,
    driftCharge: player.driftCharge,
    driftTier: player.driftTier,
    boosting: player.boosting,
    airborne: player.airborne,
    standings,
    karts: w.karts.map((k) => ({
      x: k.position.x,
      z: k.position.z,
      color: k.character.color,
      isPlayer: k.isPlayer,
      place: race.placeOf(k),
    })),
    wrongWay: app.playerWrongWay,
  };
}

// ---------------------------------------------------------------------------
// Main loop
// ---------------------------------------------------------------------------

const ZERO_INPUT = { steer: 0, throttle: 0, brake: 0, drift: false };
let lastTime = performance.now();

function frame(now) {
  requestAnimationFrame(frame);
  const dt = Math.min(0.05, (now - lastTime) / 1000);
  lastTime = now;
  app.elapsed += dt;

  tryUnlockAudio();
  input.update();

  const w = app.world;
  const inRace = !!w && (app.state === 'racing' || app.state === 'paused' || app.state === 'results');

  if (inRace) {
    const race = w.race;
    const player = w.playerKart;

    if (app.state !== 'paused') {
      race.update(dt);

      const playerDone = race.finishOrder.some((e) => e.kart === player);

      // player input (frozen before GO; coasting after finishing)
      let playerInput = ZERO_INPUT;
      if (race.canDrive && !playerDone) {
        playerInput = {
          steer: input.state.steer,
          throttle: input.state.throttle,
          brake: input.state.brake,
          drift: input.state.drift,
        };
        if (input.pressed('item')) w.items.useItem(player);
      }

      // AI inputs
      for (let i = 0; i < w.ais.length; i++) {
        const kart = w.karts[i + 1];
        if (!race.canDrive) {
          kart._aiInput = ZERO_INPUT;
          continue;
        }
        const aiInput = w.ais[i].update(dt);
        kart._aiInput = aiInput;
        if (aiInput.useItem && kart.item) w.items.useItem(kart);
      }

      // physics
      for (const kart of w.karts) {
        let kInput;
        if (!race.canDrive) kInput = ZERO_INPUT;
        else if (kart.isPlayer) kInput = playerInput;
        else kInput = kart._aiInput || ZERO_INPUT;
        const surface = w.track.surfaceAt(kart.position);
        kart.update(dt, kInput, surface);
      }

      // world systems
      updateBoostPads(dt);
      separateKarts(w.karts);
      updateWaterRespawns(dt);
      w.items.update(dt);
      w.track.update(dt, app.elapsed);
      w.environment.update(dt, app.elapsed);
      particles.update(dt, camera);

      // global keys
      if (input.pressed('reset') && race.canDrive && !playerDone && !player.airborne) {
        const rp = w.track.respawnPoint(player.position);
        player.respawn(rp.position, rp.quaternion);
      }
      if (input.pressed('mute')) audio.setMuted(!audio.muted);

      // camera mode transitions
      if (race.state === 'countdown') setCameraMode('countdown');
      else if (race.state === 'racing') setCameraMode('race');
      else if (race.state === 'finished') setCameraMode('finish');

      // engine audio
      if (race.state === 'racing' && !playerDone) {
        const surface = w.track.surfaceAt(player.position);
        audio.engine.update('player', {
          speed01: Math.min(1, Math.abs(player.speed) / 34),
          drifting: player.drifting,
          boosting: player.boosting,
          offroad: surface.type !== 'road',
        });
      }

      // HUD
      hud.update(buildHUDFrame());

      // results flow
      if (app.resultsTimer > 0) {
        app.resultsTimer -= dt;
        if (app.resultsTimer <= 0 && app.state === 'racing') {
          app.state = 'results';
          showResults();
        }
      }

      // pause
      if (app.state === 'racing' && input.pressed('pause')) pauseGame();
    }

    // camera + render continue while paused (frozen scene behind the menu)
    const speed01 = Math.min(1, Math.abs(player.speed) / 34);
    chaseCam.update(app.state === 'paused' ? 0 : dt, player, {
      speed01,
      boosting: player.boosting,
      airborne: player.airborne,
    });
  }

  if (app.state === 'paused' && input.pressed('pause')) resumeFromPause();

  renderer.render(scene, camera);
}

function showResults() {
  const w = app.world;
  const race = w.race;
  const order = race.finishOrder.map((e) => ({
    name: e.kart.name,
    color: e.kart.character.color,
    isPlayer: e.kart.isPlayer,
    place: e.place,
    time: e.time,
    bestLap: e.bestLap,
    laps: e.laps,
    finished: true,
  }));
  // append karts that never finished (race may end 6s after the player)
  let nextPlace = order.length + 1;
  for (const k of race.standings) {
    if (!order.some((o) => o.isPlayer === k.isPlayer && o.name === k.name)) {
      order.push({
        name: k.name, color: k.character.color, isPlayer: k.isPlayer,
        place: nextPlace++, time: null, bestLap: null, laps: app.config.laps, finished: false,
      });
    }
  }
  order.sort((a, b) => a.place - b.place);
  const playerPlace = order.find((o) => o.isPlayer)?.place ?? order.length;
  hud.hide();
  menus.show('results', { order, playerPlace, trackName: w.def.name });
}

// ---------------------------------------------------------------------------
// Resize / visibility
// ---------------------------------------------------------------------------

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

document.addEventListener('visibilitychange', () => {
  if (document.hidden && app.state === 'racing') pauseGame();
});

// ---------------------------------------------------------------------------
// Go
// ---------------------------------------------------------------------------

menus.show('title');
requestAnimationFrame(frame);