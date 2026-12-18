// Turbo Kart — in-race HUD (Agent A5), CONTRACT.md §6.2 / §6.2.1.
//
// createHUD() -> { element, update(frame), setMinimapTrack(track),
//   showCountdown(n), hideCountdown(), showGo(), showWrongWay(on),
//   showItemFlash(color?), showFinishBanner(text), hide(), dispose }
//
// Rules honored here:
//   * ALL DOM is built inside the factory — no document access at module top
//     level (Node import-safe).
//   * element is pointer-events:none (CSS class tk-hud); the HUD never needs
//     pointer input.
//   * update(frame) is called EVERY frame: node refs are cached, and every
//     textContent/style/class write is guarded by a cached previous value.
//   * Only bus event consumed: 'kart:mini-turbo' -> speedo/item flash (§8).
//   * All styling lives in src/ui/styles.css (injected by main.js).

import { events } from '../core/events.js';

const ITEM_ICONS = {
  mushroom: '🍄',
  'shell-green': '🐢',
  'shell-red': '🔴',
  banana: '🍌',
  star: '⭐',
  lightning: '⚡',
};

// drift-charge arc colors per tier (white -> blue -> orange, §6.2)
const TIER_ARC = ['#ffffff', '#ffffff', '#4cc9f0', '#ff9f1c'];
const DRIFT_MAX_CHARGE = 3.8; // tier-3 charge in kart.js

const SPEEDO_SIZE = 190; // css px
const SPEEDO_DPR = 2;
const MINIMAP_SIZE = 190;
const MINIMAP_PAD = 14;

function ordinal(n) {
  const s = ['th', 'st', 'nd', 'rd'];
  const v = n % 100;
  return n + (s[(v - 20) % 10] || s[v] || s[0]);
}

function formatRaceTime(t) {
  if (!isFinite(t) || t < 0) t = 0;
  const m = Math.floor(t / 60);
  const s = Math.floor(t % 60);
  const tenth = Math.floor((t * 10) % 10);
  return `${m}:${String(s).padStart(2, '0')}.${tenth}`;
}

function placeClass(place) {
  if (place === 1) return 'tk-place-1';
  if (place === 2) return 'tk-place-2';
  if (place === 3) return 'tk-place-3';
  return '';
}

function hexCss(color) {
  // color arrives as a hex number (character.color) — build #rrggbb.
  return '#' + (color >>> 0).toString(16).padStart(6, '0');
}

function el(tag, cls, parent) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (parent) parent.appendChild(node);
  return node;
}

export function createHUD() {
  // ---- structure -----------------------------------------------------------
  const root = el('div', 'tk-hud');

  // top-left: lap + time
  const topLeft = el('div', 'tk-panel tk-hud-topleft', root);
  const lapEl = el('div', 'tk-lap', topLeft);
  const timeEl = el('div', 'tk-time', topLeft);

  // top-right: place + minimap
  const topRight = el('div', 'tk-hud-topright', root);
  const placeEl = el('div', 'tk-place', topRight);
  const minimapWrap = el('div', 'tk-panel tk-minimap-wrap', topRight);
  const minimapCanvas = document.createElement('canvas');
  minimapCanvas.className = 'tk-minimap';
  minimapCanvas.width = MINIMAP_SIZE * 2;
  minimapCanvas.height = MINIMAP_SIZE * 2;
  minimapWrap.appendChild(minimapCanvas);
  const minimapCtx = minimapCanvas.getContext('2d');

  // left edge: standings strip
  const standingsEl = el('div', 'tk-standings', root);
  const standingsRows = [];
  for (let i = 0; i < 8; i++) {
    const row = el('div', 'tk-stand-row', standingsEl);
    const place = el('span', 'tk-stand-place', row);
    const chip = el('span', 'tk-stand-chip', row);
    const name = el('span', 'tk-stand-name', row);
    const lap = el('span', 'tk-stand-lap', row);
    standingsRows.push({ row, place, chip, name, lap, _p: '', _n: '', _l: '', _c: -1 });
  }

  // bottom-left: item slot
  const itemSlot = el('div', 'tk-panel tk-item-slot', root);
  const itemIcon = el('div', 'tk-item-icon', itemSlot);
  itemIcon.textContent = '';

  // bottom-right: speedometer
  const speedoWrap = el('div', 'tk-speedo-wrap', root);
  const speedoCanvas = document.createElement('canvas');
  speedoCanvas.className = 'tk-speedo';
  // internal resolution is 2x; CSS (.tk-speedo { width/height: 100% }) scales it
  speedoCanvas.width = SPEEDO_SIZE * SPEEDO_DPR;
  speedoCanvas.height = SPEEDO_SIZE * SPEEDO_DPR;
  speedoWrap.appendChild(speedoCanvas);
  const speedoCtx = speedoCanvas.getContext('2d');
  const speedoDigital = el('div', 'tk-speedo-digital', speedoWrap);
  const speedoUnit = el('div', 'tk-speedo-unit', speedoWrap);
  speedoUnit.textContent = 'km/h';

  // center overlays
  const countdownEl = el('div', 'tk-countdown', root);
  const goEl = el('div', 'tk-go', root);
  const wrongWayEl = el('div', 'tk-wrongway', root);
  wrongWayEl.textContent = '⚠ WRONG WAY ⚠';
  const finishEl = el('div', 'tk-finish-banner', root);
  const flashEl = el('div', 'tk-flash', root);

  root.style.pointerEvents = 'none';

  // ---- state caches (cheap per-frame updates) -------------------------------
  let hidden = true;
  let minimap = null; // { points, bounds } from setMinimapTrack
  let minimapScaled = null; // pre-scaled [x, y] canvas coords
  let disposed = false;

  const cache = {
    lapText: '',
    timeText: '',
    placeText: '',
    placeClass: '',
    itemKey: '', // '' | 'roulette' | itemId
    boosting: false,
    driftTier: -1,
    driftBucket: -1, // quantized charge 0..40 for arc redraw
    speedKmh: -1,
    flashTimer: null,
  };

  // ---- speedometer drawing ---------------------------------------------------
  function drawSpeedo(kmh, boosting, tier, charge01) {
    const ctx = speedoCtx;
    const S = SPEEDO_SIZE;
    ctx.save();
    ctx.scale(SPEEDO_DPR, SPEEDO_DPR);
    ctx.clearRect(0, 0, S, S);

    const cx = S / 2;
    const cy = S / 2;
    const rOuter = S / 2 - 6;

    // glass face
    ctx.beginPath();
    ctx.arc(cx, cy, rOuter - 10, 0, Math.PI * 2);
    const face = ctx.createRadialGradient(cx, cy - 14, 8, cx, cy, rOuter);
    face.addColorStop(0, 'rgba(30,36,64,0.82)');
    face.addColorStop(1, 'rgba(10,12,26,0.82)');
    ctx.fillStyle = face;
    ctx.fill();

    if (boosting) {
      ctx.save();
      ctx.shadowColor = 'rgba(255,159,28,0.9)';
      ctx.shadowBlur = 22;
      ctx.strokeStyle = 'rgba(255,159,28,0.85)';
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.arc(cx, cy, rOuter - 10, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }

    // tick marks: 240° sweep from 150° to 390° (i.e. -210°..30° in canvas terms)
    const startA = Math.PI * 0.75; // 135°... use standard: start bottom-left
    const sweepA = Math.PI * 1.5; // 270° sweep
    const a0 = startA;
    ctx.save();
    ctx.translate(cx, cy);
    for (let i = 0; i <= 10; i++) {
      const a = a0 + (sweepA * i) / 10;
      const major = i % 2 === 0;
      const r1 = rOuter - (major ? 24 : 20);
      const r2 = rOuter - 14;
      ctx.beginPath();
      ctx.moveTo(Math.cos(a) * r1, Math.sin(a) * r1);
      ctx.lineTo(Math.cos(a) * r2, Math.sin(a) * r2);
      ctx.strokeStyle = major ? 'rgba(230,238,255,0.85)' : 'rgba(160,175,210,0.5)';
      ctx.lineWidth = major ? 2.4 : 1.4;
      ctx.stroke();
    }
    ctx.restore();

    // needle
    const frac = Math.max(0, Math.min(1, kmh / 160));
    const needleA = a0 + sweepA * frac;
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(needleA);
    ctx.beginPath();
    ctx.moveTo(-6, 0);
    ctx.lineTo(rOuter - 30, -2.4);
    ctx.lineTo(rOuter - 30, 2.4);
    ctx.closePath();
    ctx.fillStyle = boosting ? '#ffb347' : '#ff5d5d';
    if (boosting) {
      ctx.shadowColor = 'rgba(255,159,28,0.95)';
      ctx.shadowBlur = 12;
    }
    ctx.fill();
    ctx.restore();

    // hub
    ctx.beginPath();
    ctx.arc(cx, cy, 7, 0, Math.PI * 2);
    ctx.fillStyle = '#e6eeff';
    ctx.fill();
    ctx.beginPath();
    ctx.arc(cx, cy, 3.2, 0, Math.PI * 2);
    ctx.fillStyle = '#141a30';
    ctx.fill();

    // drift charge arc (outer ring), tier-colored
    if (charge01 > 0.01 && tier >= 0) {
      ctx.beginPath();
      ctx.arc(cx, cy, rOuter - 3, a0, a0 + sweepA * Math.min(1, charge01));
      ctx.strokeStyle = TIER_ARC[Math.min(3, Math.max(0, tier))] || TIER_ARC[1];
      ctx.lineWidth = 5;
      ctx.lineCap = 'round';
      if (tier >= 2) {
        ctx.shadowColor = TIER_ARC[tier];
        ctx.shadowBlur = 10;
      }
      ctx.stroke();
      ctx.shadowBlur = 0;
    }

    ctx.restore();
  }

  // ---- minimap ----------------------------------------------------------------
  function rebuildMinimap() {
    if (!minimap || !minimap.points || minimap.points.length < 2) {
      minimapScaled = null;
      return;
    }
    const b = minimap.bounds;
    const w = Math.max(1e-6, b.maxX - b.minX);
    const h = Math.max(1e-6, b.maxZ - b.minZ);
    const size = MINIMAP_SIZE - MINIMAP_PAD * 2;
    const scale = Math.min(size / w, size / h);
    const ox = MINIMAP_PAD + (size - w * scale) / 2;
    const oy = MINIMAP_PAD + (size - h * scale) / 2;
    minimapScaled = new Array(minimap.points.length);
    for (let i = 0; i < minimap.points.length; i++) {
      const [x, z] = minimap.points[i];
      minimapScaled[i] = [
        ox + (x - b.minX) * scale,
        oy + (z - b.minZ) * scale,
      ];
    }
  }

  function drawMinimap(karts) {
    if (!minimapCtx) return;
    const ctx = minimapCtx;
    ctx.save();
    ctx.scale(2, 2);
    ctx.clearRect(0, 0, MINIMAP_SIZE, MINIMAP_SIZE);

    if (minimapScaled) {
      // track outline
      ctx.beginPath();
      ctx.moveTo(minimapScaled[0][0], minimapScaled[0][1]);
      for (let i = 1; i < minimapScaled.length; i++) {
        ctx.lineTo(minimapScaled[i][0], minimapScaled[i][1]);
      }
      ctx.closePath();
      ctx.strokeStyle = 'rgba(230,238,255,0.75)';
      ctx.lineWidth = 4;
      ctx.lineJoin = 'round';
      ctx.stroke();
      ctx.strokeStyle = 'rgba(20,26,48,0.9)';
      ctx.lineWidth = 1.6;
      ctx.stroke();
    }

    // kart dots
    if (karts) {
      const b = minimap?.bounds;
      if (minimapScaled && b) {
        const w = Math.max(1e-6, b.maxX - b.minX);
        const h = Math.max(1e-6, b.maxZ - b.minZ);
        const size = MINIMAP_SIZE - MINIMAP_PAD * 2;
        const scale = Math.min(size / w, size / h);
        const ox = MINIMAP_PAD + (size - w * scale) / 2;
        const oy = MINIMAP_PAD + (size - h * scale) / 2;
        for (let i = 0; i < karts.length; i++) {
          const k = karts[i];
          const x = ox + (k.x - b.minX) * scale;
          const y = oy + (k.z - b.minZ) * scale;
          if (k.isPlayer) {
            ctx.beginPath();
            ctx.arc(x, y, 6.4, 0, Math.PI * 2);
            ctx.fillStyle = '#ffffff';
            ctx.fill();
            ctx.beginPath();
            ctx.arc(x, y, 4.6, 0, Math.PI * 2);
            ctx.fillStyle = hexCss(k.color);
            ctx.fill();
          } else {
            ctx.beginPath();
            ctx.arc(x, y, 3.4, 0, Math.PI * 2);
            ctx.fillStyle = hexCss(k.color);
            ctx.fill();
            ctx.strokeStyle = 'rgba(10,12,26,0.8)';
            ctx.lineWidth = 1;
            ctx.stroke();
          }
        }
      }
    }
    ctx.restore();
  }

  // ---- standings ----------------------------------------------------------------
  function updateStandings(standings) {
    const n = Math.min(standings.length, standingsRows.length);
    for (let i = 0; i < standingsRows.length; i++) {
      const rowRef = standingsRows[i];
      if (i >= n) {
        if (rowRef.row.style.display !== 'none') rowRef.row.style.display = 'none';
        continue;
      }
      if (rowRef.row.style.display === 'none') rowRef.row.style.display = '';
      const s = standings[i];
      const pText = String(s.place);
      if (pText !== rowRef._p) { rowRef.place.textContent = pText; rowRef._p = pText; }
      const nText = s.name;
      if (nText !== rowRef._n) { rowRef.name.textContent = nText; rowRef._n = nText; }
      const lText = s.finished ? '🏁' : String(s.lap);
      if (lText !== rowRef._l) { rowRef.lap.textContent = lText; rowRef._l = lText; }
      if (s.color !== rowRef._c) {
        rowRef.chip.style.background = hexCss(s.color);
        rowRef._c = s.color;
      }
      const playerCls = s.isPlayer ? 'tk-stand-row tk-stand-player' : 'tk-stand-row';
      if (rowRef.row.className !== playerCls) rowRef.row.className = playerCls;
    }
  }

  // ---- per-frame update -----------------------------------------------------------
  function update(frame) {
    if (disposed || !frame) return;
    // main only calls update() while a race world exists; the first frame
    // after hide() re-shows the HUD (there is no separate show() in §6.2).
    if (hidden) {
      hidden = false;
      root.style.display = '';
    }

    // lap
    const lapText = `LAP ${frame.lap}/${frame.laps}`;
    if (lapText !== cache.lapText) {
      lapEl.textContent = lapText;
      cache.lapText = lapText;
      if (frame.lap === frame.laps) lapEl.classList.add('tk-lap-final');
      else lapEl.classList.remove('tk-lap-final');
    }

    // time
    const timeText = formatRaceTime(frame.time);
    if (timeText !== cache.timeText) {
      timeEl.textContent = timeText;
      cache.timeText = timeText;
    }

    // place
    const placeText = `${ordinal(frame.place)}/${frame.racers}`;
    if (placeText !== cache.placeText) {
      placeEl.textContent = placeText;
      const pc = placeClass(frame.place);
      if (pc !== cache.placeClass) {
        placeEl.classList.remove('tk-place-1', 'tk-place-2', 'tk-place-3');
        if (pc) placeEl.classList.add(pc);
        cache.placeClass = pc;
      }
      // flash on change
      placeEl.classList.remove('tk-place-flash');
      // force reflow so the animation restarts
      void placeEl.offsetWidth;
      placeEl.classList.add('tk-place-flash');
      cache.placeText = placeText;
    }

    // item / roulette
    let itemKey;
    if (frame.roulette) itemKey = 'roulette';
    else if (frame.item) itemKey = frame.item;
    else itemKey = '';
    if (itemKey !== cache.itemKey) {
      itemSlot.classList.remove('tk-item-roulette', 'tk-item-held');
      if (itemKey === 'roulette') {
        itemIcon.textContent = '❓';
        itemSlot.classList.add('tk-item-roulette');
      } else if (itemKey) {
        itemIcon.textContent = ITEM_ICONS[itemKey] || '❔';
        itemSlot.classList.add('tk-item-held');
      } else {
        itemIcon.textContent = '';
      }
      cache.itemKey = itemKey;
    }

    // speedometer (redraw only when the displayed value changes)
    const kmh = Math.round((frame.speed / Math.max(1, frame.maxSpeed)) * 160);
    const charge01 = Math.min(1, frame.driftCharge / DRIFT_MAX_CHARGE);
    const driftBucket = frame.driftTier > 0 || charge01 > 0.01 ? Math.round(charge01 * 40) : -1;
    if (kmh !== cache.speedKmh || frame.boosting !== cache.boosting ||
        frame.driftTier !== cache.driftTier || driftBucket !== cache.driftBucket) {
      drawSpeedo(kmh, frame.boosting, frame.driftTier, charge01);
      cache.speedKmh = kmh;
      cache.boosting = frame.boosting;
      cache.driftTier = frame.driftTier;
      cache.driftBucket = driftBucket;
    }
    const digital = String(kmh);
    if (speedoDigital.textContent !== digital) speedoDigital.textContent = digital;
    speedoWrap.classList.toggle('tk-boosting', !!frame.boosting);

    // standings + minimap
    updateStandings(frame.standings || []);
    drawMinimap(frame.karts);
  }

  // ---- overlays --------------------------------------------------------------------
  // Visibility is class-driven ('tk-on') so CSS owns layout/centering.
  function showCountdown(n) {
    if (disposed) return;
    countdownEl.textContent = String(n);
    countdownEl.classList.remove('tk-countdown-pop');
    void countdownEl.offsetWidth;
    countdownEl.classList.add('tk-countdown-pop');
    countdownEl.classList.add('tk-on');
  }

  function hideCountdown() {
    if (disposed) return;
    countdownEl.classList.remove('tk-on');
    countdownEl.classList.remove('tk-countdown-pop');
  }

  function showGo() {
    if (disposed) return;
    goEl.classList.add('tk-on');
    goEl.classList.remove('tk-go-flash');
    void goEl.offsetWidth;
    goEl.classList.add('tk-go-flash');
    if (cache.flashTimer) clearTimeout(cache.flashTimer);
    cache.flashTimer = setTimeout(() => {
      goEl.classList.remove('tk-on');
      goEl.classList.remove('tk-go-flash');
      cache.flashTimer = null;
    }, 1100);
  }

  function showWrongWay(on) {
    if (disposed) return;
    wrongWayEl.classList.toggle('tk-on', !!on);
  }

  function showItemFlash(color) {
    if (disposed) return;
    flashEl.style.background = color ? hexCss(color) : '#ffffff';
    flashEl.classList.remove('tk-flash-go');
    void flashEl.offsetWidth;
    flashEl.classList.add('tk-flash-go');
  }

  function showFinishBanner(text) {
    if (disposed) return;
    finishEl.textContent = text || 'FINISH!';
    finishEl.classList.remove('tk-finish-pop');
    void finishEl.offsetWidth;
    finishEl.classList.add('tk-finish-pop');
    finishEl.classList.add('tk-on');
  }

  function hide() {
    if (disposed) return;
    hidden = true;
    root.style.display = 'none';
    hideCountdown();
    goEl.classList.remove('tk-on', 'tk-go-flash');
    wrongWayEl.classList.remove('tk-on');
    finishEl.classList.remove('tk-on', 'tk-finish-pop');
    flashEl.classList.remove('tk-flash-go');
    // reset caches so the next race redraws everything
    cache.lapText = '';
    cache.timeText = '';
    cache.placeText = '';
    cache.itemKey = '__';
    cache.speedKmh = -1;
    cache.driftTier = -1;
    cache.driftBucket = -1;
    for (const r of standingsRows) { r._p = ''; r._n = ''; r._l = ''; r._c = -1; }
  }

  function setMinimapTrack(track) {
    minimap = track?.minimap || null;
    rebuildMinimap();
  }

  // ---- mini-turbo flash (the one bus event the HUD consumes, §8) -----------------
  const offMiniTurbo = events.on('kart:mini-turbo', () => {
    if (disposed || hidden) return;
    speedoWrap.classList.remove('tk-mini-flash');
    itemSlot.classList.remove('tk-mini-flash');
    void speedoWrap.offsetWidth;
    speedoWrap.classList.add('tk-mini-flash');
    itemSlot.classList.add('tk-mini-flash');
    setTimeout(() => {
      speedoWrap.classList.remove('tk-mini-flash');
      itemSlot.classList.remove('tk-mini-flash');
    }, 350);
  });

  // initial hidden state (main calls hide() right after append, but be safe)
  root.style.display = 'none';

  function dispose() {
    if (disposed) return;
    disposed = true;
    offMiniTurbo();
    if (cache.flashTimer) clearTimeout(cache.flashTimer);
    root.remove();
  }

  return {
    element: root,
    update,
    setMinimapTrack,
    showCountdown,
    hideCountdown,
    showGo,
    showWrongWay,
    showItemFlash,
    showFinishBanner,
    hide,
    dispose,
  };
}