// Turbo Kart — menu screens (Agent A5), CONTRACT.md §6.3.
//
// createMenus({ audio, callbacks }) -> { element, show(screen, data?), hide(), current }
//
// Screens: 'title' | 'trackSelect' | 'charSelect' | 'pause' | 'results' | 'loading'.
// * All DOM built inside the factory — Node import-safe (no top-level document).
// * Menus own keyboard + mouse navigation ONLY while a screen is visible:
//   listeners are added on show() and removed on hide()/screen switch.
// * All screens are full-screen opaque except 'pause' (translucent dark over
//   the frozen game).
// * Navigation sfx: audio.sfx('menu-move' | 'menu-select' | 'menu-back').
// * Track data (TRACKS) is imported from the game module per contract; if a
//   track module is missing the screen degrades to an empty state gracefully.
//
// Styling: everything in src/ui/styles.css (class names tk-*).

import { TRACKS } from '../game/tracks/index.js';
import { CHARACTERS } from '../game/characters.js';

const LAPS_OPTIONS = [3, 5, 8];
const DIFFICULTIES = ['easy', 'normal', 'hard'];
const DIFF_LABELS = { easy: 'Easy', normal: 'Normal', hard: 'Hard' };
const THEME_CLASSES = {
  'sunset-speedway': 'tk-theme-sunset',
  'coconut-lagoon': 'tk-theme-lagoon',
  'summit-peaks': 'tk-theme-peaks',
};

function el(tag, cls, parent, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  if (parent) parent.appendChild(node);
  return node;
}

function hexCss(color) {
  return '#' + (color >>> 0).toString(16).padStart(6, '0');
}

function formatLapTime(t) {
  if (t === null || t === undefined || !isFinite(t)) return '—:——.———';
  const m = Math.floor(t / 60);
  const s = Math.floor(t % 60);
  const ms = Math.floor((t * 1000) % 1000);
  return `${m}:${String(s).padStart(2, '0')}.${String(ms).padStart(3, '0')}`;
}

function ordinal(n) {
  const s = ['th', 'st', 'nd', 'rd'];
  const v = n % 100;
  return n + (s[(v - 20) % 10] || s[v] || s[0]);
}

function stars(n) {
  return '★'.repeat(Math.max(0, Math.min(3, n))) + '☆'.repeat(Math.max(0, 3 - n));
}

export function createMenus({ audio, callbacks }) {
  const sfx = (name) => {
    try { audio?.sfx?.(name); } catch { /* audio must never break menus */ }
  };

  // ---- shared state ----------------------------------------------------------
  const config = {
    trackId: TRACKS[0]?.id ?? 'sunset-speedway',
    characterId: CHARACTERS[0]?.id ?? 'ruby',
    laps: 3,
    difficulty: 'normal',
  };
  let lastConfig = { ...config }; // for "Race Again" on results

  let current = null;
  let activeCleanup = null; // removes listeners for the visible screen
  let navButtons = []; // focusable buttons of the visible screen (for ↑↓ nav)
  let navIndex = 0;

  // ---- root -------------------------------------------------------------------
  const root = el('div', 'tk-menus');
  root.style.pointerEvents = 'none';

  // screen containers (built once, toggled)
  const screens = {};
  for (const name of ['title', 'trackSelect', 'charSelect', 'pause', 'results', 'loading']) {
    const s = el('div', `tk-screen tk-screen-${name}`, root);
    s.style.display = 'none';
    screens[name] = s;
  }

  // =========================================================================
  // TITLE
  // =========================================================================
  {
    const s = screens.title;
    s.classList.add('tk-opaque');
    // animated floating shapes backdrop
    const bg = el('div', 'tk-title-bg', s);
    for (let i = 0; i < 9; i++) {
      const shape = el('div', `tk-float tk-float-${i % 3}`, bg);
      shape.style.left = `${(i * 37 + 11) % 92}%`;
      shape.style.top = `${(i * 53 + 7) % 88}%`;
      shape.style.animationDelay = `${(i * 0.9) % 6}s`;
      shape.style.animationDuration = `${7 + (i % 5) * 2.4}s`;
    }
    const content = el('div', 'tk-title-content', s);
    const logoWrap = el('div', 'tk-logo-wrap', content);
    el('div', 'tk-logo', logoWrap, 'TURBO KART');
    // shine overlay: identical text, gradient-clipped, animated sweep
    el('div', 'tk-logo-shine', logoWrap, 'TURBO KART');
    el('div', 'tk-subtitle', content, 'a Three.js Mario Kart clone');
    el('div', 'tk-title-prompt', content, 'Press Enter or Click to Start');
    el('div', 'tk-version', s, 'v1.0 · procedurally generated · no assets');
    // click anywhere on the title screen starts (prompt included via bubbling)
    s.addEventListener('click', () => { sfx('menu-select'); goto('trackSelect'); });
  }

  // =========================================================================
  // TRACK SELECT
  // =========================================================================
  let trackIndex = 0;
  let lapIndex = 0; // index into LAPS_OPTIONS
  let diffIndex = 1; // index into DIFFICULTIES ('normal')
  let trackSection = 'track'; // 'track' | 'laps' | 'difficulty' — keyboard focus zone
  let trackCards = [];
  let lapButtons = [];
  let diffButtons = [];

  {
    const s = screens.trackSelect;
    s.classList.add('tk-opaque');
    el('h1', 'tk-header', s, 'SELECT TRACK');
    el('div', 'tk-screen-sub', s, 'Choose your circuit, laps and difficulty');

    const cardsRow = el('div', 'tk-track-row', s);
    TRACKS.forEach((def, i) => {
      const card = el('button', `tk-card tk-track-card ${THEME_CLASSES[def.id] || 'tk-theme-sunset'}`, cardsRow);
      card.type = 'button';
      const art = el('div', 'tk-track-art', card);
      // little CSS "track shape" hint: a rounded loop drawn with border tricks
      el('div', 'tk-track-shape', art);
      el('div', 'tk-track-name', card, def.name);
      el('div', 'tk-track-tag', card, def.tagline || '');
      el('div', 'tk-track-stars', card, stars(def.difficulty ?? 1));
      card.addEventListener('click', () => {
        if (trackIndex === i && trackSection === 'track') {
          selectTrack();
        } else {
          trackIndex = i;
          trackSection = 'track';
          refreshTrackSelect();
          sfx('menu-move');
        }
      });
      card.addEventListener('dblclick', () => { trackIndex = i; selectTrack(); });
      trackCards.push(card);
    });

    // laps + difficulty selectors
    const opts = el('div', 'tk-select-row', s);
    const lapGroup = el('div', 'tk-select-group', opts);
    el('div', 'tk-select-label', lapGroup, 'LAPS');
    const lapBtns = el('div', 'tk-seg', lapGroup);
    LAPS_OPTIONS.forEach((laps, i) => {
      const b = el('button', 'tk-seg-btn', lapBtns, String(laps));
      b.type = 'button';
      b.addEventListener('click', () => { lapIndex = i; trackSection = 'laps'; refreshTrackSelect(); sfx('menu-move'); });
      lapButtons.push(b);
    });
    const diffGroup = el('div', 'tk-select-group', opts);
    el('div', 'tk-select-label', diffGroup, 'DIFFICULTY');
    const diffBtns = el('div', 'tk-seg', diffGroup);
    DIFFICULTIES.forEach((d, i) => {
      const b = el('button', 'tk-seg-btn', diffBtns, DIFF_LABELS[d]);
      b.type = 'button';
      b.addEventListener('click', () => { diffIndex = i; trackSection = 'difficulty'; refreshTrackSelect(); sfx('menu-move'); });
      diffButtons.push(b);
    });

    const go = el('button', 'tk-btn tk-btn-primary tk-track-go', s, 'START ›');
    go.type = 'button';
    go.addEventListener('click', () => selectTrack());
  }

  function refreshTrackSelect() {
    trackCards.forEach((c, i) => c.classList.toggle('tk-selected', i === trackIndex && trackSection === 'track'));
    lapButtons.forEach((b, i) => {
      b.classList.toggle('tk-seg-on', i === lapIndex);
      b.parentElement?.classList.toggle('tk-zone-on', trackSection === 'laps');
    });
    diffButtons.forEach((b, i) => {
      b.classList.toggle('tk-seg-on', i === diffIndex);
      b.parentElement?.classList.toggle('tk-zone-on', trackSection === 'difficulty');
    });
  }

  function selectTrack() {
    const def = TRACKS[trackIndex];
    if (!def) return;
    config.trackId = def.id;
    config.laps = LAPS_OPTIONS[lapIndex];
    config.difficulty = DIFFICULTIES[diffIndex];
    sfx('menu-select');
    goto('charSelect');
  }

  // =========================================================================
  // CHARACTER SELECT
  // =========================================================================
  let charIndex = 0;

  {
    const s = screens.charSelect;
    s.classList.add('tk-opaque');
    el('h1', 'tk-header', s, 'CHOOSE YOUR RACER');
    el('div', 'tk-screen-sub', s, '← → to browse · Enter to race · Backspace to go back');

    const row = el('div', 'tk-char-row', s);
    CHARACTERS.forEach((ch, i) => {
      const card = el('button', 'tk-card tk-char-card', row);
      card.type = 'button';
      card.style.setProperty('--char-color', hexCss(ch.color));
      card.style.setProperty('--char-accent', hexCss(ch.accent ?? ch.color));

      // kart icon: pure CSS art (body + wheels + driver helmet)
      const kart = el('div', 'tk-char-kart', card);
      el('div', 'tk-char-kart-body', kart);
      el('div', 'tk-char-kart-helmet', kart);
      el('div', 'tk-char-kart-wheel tk-char-kart-wheel-fl', kart);
      el('div', 'tk-char-kart-wheel tk-char-kart-wheel-fr', kart);
      el('div', 'tk-char-kart-wheel tk-char-kart-wheel-bl', kart);
      el('div', 'tk-char-kart-wheel tk-char-kart-wheel-br', kart);

      el('div', 'tk-char-name', card, ch.name);
      const stats = el('div', 'tk-char-stats', card);
      for (const key of ['speed', 'accel', 'handling', 'weight']) {
        const line = el('div', 'tk-stat-line', stats);
        el('span', 'tk-stat-label', line, key === 'accel' ? 'ACC' : key === 'handling' ? 'HND' : key.toUpperCase().slice(0, 3));
        const bar = el('div', 'tk-stat-bar', line);
        const fill = el('div', 'tk-stat-fill', bar);
        const v = ch.stats?.[key] ?? 5;
        fill.style.width = `${Math.max(6, Math.min(100, v * 10))}%`;
        fill.style.transitionDelay = `${i * 40}ms`;
      }
      card.addEventListener('click', () => {
        if (charIndex === i) pickCharacter();
        else { charIndex = i; refreshCharSelect(); sfx('menu-move'); }
      });
      card.addEventListener('dblclick', pickCharacter);
    });

    const go = el('button', 'tk-btn tk-btn-primary tk-char-go', s, 'RACE! ›');
    go.type = 'button';
    go.addEventListener('click', () => pickCharacter());
  }

  const charCards = [...screens.charSelect.querySelectorAll('.tk-char-card')];

  function refreshCharSelect() {
    charCards.forEach((c, i) => c.classList.toggle('tk-selected', i === charIndex));
  }

  function pickCharacter() {
    const ch = CHARACTERS[charIndex];
    if (!ch) return;
    config.characterId = ch.id;
    sfx('menu-select');
    lastConfig = { ...config };
    callbacks?.onStartRace?.({ ...config });
  }

  // =========================================================================
  // PAUSE
  // =========================================================================
  {
    const s = screens.pause;
    s.classList.add('tk-translucent');
    const panel = el('div', 'tk-pause-panel', s);
    el('h1', 'tk-pause-title', panel, 'PAUSED');
    const btns = el('div', 'tk-btn-col', panel);
    const mkBtn = (label, cls, fn) => {
      const b = el('button', `tk-btn ${cls}`, btns, label);
      b.type = 'button';
      b.addEventListener('click', fn);
      return b;
    };
    const resumeBtn = mkBtn('Resume', 'tk-btn-primary', () => { sfx('menu-select'); callbacks?.onResume?.(); });
    const restartBtn = mkBtn('Restart Race', '', () => { sfx('menu-select'); callbacks?.onRestart?.(); });
    const quitBtn = mkBtn('Quit to Title', 'tk-btn-ghost', () => { sfx('menu-back'); callbacks?.onQuitToTitle?.(); });

    const hints = el('div', 'tk-controls-hints', panel);
    const hintRows = [
      ['WASD / Arrows', 'drive & steer'],
      ['Space', 'hop / drift'],
      ['Shift / E', 'use item'],
      ['R', 'reset to track'],
      ['M', 'mute'],
      ['Esc', 'pause'],
    ];
    for (const [key, desc] of hintRows) {
      const row = el('div', 'tk-hint-row', hints);
      el('span', 'tk-hint-key', row, key);
      el('span', 'tk-hint-desc', row, desc);
    }

    screens.pause._nav = [resumeBtn, restartBtn, quitBtn];
  }

  // =========================================================================
  // RESULTS
  // =========================================================================
  {
    const s = screens.results;
    s.classList.add('tk-opaque');
    const wrap = el('div', 'tk-results-wrap', s);
    // dynamic content (headline, podium, table) is rebuilt per show();
    // the button row is built once and kept below it.
    screens.results._content = el('div', 'tk-results-content', wrap);
    const btns = el('div', 'tk-btn-row tk-results-btns', wrap);
    const againBtn = el('button', 'tk-btn tk-btn-primary', btns, 'Race Again');
    againBtn.type = 'button';
    againBtn.addEventListener('click', () => {
      sfx('menu-select');
      callbacks?.onStartRace?.({ ...lastConfig });
    });
    const changeBtn = el('button', 'tk-btn', btns, 'Change Track');
    changeBtn.type = 'button';
    changeBtn.addEventListener('click', () => { sfx('menu-back'); goto('trackSelect'); });
    const titleBtn = el('button', 'tk-btn tk-btn-ghost', btns, 'Title');
    titleBtn.type = 'button';
    titleBtn.addEventListener('click', () => { sfx('menu-back'); callbacks?.onQuitToTitle?.(); });
    screens.results._nav = [againBtn, changeBtn, titleBtn];
  }

  function renderResults(data) {
    const content = screens.results._content;
    content.textContent = '';
    const order = data?.order ?? [];
    const playerPlace = data?.playerPlace ?? order.length;
    const placeText = `${ordinal(playerPlace)} Place`;
    const headCls = playerPlace === 1 ? 'tk-gold' : playerPlace === 2 ? 'tk-silver' : playerPlace === 3 ? 'tk-bronze' : '';
    el('h1', `tk-results-headline ${headCls}`, content, placeText);
    if (data?.trackName) el('div', 'tk-results-track', content, data.trackName);

    // podium (top 3)
    const podium = el('div', 'tk-podium', content);
    const podiumOrder = [order[1], order[0], order[2]]; // 2nd, 1st, 3rd visual
    const podiumCls = ['tk-podium-2', 'tk-podium-1', 'tk-podium-3'];
    for (let i = 0; i < 3; i++) {
      const entry = podiumOrder[i];
      if (!entry) continue;
      const col = el('div', `tk-podium-col ${podiumCls[i]}`, podium);
      el('div', 'tk-podium-medal', col, i === 1 ? '🥇' : i === 0 ? '🥈' : '🥉');
      const chip = el('div', 'tk-podium-chip', col);
      chip.style.background = hexCss(entry.color);
      el('div', 'tk-podium-name', col, entry.name);
      el('div', 'tk-podium-time', col, formatLapTime(entry.time));
    }

    // full standings table
    const table = el('div', 'tk-results-table', content);
    const headRow = el('div', 'tk-results-row tk-results-thead', table);
    el('span', 'tk-col-place', headRow, '#');
    el('span', 'tk-col-name', headRow, 'Racer');
    el('span', 'tk-col-time', headRow, 'Total');
    el('span', 'tk-col-best', headRow, 'Best Lap');
    for (const entry of order) {
      const row = el('div', `tk-results-row${entry.isPlayer ? ' tk-results-player' : ''}`, table);
      el('span', 'tk-col-place', row, String(entry.place));
      const nameCell = el('span', 'tk-col-name', row);
      const chip = el('span', 'tk-results-chip', nameCell);
      chip.style.background = hexCss(entry.color);
      el('span', '', nameCell, entry.name + (entry.isPlayer ? ' (you)' : ''));
      el('span', 'tk-col-time', row, entry.finished ? formatLapTime(entry.time) : '—');
      el('span', 'tk-col-best', row, formatLapTime(entry.bestLap));
    }
  }

  // =========================================================================
  // LOADING
  // =========================================================================
  {
    const s = screens.loading;
    s.classList.add('tk-opaque');
    const wrap = el('div', 'tk-loading-wrap', s);
    el('div', 'tk-spinner', wrap);
    el('div', 'tk-loading-text', wrap, 'Building world…');
  }

  // =========================================================================
  // navigation plumbing
  // =========================================================================
  function setNav(list, index = 0) {
    navButtons = list || [];
    navIndex = Math.max(0, Math.min(index, Math.max(0, navButtons.length - 1)));
    paintNav();
  }

  function paintNav() {
    navButtons.forEach((b, i) => b.classList.toggle('tk-nav-focus', i === navIndex));
  }

  function moveNav(delta) {
    if (navButtons.length === 0) return;
    navIndex = (navIndex + delta + navButtons.length) % navButtons.length;
    paintNav();
    sfx('menu-move');
  }

  function activateNav() {
    const b = navButtons[navIndex];
    if (b) b.click();
  }

  // Per-screen keyboard handlers. Returns a cleanup fn.
  function attachKeys(screen, handler) {
    const fn = (e) => {
      // stop the key from reaching anything else; menus own input while open
      if (['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'Enter', ' ', 'Backspace'].includes(e.key)) {
        e.preventDefault();
      }
      handler(e);
    };
    window.addEventListener('keydown', fn);
    return () => window.removeEventListener('keydown', fn);
  }

  const keyHandlers = {
    title: (e) => {
      if (e.key === 'Enter' || e.key === ' ') { sfx('menu-select'); goto('trackSelect'); }
    },
    trackSelect: (e) => {
      switch (e.key) {
        case 'ArrowLeft':
          if (trackSection === 'track') { trackIndex = (trackIndex + TRACKS.length - 1) % TRACKS.length; sfx('menu-move'); }
          else if (trackSection === 'laps') { lapIndex = (lapIndex + LAPS_OPTIONS.length - 1) % LAPS_OPTIONS.length; sfx('menu-move'); }
          else { diffIndex = (diffIndex + DIFFICULTIES.length - 1) % DIFFICULTIES.length; sfx('menu-move'); }
          refreshTrackSelect();
          break;
        case 'ArrowRight':
          if (trackSection === 'track') { trackIndex = (trackIndex + 1) % TRACKS.length; sfx('menu-move'); }
          else if (trackSection === 'laps') { lapIndex = (lapIndex + 1) % LAPS_OPTIONS.length; sfx('menu-move'); }
          else { diffIndex = (diffIndex + 1) % DIFFICULTIES.length; sfx('menu-move'); }
          refreshTrackSelect();
          break;
        case 'ArrowDown':
          // cycle focus zone: track -> laps -> difficulty -> track
          trackSection = trackSection === 'track' ? 'laps' : trackSection === 'laps' ? 'difficulty' : 'track';
          sfx('menu-move');
          refreshTrackSelect();
          break;
        case 'ArrowUp':
          trackSection = trackSection === 'track' ? 'difficulty' : trackSection === 'difficulty' ? 'laps' : 'track';
          sfx('menu-move');
          refreshTrackSelect();
          break;
        case 'Enter':
        case ' ':
          selectTrack();
          break;
        case 'Escape':
        case 'Backspace':
          sfx('menu-back');
          goto('title');
          break;
        default: break;
      }
    },
    charSelect: (e) => {
      switch (e.key) {
        case 'ArrowLeft':
          charIndex = (charIndex + CHARACTERS.length - 1) % CHARACTERS.length;
          refreshCharSelect();
          sfx('menu-move');
          break;
        case 'ArrowRight':
          charIndex = (charIndex + 1) % CHARACTERS.length;
          refreshCharSelect();
          sfx('menu-move');
          break;
        case 'Enter':
        case ' ':
          pickCharacter();
          break;
        case 'Backspace':
        case 'Escape':
        case 'x':
        case 'X':
          sfx('menu-back');
          goto('trackSelect');
          break;
        default: break;
      }
    },
    pause: (e) => {
      switch (e.key) {
        case 'ArrowUp': moveNav(-1); break;
        case 'ArrowDown': moveNav(1); break;
        case 'Enter': activateNav(); break;
        case 'Escape':
          sfx('menu-select');
          callbacks?.onResume?.();
          break;
        default: break;
      }
    },
    results: (e) => {
      switch (e.key) {
        case 'ArrowUp': moveNav(-1); break;
        case 'ArrowDown': moveNav(1); break;
        case 'ArrowLeft': moveNav(-1); break;
        case 'ArrowRight': moveNav(1); break;
        case 'Enter': activateNav(); break;
        default: break;
      }
    },
    loading: () => { /* no input during world build */ },
  };

  function goto(screen, data) {
    if (!screens[screen]) return;
    // teardown previous screen listeners
    if (activeCleanup) { activeCleanup(); activeCleanup = null; }
    for (const name of Object.keys(screens)) screens[name].style.display = 'none';

    current = screen;
    screens[screen].style.display = 'flex';
    root.style.pointerEvents = screen === 'loading' ? 'none' : 'auto';

    switch (screen) {
      case 'title':
        break;
      case 'trackSelect':
        refreshTrackSelect();
        break;
      case 'charSelect':
        refreshCharSelect();
        break;
      case 'pause':
        setNav(screens.pause._nav, 0);
        break;
      case 'results':
        renderResults(data);
        setNav(screens.results._nav, 0);
        break;
      case 'loading':
        break;
      default: break;
    }

    activeCleanup = attachKeys(screen, keyHandlers[screen] || (() => {}));
  }

  function show(screen, data) {
    goto(screen, data);
  }

  function hide() {
    if (activeCleanup) { activeCleanup(); activeCleanup = null; }
    for (const name of Object.keys(screens)) screens[name].style.display = 'none';
    root.style.pointerEvents = 'none';
    current = null;
    navButtons = [];
  }

  // initial state: nothing visible until main calls show('title')
  root.style.pointerEvents = 'none';

  return {
    element: root,
    show,
    hide,
    get current() { return current; },
  };
}