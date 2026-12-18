// Turbo Kart — race state machine, progress, standings, laps (CONTRACT §4.4).
//
// Flow: start() → 'grid' flips to 'countdown' (3..2..1 over 3.2 s, emitting
// race:countdown {n} then race:go {}) → 'racing' → 'finished'.
//
// Lap validation: each kart must cross the 16 track checkpoints (evenly spaced
// gates on track.checkpoints[i].t) IN ORDER before crossing the start line
// (gate 0, t≈0) counts as a lap. Reversing over the line never decrements a
// lap — crossings are only detected in the forward arc direction. Lateral
// bounds (+8 m beyond the road edge) reject infield cutters.
//
// progress(kart) = (lapNumber - 1) + fraction-of-current-lap, where the
// fraction is normalized to the kart's grid spawn t so every kart starts at
// progress ≈ 0 despite the staggered grid. Finished karts get lapNumber =
// laps + 1, so progress ends ≥ laps. lapOf() clamps to `laps` (1..N).
//
// finishOrder entries: { kart, place, time, bestLap, laps } — main.js reads
// `place` off these.

import * as THREE from 'three';
import { events } from '../core/events.js';

const COUNTDOWN_TOTAL = 3.2;   // s from start() to GO
const G2_AT = 2.2;             // countdown timer values that fire each beep
const G1_AT = 1.2;
const WRONGWAY_DOT = -2;       // m/s along tangent
const WRONGWAY_DELAY = 1.2;    // s
const WRONGWAY_CLEAR = -0.5;   // hysteresis to clear the warning
const GATE_LATERAL_MARGIN = 8; // m beyond road edge still counts as "on track"
const PLAYER_FINISH_GRACE = 6; // s after player finishes before race ends

// Forward arc crossing test: does the forward arc (a → b, mod 1) contain x?
function crossedForward(a, b, x) {
  let d = b - a;
  if (d < -0.5) d += 1;        // wrapped forward over the seam
  else if (d > 0.5) d -= 1;    // wrapped backward — not a forward crossing
  if (d <= 0) return false;
  let dx = x - a;
  if (dx <= 0) dx += 1;
  return dx <= d + 1e-9;
}

export function createRace({ track, karts, laps = 3 }) {
  if (!track) throw new Error('createRace: track required');
  if (!karts || karts.length === 0) throw new Error('createRace: karts required');

  const checkpoints = track.checkpoints && track.checkpoints.length
    ? track.checkpoints
    : Array.from({ length: 16 }, (_, i) => ({ t: i / 16 }));
  const gateCount = checkpoints.length;
  const gateT = checkpoints.map((c) => (typeof c.t === 'number' ? c.t : 0));

  const race = {
    // --- public surface ---
    track,
    karts,          // exposed for ai.js rubber-banding (documented extra)
    laps,
    state: 'grid',  // 'grid' | 'countdown' | 'racing' | 'finished'
    raceTime: 0,
    canDrive: false,
    standings: [...karts],
    finishOrder: [],
    playerFinished: false,

    lapOf(kart) {
      const st = states.get(kart);
      return st ? Math.min(st.lapNum, laps) : 1;
    },

    progress(kart) {
      const st = states.get(kart);
      if (!st) return 0;
      return (st.lapNum - 1) + st.frac;
    },

    placeOf(kart) {
      const i = race.standings.indexOf(kart);
      return i < 0 ? race.standings.length : i + 1;
    },

    start() {
      resetState();
      race.state = 'countdown';
      countdownT = COUNTDOWN_TOTAL;
      emitted2 = false;
      emitted1 = false;
      events.emit('race:countdown', { n: 3 });
    },

    reset() {
      resetState();
    },

    update(dt) {
      if (race.state === 'grid') return;

      if (race.state === 'countdown') {
        countdownT -= dt;
        if (!emitted2 && countdownT <= G2_AT) {
          emitted2 = true;
          events.emit('race:countdown', { n: 2 });
        }
        if (!emitted1 && countdownT <= G1_AT) {
          emitted1 = true;
          events.emit('race:countdown', { n: 1 });
        }
        if (countdownT <= 0) {
          race.state = 'racing';
          race.canDrive = true;
          race.raceTime = 0;
          events.emit('race:go', {});
        }
        // Karts cannot move before GO (main feeds zero input), but keep
        // standings/lastT fresh so the first racing frame is consistent.
        for (const kart of karts) {
          const st = states.get(kart);
          const proj = track.project(kart.position);
          st.lastT = proj.t;
        }
        return;
      }

      // --- 'racing' or 'finished': keep simulating ---
      // raceTime also ticks after the player's grace ends the race, so late
      // finishers still get true race times.
      race.raceTime += dt;

      for (const kart of karts) {
        const st = states.get(kart);
        if (st.finished) continue; // frozen at finish

        const proj = track.project(kart.position);
        const t = proj.t;

        // --- wrong-way detection ---
        const tan = track.curve.getTangentAt(t, _tanTmp); // Vector3
        const dot = kart.velocity.x * tan.x + kart.velocity.z * tan.z;
        if (race.canDrive && dot < WRONGWAY_DOT) {
          st.wrongTimer += dt;
          if (st.wrongTimer > WRONGWAY_DELAY && !st.wrongOn) {
            st.wrongOn = true;
            events.emit('race:wrongway', { kart, on: true });
          }
        } else if (st.wrongOn && dot > WRONGWAY_CLEAR) {
          st.wrongOn = false;
          st.wrongTimer = 0;
          events.emit('race:wrongway', { kart, on: false });
        } else if (!st.wrongOn) {
          st.wrongTimer = 0;
        }

        // --- checkpoint gates (in order); the line (gate 0) completes a lap ---
        const onRoadish = Math.abs(proj.lateral) <= track.width / 2 + GATE_LATERAL_MARGIN;
        let lapCompleted = false;
        if (onRoadish && crossedForward(st.lastT, t, gateT[st.nextGate])) {
          if (st.nextGate === 0) {
            completeLap(kart, st, race.raceTime);
            lapCompleted = true;
          } else {
            st.nextGate = (st.nextGate + 1) % gateCount;
          }
        }

        // --- progress fraction: dead-reckoned forward accumulator ---
        // Honest motion accumulates symmetrically (small reversals count);
        // a gentle pull toward the absolute grid-normalized reference kills
        // integration drift. The seam only wraps on a REAL gate-validated
        // line crossing — otherwise the fraction simply holds (it never
        // regresses and never advances a phantom lap).
        let delta = t - st.lastT;
        if (delta > 0.5) delta -= 1;
        else if (delta < -0.5) delta += 1;
        if (delta > -0.05) {
          let nf = st.frac + delta;
          const ref = (t - st.spawnT + 1) % 1;
          let dd = ref - nf;
          if (dd > 0.5) dd -= 1;
          else if (dd < -0.5) dd += 1;
          if (dd > -0.01 && dd < 0.01) nf += dd * 0.25;
          if (nf >= 1) {
            if (lapCompleted) nf -= 1;
            else nf = Math.min(nf, Math.max(st.frac, 1)); // hold
          }
          if (nf < 0) nf = 0;
          st.frac = nf;
        }
        st.lastT = t;

        // --- line-hold safety net ---
        // frac pinned at the line (≥ 0.999) without a completed lap means gate
        // detections were missed (off-road gate crossings, respawn teleports).
        // frac can only reach 1.0 by integrating a FULL lap of forward arc
        // distance, so after a short hold the lap is credited directly — the
        // kart has genuinely driven it. Arming gate 0 instead would be too
        // late: the kart is usually already past the line by then.
        if (st.frac >= 0.999) {
          st.lineHoldT += dt;
          if (st.lineHoldT > 2.5) {
            st.lineHoldT = 0;
            st.frac = Math.max(0, st.frac - 1);
            completeLap(kart, st, race.raceTime);
          }
        } else {
          st.lineHoldT = 0;
        }
      }

      // --- player-finish grace timer ---
      if (race.playerFinished && race.state === 'racing') {
        playerGraceT -= dt;
        if (playerGraceT <= 0) endRace();
      }

      updateStandings();
    },
  };

  // -----------------------------------------------------------------------
  // Internals
  // -----------------------------------------------------------------------
  const states = new Map();
  let countdownT = 0;
  let emitted2 = false;
  let emitted1 = false;
  let playerGraceT = PLAYER_FINISH_GRACE;
  const _tanTmp = new THREE.Vector3();

  function initState(kart, index) {
    const proj = track.project(kart.position);
    return {
      lapNum: 1,
      nextGate: 1,           // gates 1..15, then the line (0) completes a lap
      lastT: proj.t,
      spawnT: proj.t,
      frac: 0,
      lapStart: 0,
      bestLap: null,
      finished: false,
      finishTime: null,
      place: 0,
      wrongTimer: 0,
      wrongOn: false,
      lineHoldT: 0,
      index,
    };
  }

  function resetState() {
    race.state = 'grid';
    race.canDrive = false;
    race.raceTime = 0;
    race.finishOrder.length = 0;
    race.playerFinished = false;
    playerGraceT = PLAYER_FINISH_GRACE;
    countdownT = 0;
    emitted2 = false;
    emitted1 = false;
    states.clear();
    karts.forEach((kart, i) => states.set(kart, initState(kart, i)));
    race.standings = [...karts]; // grid order until the first update
    // Reset kart-visible race side effects (items/shrunk are others' business;
    // only wrong-way flags live here).
  }

  function completeLap(kart, st, now) {
    const lapTime = now - st.lapStart;
    st.lapStart = now;
    if (st.bestLap === null || lapTime < st.bestLap) st.bestLap = lapTime;

    st.lapNum += 1;
    st.nextGate = 1;

    if (st.lapNum > laps) {
      // --- finished ---
      st.finished = true;
      st.finishTime = now;
      st.place = race.finishOrder.length + 1;
      race.finishOrder.push({
        kart, place: st.place, time: now, bestLap: st.bestLap, laps,
      });
      events.emit('kart:finish', { kart, place: st.place, time: now });
      if (kart.isPlayer) {
        race.playerFinished = true;
        playerGraceT = PLAYER_FINISH_GRACE;
      }
      if (race.finishOrder.length >= karts.length) endRace();
    } else {
      events.emit('race:lap', { kart, lap: st.lapNum });
    }
  }

  function endRace() {
    if (race.state === 'finished') return;
    race.state = 'finished';
    updateStandings();
    events.emit('race:finish', { order: race.finishOrder.slice() });
  }

  function sortKey(st, kart) {
    // finished karts first, by time ASC (smaller key = earlier finish);
    // then unfinished by progress desc (negated).
    if (st.finished) return { fin: 0, key: st.finishTime };
    return { fin: 1, key: -(st.lapNum + st.frac) };
  }

  function updateStandings() {
    const decorated = race.standings.map((kart) => {
      const st = states.get(kart);
      const k = sortKey(st, kart);
      return { kart, fin: k.fin, key: k.key, index: st.index };
    });
    decorated.sort((a, b) => {
      if (a.fin !== b.fin) return a.fin - b.fin;
      if (a.key !== b.key) return a.key - b.key;
      return a.index - b.index; // stable tie-break: grid order
    });
    const newOrder = decorated.map((d) => d.kart);
    // emit place changes
    for (let i = 0; i < newOrder.length; i++) {
      const kart = newOrder[i];
      const st = states.get(kart);
      const prev = st.lastPlace || 0;
      if (prev !== i + 1) {
        st.lastPlace = i + 1;
        if (prev > 0) events.emit('race:place', { kart, place: i + 1, prevPlace: prev });
      }
    }
    race.standings = newOrder;
  }

  resetState();
  return race;
}