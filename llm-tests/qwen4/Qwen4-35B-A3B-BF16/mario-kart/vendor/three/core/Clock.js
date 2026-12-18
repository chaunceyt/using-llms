// Clock — monotonic time source for the game loop (Three.js semantics).
// Uses performance.now() when available (Node 16+ and all browsers), else
// Date.now(). getDelta() returns seconds since the previous call and is
// never negative; getElapsedTime() returns the accumulated running total.

function now() {
  if (typeof performance !== 'undefined' && typeof performance.now === 'function') {
    return performance.now();
  }
  return Date.now();
}

export class Clock {
  constructor(autoStart = true) {
    this.autoStart = autoStart;
    this.startTime = 0;
    this.oldTime = 0;
    this.elapsedTime = 0;
    this.running = false;
  }

  start() {
    this.startTime = now();
    this.oldTime = this.startTime;
    this.elapsedTime = 0;
    this.running = true;
  }

  stop() {
    this.getDelta();
    this.running = false;
  }

  getDelta() {
    let diff = 0;

    if (this.autoStart && !this.running) {
      this.start();
      return 0;
    }

    if (this.running) {
      const newTime = now();
      diff = (newTime - this.oldTime) / 1000;
      this.oldTime = newTime;
      this.elapsedTime += diff;
    }

    return diff;
  }

  getElapsedTime() {
    this.getDelta();
    return this.elapsedTime;
  }
}