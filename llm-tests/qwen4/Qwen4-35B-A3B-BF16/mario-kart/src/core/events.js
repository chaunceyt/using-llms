// Global event bus. All subsystems communicate through named events.
// Event names and payload shapes are documented in CONTRACT.md.

class EventBus {
  constructor() {
    this._listeners = new Map();
  }

  on(name, fn) {
    if (!this._listeners.has(name)) this._listeners.set(name, new Set());
    this._listeners.get(name).add(fn);
    return () => this.off(name, fn);
  }

  once(name, fn) {
    const off = this.on(name, (data) => {
      off();
      fn(data);
    });
    return off;
  }

  off(name, fn) {
    const set = this._listeners.get(name);
    if (set) set.delete(fn);
  }

  emit(name, data) {
    const set = this._listeners.get(name);
    if (!set) return;
    for (const fn of [...set]) {
      try {
        fn(data);
      } catch (err) {
        console.error(`[events] listener for "${name}" threw:`, err);
      }
    }
  }

  clear() {
    this._listeners.clear();
  }
}

export const events = new EventBus();