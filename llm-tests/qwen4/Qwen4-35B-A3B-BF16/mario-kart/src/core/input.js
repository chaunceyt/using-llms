// Keyboard + gamepad input. Produces a per-frame analog state plus
// edge-triggered "pressed(action)" queries (true on the frame of press only).

const KEY_MAP = {
  steerLeft: ['ArrowLeft', 'KeyA'],
  steerRight: ['ArrowRight', 'KeyD'],
  throttle: ['ArrowUp', 'KeyW'],
  brake: ['ArrowDown', 'KeyS'],
  drift: ['Space'],
  item: ['ShiftLeft', 'ShiftRight', 'KeyE', 'ControlLeft'],
  pause: ['Escape', 'KeyP'],
  confirm: ['Enter', 'NumpadEnter', 'KeyZ'],
  back: ['Backspace', 'KeyX'],
  reset: ['KeyR'],
  mute: ['KeyM'],
};

// Standard gamepad mapping: 0=A, 1=B, 2=X, 3=Y, 6=LT, 7=RT, 9=Start
const PAD_MAP = {
  steerLeftAxis: true, // handled via axes[0]
  throttle: [7],
  brake: [6],
  drift: [0, 5],
  item: [2],
  pause: [9],
  confirm: [0],
  back: [1],
  reset: [3],
};

const PREVENT_DEFAULT = new Set([
  'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'Space', 'Tab',
]);

export class Input {
  constructor() {
    this.state = {
      steer: 0,      // -1 (left) .. 1 (right)
      throttle: 0,   // 0..1
      brake: 0,      // 0..1
      drift: false,
      item: false,
    };

    this._down = new Set();        // currently held key codes
    this._prevDown = new Set();    // held codes as of previous update()
    this._pressedThisFrame = new Set(); // action names pressed this frame
    this._padPrev = new Map();     // button index -> wasPressed
    this._padPressedThisFrame = new Set();
    this._gamepadIndex = null;
    this.anyInputSeen = false;

    this._onKeyDown = (e) => {
      if (PREVENT_DEFAULT.has(e.code)) e.preventDefault();
      if (!e.repeat) {
        this._down.add(e.code);
        this.anyInputSeen = true;
      }
    };
    this._onKeyUp = (e) => {
      this._down.delete(e.code);
    };
    this._onMouseDown = () => { this.anyInputSeen = true; };
    this._onGamepadConnected = (e) => { this._gamepadIndex = e.gamepad.index; };
    this._onGamepadDisconnected = () => { this._gamepadIndex = null; };

    window.addEventListener('keydown', this._onKeyDown);
    window.addEventListener('keyup', this._onKeyUp);
    window.addEventListener('mousedown', this._onMouseDown);
    window.addEventListener('gamepadconnected', this._onGamepadConnected);
    window.addEventListener('gamepaddisconnected', this._onGamepadDisconnected);
  }

  _isActionDown(action) {
    const codes = KEY_MAP[action];
    if (codes) {
      for (const c of codes) if (this._down.has(c)) return true;
    }
    const pad = this._gamepad();
    const buttons = PAD_MAP[action];
    if (pad && buttons) {
      for (const b of buttons) if (pad.buttons[b]?.pressed) return true;
    }
    return false;
  }

  _gamepad() {
    if (this._gamepadIndex === null || !navigator.getGamepads) return null;
    return navigator.getGamepads()[this._gamepadIndex] || null;
  }

  // Call exactly once per frame, before reading state / pressed().
  update() {
    this._pressedThisFrame.clear();
    for (const action of Object.keys(KEY_MAP)) {
      const codes = KEY_MAP[action];
      for (const c of codes) {
        if (this._down.has(c) && !this._prevDown.has(c)) {
          this._pressedThisFrame.add(action);
          break;
        }
      }
    }

    // gamepad button edges
    this._padPressedThisFrame.clear();
    const pad = this._gamepad();
    if (pad) {
      for (const [action, buttons] of Object.entries(PAD_MAP)) {
        if (!Array.isArray(buttons)) continue;
        for (const b of buttons) {
          const now = !!pad.buttons[b]?.pressed;
          const was = this._padPrev.get(b) || false;
          if (now && !was) this._padPressedThisFrame.add(action);
          this._padPrev.set(b, now);
        }
      }
    }

    this._prevDown = new Set(this._down);

    // analog axes
    let steer = 0;
    let throttle = 0;
    let brake = 0;
    if (this._isActionDown('steerLeft')) steer -= 1;
    if (this._isActionDown('steerRight')) steer += 1;
    if (this._isActionDown('throttle')) throttle = 1;
    if (this._isActionDown('brake')) brake = 1;

    if (pad) {
      const lx = pad.axes[0] || 0;
      if (Math.abs(lx) > 0.15) steer = Math.max(-1, Math.min(1, lx));
      const rt = pad.buttons[7]?.value || 0;
      const lt = pad.buttons[6]?.value || 0;
      if (rt > 0.05) throttle = Math.max(throttle, rt);
      if (lt > 0.05) brake = Math.max(brake, lt);
    }

    this.state.steer = steer;
    this.state.throttle = throttle;
    this.state.brake = brake;
    this.state.drift = this._isActionDown('drift');
    this.state.item = this._isActionDown('item');
  }

  // True only on the frame the action was pressed.
  pressed(action) {
    return this._pressedThisFrame.has(action) || this._padPressedThisFrame.has(action);
  }

  dispose() {
    window.removeEventListener('keydown', this._onKeyDown);
    window.removeEventListener('keyup', this._onKeyUp);
    window.removeEventListener('mousedown', this._onMouseDown);
    window.removeEventListener('gamepadconnected', this._onGamepadConnected);
    window.removeEventListener('gamepaddisconnected', this._onGamepadDisconnected);
  }
}