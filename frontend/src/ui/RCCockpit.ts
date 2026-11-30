import type { RCArmState, RCFlightSubMode, RCTelemetry } from '../types';

export interface RCInputPayload {
  type: 'rc_input';
  roll: number;
  pitch: number;
  throttle: number;
  yaw: number;
  flight_mode: RCFlightSubMode;
  alpha_switch: number;
  dphi_deg: number;
  arm_state: RCArmState;
  source: 'keyboard' | 'virtual' | 'gamepad';
}

/** Unified 8-Channel RC Input Controller: Keyboard + Mode-2 Dual Virtual Sticks + Gamepad API. */
export class RCCockpit {
  public active = false;
  public flightMode: RCFlightSubMode = 'pos_hold';
  public alphaSwitch = 1.0; // 0.0 / 0.5 / 1.0
  public dphiDeg = 90.0;
  public armState: RCArmState = 'armed';

  private vThrottle = 0.5;
  private vYaw = 0.0;
  private vPitch = 0.0;
  private vRoll = 0.0;

  private keys = new Set<string>();
  private gamepadName: string | null = null;
  private gamepadActive = false;
  private draggingStick = false;
  private onEmit: (payload: RCInputPayload) => void;
  private onGamepadStatus: (name: string | null) => void;

  private leftKnob: HTMLElement | null = null;
  private rightKnob: HTMLElement | null = null;
  private tickTimer: number;

  private readonly onKeyDown: (e: KeyboardEvent) => void;
  private readonly onKeyUp: (e: KeyboardEvent) => void;
  private readonly onBlur: () => void;
  private readonly onGpConn: (e: GamepadEvent) => void;
  private readonly onGpDisc: () => void;

  constructor(
    onEmit: (payload: RCInputPayload) => void,
    onGamepadStatus: (name: string | null) => void,
  ) {
    this.onEmit = onEmit;
    this.onGamepadStatus = onGamepadStatus;

    this.onKeyDown = (e: KeyboardEvent) => {
      if (
        e.target instanceof HTMLInputElement
        || e.target instanceof HTMLTextAreaElement
        || e.target instanceof HTMLSelectElement
      ) {
        return;
      }
      if (
        this.active
        && (e.code === 'ArrowUp' || e.code === 'ArrowDown' || e.code === 'ArrowLeft' || e.code === 'ArrowRight')
      ) {
        e.preventDefault();
      }
      this.keys.add(e.code);
    };
    this.onKeyUp = (e: KeyboardEvent) => {
      this.keys.delete(e.code);
    };
    this.onBlur = () => {
      this.keys.clear();
    };
    this.onGpConn = (e: GamepadEvent) => {
      this.gamepadName = e.gamepad.id;
      this.onGamepadStatus(this.gamepadName);
    };
    this.onGpDisc = () => {
      this.gamepadName = null;
      this.gamepadActive = false;
      this.onGamepadStatus(null);
    };

    window.addEventListener('keydown', this.onKeyDown);
    window.addEventListener('keyup', this.onKeyUp);
    window.addEventListener('blur', this.onBlur);
    window.addEventListener('gamepadconnected', this.onGpConn);
    window.addEventListener('gamepaddisconnected', this.onGpDisc);
    this.tickTimer = window.setInterval(() => this.tick(), 33); // 30 Hz RC link
  }

  public dispose(): void {
    window.clearInterval(this.tickTimer);
    window.removeEventListener('keydown', this.onKeyDown);
    window.removeEventListener('keyup', this.onKeyUp);
    window.removeEventListener('blur', this.onBlur);
    window.removeEventListener('gamepadconnected', this.onGpConn);
    window.removeEventListener('gamepaddisconnected', this.onGpDisc);
  }

  public syncSwitchesFromTelemetry(rc: RCTelemetry): void {
    // Only sync auxiliary switches when backend source is external (SBUS/CRSF/HIL)
    if (rc.source === 'sbus' || rc.source === 'crsf' || rc.source === 'hil') {
      this.flightMode = rc.submode;
      this.alphaSwitch = rc.alpha_switch;
      this.dphiDeg = rc.dphi_knob_deg;
      this.armState = rc.arm_state;
    }
  }

  public setFlightMode(mode: RCFlightSubMode): void {
    this.flightMode = mode;
    if (mode === 'pos_hold') {
      this.vThrottle = 0.5;
      this.renderKnobs(this.vRoll, this.vPitch, this.vThrottle, this.vYaw);
    }
    this.emitImmediate();
  }

  public setAlphaSwitch(alpha: number): void {
    this.alphaSwitch = alpha;
    this.emitImmediate();
  }

  public setArmState(arm: RCArmState): void {
    this.armState = arm;
    this.emitImmediate();
  }

  public setDphiDeg(deg: number): void {
    this.dphiDeg = deg;
    this.emitImmediate();
  }

  private emitImmediate(): void {
    if (!this.active) return;
    this.onEmit({
      type: 'rc_input',
      roll: this.vRoll,
      pitch: this.vPitch,
      throttle: this.vThrottle,
      yaw: this.vYaw,
      flight_mode: this.flightMode,
      alpha_switch: this.alphaSwitch,
      dphi_deg: this.dphiDeg,
      arm_state: this.armState,
      source: 'virtual',
    });
  }

  public bindVirtualSticks(
    leftWell: HTMLElement,
    leftKnob: HTMLElement,
    rightWell: HTMLElement,
    rightKnob: HTMLElement,
  ): void {
    this.leftKnob = leftKnob;
    this.rightKnob = rightKnob;
    this.setupStickDrag(leftWell, leftKnob, true);
    this.setupStickDrag(rightWell, rightKnob, false);
    this.renderKnobs(0, 0, 0.5, 0);
  }

  private setupStickDrag(well: HTMLElement, knob: HTMLElement, isLeft: boolean): void {
    let dragging = false;
    const update = (ev: PointerEvent) => {
      const r = well.getBoundingClientRect();
      const cx = r.left + r.width * 0.5;
      const cy = r.top + r.height * 0.5;
      const maxR = Math.max(12, r.width * 0.36);
      let nx = (ev.clientX - cx) / maxR;
      let ny = -(ev.clientY - cy) / maxR;
      const mag = Math.hypot(nx, ny);
      if (mag > 1) {
        nx /= mag;
        ny /= mag;
      }
      if (isLeft) {
        this.vYaw = -nx;
        this.vThrottle = Math.max(0, Math.min(1, (ny + 1) * 0.5));
      } else {
        this.vRoll = nx;
        this.vPitch = ny;
      }
      this.renderKnobs(this.vRoll, this.vPitch, this.vThrottle, this.vYaw);
    };

    well.addEventListener('pointerdown', (ev) => {
      if (!this.active) return;
      dragging = true;
      this.draggingStick = true;
      this.gamepadActive = false;
      well.setPointerCapture(ev.pointerId);
      update(ev);
    });
    well.addEventListener('pointermove', (ev) => {
      if (dragging) update(ev);
    });
    const end = () => {
      if (!dragging) return;
      dragging = false;
      this.draggingStick = false;
      if (isLeft) {
        this.vYaw = 0;
        if (this.flightMode === 'pos_hold') this.vThrottle = 0.5;
      } else {
        this.vRoll = 0;
        this.vPitch = 0;
      }
      this.renderKnobs(this.vRoll, this.vPitch, this.vThrottle, this.vYaw);
    };
    well.addEventListener('pointerup', end);
    well.addEventListener('pointercancel', end);
    knob.style.touchAction = 'none';
  }

  private renderKnobs(roll: number, pitch: number, throttle: number, yaw: number): void {
    if (this.leftKnob) {
      const lx = -yaw * 30;
      const ly = -(throttle * 2 - 1) * 30;
      this.leftKnob.style.transform = `translate(${lx.toFixed(1)}px, ${ly.toFixed(1)}px)`;
    }
    if (this.rightKnob) {
      const rx = roll * 30;
      const ry = -pitch * 30;
      this.rightKnob.style.transform = `translate(${rx.toFixed(1)}px, ${ry.toFixed(1)}px)`;
    }
  }

  private pollGamepad(): { roll: number; pitch: number; throttle: number; yaw: number } | null {
    const pads = navigator.getGamepads ? navigator.getGamepads() : [];
    for (const gp of pads) {
      if (!gp || !gp.connected) continue;
      if (this.gamepadName !== gp.id) {
        this.gamepadName = gp.id;
        this.onGamepadStatus(this.gamepadName);
      }
      const lx = gp.axes[0] ?? 0;
      const ly = -(gp.axes[1] ?? 0);
      const rx = gp.axes[2] ?? 0;
      const ry = -(gp.axes[3] ?? 0);
      const moved = Math.abs(lx) > 0.06 || Math.abs(ly) > 0.06 || Math.abs(rx) > 0.06 || Math.abs(ry) > 0.06;
      if (moved) this.gamepadActive = true;
      if (this.gamepadActive && !this.draggingStick) {
        return {
          roll: rx,
          pitch: ry,
          throttle: Math.max(0, Math.min(1, (ly + 1) * 0.5)),
          yaw: -lx,
        };
      }
    }
    return null;
  }

  private tick(): void {
    if (!this.active) return;

    const gp = this.pollGamepad();
    let roll = this.vRoll;
    let pitch = this.vPitch;
    let throttle = this.vThrottle;
    let yaw = this.vYaw;
    let source: 'keyboard' | 'virtual' | 'gamepad' = 'virtual';

    let kbUsed = false;
    let kPitch = 0;
    let kRoll = 0;
    let kYaw = 0;
    let kThr = 0;
    if (this.keys.has('KeyW') || this.keys.has('ArrowUp')) { kPitch += 1; kbUsed = true; }
    if (this.keys.has('KeyS') || this.keys.has('ArrowDown')) { kPitch -= 1; kbUsed = true; }
    if (this.keys.has('KeyD') || this.keys.has('ArrowRight')) { kRoll += 1; kbUsed = true; }
    if (this.keys.has('KeyA') || this.keys.has('ArrowLeft')) { kRoll -= 1; kbUsed = true; }
    if (this.keys.has('KeyQ')) { kYaw += 1; kbUsed = true; }
    if (this.keys.has('KeyE')) { kYaw -= 1; kbUsed = true; }
    if (this.keys.has('KeyR') || this.keys.has('ShiftLeft')) { kThr += 1; kbUsed = true; }
    if (this.keys.has('KeyF') || this.keys.has('ControlLeft')) { kThr -= 1; kbUsed = true; }

    if (kbUsed) {
      this.gamepadActive = false;
      roll = kRoll * 0.85;
      pitch = kPitch * 0.85;
      yaw = kYaw * 0.85;
      if (this.flightMode === 'pos_hold') {
        throttle = 0.5 + kThr * 0.42;
      } else {
        this.vThrottle = Math.max(0, Math.min(1, this.vThrottle + kThr * 0.025));
        throttle = this.vThrottle;
      }
      source = 'keyboard';
    } else if (gp) {
      roll = gp.roll;
      pitch = gp.pitch;
      throttle = gp.throttle;
      yaw = gp.yaw;
      source = 'gamepad';
    }

    this.renderKnobs(roll, pitch, throttle, yaw);
    this.onEmit({
      type: 'rc_input',
      roll,
      pitch,
      throttle,
      yaw,
      flight_mode: this.flightMode,
      alpha_switch: this.alphaSwitch,
      dphi_deg: this.dphiDeg,
      arm_state: this.armState,
      source,
    });
  }
}
