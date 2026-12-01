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

export interface RCStickVisualRefs {
  leftWell: HTMLElement;
  leftKnob: HTMLElement;
  leftVec?: SVGLineElement | null;
  leftReadout?: HTMLElement | null;
  leftThrFill?: HTMLElement | null;
  rightWell: HTMLElement;
  rightKnob: HTMLElement;
  rightVec?: SVGLineElement | null;
  rightReadout?: HTMLElement | null;
  keyBadges?: NodeListOf<HTMLElement> | null;
}

/**
 * Unified 8-Channel RC Input Controller:
 * - Dynamic gimbal travel automatically computed from actual DOM well/knob geometry (zero hardcoded 30px!)
 * - Independent left/right multi-touch drag state (never clobbers simultaneous dual-stick input)
 * - Smooth exponential keyboard slew ramping for natural, non-twitchy W/A/S/D/Q/E/R/F flight feel
 * - Live SVG deflection vector lines, axis readouts, throttle gauge, and active key highlighting
 * - Gamepad API hot-plug support
 */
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

  // Smoothed keyboard stick state for fluid flight control
  private kRollCur = 0.0;
  private kPitchCur = 0.0;
  private kYawCur = 0.0;
  private kThrCur = 0.0;

  private keys = new Set<string>();
  private gamepadName: string | null = null;
  private gamepadActive = false;
  private leftDragging = false;
  private rightDragging = false;
  private onEmit: (payload: RCInputPayload) => void;
  private onGamepadStatus: (name: string | null) => void;

  private refs: RCStickVisualRefs | null = null;
  private lastRendered: { roll: number; pitch: number; throttle: number; yaw: number } = {
    roll: 0,
    pitch: 0,
    throttle: 0.5,
    yaw: 0,
  };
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
      this.syncKeyHighlights();
    };
    this.onKeyUp = (e: KeyboardEvent) => {
      this.keys.delete(e.code);
      this.syncKeyHighlights();
    };
    this.onBlur = () => {
      this.keys.clear();
      this.kRollCur = 0;
      this.kPitchCur = 0;
      this.kYawCur = 0;
      this.kThrCur = 0;
      this.syncKeyHighlights();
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

  public centerThrottle(): void {
    this.vThrottle = 0.5;
    this.renderKnobs(this.vRoll, this.vPitch, this.vThrottle, this.vYaw);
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

  public refreshStickGeometry(): void {
    const r = this.lastRendered;
    this.renderKnobs(r.roll, r.pitch, r.throttle, r.yaw);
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

  public bindVirtualSticks(refs: RCStickVisualRefs): void {
    this.refs = refs;
    this.setupStickDrag(refs.leftWell, refs.leftKnob, true);
    this.setupStickDrag(refs.rightWell, refs.rightKnob, false);
    this.renderKnobs(0, 0, 0.5, 0);
  }

  private computeMaxTravelPx(well: HTMLElement, knob: HTMLElement): number {
    const ww = well.clientWidth || well.getBoundingClientRect().width || 152;
    const kw = knob.clientWidth || knob.getBoundingClientRect().width || 44;
    return Math.max(22, (ww - kw) * 0.45);
  }

  private setupStickDrag(well: HTMLElement, knob: HTMLElement, isLeft: boolean): void {
    let pointerId: number | null = null;

    const update = (ev: PointerEvent) => {
      const r = well.getBoundingClientRect();
      const cx = r.left + r.width * 0.5;
      const cy = r.top + r.height * 0.5;
      const maxR = this.computeMaxTravelPx(well, knob);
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
      ev.preventDefault();
      ev.stopPropagation();
      pointerId = ev.pointerId;
      if (isLeft) this.leftDragging = true;
      else this.rightDragging = true;
      this.gamepadActive = false;
      well.classList.add('dragging');
      well.setPointerCapture(ev.pointerId);
      update(ev);
    });

    well.addEventListener('pointermove', (ev) => {
      if (pointerId === ev.pointerId) {
        ev.preventDefault();
        update(ev);
      }
    });

    const end = (ev: PointerEvent) => {
      if (pointerId !== ev.pointerId) return;
      pointerId = null;
      if (isLeft) this.leftDragging = false;
      else this.rightDragging = false;
      well.classList.remove('dragging');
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
    well.addEventListener('dblclick', () => {
      if (isLeft) this.centerThrottle();
    });
    knob.style.touchAction = 'none';
  }

  private syncKeyHighlights(): void {
    const badges = this.refs?.keyBadges;
    if (!badges) return;
    badges.forEach((b) => {
      const codes = (b.dataset.rcKey ?? '').split(',');
      const pressed = this.active && codes.some((c) => this.keys.has(c));
      b.classList.toggle('pressed', pressed);
    });
  }

  private renderKnobs(roll: number, pitch: number, throttle: number, yaw: number): void {
    this.lastRendered = { roll, pitch, throttle, yaw };
    if (!this.refs) return;

    const { leftWell, leftKnob, leftVec, leftReadout, leftThrFill, rightWell, rightKnob, rightVec, rightReadout } = this.refs;

    // Left stick: Yaw (-X) & Throttle (+Y)
    const maxL = this.computeMaxTravelPx(leftWell, leftKnob);
    const lx = -yaw * maxL;
    const ly = -(throttle * 2 - 1) * maxL;
    leftKnob.style.transform = `translate(${lx.toFixed(1)}px, ${ly.toFixed(1)}px)`;
    const leftActive = this.leftDragging || Math.abs(yaw) > 0.03 || Math.abs(throttle - 0.5) > 0.03;
    leftKnob.classList.toggle('active', leftActive);
    if (leftVec) {
      const nx = 50 + (-yaw) * 38;
      const ny = 50 - (throttle * 2 - 1) * 38;
      leftVec.setAttribute('x2', nx.toFixed(1));
      leftVec.setAttribute('y2', ny.toFixed(1));
      leftVec.style.opacity = leftActive ? '0.9' : '0.18';
    }
    if (leftThrFill) {
      leftThrFill.style.height = `${Math.round(throttle * 100)}%`;
    }
    if (leftReadout) {
      const yTxt = yaw >= 0 ? `+${yaw.toFixed(2)}` : yaw.toFixed(2);
      leftReadout.textContent = `油门 ${Math.round(throttle * 100)}% · 偏航 ${yTxt}`;
    }

    // Right stick: Roll (+X) & Pitch (+Y)
    const maxR = this.computeMaxTravelPx(rightWell, rightKnob);
    const rx = roll * maxR;
    const ry = -pitch * maxR;
    rightKnob.style.transform = `translate(${rx.toFixed(1)}px, ${ry.toFixed(1)}px)`;
    const rightActive = this.rightDragging || Math.abs(roll) > 0.03 || Math.abs(pitch) > 0.03;
    rightKnob.classList.toggle('active', rightActive);
    if (rightVec) {
      const nx = 50 + roll * 38;
      const ny = 50 - pitch * 38;
      rightVec.setAttribute('x2', nx.toFixed(1));
      rightVec.setAttribute('y2', ny.toFixed(1));
      rightVec.style.opacity = rightActive ? '0.9' : '0.18';
    }
    if (rightReadout) {
      const pTxt = pitch >= 0 ? `+${pitch.toFixed(2)}` : pitch.toFixed(2);
      const rTxt = roll >= 0 ? `+${roll.toFixed(2)}` : roll.toFixed(2);
      rightReadout.textContent = `俯仰 ${pTxt} · 滚转 ${rTxt}`;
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
      if (this.gamepadActive && !this.leftDragging && !this.rightDragging) {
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
    let tPitch = 0;
    let tRoll = 0;
    let tYaw = 0;
    let tThr = 0;
    if (this.keys.has('KeyW') || this.keys.has('ArrowUp')) { tPitch += 1; kbUsed = true; }
    if (this.keys.has('KeyS') || this.keys.has('ArrowDown')) { tPitch -= 1; kbUsed = true; }
    if (this.keys.has('KeyD') || this.keys.has('ArrowRight')) { tRoll += 1; kbUsed = true; }
    if (this.keys.has('KeyA') || this.keys.has('ArrowLeft')) { tRoll -= 1; kbUsed = true; }
    if (this.keys.has('KeyQ')) { tYaw += 1; kbUsed = true; }
    if (this.keys.has('KeyE')) { tYaw -= 1; kbUsed = true; }
    if (this.keys.has('KeyR') || this.keys.has('ShiftLeft')) { tThr += 1; kbUsed = true; }
    if (this.keys.has('KeyF') || this.keys.has('ControlLeft')) { tThr -= 1; kbUsed = true; }

    // Smooth slew for keyboard axes (snappy yet non-jerky)
    const ramp = (cur: number, target: number) => {
      const alpha = target === 0 ? 0.48 : 0.36;
      const next = cur + (target - cur) * alpha;
      return Math.abs(next) < 0.012 && target === 0 ? 0 : next;
    };
    this.kRollCur = ramp(this.kRollCur, tRoll * 0.85);
    this.kPitchCur = ramp(this.kPitchCur, tPitch * 0.85);
    this.kYawCur = ramp(this.kYawCur, tYaw * 0.85);
    this.kThrCur = ramp(this.kThrCur, tThr * 0.42);

    const kbActiveNow =
      kbUsed
      || Math.abs(this.kRollCur) > 0.01
      || Math.abs(this.kPitchCur) > 0.01
      || Math.abs(this.kYawCur) > 0.01
      || Math.abs(this.kThrCur) > 0.01;

    if (kbActiveNow && !this.leftDragging && !this.rightDragging) {
      this.gamepadActive = false;
      roll = this.kRollCur;
      pitch = this.kPitchCur;
      yaw = this.kYawCur;
      if (this.flightMode === 'pos_hold') {
        throttle = Math.max(0, Math.min(1, 0.5 + this.kThrCur));
      } else {
        if (tThr !== 0) {
          this.vThrottle = Math.max(0, Math.min(1, this.vThrottle + tThr * 0.022));
        }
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
