import type { RCArmState, RCFlightSubMode, RCTelemetry } from '../types';
import { isTextEntryElement, setText } from './dom';

export interface RCInputPayload {
  type: 'rc_input';
  roll: number;
  pitch: number;
  throttle: number;
  yaw: number;
  flight_mode: RCFlightSubMode;
  alpha_switch: number;
  alpha_switch_explicit?: boolean;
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

const RC_PREVENT_CODES = new Set([
  'ArrowUp',
  'ArrowDown',
  'ArrowLeft',
  'ArrowRight',
  'PageUp',
  'PageDown',
  'Space',
]);

function applyDeadzone(v: number, dz = 0.08): number {
  const a = Math.abs(v);
  if (a <= dz) return 0;
  return Math.sign(v) * ((a - dz) / (1 - dz));
}

/**
 * Unified 8-Channel RC Input Controller:
 * - Zero forced synchronous reflows: caches gimbal travel radius on resize/layout change
 * - Safe key bindings: W/A/S/D/Q/E/R/F (plus ShiftLeft/PageUp climb, KeyC/PageDown descend; never binds Ctrl!)
 * - Independent left/right multi-touch drag state & GPU-composited transforms
 * - Smooth exponential keyboard slew ramping + Gamepad deadzone support
 */
export class RCCockpit {
  public active = false;
  /** When true (e.g. help modal / replay / paused in RC mode), suppress 30Hz stick driving and send low-rate rc_heartbeat only. */
  public heartbeatOnly = false;
  public flightMode: RCFlightSubMode = 'pos_hold';
  public alphaSwitch = 1.0; // 0.0 / 0.5 / 1.0
  public dphiDeg = 90.0;
  public armState: RCArmState = 'armed';

  private vThrottle = 0.5;
  private vYaw = 0.0;
  private vPitch = 0.0;
  private vRoll = 0.0;

  // Track last sent stick axes so switch toggles (CH6/CH7/CH8) don't zero active keyboard/gamepad input
  private lastSentRoll = 0.0;
  private lastSentPitch = 0.0;
  private lastSentThrottle = 0.5;
  private lastSentYaw = 0.0;
  private lastSentSource: 'keyboard' | 'virtual' | 'gamepad' = 'virtual';
  private lastTelemetryArm: RCArmState | null = null;
  private lastGamepadThrottle = 0.5;
  private heartbeatDivider = 0;

  // Smoothed keyboard stick state for fluid flight control
  private kRollCur = 0.0;
  private kPitchCur = 0.0;
  private kYawCur = 0.0;
  private kThrCur = 0.0;

  private keys = new Set<string>();
  private gamepadName: string | null = null;
  private gamepadActive = false;
  private gamepadIdleTicks = 0;
  private leftDragging = false;
  private rightDragging = false;
  private onEmit: (payload: RCInputPayload) => void;
  private onGamepadStatus: (name: string | null) => void;
  private onHeartbeat?: () => void;
  private stickCleanups: (() => void)[] = [];

  private refs: RCStickVisualRefs | null = null;
  private cachedLeftMaxTravel = 52;
  private cachedRightMaxTravel = 52;
  private geomDirty = true;
  private lastRendered = {
    roll: Number.NaN,
    pitch: Number.NaN,
    throttle: Number.NaN,
    yaw: Number.NaN,
    leftDrag: false,
    rightDrag: false,
  };
  private wasActive = false;
  private tickTimer: number;

  private readonly onKeyDown: (e: KeyboardEvent) => void;
  private readonly onKeyUp: (e: KeyboardEvent) => void;
  private readonly onBlur: () => void;
  private readonly onGpConn: (e: GamepadEvent) => void;
  private readonly onGpDisc: () => void;

  constructor(
    onEmit: (payload: RCInputPayload) => void,
    onGamepadStatus: (name: string | null) => void,
    onHeartbeat?: () => void,
  ) {
    this.onEmit = onEmit;
    this.onGamepadStatus = onGamepadStatus;
    this.onHeartbeat = onHeartbeat;

    this.onKeyDown = (e: KeyboardEvent) => {
      if (!this.active || this.heartbeatOnly) return;
      if (isTextEntryElement(e.target)) {
        return;
      }
      // Never intercept browser modifier combos (Ctrl+W, Ctrl+R, etc.)
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      if (RC_PREVENT_CODES.has(e.code)) {
        e.preventDefault();
      }
      if (!this.keys.has(e.code)) {
        this.keys.add(e.code);
        this.syncKeyHighlights();
      }
    };
    this.onKeyUp = (e: KeyboardEvent) => {
      if (this.keys.delete(e.code)) {
        this.syncKeyHighlights();
      }
    };
    this.onBlur = () => {
      this.clearKeyboardState();
      this.resetVirtualDrag(true);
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

  public clearKeyboardState(): void {
    this.keys.clear();
    this.kRollCur = 0;
    this.kPitchCur = 0;
    this.kYawCur = 0;
    this.kThrCur = 0;
    this.syncKeyHighlights();
  }

  /** Force-release any virtual stick drag (on window blur, lostpointercapture, tab hide, or deactivation). */
  public resetVirtualDrag(emitNeutral = false): void {
    const hadDrag = this.leftDragging || this.rightDragging || this.vRoll !== 0 || this.vPitch !== 0 || this.vYaw !== 0;
    this.leftDragging = false;
    this.rightDragging = false;
    this.vRoll = 0;
    this.vPitch = 0;
    this.vYaw = 0;
    if (this.flightMode === 'pos_hold') {
      this.vThrottle = 0.5;
    }
    this.refs?.leftWell.classList.remove('dragging');
    this.refs?.rightWell.classList.remove('dragging');
    this.renderKnobs(this.vRoll, this.vPitch, this.vThrottle, this.vYaw, true);
    if (emitNeutral && hadDrag && this.active) {
      this.lastSentRoll = 0;
      this.lastSentPitch = 0;
      this.lastSentYaw = 0;
      this.lastSentThrottle = this.vThrottle;
      this.lastSentSource = 'virtual';
      this.onEmit({
        type: 'rc_input',
        roll: 0,
        pitch: 0,
        throttle: this.vThrottle,
        yaw: 0,
        flight_mode: this.flightMode,
        alpha_switch: this.alphaSwitch,
        dphi_deg: this.dphiDeg,
        arm_state: this.armState,
        source: 'virtual',
      });
    }
  }

  public dispose(): void {
    window.clearInterval(this.tickTimer);
    window.removeEventListener('keydown', this.onKeyDown);
    window.removeEventListener('keyup', this.onKeyUp);
    window.removeEventListener('blur', this.onBlur);
    window.removeEventListener('gamepadconnected', this.onGpConn);
    window.removeEventListener('gamepaddisconnected', this.onGpDisc);
    for (const fn of this.stickCleanups) fn();
    this.stickCleanups = [];
  }

  /** Synchronize arm state directly from UI flight actions (takeoff / emergency_kill) so 30Hz loop never fights backend. */
  public syncArmState(arm: RCArmState): void {
    this.armState = arm;
    this.lastTelemetryArm = arm;
  }

  /** Align virtual RC switches & throttle before explicit takeoff/air-reset so 30Hz ticks never fight backend handoff. */
  public prepareForTakeoff(): void {
    if (this.armState !== 'armed') {
      this.syncArmState('armed');
    }
    if (this.flightMode === 'glide') {
      this.flightMode = 'pos_hold';
      this.vThrottle = 0.5;
      this.renderKnobs(this.vRoll, this.vPitch, this.vThrottle, this.vYaw, true);
    } else if (this.flightMode === 'stabilize' && this.vThrottle < 0.70) {
      this.vThrottle = 0.72;
      this.renderKnobs(this.vRoll, this.vPitch, this.vThrottle, this.vYaw, true);
    }
  }

  public syncSwitchesFromTelemetry(rc: RCTelemetry, forceSync = false): void {
    // Always adopt backend arm_state edge transitions (e.g. emergency_kill / takeoff) so 30Hz ticks never overwrite CH8
    if (this.lastTelemetryArm !== null && rc.arm_state !== this.lastTelemetryArm) {
      this.armState = rc.arm_state;
    }
    this.lastTelemetryArm = rc.arm_state;

    // Full switch sync on external hardware link (SBUS/CRSF/HIL) OR upon entering RC mode
    if (forceSync || rc.source === 'sbus' || rc.source === 'crsf' || rc.source === 'hil') {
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
      this.renderKnobs(this.vRoll, this.vPitch, this.vThrottle, this.vYaw, true);
    }
    this.emitImmediate();
  }

  public centerThrottle(): void {
    this.vThrottle = 0.5;
    this.renderKnobs(this.vRoll, this.vPitch, this.vThrottle, this.vYaw, true);
    this.emitImmediate();
  }

  public setAlphaSwitch(alpha: number): void {
    this.alphaSwitch = alpha;
    this.emitImmediate(true);
  }

  public setArmState(arm: RCArmState): void {
    this.armState = arm;
    this.emitImmediate();
  }

  public setDphiDeg(deg: number): void {
    this.dphiDeg = deg;
    this.emitImmediate();
  }

  /** Batch-measure stick geometry once on layout/resize (eliminates per-frame forced reflows). */
  public refreshStickGeometry(): void {
    this.geomDirty = true;
    this.measureStickGeometryIfVisible();
    if (Number.isFinite(this.lastRendered.roll)) {
      this.renderKnobs(
        this.lastRendered.roll,
        this.lastRendered.pitch,
        this.lastRendered.throttle,
        this.lastRendered.yaw,
        true,
      );
    }
  }

  private measureStickGeometryIfVisible(): boolean {
    if (!this.refs) return false;
    const { leftWell, leftKnob, rightWell, rightKnob } = this.refs;
    const lww = leftWell.clientWidth;
    const rww = rightWell.clientWidth;
    if (lww === 0 || rww === 0) return false; // Overlay is hidden -> skip work
    const lkw = leftKnob.clientWidth || 44;
    const rkw = rightKnob.clientWidth || 44;
    this.cachedLeftMaxTravel = Math.max(22, (lww - lkw) * 0.45);
    this.cachedRightMaxTravel = Math.max(22, (rww - rkw) * 0.45);
    this.geomDirty = false;
    return true;
  }

  private emitImmediate(alphaExplicit = false): void {
    if (!this.active) return;
    const payload: RCInputPayload = {
      type: 'rc_input',
      roll: this.lastSentRoll,
      pitch: this.lastSentPitch,
      throttle: this.lastSentThrottle,
      yaw: this.lastSentYaw,
      flight_mode: this.flightMode,
      alpha_switch: this.alphaSwitch,
      dphi_deg: this.dphiDeg,
      arm_state: this.armState,
      source: this.lastSentSource,
    };
    if (alphaExplicit) {
      payload.alpha_switch_explicit = true;
    }
    this.onEmit(payload);
  }

  public bindVirtualSticks(refs: RCStickVisualRefs): void {
    for (const fn of this.stickCleanups) fn();
    this.stickCleanups = [];
    this.refs = refs;
    this.geomDirty = true;
    this.setupStickDrag(refs.leftWell, refs.leftKnob, true);
    this.setupStickDrag(refs.rightWell, refs.rightKnob, false);
    this.renderKnobs(0, 0, 0.5, 0, true);
  }

  private setupStickDrag(well: HTMLElement, knob: HTMLElement, isLeft: boolean): void {
    let pointerId: number | null = null;
    let cachedRect: DOMRect | null = null;

    const update = (ev: PointerEvent) => {
      const r = cachedRect ?? well.getBoundingClientRect();
      const cx = r.left + r.width * 0.5;
      const cy = r.top + r.height * 0.5;
      const maxR = isLeft ? this.cachedLeftMaxTravel : this.cachedRightMaxTravel;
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

    const onDown = (ev: PointerEvent) => {
      if (!this.active || this.heartbeatOnly) return;
      ev.preventDefault();
      ev.stopPropagation();
      pointerId = ev.pointerId;
      this.measureStickGeometryIfVisible();
      cachedRect = well.getBoundingClientRect();
      if (isLeft) this.leftDragging = true;
      else this.rightDragging = true;
      this.gamepadActive = false;
      well.classList.add('dragging');
      try {
        well.setPointerCapture(ev.pointerId);
      } catch {
        // Ignore capture failure on synthetic pointers
      }
      update(ev);
    };

    const onMove = (ev: PointerEvent) => {
      if (pointerId === ev.pointerId) {
        ev.preventDefault();
        update(ev);
      }
    };

    const releaseStick = () => {
      pointerId = null;
      cachedRect = null;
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
      this.renderKnobs(this.vRoll, this.vPitch, this.vThrottle, this.vYaw, true);
    };

    const onEnd = (ev: PointerEvent) => {
      if (pointerId !== ev.pointerId) return;
      releaseStick();
    };

    const onLostCapture = () => {
      if (pointerId !== null) releaseStick();
    };

    const onDblClick = () => {
      if (isLeft) this.centerThrottle();
    };

    well.addEventListener('pointerdown', onDown);
    well.addEventListener('pointermove', onMove);
    well.addEventListener('pointerup', onEnd);
    well.addEventListener('pointercancel', onEnd);
    well.addEventListener('lostpointercapture', onLostCapture);
    well.addEventListener('dblclick', onDblClick);
    knob.style.touchAction = 'none';

    this.stickCleanups.push(() => {
      well.removeEventListener('pointerdown', onDown);
      well.removeEventListener('pointermove', onMove);
      well.removeEventListener('pointerup', onEnd);
      well.removeEventListener('pointercancel', onEnd);
      well.removeEventListener('lostpointercapture', onLostCapture);
      well.removeEventListener('dblclick', onDblClick);
    });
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

  private renderKnobs(roll: number, pitch: number, throttle: number, yaw: number, force = false): void {
    if (!this.refs) return;
    const prev = this.lastRendered;
    if (
      !force
      && Math.abs(roll - prev.roll) < 0.002
      && Math.abs(pitch - prev.pitch) < 0.002
      && Math.abs(throttle - prev.throttle) < 0.002
      && Math.abs(yaw - prev.yaw) < 0.002
      && this.leftDragging === prev.leftDrag
      && this.rightDragging === prev.rightDrag
    ) {
      return;
    }

    if (this.geomDirty) {
      if (!this.measureStickGeometryIfVisible()) return;
    }

    this.lastRendered = {
      roll,
      pitch,
      throttle,
      yaw,
      leftDrag: this.leftDragging,
      rightDrag: this.rightDragging,
    };

    const { leftKnob, leftVec, leftReadout, leftThrFill, rightKnob, rightVec, rightReadout } = this.refs;

    // Left stick: Yaw (-X) & Throttle (+Y) — zero DOM layout reads!
    const maxL = this.cachedLeftMaxTravel;
    const lx = -yaw * maxL;
    const ly = -(throttle * 2 - 1) * maxL;
    leftKnob.style.transform = `translate3d(${lx.toFixed(1)}px, ${ly.toFixed(1)}px, 0)`;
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
      leftThrFill.style.transform = `scaleY(${Math.max(0, Math.min(1, throttle)).toFixed(3)})`;
    }
    if (leftReadout) {
      const yTxt = yaw >= 0 ? `+${yaw.toFixed(2)}` : yaw.toFixed(2);
      setText(leftReadout, `油门 ${Math.round(throttle * 100)}% · 偏航 ${yTxt}`);
    }

    // Right stick: Roll (+X) & Pitch (+Y)
    const maxR = this.cachedRightMaxTravel;
    const rx = roll * maxR;
    const ry = -pitch * maxR;
    rightKnob.style.transform = `translate3d(${rx.toFixed(1)}px, ${ry.toFixed(1)}px, 0)`;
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
      setText(rightReadout, `俯仰 ${pTxt} · 滚转 ${rTxt}`);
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
      const lx = applyDeadzone(gp.axes[0] ?? 0, 0.08);
      const ly = applyDeadzone(-(gp.axes[1] ?? 0), 0.08);
      const rx = applyDeadzone(gp.axes[2] ?? 0, 0.08);
      const ry = applyDeadzone(-(gp.axes[3] ?? 0), 0.08);
      const moved = lx !== 0 || ly !== 0 || rx !== 0 || ry !== 0;
      if (moved) {
        this.gamepadActive = true;
        this.gamepadIdleTicks = 0;
      } else if (this.gamepadActive) {
        this.gamepadIdleTicks += 1;
        if (this.gamepadIdleTicks > 45) {
          // Hand off last gamepad throttle smoothly to virtual throttle (no sudden 1.5s altitude jump)
          this.vThrottle = this.flightMode === 'pos_hold' ? 0.5 : this.lastGamepadThrottle;
          this.gamepadActive = false;
        }
      }
      if (this.gamepadActive && !this.leftDragging && !this.rightDragging) {
        const thr = Math.max(0, Math.min(1, (ly + 1) * 0.5));
        this.lastGamepadThrottle = thr;
        return {
          roll: rx,
          pitch: ry,
          throttle: thr,
          yaw: -lx,
        };
      }
    }
    return null;
  }

  private tick(): void {
    if (!this.active) {
      if (this.wasActive) {
        this.wasActive = false;
        this.clearKeyboardState();
        this.resetVirtualDrag(false);
      }
      return;
    }
    this.wasActive = true;

    // When modal/replay/pause suppresses stick driving in RC mode, keep link alive via ~3.8 Hz heartbeat (matches 4 Hz idle cadence)
    if (this.heartbeatOnly) {
      if (this.leftDragging || this.rightDragging) {
        this.resetVirtualDrag(true);
      }
      if (this.keys.size > 0) {
        this.clearKeyboardState();
      }
      const fireNow = this.heartbeatDivider === 0;
      this.heartbeatDivider = (this.heartbeatDivider + 1) % 8;
      if (fireNow) {
        this.onHeartbeat?.();
      }
      return;
    }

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
    if (this.keys.has('KeyR') || this.keys.has('ShiftLeft') || this.keys.has('ShiftRight') || this.keys.has('PageUp')) {
      tThr += 1;
      kbUsed = true;
    }
    // Never bind ControlLeft (prevents Ctrl+W closing browser tab or Ctrl+R reloading!)
    if (this.keys.has('KeyF') || this.keys.has('KeyC') || this.keys.has('PageDown')) { tThr -= 1; kbUsed = true; }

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

    const kbRightActive = Math.abs(this.kRollCur) > 0.01 || Math.abs(this.kPitchCur) > 0.01 || tRoll !== 0 || tPitch !== 0;
    const kbLeftActive = Math.abs(this.kYawCur) > 0.01 || Math.abs(this.kThrCur) > 0.01 || tYaw !== 0 || tThr !== 0;
    const kbActiveNow = kbUsed || kbRightActive || kbLeftActive;

    // Decoupled per-stick blending: dragging one virtual gimbal still lets keyboard drive the other stick!
    if (kbActiveNow && (!this.leftDragging || !this.rightDragging)) {
      this.gamepadActive = false;
      if (!this.rightDragging) {
        roll = this.kRollCur;
        pitch = this.kPitchCur;
      }
      if (!this.leftDragging) {
        yaw = this.kYawCur;
        if (this.flightMode === 'pos_hold') {
          throttle = Math.max(0, Math.min(1, 0.5 + this.kThrCur));
        } else {
          if (tThr !== 0) {
            this.vThrottle = Math.max(0, Math.min(1, this.vThrottle + tThr * 0.022));
          }
          throttle = this.vThrottle;
        }
      }
      source = (this.leftDragging || this.rightDragging) ? 'virtual' : 'keyboard';
    } else if (gp) {
      roll = gp.roll;
      pitch = gp.pitch;
      throttle = gp.throttle;
      yaw = gp.yaw;
      source = 'gamepad';
    }

    this.lastSentRoll = roll;
    this.lastSentPitch = pitch;
    this.lastSentThrottle = throttle;
    this.lastSentYaw = yaw;
    this.lastSentSource = source;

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
