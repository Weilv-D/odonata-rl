import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { RCCockpit, type RCInputPayload } from '../ui/RCCockpit';

describe('RCCockpit', () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it('sends 5 Hz rc_heartbeat only when heartbeatOnly=true (no 30 Hz stick spam)', () => {
    const emitted: RCInputPayload[] = [];
    let heartbeats = 0;
    const rc = new RCCockpit(
      (p) => emitted.push(p),
      () => {},
      () => { heartbeats += 1; },
    );

    rc.active = true;
    rc.heartbeatOnly = true;

    // Advance 660 ms (~20 ticks at 33ms) -> ~3-4 heartbeats, ZERO rc_input payloads
    vi.advanceTimersByTime(660);
    expect(emitted).toHaveLength(0);
    expect(heartbeats).toBeGreaterThanOrEqual(3);

    rc.dispose();
  });

  it('accepts ShiftLeft and ShiftRight for throttle climb and clears cleanly on blur', () => {
    const emitted: RCInputPayload[] = [];
    const rc = new RCCockpit((p) => emitted.push(p), () => {});
    rc.active = true;

    window.dispatchEvent(new KeyboardEvent('keydown', { code: 'ShiftRight' }));
    vi.advanceTimersByTime(200);
    expect(emitted.length).toBeGreaterThan(0);
    expect(emitted[emitted.length - 1].throttle).toBeGreaterThan(0.55);

    // Window blur clears keyboard state cleanly
    window.dispatchEvent(new Event('blur'));
    emitted.length = 0;
    vi.advanceTimersByTime(100);
    expect(emitted.length).toBeGreaterThan(0);
    expect(emitted[emitted.length - 1].throttle).toBeCloseTo(0.5, 2);

    rc.dispose();
  });

  it('syncs armState bidirectionally on backend edge changes without fighting local switches', () => {
    const emitted: RCInputPayload[] = [];
    const rc = new RCCockpit((p) => emitted.push(p), () => {});
    rc.active = true;
    expect(rc.armState).toBe('armed');

    // First telemetry observation sets baseline
    rc.syncSwitchesFromTelemetry({
      pwm: [1500, 1500, 1500, 1500, 1000, 2000, 1500, 1500],
      submode: 'pos_hold',
      alpha_switch: 1.0,
      dphi_knob_deg: 90,
      arm_state: 'armed',
      failsafe: false,
      rssi_pct: 99,
      source: 'virtual',
    });

    // Backend transitions to 'kill' (e.g. emergency_kill button) -> cockpit adopts 'kill'
    rc.syncSwitchesFromTelemetry({
      pwm: [1500, 1500, 1500, 1500, 1000, 2000, 1500, 1000],
      submode: 'pos_hold',
      alpha_switch: 1.0,
      dphi_knob_deg: 90,
      arm_state: 'kill',
      failsafe: false,
      rssi_pct: 99,
      source: 'virtual',
    });
    expect(rc.armState).toBe('kill');

    // Direct syncArmState helper updates cleanly too
    rc.syncArmState('armed');
    expect(rc.armState).toBe('armed');

    rc.dispose();
  });

  it('resets virtual drag and emits neutral axes on resetVirtualDrag(true)', () => {
    const emitted: RCInputPayload[] = [];
    const rc = new RCCockpit((p) => emitted.push(p), () => {});
    rc.active = true;

    // Simulate active virtual stick state via bindVirtualSticks + pointerdown
    const leftWell = document.createElement('div');
    const leftKnob = document.createElement('div');
    const rightWell = document.createElement('div');
    const rightKnob = document.createElement('div');
    rightWell.getBoundingClientRect = () => ({
      left: 0, top: 0, width: 120, height: 120, right: 120, bottom: 120, x: 0, y: 0, toJSON: () => ({}),
    });
    leftWell.getBoundingClientRect = rightWell.getBoundingClientRect;
    rightWell.setPointerCapture = () => {};
    leftWell.setPointerCapture = () => {};
    rc.bindVirtualSticks({ leftWell, leftKnob, rightWell, rightKnob });

    // Trigger pointerdown off-center on right stick
    rightWell.dispatchEvent(new MouseEvent('pointerdown', { clientX: 110, clientY: 10, bubbles: true }));
    emitted.length = 0;

    rc.resetVirtualDrag(true);
    expect(emitted).toHaveLength(1);
    expect(emitted[0].roll).toBe(0);
    expect(emitted[0].pitch).toBe(0);
    expect(emitted[0].yaw).toBe(0);

    rc.dispose();
  });
});
