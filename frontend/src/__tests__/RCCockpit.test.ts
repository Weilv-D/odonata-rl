import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { RCCockpit, type RCInputPayload } from '../ui/RCCockpit';

describe('RCCockpit', () => {
  const activeCockpits: RCCockpit[] = [];

  const createCockpit = (
    onEmit: (p: RCInputPayload) => void,
    onGp: (name: string | null) => void = () => {},
    onHb?: () => void,
  ): RCCockpit => {
    const rc = new RCCockpit(onEmit, onGp, onHb);
    activeCockpits.push(rc);
    return rc;
  };

  beforeEach(() => {
    vi.useFakeTimers();
  });

  afterEach(() => {
    // T-C08 FIX: Always dispose every RCCockpit instance even if an assertion fails (no leaked 33 ms timers!)
    while (activeCockpits.length > 0) {
      activeCockpits.pop()!.dispose();
    }
    vi.useRealTimers();
  });

  it('sends ~4 Hz rc_heartbeat only when heartbeatOnly=true (no 30 Hz stick spam)', () => {
    const emitted: RCInputPayload[] = [];
    let heartbeats = 0;
    const rc = createCockpit(
      (p) => emitted.push(p),
      () => {},
      () => { heartbeats += 1; },
    );

    rc.active = true;
    rc.heartbeatOnly = true;

    // Advance 660 ms (~20 ticks at 33ms) -> 3 heartbeats (~3.8 Hz with immediate first beat), ZERO rc_input payloads
    vi.advanceTimersByTime(660);
    expect(emitted).toHaveLength(0);
    expect(heartbeats).toBe(3);
  });

  it('accepts BOTH ShiftLeft and ShiftRight for throttle climb and clears cleanly on blur', () => {
    // T-H07 FIX: Explicitly test BOTH ShiftLeft and ShiftRight!
    for (const code of ['ShiftLeft', 'ShiftRight']) {
      const emitted: RCInputPayload[] = [];
      const rc = createCockpit((p) => emitted.push(p));
      rc.active = true;

      window.dispatchEvent(new KeyboardEvent('keydown', { code }));
      vi.advanceTimersByTime(200);
      expect(emitted.length).toBeGreaterThan(0);
      expect(emitted[emitted.length - 1].throttle).toBeGreaterThan(0.55);

      window.dispatchEvent(new Event('blur'));
      emitted.length = 0;
      vi.advanceTimersByTime(100);
      expect(emitted.length).toBeGreaterThan(0);
      expect(emitted[emitted.length - 1].throttle).toBeCloseTo(0.5, 2);
      rc.dispose();
    }
  });

  it('syncs armState on backend edge changes without overwriting local switch edits and emits explicit alpha flag', () => {
    const emitted: RCInputPayload[] = [];
    const rc = createCockpit((p) => emitted.push(p));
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

    // Local switch change via setFlightMode / setAlphaSwitch must NOT be clobbered by stale unchanged telemetry
    rc.setFlightMode('stabilize');
    rc.setAlphaSwitch(0.5);
    expect(emitted[emitted.length - 1].alpha_switch).toBe(0.5);
    expect(emitted[emitted.length - 1].alpha_switch_explicit).toBe(true);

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
    expect(rc.flightMode).toBe('stabilize');
    expect(rc.alphaSwitch).toBe(0.5);

    // Backend transitions arm_state to 'kill' -> cockpit adopts 'kill'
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

    // emitImmediate preserves current non-zero stick axes
    window.dispatchEvent(new KeyboardEvent('keydown', { code: 'KeyW' }));
    vi.advanceTimersByTime(150);
    const prevPitch = emitted[emitted.length - 1].pitch;
    expect(prevPitch).toBeGreaterThan(0.3);
    emitted.length = 0;
    rc.setDphiDeg(120);
    expect(emitted).toHaveLength(1);
    expect(emitted[0].dphi_deg).toBe(120);
    expect(emitted[0].pitch).toBeCloseTo(prevPitch, 3);
  });

  it('releases virtual drag via real window blur & lostpointercapture, unlocks keyboard, and allows 1-stick+keyboard mix', () => {
    // T-C08 & T-H07 FIX: Drive real pointerdown/lostpointercapture/blur (NOT manual resetVirtualDrag!)
    const emitted: RCInputPayload[] = [];
    const rc = createCockpit((p) => emitted.push(p));
    rc.active = true;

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

    // Real pointerdown off-center on right stick (clientX=110 -> +roll, clientY=10 -> +pitch)
    const downEv = new MouseEvent('pointerdown', { clientX: 110, clientY: 10, bubbles: true });
    Object.defineProperty(downEv, 'pointerId', { value: 1 });
    rightWell.dispatchEvent(downEv);
    vi.advanceTimersByTime(66);
    expect(emitted.length).toBeGreaterThan(0);
    const dragged = emitted[emitted.length - 1];
    expect(dragged.roll).toBeGreaterThan(0.5);
    expect(dragged.pitch).toBeGreaterThan(0.5);

    // 1-stick drag + keyboard mixed control: while right stick is dragged, KeyQ still drives yaw!
    window.dispatchEvent(new KeyboardEvent('keydown', { code: 'KeyQ' }));
    vi.advanceTimersByTime(150);
    expect(emitted[emitted.length - 1].yaw).toBeGreaterThan(0.3);
    expect(emitted[emitted.length - 1].roll).toBeGreaterThan(0.5);
    window.dispatchEvent(new KeyboardEvent('keyup', { code: 'KeyQ' }));

    // Real window blur releases drag and emits neutral axes
    emitted.length = 0;
    window.dispatchEvent(new Event('blur'));
    expect(emitted.length).toBeGreaterThanOrEqual(1);
    expect(emitted[0].roll).toBe(0);
    expect(emitted[0].pitch).toBe(0);

    // After blur release, keyboard KeyW drives pitch cleanly (proving right stick unlocked!)
    window.dispatchEvent(new KeyboardEvent('keydown', { code: 'KeyW' }));
    vi.advanceTimersByTime(150);
    expect(emitted[emitted.length - 1].pitch).toBeGreaterThan(0.3);
    window.dispatchEvent(new KeyboardEvent('keyup', { code: 'KeyW' }));

    // Real lostpointercapture also releases drag cleanly
    rightWell.dispatchEvent(downEv);
    vi.advanceTimersByTime(40);
    expect(emitted[emitted.length - 1].roll).toBeGreaterThan(0.5);
    rightWell.dispatchEvent(new Event('lostpointercapture'));
    vi.advanceTimersByTime(40);
    expect(emitted[emitted.length - 1].roll).toBe(0);
  });

  it('ignores keyboard RC keys when focused on text input, but allows driving while focused on range/checkbox', () => {
    const emitted: RCInputPayload[] = [];
    const rc = createCockpit((p) => emitted.push(p));
    rc.active = true;

    const textInput = document.createElement('input');
    textInput.type = 'text';
    document.body.appendChild(textInput);
    const rangeInput = document.createElement('input');
    rangeInput.type = 'range';
    document.body.appendChild(rangeInput);

    try {
      // Keydown targeted at text input MUST be ignored
      textInput.dispatchEvent(new KeyboardEvent('keydown', { code: 'KeyW', bubbles: true }));
      vi.advanceTimersByTime(150);
      expect(emitted[emitted.length - 1].pitch).toBe(0);

      // Keydown targeted at range slider MUST NOT block RC flight (F-P2-03)
      rangeInput.dispatchEvent(new KeyboardEvent('keydown', { code: 'KeyW', bubbles: true }));
      vi.advanceTimersByTime(150);
      expect(emitted[emitted.length - 1].pitch).toBeGreaterThan(0.3);
    } finally {
      textInput.remove();
      rangeInput.remove();
    }
  });

  it('prepareForTakeoff clears kill/rth locks, exits glide to pos_hold, and raises low stabilize throttle to hover authority', () => {
    const emitted: RCInputPayload[] = [];
    const rc = createCockpit((p) => emitted.push(p));
    rc.active = true;

    // From CH8=rth + glide -> prepareForTakeoff arms CH8 and switches to pos_hold
    rc.setArmState('rth');
    rc.setFlightMode('glide');
    rc.prepareForTakeoff();
    expect(rc.armState).toBe('armed');
    expect(rc.flightMode).toBe('pos_hold');

    // From CH8=kill + stabilize with low throttle (50% < 70%) -> arms CH8 and lifts virtual throttle to 72%
    rc.setArmState('kill');
    rc.setFlightMode('stabilize');
    emitted.length = 0;
    rc.prepareForTakeoff();
    expect(rc.armState).toBe('armed');
    expect(rc.flightMode).toBe('stabilize');
    vi.advanceTimersByTime(66);
    expect(emitted.length).toBeGreaterThan(0);
    expect(emitted[emitted.length - 1].arm_state).toBe('armed');
    expect(emitted[emitted.length - 1].throttle).toBeGreaterThanOrEqual(0.70);
  });
});
