import { describe, it, expect } from 'vitest';
import { AlertEngine } from '../state/AlertEngine';
import { makeMockFrame } from './mockFrame';

describe('AlertEngine', () => {
  it('raises root_overload, low_soc, and motor_overtemp after sustained debounce', () => {
    const engine = new AlertEngine();
    const logs: string[] = [];
    const onLog = (_l: string, _c: string, msg: string) => { logs.push(msg); };

    // Initial tick at t=1.0 starts pending timers (onDelayMs = 150 / 250 / 300 ms)
    const f0 = makeMockFrame({
      t: 1.0,
      structural: { root_bending_Nm: [0, 0, 0, 0], root_twist_Nm: [0, 0, 0, 0], wing_bend_deg: [0, 0, 0, 0], root_load_pct: 92 },
      powertrain: { soc_pct: 12, mah_used: 400, cap_mah: 450, voltage_V: 7.3, current_A: 2, elec_power_W: 15, motor_temp_C: 80, endurance_min: 1, low_voltage: false },
    });
    expect(engine.update(f0, 1000, onLog)).toHaveLength(0);

    // Advance 0.35s sim time -> all three exceed their onDelayMs
    const f1 = makeMockFrame({
      ...f0,
      t: 1.35,
    });
    const alerts = engine.update(f1, 1350, onLog).map((a) => a.id);
    expect(alerts).toContain('root_overload');
    expect(alerts).toContain('low_soc');
    expect(alerts).toContain('motor_overtemp');
    expect(logs.length).toBeGreaterThanOrEqual(3);
  });

  it('suppresses stall and ground_effect in IDLE and ground_effect in manual mode', () => {
    const engine = new AlertEngine();
    const noop = () => {};

    const fIdle0 = makeMockFrame({
      t: 1.0,
      flight_phase: 'IDLE',
      telemetry: { ...makeMockFrame().telemetry, stall_ratio: 0.6 },
      physics: { ...makeMockFrame().physics, ground_effect_pct: 15.0 },
    });
    engine.update(fIdle0, 1000, noop);
    const fIdle1 = makeMockFrame({ ...fIdle0, t: 1.5 });
    expect(engine.update(fIdle1, 1500, noop)).toHaveLength(0);

    const fMan0 = makeMockFrame({
      t: 2.0,
      control_mode: 'manual',
      flight_phase: 'FLYING',
      physics: { ...makeMockFrame().physics, ground_effect_pct: 18.0 },
    });
    engine.update(fMan0, 2000, noop);
    const fMan1 = makeMockFrame({ ...fMan0, t: 2.5 });
    expect(engine.update(fMan1, 2500, noop).map((a) => a.id)).not.toContain('ground_effect');
  });

  it('uses wall-clock fallback when paused so resolved alerts expire instead of freezing', () => {
    const engine = new AlertEngine();
    const noop = () => {};

    // Trigger immediate fault alert (onDelayMs = 0, minHoldMs = 1200)
    const fFault = makeMockFrame({ t: 1.0, running: true, servo_health: [1, 0.4, 1, 1] });
    expect(engine.update(fFault, 1000, noop).map((a) => a.id)).toContain('fault');

    // Pause simulation and clear fault; advance wall clock in <=500ms steps past 1200ms minHoldMs
    const fFixedPaused = makeMockFrame({ t: 1.0, running: false, servo_health: [1, 1, 1, 1] });
    expect(engine.update(fFixedPaused, 1400, noop).map((a) => a.id)).toContain('fault');
    expect(engine.update(fFixedPaused, 1800, noop).map((a) => a.id)).toContain('fault');
    expect(engine.update(fFixedPaused, 2300, noop).map((a) => a.id)).not.toContain('fault');
  });

  it('clamps huge sim-time jumps (dtSim >= 2.0) instead of collapsing debounce windows', () => {
    // T-C06 FIX: Start low_soc pending BEFORE the jump so pendingSince is already armed at t=1.0!
    // Without dtSim clamping, jumping t=1.0 -> 51.0 would add 50,000 ms to nowMs and immediately fire low_soc.
    const engine = new AlertEngine();
    const noop = () => {};
    const fStart = makeMockFrame({
      t: 1.0,
      powertrain: { ...makeMockFrame().powertrain, soc_pct: 10 },
    });
    expect(engine.update(fStart, 1000, noop)).toHaveLength(0);

    // Jump sim time by +50.0 s while only 50 ms of wall time elapsed (< 250 ms onDelayMs): MUST NOT fire!
    const fJump = makeMockFrame({
      t: 51.0,
      powertrain: { ...makeMockFrame().powertrain, soc_pct: 10 },
    });
    expect(engine.update(fJump, 1050, noop)).toHaveLength(0);

    // Once real sim time advances past 250 ms debounce (t=51.30), low_soc MUST fire cleanly
    const fAfter = makeMockFrame({
      t: 51.30,
      powertrain: { ...makeMockFrame().powertrain, soc_pct: 10 },
    });
    expect(engine.update(fAfter, 1350, noop).map((a) => a.id)).toContain('low_soc');
  });
});
