import { describe, it, expect } from 'vitest';
import { ConsoleStore } from '../state/ConsoleStore';
import { SimClient } from '../net/SimClient';
import { unwrapAngleNear } from '../scene/DragonflyScene';
import { makeMockFrame } from './mockFrame';

describe('SimClient delta-session rehydration & phase unwrapping', () => {
  it('rehydrates omitted cold session from cached snapshot and updates on new full session', () => {
    const store = new ConsoleStore();
    const client = new SimClient(store);

    // Delta frame arriving before first full session is safely dropped
    const orphan = { ...makeMockFrame({ t: 0.01 }) } as Partial<ReturnType<typeof makeMockFrame>>;
    delete orphan.session;
    expect(client.rehydrateDeltaFrame(orphan)).toBeNull();

    // Full frame caches authoritative session
    const f1 = makeMockFrame({ t: 0.02 });
    const r1 = client.rehydrateDeltaFrame(f1);
    expect(r1).not.toBeNull();
    expect(r1!.session.alpha_rl_setting).toBe(1.0);

    // Subsequent delta frame reuses cached immutable session reference cleanly
    const f2Raw = { ...makeMockFrame({ t: 0.03 }) } as Partial<ReturnType<typeof makeMockFrame>>;
    delete f2Raw.session;
    const r2 = client.rehydrateDeltaFrame(f2Raw);
    expect(r2).not.toBeNull();
    expect(r2!.session).toBe(r1!.session);

    // New full session replaces cache immediately
    const f3 = makeMockFrame({ t: 0.04, session: { ...f1.session, alpha_rl_setting: 0.4 } });
    const r3 = client.rehydrateDeltaFrame(f3);
    expect(r3!.session.alpha_rl_setting).toBe(0.4);

    const f4Raw = { ...makeMockFrame({ t: 0.05 }) } as Partial<ReturnType<typeof makeMockFrame>>;
    delete f4Raw.session;
    const r4 = client.rehydrateDeltaFrame(f4Raw);
    expect(r4!.session.alpha_rl_setting).toBe(0.4);
  });

  it('unwraps 2*pi wing phase transitions continuously without backward jumps', () => {
    const twoPi = Math.PI * 2;
    // Forward wrap across 2*pi boundary (6.20 -> 0.10 should advance by +0.183 rad, not jump -6.10 rad)
    const unwrappedFwd = unwrapAngleNear(6.20, 0.10);
    expect(unwrappedFwd).toBeCloseTo(0.10 + twoPi, 5);
    expect(unwrappedFwd - 6.20).toBeGreaterThan(0);
    expect(unwrappedFwd - 6.20).toBeLessThan(0.5);

    // Small backward nudge across 0 boundary (0.05 -> 6.25 should step -0.083 rad)
    const unwrappedBack = unwrapAngleNear(0.05, 6.25);
    expect(unwrappedBack).toBeCloseTo(6.25 - twoPi, 5);
    expect(Math.abs(unwrappedBack - 0.05)).toBeLessThan(0.2);

    // Multi-revolution accumulated prev angle stays continuous
    const unwrappedMulti = unwrapAngleNear(10 * twoPi + 6.1, 0.2);
    expect(unwrappedMulti - (10 * twoPi + 6.1)).toBeCloseTo(0.2 + twoPi - 6.1, 5);
  });
});
