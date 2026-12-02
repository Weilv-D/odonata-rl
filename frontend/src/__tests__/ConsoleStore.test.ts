import { describe, it, expect } from 'vitest';
import { ConsoleStore } from '../state/ConsoleStore';
import { makeMockFrame } from './mockFrame';

describe('ConsoleStore', () => {
  it('captures ref_path on every WS frame before rAF coalescing (P0-06)', () => {
    const store = new ConsoleStore();
    expect(store.refPathVersion).toBe(0);

    const pathA: [number, number, number][] = [[0, 2, 0], [3, 2, 0]];
    store.ingestLiveFrame(makeMockFrame({ t: 0.01, ref_path: pathA }));
    expect(store.refPathVersion).toBe(1);
    expect(store.latestRefPath).toEqual(pathA);

    // Subsequent frame without ref_path must NOT erase latestRefPath
    store.ingestLiveFrame(makeMockFrame({ t: 0.02 }));
    expect(store.refPathVersion).toBe(1);
    expect(store.latestRefPath).toEqual(pathA);
  });

  it('maintains O(1) circular ring buffer beyond 6000 frames and recomputes recMaxLoad on peak eviction', () => {
    const store = new ConsoleStore();
    store.toggleRecording();
    expect(store.isRecording).toBe(true);

    // Frame 0 carries a peak root_load_pct = 95%
    store.ingestLiveFrame(makeMockFrame({
      t: 0.0,
      structural: { ...makeMockFrame().structural, root_load_pct: 95.0 },
    }));
    expect(store.recMaxLoad).toBe(95.0);

    // Push 5999 normal frames (load = 40%) to fill ring to 6000
    for (let i = 1; i < 6000; i++) {
      store.ingestLiveFrame(makeMockFrame({
        t: i * 0.01,
        structural: { ...makeMockFrame().structural, root_load_pct: 40.0 },
      }));
    }
    expect(store.recordedCount).toBe(6000);
    expect(store.recMaxLoad).toBe(95.0);

    // Push frame #6000 -> evicts frame #0 (95% peak) -> recMaxLoad recomputes to 40%!
    store.ingestLiveFrame(makeMockFrame({
      t: 60.0,
      structural: { ...makeMockFrame().structural, root_load_pct: 40.0 },
    }));
    expect(store.recordedCount).toBe(6000);
    expect(store.recMaxLoad).toBe(40.0);
    expect(store.getRecordedFrame(0)?.t).toBeCloseTo(0.01, 6);
    expect(store.getRecordedFrame(5999)?.t).toBeCloseTo(60.0, 6);
    expect(store.recordedDurationS).toBeCloseTo(59.99, 2);

    // Replay slice is capped at 280 frames matching Scopes.maxLen
    store.setReplayMode(true, 5000);
    expect(store.replaySlice).toHaveLength(280);
    expect(store.replaySlice?.[0].t).toBeCloseTo(store.getRecordedFrame(5000 - 279)!.t, 6);
  });

  it('resets alerts, metrics, and stops active recording cleanly on reconnect', () => {
    const store = new ConsoleStore();
    store.toggleRecording();
    store.ingestLiveFrame(makeMockFrame({ t: 1.0, servo_health: [1, 0.3, 1, 1] }));
    expect(store.activeAlerts.length).toBeGreaterThan(0);
    expect(store.liveMetrics.n).toBe(1);
    expect(store.isRecording).toBe(true);

    store.handleReconnectReset();
    expect(store.activeAlerts).toHaveLength(0);
    expect(store.liveMetrics.n).toBe(0);
    expect(store.isRecording).toBe(false);
    expect(store.recordedCount).toBe(1); // recorded data preserved!
  });
});
