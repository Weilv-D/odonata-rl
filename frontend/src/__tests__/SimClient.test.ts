import * as THREE from 'three';
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { ConsoleStore } from '../state/ConsoleStore';
import { SimClient } from '../net/SimClient';
import {
  KinematicJitterBuffer,
  computeAdaptiveJitterDelayMs,
  computeNonPoseVisualSig,
  unwrapAngleNear,
  unwrapWingPhase,
} from '../scene/DragonflyScene';
import { makeMockFrame } from './mockFrame';

class MockWebSocket {
  public static readonly CONNECTING = 0;
  public static readonly OPEN = 1;
  public static readonly CLOSING = 2;
  public static readonly CLOSED = 3;
  public static instances: MockWebSocket[] = [];

  public readyState = MockWebSocket.CONNECTING;
  public bufferedAmount = 0;
  public sent: string[] = [];
  public onopen: (() => void) | null = null;
  public onclose: (() => void) | null = null;
  public onerror: (() => void) | null = null;
  public onmessage: ((ev: { data: string }) => void) | null = null;

  constructor(public readonly url: string) {
    MockWebSocket.instances.push(this);
  }

  public send(data: string): void {
    this.sent.push(data);
  }

  public close(): void {
    this.readyState = MockWebSocket.CLOSED;
    this.onclose?.();
  }

  public triggerOpen(): void {
    this.readyState = MockWebSocket.OPEN;
    this.onopen?.();
  }

  public triggerMessage(data: string): void {
    this.onmessage?.({ data });
  }
}

describe('SimClient WebSocket integration, delta rehydration, watchdog & phase unwrapping', () => {
  const origWS = globalThis.WebSocket;
  const origFetch = globalThis.fetch;
  let fetchUrls: string[] = [];

  beforeEach(() => {
    vi.useFakeTimers({
      toFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval', 'Date', 'performance'],
    });
    MockWebSocket.instances = [];
    fetchUrls = [];
    vi.stubGlobal('WebSocket', MockWebSocket);
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: string | URL) => {
        const url = String(input);
        fetchUrls.push(url);
        if (url.startsWith('/api/policies')) {
          return { ok: true, status: 200, json: async () => ({ policies: [{ id: 'classical', label: 'Classical', compatible: true }] }) };
        }
        if (url.startsWith('/api/config')) {
          return { ok: true, status: 200, json: async () => ({ bounds: { mass_scale: [0.7, 1.4] } }) };
        }
        return { ok: true, status: 200, json: async () => ({}) };
      }),
    );
  });

  afterEach(() => {
    vi.stubGlobal('WebSocket', origWS);
    vi.stubGlobal('fetch', origFetch);
    vi.useRealTimers();
  });

  it('negotiates delta_session on WS open, rehydrates immutably, guards malformed JSON/null, and handles refreshPolicies?refresh=1', async () => {
    // T-H07 & F-P1-03 FIX: Full MockWebSocket integration test (reverting onopen/onmessage/rehydrate MUST fail!)
    const store = new ConsoleStore();
    const client = new SimClient(store);
    const rawFrames: number[] = [];
    client.onRawLiveFrame = (f) => rawFrames.push(f.t);

    client.connect();
    expect(MockWebSocket.instances).toHaveLength(1);
    const ws = MockWebSocket.instances[0];
    ws.triggerOpen();

    // Must immediately negotiate delta_session=true and fetch /api/policies + /api/config
    const initMsgs = ws.sent.map((s) => JSON.parse(s));
    expect(initMsgs.some((m) => m.type === 'set_params' && m.delta_session === true)).toBe(true);
    await vi.waitFor(() => expect(store.configBounds?.mass_scale).toEqual([0.7, 1.4]));
    expect(fetchUrls).toContain('/api/config');

    // Malformed JSON, JSON null, array, and error receipts must NOT throw or crash the stream
    expect(() => ws.triggerMessage('{not json')).not.toThrow();
    expect(() => ws.triggerMessage('null')).not.toThrow();
    expect(() => ws.triggerMessage('[1,2,3]')).not.toThrow();
    expect(() => ws.triggerMessage(JSON.stringify({ type: 'error', message: 'bad cmd' }))).not.toThrow();
    expect(store.logs.some((l) => l.message.includes('bad cmd'))).toBe(true);

    // Orphan delta frame before first full session is dropped safely
    const orphanObj = { ...makeMockFrame({ t: 0.01 }) } as Partial<ReturnType<typeof makeMockFrame>>;
    delete orphanObj.session;
    ws.triggerMessage(JSON.stringify(orphanObj));
    expect(store.liveFrame).toBeNull();

    // Full frame caches authoritative session; subsequent delta frame rehydrates WITHOUT mutating input object
    const f1 = makeMockFrame({ t: 0.02 });
    ws.triggerMessage(JSON.stringify(f1));
    expect(store.liveFrame?.t).toBe(0.02);
    const cachedSession = store.liveFrame!.session;

    const f2Raw = { ...makeMockFrame({ t: 0.03 }) } as Partial<ReturnType<typeof makeMockFrame>>;
    delete f2Raw.session;
    const r2 = client.rehydrateDeltaFrame(f2Raw);
    expect(r2).not.toBeNull();
    expect(r2!.session).toBe(cachedSession);
    expect(f2Raw.session).toBeUndefined(); // Input object NOT mutated (F-P1-03)

    ws.triggerMessage(JSON.stringify(f2Raw));
    expect(store.liveFrame?.t).toBe(0.03);
    expect(store.liveFrame?.session).toBe(cachedSession);
    expect(rawFrames).toEqual([0.02, 0.03]);

    // Backpressure drops high-rate rc_input when bufferedAmount > 65536 but keeps critical commands
    ws.bufferedAmount = 70_000;
    expect(client.send({ type: 'rc_input', roll: 0.2 })).toBe(false);
    expect(client.send({ type: 'flight_action', action: 'emergency_kill' })).toBe(true);
    ws.bufferedAmount = 0;

    // refreshPolicies() must request /api/policies?refresh=1 (F-P1-03)
    client.refreshPolicies();
    await vi.waitFor(() => expect(fetchUrls).toContain('/api/policies?refresh=1'));

    // 4.5s silent-stream watchdog closes stale socket & clears lastSession & triggers reconnect!
    vi.advanceTimersByTime(6500);
    expect(ws.readyState).toBe(MockWebSocket.CLOSED);
    expect(client.rehydrateDeltaFrame(f2Raw)).toBeNull(); // lastSession cleared on close (F-P3-03)
    vi.advanceTimersByTime(1100);
    expect(MockWebSocket.instances).toHaveLength(2);

    client.dispose();
  });

  it('unwraps 2*pi wing phase forward at high speed / 2x time_scale without crank reversal', () => {
    const twoPi = Math.PI * 2;
    // General angle unwrap across 2*pi boundary
    const unwrappedFwd = unwrapAngleNear(6.20, 0.10);
    expect(unwrappedFwd).toBeCloseTo(0.10 + twoPi, 5);
    const unwrappedBack = unwrapAngleNear(0.05, 6.25);
    expect(unwrappedBack).toBeCloseTo(6.25 - twoPi, 5);

    // V-P1-02: At f=15 Hz & time_scale=2.0 with 60 Hz frame coalescing (simDt=0.04 s),
    // true advance is 2*pi*15*0.04 = 3.77 rad (> pi!). unwrapWingPhase MUST advance +3.77 rad, NOT -2.51 rad!
    const prev = 1.0;
    const trueNext = prev + twoPi * 15.0 * 0.04;
    const rawWrapped = trueNext % twoPi;
    const unwrapped = unwrapWingPhase(prev, rawWrapped, 15.0, 0.04);
    expect(unwrapped).toBeCloseTo(trueNext, 4);
    expect(unwrapped - prev).toBeGreaterThan(Math.PI);

    // Even > 1 full revolution (e.g. f=16 Hz, simDt=0.07 s -> ~7.04 rad) stays strictly forward
    const trueFast = prev + twoPi * 16.0 * 0.07;
    const unwrappedFast = unwrapWingPhase(prev, trueFast % twoPi, 16.0, 0.07);
    expect(unwrappedFast).toBeCloseTo(trueFast, 4);
  });

  it('queues refreshPolicies(?refresh=1) when called while initial fetchPolicies is still in flight (F-P2-03)', async () => {
    let releaseFirst!: () => void;
    const firstGate = new Promise<void>((res) => {
      releaseFirst = res;
    });
    const reqUrls: string[] = [];
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: string | URL) => {
        const url = String(input);
        reqUrls.push(url);
        if (url === '/api/policies') {
          await firstGate;
          return { ok: true, status: 200, json: async () => ({ policies: [{ id: 'classical', label: 'Classical', compatible: true }] }) };
        }
        if (url === '/api/policies?refresh=1') {
          return {
            ok: true,
            status: 200,
            json: async () => ({
              policies: [
                { id: 'classical', label: 'Classical', compatible: true },
                { id: 'run:fresh', label: 'Fresh', compatible: true },
              ],
            }),
          };
        }
        return { ok: true, status: 200, json: async () => ({ bounds: {} }) };
      }),
    );

    const store = new ConsoleStore();
    const client = new SimClient(store);
    client.connect();
    MockWebSocket.instances[0].triggerOpen();
    expect(reqUrls).toContain('/api/policies');

    // User clicks refresh while initial /api/policies is still pending -> MUST NOT be dropped!
    client.refreshPolicies();
    releaseFirst();
    await vi.waitFor(() => expect(reqUrls).toContain('/api/policies?refresh=1'));
    await vi.waitFor(() => expect(store.policies.some((p) => p.id === 'run:fresh')).toBe(true));
    client.dispose();
  });

  it('adapts KinematicJitterBuffer delay across 100Hz / 50Hz / 0.05x slow-mo and detects paused visual edits (V-P1-01/V-P1-02)', () => {
    // V-P1-02: Adaptive delay bounds
    expect(computeAdaptiveJitterDelayMs(10)).toBe(18);
    expect(computeAdaptiveJitterDelayMs(20)).toBeCloseTo(31, 1);
    expect(computeAdaptiveJitterDelayMs(200)).toBe(85);

    const outPos = new THREE.Vector3();
    const outQuat = new THREE.Quaternion();
    const outKin = { t: 0, psiF: 0, psiH: 0, fActHz: 0, airspeedMps: 0 };
    const outTheta = [0, 0, 0, 0];
    const outAbd = [0, 0];
    const outBend = [0, 0, 0, 0];

    // 50 Hz stream (20 ms step intervals): adaptive delay (~31 ms) guarantees smooth bracketed interpolation with zero underrun!
    const buf50 = new KinematicJitterBuffer();
    for (let k = 0; k < 12; k++) {
      buf50.push(makeMockFrame({ t: k * 0.02, pos: [k * 0.1, 2.0, 0] }), 1000 + k * 20);
    }
    expect(buf50.effectiveDelayMs).toBeGreaterThan(24);
    const res50 = buf50.sample(1000 + 11 * 20 + 5, outPos, outQuat, outKin, outTheta, outAbd, outBend);
    expect(res50.sampled).toBe(true);
    expect(res50.underrun).toBe(false);
    // Smoothly interpolated strictly between earlier samples, NOT snapped to newest (1.1)
    expect(outPos.x).toBeGreaterThan(0.85);
    expect(outPos.x).toBeLessThan(1.06);

    // 0.05x slow-mo (sim advances every 100 ms wall time): adaptive delay widens up to <= 85 ms and smoothly interpolates
    const bufSlow = new KinematicJitterBuffer();
    for (let k = 0; k < 10; k++) {
      bufSlow.push(makeMockFrame({ t: k * 0.01, pos: [k * 0.05, 2.0, 0] }), 2000 + k * 100);
    }
    expect(bufSlow.effectiveDelayMs).toBeGreaterThan(60);
    expect(bufSlow.effectiveDelayMs).toBeLessThanOrEqual(85);
    const resSlow = bufSlow.sample(2000 + 9 * 100 + 20, outPos, outQuat, outKin, outTheta, outAbd, outBend);
    expect(resSlow.sampled).toBe(true);
    expect(resSlow.underrun).toBe(false);
    expect(outPos.x).toBeGreaterThan(0.39);
    expect(outPos.x).toBeLessThan(0.45);

    // V-P1-01: computeNonPoseVisualSig detects paused waypoint (including middle wp) / phase / fault / target / wind edits
    const base = makeMockFrame({ t: 5.0, running: false });
    const sigBase = computeNonPoseVisualSig(base, true, true, true, true);
    expect(computeNonPoseVisualSig(base, true, true, true, true)).toBe(sigBase);
    expect(computeNonPoseVisualSig(makeMockFrame({ t: 5.0, running: false, flight_phase: 'CRASHED' }), true, true, true, true)).not.toBe(sigBase);
    expect(computeNonPoseVisualSig(makeMockFrame({ t: 5.0, running: false, target_pos: [1.5, 2.5, -1.0] }), true, true, true, true)).not.toBe(sigBase);
    expect(computeNonPoseVisualSig(makeMockFrame({ t: 5.0, running: false, servo_health: [0.3, 1, 1, 1] }), true, true, true, true)).not.toBe(sigBase);
    expect(computeNonPoseVisualSig(makeMockFrame({ t: 5.0, running: false, wind_world: [2.5, 0, -1.0] }), true, true, true, true)).not.toBe(sigBase);
    const wpMidA = makeMockFrame({ t: 5.0, running: false });
    wpMidA.session.waypoints = [[0, 2, 0], [2, 2, 2], [4, 2, 0]];
    const wpMidB = makeMockFrame({ t: 5.0, running: false });
    wpMidB.session.waypoints = [[0, 2, 0], [3, 2, 2], [4, 2, 0]];
    expect(computeNonPoseVisualSig(wpMidA, true, true, true, true)).not.toBe(computeNonPoseVisualSig(wpMidB, true, true, true, true));
    expect(computeNonPoseVisualSig(base, true, true, false, true)).not.toBe(sigBase);
  });
});
