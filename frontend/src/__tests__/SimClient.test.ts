import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { ConsoleStore } from '../state/ConsoleStore';
import { SimClient } from '../net/SimClient';
import { unwrapAngleNear, unwrapWingPhase } from '../scene/DragonflyScene';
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
});
