import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { SoundEngine } from '../audio/SoundEngine';
import type { SimClient } from '../net/SimClient';
import { ConsoleStore } from '../state/ConsoleStore';
import { HudOverlay } from '../ui/HudOverlay';
import { LeftDock } from '../ui/LeftDock';
import type { RCCockpit } from '../ui/RCCockpit';
import { RightDock } from '../ui/RightDock';
import { ScopesRenderer } from '../ui/Scopes';
import { TopBar } from '../ui/TopBar';
import { makeMockFrame } from './mockFrame';

function createMock2dContext() {
  const strokeStyles: string[] = [];
  const ctx = {
    strokeStyles,
    clearRect: vi.fn(),
    fillRect: vi.fn(),
    strokeRect: vi.fn(),
    beginPath: vi.fn(),
    closePath: vi.fn(),
    moveTo: vi.fn(),
    lineTo: vi.fn(),
    arc: vi.fn(),
    arcTo: vi.fn(),
    quadraticCurveTo: vi.fn(),
    rect: vi.fn(),
    clip: vi.fn(),
    stroke: vi.fn(() => {
      strokeStyles.push(String(ctx.strokeStyle));
    }),
    fill: vi.fn(),
    save: vi.fn(),
    restore: vi.fn(),
    translate: vi.fn(),
    rotate: vi.fn(),
    scale: vi.fn(),
    setLineDash: vi.fn(),
    fillText: vi.fn(),
    drawImage: vi.fn(),
    measureText: vi.fn((txt: string) => ({ width: txt.length * 6 })),
    createLinearGradient: vi.fn(() => ({ addColorStop: vi.fn() })),
    createRadialGradient: vi.fn(() => ({ addColorStop: vi.fn() })),
    font: '',
    fillStyle: '',
    strokeStyle: '',
    lineWidth: 1,
    textAlign: 'left',
    textBaseline: 'alphabetic',
    globalAlpha: 1,
  };
  return ctx;
}

function makeCanvas(w = 240, h = 140) {
  const cv = document.createElement('canvas');
  cv.width = w;
  cv.height = h;
  cv.getBoundingClientRect = () => ({
    left: 0, top: 0, width: w, height: h, right: w, bottom: h, x: 0, y: 0, toJSON: () => ({}),
  });
  const ctx = createMock2dContext();
  vi.spyOn(cv, 'getContext').mockReturnValue(ctx as unknown as CanvasRenderingContext2D);
  return { cv, ctx };
}

describe('ScopesRenderer, HudOverlay, SoundEngine & ConsoleStore replay ref_path', () => {
  beforeEach(() => {
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockImplementation(
      () => createMock2dContext() as unknown as CanvasRenderingContext2D,
    );
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('ScopesRenderer flushes pending staggered sample on pause AND repaints on paused alpha/RC edits (F-P1-01)', () => {
    const fCv = makeCanvas();
    const rCv = makeCanvas();
    const rcCv = makeCanvas();
    const uCv = makeCanvas();
    const scopes = new ScopesRenderer(fCv.cv, rCv.cv, rcCv.cv, uCv.cv);
    const vis = { force: true, residual: true, rc: true, uvlm: false };

    const f1 = makeMockFrame({ t: 1.0, running: true });
    scopes.pushAndDraw(f1, null, null, vis);
    fCv.ctx.clearRect.mockClear();
    rCv.ctx.clearRect.mockClear();
    rcCv.ctx.clearRect.mockClear();

    // Staggered off-slot frame pushes sample without drawing (pushSampleOnly sets pendingDraw=true)
    const f2 = makeMockFrame({ t: 1.01, running: true });
    expect(scopes.pushSampleOnly(f2)).toBe(true);
    expect(fCv.ctx.clearRect).toHaveBeenCalledTimes(0);

    // Simulation pauses on the SAME timestamp t=1.01 -> MUST flush the pending draw!
    const f2Paused = makeMockFrame({ t: 1.01, running: false });
    scopes.pushAndDraw(f2Paused, null, null, vis);
    expect(fCv.ctx.clearRect).toHaveBeenCalledTimes(1);
    expect(rCv.ctx.clearRect).toHaveBeenCalledTimes(1);

    // Identical paused heartbeat frame skips redundant redraw
    fCv.ctx.clearRect.mockClear();
    rCv.ctx.clearRect.mockClear();
    scopes.pushAndDraw(f2Paused, null, null, vis);
    expect(fCv.ctx.clearRect).toHaveBeenCalledTimes(0);
    expect(rCv.ctx.clearRect).toHaveBeenCalledTimes(0);

    // Paused parameter edit (alpha_rl changed from 1.0 -> 0.4) MUST repaint residual scope!
    const f2Edited = makeMockFrame({ t: 1.01, running: false, alpha_rl: 0.4 });
    scopes.pushAndDraw(f2Edited, null, null, vis);
    expect(rCv.ctx.clearRect).toHaveBeenCalledTimes(1);

    scopes.dispose();
  });

  it('HudOverlay enforces Shift+Click in autonomous mode, avoids per-frame measureText churn, and guards empty liveTrailFlat', () => {
    const hCv = makeCanvas(220, 220);
    const rCv = makeCanvas(220, 220);
    const hud = new HudOverlay(hCv.cv, rCv.cv);

    const picked: { pos: [number, number, number]; append: boolean }[] = [];
    hud.onRadarWaypointClick = (pos, append) => picked.push({ pos, append });

    // Autonomous mode: requireShiftForRadarClick=true -> plain click MUST be ignored; Shift+Click succeeds!
    hud.allowRadarClick = true;
    hud.requireShiftForRadarClick = true;
    rCv.cv.dispatchEvent(new MouseEvent('click', { clientX: 90, clientY: 80, shiftKey: false, bubbles: true }));
    expect(picked).toHaveLength(0);
    rCv.cv.dispatchEvent(new MouseEvent('click', { clientX: 90, clientY: 80, shiftKey: true, bubbles: true }));
    expect(picked).toHaveLength(1);
    expect(picked[0].append).toBe(false);

    // Waypoint mode: requireShiftForRadarClick=false -> plain click dispatches direct, Shift+Click appends!
    hud.requireShiftForRadarClick = false;
    rCv.cv.dispatchEvent(new MouseEvent('click', { clientX: 100, clientY: 90, shiftKey: false, bubbles: true }));
    rCv.cv.dispatchEvent(new MouseEvent('click', { clientX: 110, clientY: 95, shiftKey: true, bubbles: true }));
    expect(picked).toHaveLength(3);
    expect(picked[1].append).toBe(false);
    expect(picked[2].append).toBe(true);

    // Cached monospace width: drawing 5 frames calls measureText only on first calibration (<= 2 calls total, not 30+!)
    const f = makeMockFrame({ t: 2.0 });
    hCv.ctx.measureText.mockClear();
    rCv.ctx.measureText.mockClear();
    for (let i = 0; i < 5; i++) {
      hud.draw(makeMockFrame({ t: 2.0 + i * 0.02 }), { data: new Float32Array(0), count: 0 });
    }
    expect(hCv.ctx.measureText.mock.calls.length).toBeLessThanOrEqual(1);
    expect(rCv.ctx.measureText.mock.calls.length).toBeLessThanOrEqual(1);

    // T-C01 FIX: Verify actual orange trail strokeStyle ('rgba(245, 166, 35, 0.88)') when non-empty vs strictly ZERO when cleared!
    rCv.ctx.strokeStyles.length = 0;
    hud.draw(f, [[0, 2, 0], [1, 2, 1], [2, 2, 2]]);
    const orangeWithPts = rCv.ctx.strokeStyles.filter((s) => s.includes('245, 166, 35, 0.88')).length;
    expect(orangeWithPts).toBeGreaterThanOrEqual(1);

    rCv.ctx.strokeStyles.length = 0;
    hud.draw(f, { data: new Float32Array(0), count: 0 });
    const orangeWhenCleared = rCv.ctx.strokeStyles.filter((s) => s.includes('245, 166, 35, 0.88')).length;
    expect(orangeWhenCleared).toBe(0);

    // F-P2-01: Radar click genuinely clamps against synced waypointBounds (both high altitude >8.5 and low <0.6)
    hud.waypointBounds = { xz: [-20, 20], y: [0.5, 9.5] };
    hud.getWaypointAltM = () => 12.0;
    hud.draw(makeMockFrame({ pos: [0, 0.1, 0], t: 2.5 }), { data: new Float32Array(0), count: 0 });
    picked.length = 0;
    rCv.cv.dispatchEvent(new MouseEvent('click', { clientX: 215, clientY: 5, shiftKey: false, bubbles: true }));
    expect(picked).toHaveLength(1);
    expect(picked[0].pos[1]).toBe(9.5);
    hud.getWaypointAltM = () => 0.1;
    picked.length = 0;
    rCv.cv.dispatchEvent(new MouseEvent('click', { clientX: 215, clientY: 5, shiftKey: false, bubbles: true }));
    expect(picked).toHaveLength(1);
    expect(picked[0].pos[1]).toBe(0.5);

    hud.dispose();
  });

  it('LeftDock syncs /api/config bounds to #fe-spd/alt/yaw, --range-pct, waypoint clamp & select blur (F-P1-01/F-P2-01/F-P2-04)', () => {
    const store = new ConsoleStore();
    const sent: Record<string, unknown>[] = [];
    const mockClient = {
      isOnline: true,
      send: vi.fn((msg: Record<string, unknown>) => {
        sent.push(msg);
        return true;
      }),
      setParams: vi.fn((p: Record<string, unknown>) => sent.push({ type: 'set_params', ...p })),
      setWaypoint: vi.fn((pos: [number, number, number], append?: boolean) => sent.push({ type: 'set_waypoint', pos, append })),
      setWaypoints: vi.fn((waypoints: number[][], patrol?: boolean) => sent.push({ type: 'set_waypoints', waypoints, patrol })),
      selectPolicy: vi.fn((policy_id: string) => sent.push({ type: 'select_policy', policy_id })),
      refreshPolicies: vi.fn(),
    } as unknown as SimClient;
    const mockSound = { click: vi.fn() } as unknown as SoundEngine;
    const mockRc = {
      mount: vi.fn(),
      setAuxCallbacks: vi.fn(),
      updateFromFrame: vi.fn(),
    } as unknown as RCCockpit;

    const host = document.createElement('div');
    document.body.appendChild(host);
    const dock = new LeftDock(host, store, mockClient, mockSound, mockRc, {
      onClearTrails: vi.fn(),
      onResetComplete: vi.fn(),
    });

    store.setConfigBounds({
      free_env: {
        target_speed: [0.0, 7.5],
        target_alt: [0.6, 8.5],
        target_yaw_deg: [-180, 180],
      },
      alpha_rl: [0.1, 0.9],
      waypoint_xz: [-20.0, 20.0],
      waypoint_y: [0.5, 10.0],
    });
    dock.sync();

    const feSpd = host.querySelector('#fe-spd') as HTMLInputElement;
    const feAlt = host.querySelector('#fe-alt') as HTMLInputElement;
    const alphaSl = host.querySelector('#ld-alpha-sl') as HTMLInputElement;
    const wpX = host.querySelector('#wp-in-x') as HTMLInputElement;
    const wpY = host.querySelector('#wp-in-y') as HTMLInputElement;
    const wpZ = host.querySelector('#wp-in-z') as HTMLInputElement;
    expect(feSpd.max).toBe('7.5');
    expect(feAlt.min).toBe('0.6');
    expect(feAlt.max).toBe('8.5');
    expect(feSpd.style.getPropertyValue('--range-pct')).not.toBe('');
    expect(alphaSl.min).toBe('0.1');
    expect(alphaSl.max).toBe('0.9');
    expect(alphaSl.style.getPropertyValue('--range-pct')).not.toBe('');
    expect(wpX.max).toBe('20');
    expect(wpY.max).toBe('10');

    // Adding a waypoint at [18, 8.5, -19] must NOT clamp to stale 15/6 limits (F-P2-01)
    wpX.value = '18';
    wpY.value = '8.5';
    wpZ.value = '-19';
    (host.querySelector('#ld-wp-add') as HTMLButtonElement).click();
    const wpCmd = sent.find((m) => m.type === 'set_waypoint');
    expect(wpCmd).toBeDefined();
    expect(wpCmd!.pos).toEqual([18, 8.5, -19]);
    expect(wpCmd!.append).toBe(true);

    // Policy dropdown blurs after change so keyboard hotkeys keep working (F-P2-04)
    const polSel = host.querySelector('#ld-policy-sel') as HTMLSelectElement;
    const blurSpy = vi.spyOn(polSel, 'blur');
    polSel.dispatchEvent(new Event('change'));
    expect(blurSpy).toHaveBeenCalledTimes(1);

    host.remove();
  });

  it('RightDock guards #rd-batt-inf against stale RTT snap-back and TopBar/RightDock blur selects on change (F-P2-02/F-P2-04)', () => {
    const store = new ConsoleStore();
    const sent: Record<string, unknown>[] = [];
    const mockClient = {
      isOnline: true,
      send: vi.fn((msg: Record<string, unknown>) => {
        sent.push(msg);
        return true;
      }),
      setParams: vi.fn((p: Record<string, unknown>) => sent.push({ type: 'set_params', ...p })),
      setInfiniteBattery: vi.fn((enabled: boolean) => sent.push({ type: 'set_params', infinite_battery: enabled })),
      setTimeScale: vi.fn((scale: number) => sent.push({ type: 'set_params', time_scale: scale })),
      refreshPolicies: vi.fn(),
    } as unknown as SimClient;
    const mockSound = { click: vi.fn() } as unknown as SoundEngine;

    const rHost = document.createElement('div');
    const tHost = document.createElement('div');
    document.body.appendChild(rHost);
    document.body.appendChild(tHost);

    const right = new RightDock(rHost, store, mockClient, mockSound, {
      onSaveGhost: vi.fn(),
      onClearGhost: vi.fn(),
      onReplayExit: vi.fn(),
    });
    const top = new TopBar(tHost, store, mockClient, mockSound, {
      onModeSwitch: vi.fn(),
      onToggleRun: vi.fn(),
      onStepOnce: vi.fn(),
      onToggleSfx: vi.fn(),
      onToggleZen: vi.fn(),
      onToggleHelp: vi.fn(),
      onJumpBattery: vi.fn(),
      onJumpPolicy: vi.fn(),
    });

    // Establish initial infinite_battery = false frame
    const f0 = makeMockFrame({ t: 1.0 });
    store.ingestLiveFrame(f0);
    right.syncFrame(f0, false, null, false, true);
    const battInf = rHost.querySelector('#rd-batt-inf') as HTMLInputElement;
    expect(battInf.checked).toBe(false);

    // User clicks infinite battery toggle -> sends true, blurs, and stale frame within 260 ms MUST NOT snap back!
    const battBlurSpy = vi.spyOn(battInf, 'blur');
    battInf.checked = true;
    battInf.dispatchEvent(new Event('change'));
    expect(sent.some((m) => m.type === 'set_params' && m.infinite_battery === true)).toBe(true);
    expect(battBlurSpy).toHaveBeenCalledTimes(1);

    // Stale frame still carrying infinite_battery=false arrives immediately
    const f1 = makeMockFrame({ t: 1.01 });
    store.ingestLiveFrame(f1);
    right.syncFrame(f1, false, null, false, true);
    expect(battInf.checked).toBe(true);

    // Both #tb-scale and #lab-replay-spd blur on change (F-P2-04)
    const tbScale = tHost.querySelector('#tb-scale') as HTMLSelectElement;
    const repSpd = rHost.querySelector('#lab-replay-spd') as HTMLSelectElement;
    const tbBlur = vi.spyOn(tbScale, 'blur');
    const repBlur = vi.spyOn(repSpd, 'blur');
    tbScale.value = '0.5';
    tbScale.dispatchEvent(new Event('change'));
    repSpd.value = '2';
    repSpd.dispatchEvent(new Event('change'));
    expect(tbBlur).toHaveBeenCalledTimes(1);
    expect(repBlur).toHaveBeenCalledTimes(1);

    top.sync();
    right.scopes.dispose();
    rHost.remove();
    tHost.remove();
  });

  it('ConsoleStore preserves historical ref_path per recorded frame for replay restoration (F-P2-04)', () => {
    const store = new ConsoleStore();
    store.toggleRecording();
    const pathA: [number, number, number][] = [[0, 2, 0], [2, 2, 2]];
    const pathB: [number, number, number][] = [[0, 2, 0], [-3, 2, 4]];

    store.ingestLiveFrame(makeMockFrame({ t: 0.1, ref_path: pathA }));
    store.ingestLiveFrame(makeMockFrame({ t: 0.2 })); // omits ref_path -> inherits pathA
    store.ingestLiveFrame(makeMockFrame({ t: 0.3, ref_path: pathB }));

    expect(store.getReplayRefPath(0)).toBe(pathA);
    expect(store.getReplayRefPath(1)).toBe(pathA);
    expect(store.getReplayRefPath(2)).toBe(pathB);
  });

  describe('SoundEngine ramp fade-out & mute invariants', () => {
    const origAC = globalThis.AudioContext;

    beforeEach(() => {
      vi.useFakeTimers();
    });

    afterEach(() => {
      vi.stubGlobal('AudioContext', origAC);
      vi.useRealTimers();
    });

    it('ramps wingGain smoothly to 0 before stopping/closing on dispose (V-P2-05)', () => {
      const rampSpy = vi.fn();
      const setTargetSpy = vi.fn();
      const stopSpy = vi.fn();
      const closeSpy = vi.fn(async () => {});

      class MockAudioContext {
        public state: AudioContextState = 'running';
        public currentTime = 1.0;
        public sampleRate = 48000;
        public destination = {};
        public createOscillator() {
          return {
            type: 'sine',
            frequency: { value: 0, setTargetAtTime: setTargetSpy, setValueAtTime: vi.fn() },
            connect: vi.fn(),
            start: vi.fn(),
            stop: stopSpy,
          };
        }
        public createBiquadFilter() {
          return {
            type: 'lowpass',
            frequency: { value: 0, setValueAtTime: vi.fn() },
            Q: { setValueAtTime: vi.fn() },
            connect: vi.fn(),
          };
        }
        public createGain() {
          return {
            gain: {
              value: 0.04,
              cancelScheduledValues: vi.fn(),
              setValueAtTime: vi.fn(),
              linearRampToValueAtTime: rampSpy,
              exponentialRampToValueAtTime: vi.fn(),
              setTargetAtTime: setTargetSpy,
            },
            connect: vi.fn(),
            disconnect: vi.fn(),
          };
        }
        public createBuffer() {
          return { getChannelData: () => new Float32Array(64) };
        }
        public createBufferSource() {
          return { buffer: null, connect: vi.fn(), start: vi.fn(), disconnect: vi.fn(), onended: null };
        }
        public resume = vi.fn(async () => {});
        public suspend = vi.fn(async () => {});
        public close = closeSpy;
      }

      vi.stubGlobal('AudioContext', MockAudioContext);

      const sound = new SoundEngine();
      sound.setEnabled(true);
      sound.updateWingbeat(12.0, true);
      expect(setTargetSpy).toHaveBeenCalled();

      // Stopping wingbeat ramps to 0
      sound.updateWingbeat(0.0, false);

      // dispose() MUST linearly ramp gain to 0 over 25 ms and schedule stop(now + 0.03), then close after 40 ms
      sound.dispose();
      expect(rampSpy).toHaveBeenCalledWith(0.0, expect.closeTo(1.025, 3));
      expect(stopSpy).toHaveBeenCalledWith(expect.closeTo(1.03, 3));
      expect(closeSpy).not.toHaveBeenCalled();
      vi.advanceTimersByTime(50);
      expect(closeSpy).toHaveBeenCalledTimes(1);
    });
  });
});
