import type {
  BackendBounds,
  CameraPreset,
  ExperimentsSummary,
  GhostSnapshot,
  InstrumentSize,
  LeftDockTab,
  LinkStatus,
  PolicyDescriptor,
  PrimaryMode,
  RCLayoutMode,
  RCStickSize,
  RightDockTab,
  SimFrame,
  ToastTone,
  VisualLayerState,
  WaypointClickMode,
  WindTunnelSample,
} from '../types';
import { toPrimaryMode } from '../types';
import {
  AlertEngine,
  type ActiveAlert,
  type LogCategory,
  type LogEntry,
  type LogLevel,
} from './AlertEngine';

export interface LiveMetrics {
  n: number;
  posErr: number;
  powerW: number;
  stallPct: number;
}

export type StoreEvent =
  | 'frame'
  | 'link'
  | 'ui'
  | 'recorder'
  | 'ghost'
  | 'experiments'
  | 'logs'
  | 'toast';

export interface ToastMessage {
  id: number;
  text: string;
  tone: ToastTone;
}

type Listener = (ev: StoreEvent) => void;

const MAX_RECORD_FRAMES = 6000;
const MAX_LOGS = 400;

function formatWallTime(): string {
  const d = new Date();
  const pad = (n: number) => String(n).padStart(2, '0');
  return `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
}

/** Single-source-of-truth reactive state store for the ODONATA-M200 Flight Test Station. */
export class ConsoleStore {
  public linkStatus: LinkStatus = 'connecting';
  public telemetryHz = 0;
  public renderFps = 0;

  public liveFrame: SimFrame | null = null;
  // Persistent ref_path captured on EVERY WS frame before rAF coalescing (eliminates 100 Hz dropped paths)
  public latestRefPath: [number, number, number][] = [];
  public refPathVersion = 0;

  public expSummary: ExperimentsSummary | null = null;
  public expLoadFailed = false;
  public policies: PolicyDescriptor[] = [];
  public configBounds: BackendBounds | null = null;

  // Debounced annunciators & structured event log
  public alertEngine = new AlertEngine();
  public activeAlerts: ActiveAlert[] = [];
  public logs: LogEntry[] = [];
  private nextLogId = 1;

  // Recorder & Replay state (O(1) circular ring buffer — zero shift() stalls at 100 Hz)
  public isRecording = false;
  public isReplaying = false;
  public replayPlaying = false;
  public replaySpeed = 1.0;
  public replayIndex = 0;
  private recRing: (SimFrame | null)[] = new Array<SimFrame | null>(MAX_RECORD_FRAMES).fill(null);
  private recRefPaths: ([number, number, number][] | null)[] = new Array<[number, number, number][] | null>(MAX_RECORD_FRAMES).fill(null);
  private recHead = 0;
  private recCount = 0;
  private recEvictCount = 0;
  public recErrSum = 0;
  public recPowerSum = 0;
  public recMaxLoad = 0;
  private lastRecEmitMs = 0;

  // Wind tunnel test-point logger
  public windTunnelSamples: WindTunnelSample[] = [];
  private nextWtSampleId = 1;

  // A/B Ghost Comparison
  public ghost: GhostSnapshot | null = null;
  public liveMetrics: LiveMetrics = { n: 0, posErr: 0, powerW: 0, stallPct: 0 };

  // UI workspace preferences
  public leftTab: LeftDockTab = 'control';
  public rightTab: RightDockTab = 'telemetry';
  public leftCollapsed = false;
  public rightCollapsed = false;
  public zenMode = false;
  public logDrawerOpen = false;
  public helpOpen = false;
  public showRcOverlay = true;
  public rcLayout: RCLayoutMode = 'split';
  public rcStickSize: RCStickSize = 'md';
  public instrumentSize: InstrumentSize = 'md';
  public cameraUserOrbiting = false;
  public sfxEnabled = false;
  public gamepadName: string | null = null;
  public waypointAltM = 2.2;
  public waypointClickMode: WaypointClickMode = 'direct';
  public cameraPreset: CameraPreset = 'chase';
  public toast: ToastMessage | null = null;
  private nextToastId = 1;
  public layers: VisualLayerState = {
    vectors: false,      // Clean view by default; user toggles refined 4-wing vectors on demand
    wind: true,          // Independent smooth optical wind streaks
    vortex: true,        // Tapered translucent 3D wingtip vortex ribbons
    cpMap: false,
    trails: true,
    refPath: true,
    instruments: typeof window !== 'undefined' ? window.innerWidth >= 1240 : true,
    trailColor: 'speed',
  };

  private listeners = new Set<Listener>();
  private lastMode: string | null = null;
  private lastLinkStatus: LinkStatus = 'connecting';

  public subscribe(fn: Listener): () => void {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }

  public emit(ev: StoreEvent): void {
    for (const fn of this.listeners) fn(ev);
  }

  public addLog(level: LogLevel, category: LogCategory, message: string, simT?: number): void {
    const entry: LogEntry = {
      id: this.nextLogId++,
      wallTime: formatWallTime(),
      simTime: simT ?? this.liveFrame?.t ?? 0,
      level,
      category,
      message,
    };
    this.logs.push(entry);
    if (this.logs.length > MAX_LOGS) {
      this.logs.shift();
    }
    this.emit('logs');
  }

  public clearLogs(): void {
    this.logs = [];
    this.emit('logs');
  }

  public get recordedCount(): number {
    return this.recCount;
  }

  public getRecordedFrame(logicalIndex: number): SimFrame | null {
    if (logicalIndex < 0 || logicalIndex >= this.recCount) return null;
    const start = (this.recHead - this.recCount + MAX_RECORD_FRAMES) % MAX_RECORD_FRAMES;
    return this.recRing[(start + logicalIndex) % MAX_RECORD_FRAMES];
  }

  public getReplayRefPath(logicalIndex: number): [number, number, number][] {
    if (logicalIndex < 0 || logicalIndex >= this.recCount) return [];
    const start = (this.recHead - this.recCount + MAX_RECORD_FRAMES) % MAX_RECORD_FRAMES;
    return this.recRefPaths[(start + logicalIndex) % MAX_RECORD_FRAMES] ?? [];
  }

  public getRecordedFramesArray(): SimFrame[] {
    const out: SimFrame[] = new Array(this.recCount);
    const start = (this.recHead - this.recCount + MAX_RECORD_FRAMES) % MAX_RECORD_FRAMES;
    for (let i = 0; i < this.recCount; i++) {
      out[i] = this.recRing[(start + i) % MAX_RECORD_FRAMES]!;
    }
    return out;
  }

  public get activeFrame(): SimFrame | null {
    if (this.isReplaying && this.recCount > 0) {
      const idx = Math.max(0, Math.min(this.recCount - 1, this.replayIndex));
      return this.getRecordedFrame(idx) ?? this.liveFrame;
    }
    return this.liveFrame;
  }

  /** Suppress live telemetry annunciators while viewing historical replay frames. */
  public get visibleAlerts(): ActiveAlert[] {
    return this.isReplaying ? [] : this.activeAlerts;
  }

  public get recordedDurationS(): number {
    const n = this.recCount;
    if (n < 2) return 0;
    const first = this.getRecordedFrame(0);
    const last = this.getRecordedFrame(n - 1);
    if (!first || !last) return 0;
    const dt = last.t - first.t;
    const fallbackHz = last.stream_hz ?? 100;
    return dt > 0 ? dt : (n - 1) / Math.max(10, fallbackHz);
  }

  public get primaryMode(): PrimaryMode {
    const mode = this.activeFrame?.control_mode ?? 'residual_rl';
    return toPrimaryMode(mode);
  }

  public get replaySlice(): SimFrame[] | null {
    if (!this.isReplaying || this.recCount === 0) return null;
    const idx = Math.max(0, Math.min(this.recCount - 1, this.replayIndex));
    const from = Math.max(0, idx - 279); // Matches Scopes.maxLen = 280
    const len = idx - from + 1;
    const out: SimFrame[] = new Array(len);
    for (let i = 0; i < len; i++) {
      out[i] = this.getRecordedFrame(from + i)!;
    }
    return out;
  }

  public handleReconnectReset(): void {
    this.alertEngine.reset();
    this.activeAlerts = [];
    this.lastMode = null;
    this.resetLiveMetrics();
    if (this.isRecording) {
      this.isRecording = false;
      this.addLog('warn', 'SYS', `链路重连，已自动停止录制（保留 ${this.recCount} 帧）`);
      this.emit('recorder');
    }
  }

  public setRenderFps(fps: number): void {
    if (this.renderFps !== fps) {
      this.renderFps = fps;
      this.emit('link');
    }
  }

  public setLinkStatus(status: LinkStatus, hz = this.telemetryHz): void {
    const changed = status !== this.lastLinkStatus;
    this.lastLinkStatus = status;
    this.linkStatus = status;
    this.telemetryHz = hz;
    if (changed) {
      if (status === 'online') {
        this.addLog('ok', 'SYS', 'WebSocket 遥测链路已建立 (500 Hz 物理核心)');
      } else if (status === 'reconnecting') {
        this.addLog('warn', 'SYS', '遥测链路断开，正在指数退避重连...');
      }
    }
    this.emit('link');
  }

  public ingestLiveFrame(frame: SimFrame): void {
    const modeChanged = this.lastMode !== null && this.lastMode !== frame.control_mode;
    this.lastMode = frame.control_mode;
    this.liveFrame = frame;

    // Persist ref_path on EVERY WS packet before rAF coalescing (100 Hz safe!)
    if (frame.ref_path !== undefined) {
      this.latestRefPath = frame.ref_path;
      this.refPathVersion += 1;
    }

    if (modeChanged) {
      this.resetLiveMetrics();
    }

    // Update debounced avionics annunciators only when viewing live stream
    if (!this.isReplaying) {
      this.activeAlerts = this.alertEngine.update(frame, performance.now(), (lvl, cat, msg, st) => {
        this.addLog(lvl, cat, msg, st);
      });
    }

    if (this.isRecording) {
      const prev = this.recCount > 0 ? this.getRecordedFrame(this.recCount - 1) : null;
      const isDuplicateFrozen =
        prev !== null &&
        prev.t === frame.t &&
        prev.flight_phase === frame.flight_phase &&
        !frame.running;
      if (!isDuplicateFrozen) {
        let evictedPeak = false;
        if (this.recCount >= MAX_RECORD_FRAMES) {
          const dropped = this.recRing[this.recHead];
          if (dropped) {
            this.recErrSum = Math.max(0, this.recErrSum - dropped.telemetry.pos_err_m);
            this.recPowerSum = Math.max(0, this.recPowerSum - dropped.telemetry.power_W);
            if (dropped.structural.root_load_pct >= this.recMaxLoad - 1e-6) {
              evictedPeak = true;
            }
          }
          this.recEvictCount += 1;
        } else {
          this.recCount += 1;
        }
        this.recRing[this.recHead] = frame;
        this.recRefPaths[this.recHead] = this.latestRefPath;
        this.recHead = (this.recHead + 1) % MAX_RECORD_FRAMES;
        this.recErrSum += frame.telemetry.pos_err_m;
        this.recPowerSum += frame.telemetry.power_W;

        // Periodically recompute sums on ring wrap to eliminate cumulative IEEE-754 subtraction drift
        if (this.recEvictCount >= 1000) {
          this.recEvictCount = 0;
          let errS = 0;
          let pwrS = 0;
          const start = (this.recHead - this.recCount + MAX_RECORD_FRAMES) % MAX_RECORD_FRAMES;
          for (let i = 0; i < this.recCount; i++) {
            const rf = this.recRing[(start + i) % MAX_RECORD_FRAMES];
            if (rf) {
              errS += rf.telemetry.pos_err_m;
              pwrS += rf.telemetry.power_W;
            }
          }
          this.recErrSum = errS;
          this.recPowerSum = pwrS;
        }

        if (evictedPeak) {
          // Rare path: recompute max load only when the previous peak actually aged out of the ring
          let maxL = 0;
          const start = (this.recHead - this.recCount + MAX_RECORD_FRAMES) % MAX_RECORD_FRAMES;
          for (let i = 0; i < this.recCount; i++) {
            const f = this.recRing[(start + i) % MAX_RECORD_FRAMES];
            if (f && f.structural.root_load_pct > maxL) maxL = f.structural.root_load_pct;
          }
          this.recMaxLoad = maxL;
        } else if (frame.structural.root_load_pct > this.recMaxLoad) {
          this.recMaxLoad = frame.structural.root_load_pct;
        }

        const nowMs = performance.now();
        if (nowMs - this.lastRecEmitMs >= 220) {
          this.lastRecEmitMs = nowMs;
          this.emit('recorder');
        }
      }
      if (frame.flight_phase === 'CRASHED' && this.isRecording) {
        this.isRecording = false;
        this.addLog('warn', 'SYS', `飞行中止，已自动停止录制（共 ${this.recCount} 帧）`);
        this.emit('recorder');
      }
    }

    if (frame.running && !this.isReplaying) {
      this.liveMetrics.n += 1;
      this.liveMetrics.posErr += frame.telemetry.pos_err_m;
      this.liveMetrics.powerW += frame.telemetry.power_W;
      this.liveMetrics.stallPct += frame.telemetry.stall_ratio * 100;
    }

    // Do not spam 100 Hz live redraws while inspecting historical replay frames
    if (!this.isReplaying) {
      this.emit('frame');
    }
  }

  public setExperimentsSummary(summary: ExperimentsSummary): void {
    this.expSummary = summary;
    this.expLoadFailed = false;
    this.emit('experiments');
  }

  public setExperimentsError(failed: boolean): void {
    this.expLoadFailed = failed;
    this.emit('experiments');
  }

  public setPolicies(policies: PolicyDescriptor[]): void {
    this.policies = policies;
    this.emit('ui');
  }

  public setConfigBounds(bounds: BackendBounds | null): void {
    this.configBounds = bounds;
    this.emit('ui');
  }

  public resetLiveMetrics(): void {
    this.liveMetrics = { n: 0, posErr: 0, powerW: 0, stallPct: 0 };
    if (this.ghost) this.emit('ghost');
  }

  public toggleRecording(): void {
    this.isRecording = !this.isRecording;
    if (this.isRecording && this.isReplaying) {
      this.isReplaying = false;
    }
    this.addLog('info', 'SYS', this.isRecording ? '开始录制飞行遥测帧' : `停止录制（共缓存 ${this.recCount} 帧）`);
    this.emit('recorder');
  }

  public setReplayMode(on: boolean, idx?: number): void {
    if (on && this.recCount < 2) return;
    this.isReplaying = on;
    if (on) {
      this.isRecording = false;
      this.replayPlaying = false;
      this.replayIndex = idx !== undefined
        ? Math.max(0, Math.min(this.recCount - 1, idx))
        : Math.max(0, Math.min(this.recCount - 1, this.replayIndex));
      this.addLog('info', 'SYS', `进入历史时间轴回放 (#${this.replayIndex})`);
    } else {
      this.replayPlaying = false;
      this.addLog('info', 'SYS', '退出回放，恢复实时遥测画面');
    }
    this.emit('recorder');
    this.emit('frame');
  }

  public toggleReplayPlay(): void {
    if (this.recCount < 2) return;
    if (!this.isReplaying) {
      this.isRecording = false;
      this.isReplaying = true;
      if (this.replayIndex >= this.recCount - 1) this.replayIndex = 0;
      this.replayPlaying = true;
    } else {
      if (!this.replayPlaying && this.replayIndex >= this.recCount - 1) {
        this.replayIndex = 0;
      }
      this.replayPlaying = !this.replayPlaying;
    }
    this.emit('recorder');
    this.emit('frame');
  }

  public setReplaySpeed(spd: number): void {
    this.replaySpeed = spd;
    this.emit('recorder');
  }

  public advanceReplayFrame(step = 1): void {
    if (!this.isReplaying || !this.replayPlaying || this.recCount < 2) return;
    const next = this.replayIndex + step;
    if (next >= this.recCount - 1) {
      this.replayIndex = this.recCount - 1;
      this.replayPlaying = false;
    } else {
      this.replayIndex = next;
    }
    this.emit('recorder');
    this.emit('frame');
  }

  public scrubReplay(idx: number): void {
    if (this.recCount < 2) return;
    this.isRecording = false;
    this.isReplaying = true;
    this.replayPlaying = false;
    this.replayIndex = Math.max(0, Math.min(this.recCount - 1, idx));
    this.emit('recorder');
    this.emit('frame');
  }

  public clearRecording(): void {
    this.recRing.fill(null);
    this.recRefPaths.fill(null);
    this.recHead = 0;
    this.recCount = 0;
    this.recEvictCount = 0;
    this.recErrSum = 0;
    this.recPowerSum = 0;
    this.recMaxLoad = 0;
    this.isReplaying = false;
    this.replayPlaying = false;
    this.replayIndex = 0;
    this.addLog('info', 'SYS', '已清空录制缓冲');
    this.emit('recorder');
    this.emit('frame');
  }

  public recordWindTunnelSample(): WindTunnelSample | null {
    const f = this.activeFrame;
    if (!f) return null;
    const m = f.session?.manual;
    const w = Math.max(0.1, f.telemetry.weight_N);
    const sample: WindTunnelSample = {
      id: this.nextWtSampleId++,
      freq: m?.freq ?? f.f_act_hz,
      dphi: m?.dphi_deg ?? f.dphi_actual_deg,
      airspeed: m?.airspeed ?? f.telemetry.airspeed_mps,
      pitch: m?.body_pitch_deg ?? f.euler_deg[0],
      liftN: f.telemetry.lift_total_N,
      lwRatio: f.telemetry.lift_total_N / w,
      thrustN: f.telemetry.thrust_N,
      powerW: f.telemetry.power_W,
      stallPct: Math.round(f.telemetry.stall_ratio * 100),
    };
    this.windTunnelSamples.unshift(sample);
    if (this.windTunnelSamples.length > 40) this.windTunnelSamples.pop();
    this.addLog('ok', 'ENV', `风洞测点 #${sample.id}: f=${sample.freq.toFixed(1)}Hz ΔΦ=${Math.round(sample.dphi)}° U=${sample.airspeed.toFixed(1)}m/s → L/W=${sample.lwRatio.toFixed(2)}`);
    this.emit('ui');
    return sample;
  }

  public clearWindTunnelSamples(): void {
    this.windTunnelSamples = [];
    this.emit('ui');
  }

  public saveGhost(trailPoints: [number, number, number][]): boolean {
    if (trailPoints.length < 4 || !this.liveFrame) return false;
    const n = Math.max(1, this.liveMetrics.n);
    const f = this.liveFrame;
    const modeTag = f.control_mode === 'residual_rl'
      ? `RL α=${f.alpha_rl.toFixed(2)}`
      : f.control_mode.toUpperCase();
    this.ghost = {
      label: modeTag,
      mode: f.control_mode,
      alphaRl: f.alpha_rl,
      points: trailPoints,
      meanPosErr: this.liveMetrics.posErr / n,
      meanPowerW: this.liveMetrics.powerW / n,
      meanStallPct: this.liveMetrics.stallPct / n,
    };
    this.addLog('ok', 'SYS', `已锁定 A/B 幽灵基线 [${modeTag}]，均误差 ${this.ghost.meanPosErr.toFixed(2)}m`);
    this.emit('ghost');
    return true;
  }

  public clearGhost(): void {
    this.ghost = null;
    this.addLog('info', 'SYS', '已清除幽灵对照轨迹');
    this.emit('ghost');
  }

  public showToast(text: string, tone: ToastTone = 'info'): void {
    this.toast = { id: this.nextToastId++, text, tone };
    this.emit('toast');
  }

  public setUi(patch: Partial<{
    leftTab: LeftDockTab;
    rightTab: RightDockTab;
    leftCollapsed: boolean;
    rightCollapsed: boolean;
    zenMode: boolean;
    logDrawerOpen: boolean;
    helpOpen: boolean;
    showRcOverlay: boolean;
    rcLayout: RCLayoutMode;
    rcStickSize: RCStickSize;
    instrumentSize: InstrumentSize;
    cameraUserOrbiting: boolean;
    sfxEnabled: boolean;
    gamepadName: string | null;
    waypointAltM: number;
    waypointClickMode: WaypointClickMode;
    cameraPreset: CameraPreset;
  }>): void {
    Object.assign(this, patch);
    if ('zenMode' in patch) {
      this.leftCollapsed = this.zenMode;
      this.rightCollapsed = this.zenMode;
    } else if ('leftCollapsed' in patch || 'rightCollapsed' in patch) {
      this.zenMode = this.leftCollapsed && this.rightCollapsed;
    }
    this.emit('ui');
  }

  public setLayers(patch: Partial<VisualLayerState>): void {
    this.layers = { ...this.layers, ...patch };
    this.emit('ui');
  }
}
