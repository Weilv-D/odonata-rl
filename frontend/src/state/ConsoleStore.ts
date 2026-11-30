import type {
  CameraPreset,
  ExperimentsSummary,
  GhostSnapshot,
  LeftDockTab,
  LinkStatus,
  PrimaryMode,
  RightDockTab,
  SimFrame,
  VisualLayerState,
} from '../types';
import { toPrimaryMode } from '../types';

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
  | 'experiments';

type Listener = (ev: StoreEvent) => void;

const MAX_RECORD_FRAMES = 3000;

/** Single-source-of-truth reactive state store for the ODONATA-M200 Flight Test Station. */
export class ConsoleStore {
  public linkStatus: LinkStatus = 'connecting';
  public telemetryHz = 0;

  public liveFrame: SimFrame | null = null;
  public expSummary: ExperimentsSummary | null = null;

  // Recorder & Replay state
  public isRecording = false;
  public isReplaying = false;
  public replayIndex = 0;
  public recordedFrames: SimFrame[] = [];

  // A/B Ghost Comparison
  public ghost: GhostSnapshot | null = null;
  public liveMetrics: LiveMetrics = { n: 0, posErr: 0, powerW: 0, stallPct: 0 };

  // UI workspace preferences
  public leftTab: LeftDockTab = 'control';
  public rightTab: RightDockTab = 'telemetry';
  public zenMode = false;
  public helpOpen = false;
  public showRcOverlay = true;
  public sfxEnabled = false;
  public gamepadName: string | null = null;
  public waypointAltM = 2.2;
  public cameraPreset: CameraPreset = 'chase';
  public layers: VisualLayerState = {
    vectors: true,
    vortex: true,
    cpMap: false,
    trails: true,
    refPath: true,
    instruments: true,
    trailColor: 'speed',
  };

  private listeners = new Set<Listener>();
  private lastMode: string | null = null;

  public subscribe(fn: Listener): () => void {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }

  public emit(ev: StoreEvent): void {
    for (const fn of this.listeners) fn(ev);
  }

  public get activeFrame(): SimFrame | null {
    if (this.isReplaying && this.recordedFrames.length > 0) {
      const idx = Math.max(0, Math.min(this.recordedFrames.length - 1, this.replayIndex));
      return this.recordedFrames[idx] ?? this.liveFrame;
    }
    return this.liveFrame;
  }

  public get primaryMode(): PrimaryMode {
    const mode = this.activeFrame?.control_mode ?? 'residual_rl';
    return toPrimaryMode(mode);
  }

  public get replaySlice(): SimFrame[] | null {
    if (!this.isReplaying || this.recordedFrames.length === 0) return null;
    const idx = Math.max(0, Math.min(this.recordedFrames.length - 1, this.replayIndex));
    return this.recordedFrames.slice(Math.max(0, idx - 139), idx + 1);
  }

  public setLinkStatus(status: LinkStatus, hz = this.telemetryHz): void {
    this.linkStatus = status;
    this.telemetryHz = hz;
    this.emit('link');
  }

  public ingestLiveFrame(frame: SimFrame): void {
    const modeChanged = this.lastMode !== null && this.lastMode !== frame.control_mode;
    this.lastMode = frame.control_mode;
    this.liveFrame = frame;

    if (modeChanged) {
      this.resetLiveMetrics();
    }

    if (this.isRecording) {
      this.recordedFrames.push(frame);
      if (this.recordedFrames.length > MAX_RECORD_FRAMES) {
        this.recordedFrames.shift();
      }
      this.emit('recorder');
    }

    if (frame.running && !this.isReplaying) {
      this.liveMetrics.n += 1;
      this.liveMetrics.posErr += frame.telemetry.pos_err_m;
      this.liveMetrics.powerW += frame.telemetry.power_W;
      this.liveMetrics.stallPct += frame.telemetry.stall_ratio * 100;
    }

    this.emit('frame');
  }

  public setExperimentsSummary(summary: ExperimentsSummary): void {
    this.expSummary = summary;
    this.emit('experiments');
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
    this.emit('recorder');
  }

  public setReplayMode(on: boolean, idx?: number): void {
    if (on && this.recordedFrames.length < 2) return;
    this.isReplaying = on;
    if (on) {
      this.isRecording = false;
      this.replayIndex = idx !== undefined
        ? Math.max(0, Math.min(this.recordedFrames.length - 1, idx))
        : Math.max(0, Math.min(this.recordedFrames.length - 1, this.replayIndex));
    }
    this.emit('recorder');
    this.emit('frame');
  }

  public scrubReplay(idx: number): void {
    if (this.recordedFrames.length < 2) return;
    this.isRecording = false;
    this.isReplaying = true;
    this.replayIndex = Math.max(0, Math.min(this.recordedFrames.length - 1, idx));
    this.emit('recorder');
    this.emit('frame');
  }

  public clearRecording(): void {
    this.recordedFrames = [];
    this.isReplaying = false;
    this.replayIndex = 0;
    this.emit('recorder');
    this.emit('frame');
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
    this.emit('ghost');
    return true;
  }

  public clearGhost(): void {
    this.ghost = null;
    this.emit('ghost');
  }

  public setUi(patch: Partial<{
    leftTab: LeftDockTab;
    rightTab: RightDockTab;
    zenMode: boolean;
    helpOpen: boolean;
    showRcOverlay: boolean;
    sfxEnabled: boolean;
    gamepadName: string | null;
    waypointAltM: number;
    cameraPreset: CameraPreset;
  }>): void {
    Object.assign(this, patch);
    this.emit('ui');
  }

  public setLayers(patch: Partial<VisualLayerState>): void {
    this.layers = { ...this.layers, ...patch };
    this.emit('ui');
  }
}
