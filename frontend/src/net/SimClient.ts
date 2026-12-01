import type {
  ControlMode,
  ExperimentsSummary,
  FlightAction,
  FreeEnvelopeCmd,
  ManualCmd,
  ManualPreset,
  PolicyDescriptor,
  RunMode,
  SimFrame,
} from '../types';
import type { ConsoleStore } from '../state/ConsoleStore';

/** Dedicated WebSocket & REST client for the ODONATA-M200 backend. */
export class SimClient {
  private ws: WebSocket | null = null;
  private store: ConsoleStore;
  private retryDelayMs = 1000;
  private reconnectTimer: number | null = null;
  private disposed = false;

  // Frame rate telemetry meter
  private frameCounter = 0;
  private lastHzStamp = performance.now();

  constructor(store: ConsoleStore) {
    this.store = store;
  }

  public connect(): void {
    if (this.disposed) return;
    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }

    const proto = location.protocol === 'https:' ? 'wss' : 'ws';
    const ws = new WebSocket(`${proto}://${location.host}/ws/sim`);
    this.ws = ws;

    ws.onopen = () => {
      this.retryDelayMs = 1000;
      this.frameCounter = 0;
      this.lastHzStamp = performance.now();
      this.store.setLinkStatus('online', this.store.telemetryHz);
    };

    ws.onclose = () => {
      if (this.disposed) return;
      this.store.setLinkStatus('reconnecting', 0);
      const wait = this.retryDelayMs;
      this.retryDelayMs = Math.min(5000, Math.round(this.retryDelayMs * 1.5));
      this.reconnectTimer = window.setTimeout(() => this.connect(), wait);
    };

    ws.onerror = () => {
      // onclose handles reconnect backoff cleanly
    };

    ws.onmessage = (ev) => {
      let frame: SimFrame;
      try {
        frame = JSON.parse(ev.data) as SimFrame;
      } catch {
        return;
      }
      this.frameCounter += 1;
      const now = performance.now();
      if (now - this.lastHzStamp >= 1000) {
        const hz = Math.round((this.frameCounter * 1000) / (now - this.lastHzStamp));
        this.frameCounter = 0;
        this.lastHzStamp = now;
        this.store.setLinkStatus('online', hz);
      }
      this.store.ingestLiveFrame(frame);
    };
  }

  public dispose(): void {
    this.disposed = true;
    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    this.ws?.close();
    this.ws = null;
  }

  public send(payload: Record<string, unknown>): void {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify(payload));
    }
  }

  public setParams(params: Record<string, unknown>): void {
    this.send({ type: 'set_params', ...params });
  }

  public setMode(mode: ControlMode, freeFlight = mode !== 'manual'): void {
    this.setParams({ control_mode: mode, free_flight: freeFlight });
  }

  public setRunning(running: boolean): void {
    this.setParams({ running });
  }

  public stepOnce(): void {
    this.send({ type: 'step_once' });
  }

  public setTimeScale(scale: number): void {
    this.setParams({ time_scale: scale });
  }

  public setAlphaRl(alpha: number): void {
    this.setParams({ alpha_rl: alpha });
  }

  public reset(taskId?: number, groundStart = false): void {
    const msg: Record<string, unknown> = { type: 'reset', ground_start: groundStart };
    if (taskId !== undefined) msg.task_id = taskId;
    this.send(msg);
  }

  public setManual(patch: Partial<ManualCmd>): void {
    this.setParams({ manual: patch });
  }

  public setManualPreset(preset: ManualPreset): void {
    this.send({ type: 'set_manual_preset', preset });
  }

  public setWind(windBase: [number, number, number]): void {
    this.setParams({ wind_base: windBase });
  }

  public setTurbSigma(sigma: number): void {
    this.setParams({ turb_sigma: sigma });
  }

  public resetWind(): void {
    this.send({ type: 'reset_wind' });
  }

  public setPlantScale(massScale?: number, aeroScale?: number): void {
    const patch: Record<string, unknown> = {};
    if (massScale !== undefined) patch.mass_scale = massScale;
    if (aeroScale !== undefined) patch.aero_scale = aeroScale;
    this.setParams(patch);
  }

  public resetPlantScale(): void {
    this.send({ type: 'reset_plant_scale' });
  }

  public setPhysics(patch: Record<string, boolean>): void {
    this.setParams({ physics: patch });
  }

  public triggerGust(magnitude = 3.2, angleDeg = 75, durationS = 1.5): void {
    this.send({ type: 'trigger_gust', magnitude, angle_deg: angleDeg, duration_s: durationS });
  }

  public triggerStall(): void {
    this.send({ type: 'trigger_stall' });
  }

  public recoverStall(): void {
    this.send({ type: 'recover_stall' });
  }

  public selectPolicy(policyId: string): void {
    this.send({ type: 'select_policy', policy_id: policyId });
  }

  public refreshPolicies(): void {
    this.send({ type: 'refresh_policies' });
    void this.fetchPolicies();
  }

  public resetAllDisturbances(): void {
    this.send({ type: 'reset_all_disturbances' });
  }

  public sendFlightAction(action: FlightAction): void {
    this.send({ type: 'flight_action', action });
  }

  public setRunMode(runMode: RunMode, durationS?: number): void {
    const patch: Record<string, unknown> = { run_mode: runMode };
    if (durationS !== undefined) patch.benchmark_duration_s = durationS;
    this.setParams(patch);
  }

  public startBenchmark(taskId: number, durationS: number): void {
    this.send({ type: 'start_benchmark', task_id: taskId, duration_s: durationS });
  }

  public setFreeEnv(patch: Partial<FreeEnvelopeCmd>): void {
    this.setParams({ free_env: patch });
  }

  public setInfiniteBattery(enabled: boolean): void {
    this.setParams({ infinite_battery: enabled });
  }

  public setFault(wingIdx: number, health: number, stuckDeg = 8.0): void {
    this.send({ type: 'set_fault', wing_idx: wingIdx, health, stuck_deg: stuckDeg });
  }

  public resetBattery(): void {
    this.send({ type: 'reset_battery' });
  }

  public setFailsafe(active: boolean): void {
    this.send({ type: 'trigger_failsafe', active });
  }

  public setWaypoint(pos: [number, number, number], append = false): void {
    this.send({ type: 'set_waypoint', pos, append });
  }

  public gotoWaypoint(index: number): void {
    this.send({ type: 'goto_waypoint', index });
  }

  public deleteWaypoint(index: number): void {
    this.send({ type: 'delete_waypoint', index });
  }

  public setPatrol(enabled: boolean): void {
    this.send({ type: 'set_patrol', enabled });
  }

  public clearWaypoints(): void {
    this.send({ type: 'clear_waypoints' });
  }

  public resetWaypoints(): void {
    this.send({ type: 'reset_waypoints' });
  }

  public async fetchPolicies(): Promise<void> {
    try {
      const res = await fetch('/api/policies');
      if (!res.ok) return;
      const data = (await res.json()) as { policies: PolicyDescriptor[] };
      this.store.setPolicies(data.policies ?? []);
    } catch {
      // Non-fatal
    }
  }

  public async fetchExperimentsSummary(): Promise<void> {
    try {
      const res = await fetch('/api/experiments/summary');
      if (!res.ok) return;
      const data = (await res.json()) as ExperimentsSummary;
      this.store.setExperimentsSummary(data);
    } catch {
      // Non-fatal: panel displays clean offline fallback state
    }
  }
}
