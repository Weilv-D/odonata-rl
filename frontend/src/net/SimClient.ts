import type {
  BackendConfig,
  ControlMode,
  ExperimentsSummary,
  FlightAction,
  FreeEnvelopeCmd,
  ManualCmd,
  ManualPreset,
  PolicyDescriptor,
  RunMode,
  SessionState,
  SimFrame,
} from '../types';
import type { ConsoleStore } from '../state/ConsoleStore';

/** Dedicated WebSocket & REST client for the ODONATA-M200 backend. */
export class SimClient {
  private ws: WebSocket | null = null;
  private store: ConsoleStore;
  private retryDelayMs = 1000;
  private reconnectTimer: number | null = null;
  private watchdogTimer: number | null = null;
  private disposed = false;
  private hasConnectedOnce = false;

  // Frame rate telemetry meter & silent-stream staleness tracking
  private frameCounter = 0;
  private lastHzStamp = performance.now();
  private lastMsgAt = 0;
  private lastOfflineToastAt = 0;

  // Request deduplication guards
  private policiesInFlight = false;
  private pendingPolicyForceRefresh = false;
  private expInFlight = false;
  private configInFlight = false;

  // Cached cold SessionState for hot/cold WS delta frames (shared immutable ref across unchanged frames)
  private lastSession: SessionState | null = null;

  public onDisconnect?: () => void;
  public onReconnect?: () => void;
  public onRawLiveFrame?: (frame: SimFrame, wallMs: number) => void;

  constructor(store: ConsoleStore) {
    this.store = store;
  }

  public get isOnline(): boolean {
    return this.ws !== null && this.ws.readyState === WebSocket.OPEN;
  }

  public connect(): void {
    if (this.disposed) return;
    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (this.watchdogTimer !== null) {
      window.clearInterval(this.watchdogTimer);
      this.watchdogTimer = null;
    }
    if (this.ws) {
      this.ws.onopen = null;
      this.ws.onclose = null;
      this.ws.onerror = null;
      this.ws.onmessage = null;
      try {
        this.ws.close();
      } catch {
        // Ignore
      }
      this.ws = null;
    }

    const proto = location.protocol === 'https:' ? 'wss' : 'ws';
    const ws = new WebSocket(`${proto}://${location.host}/ws/sim`);
    this.ws = ws;

    ws.onopen = () => {
      if (this.ws !== ws) return;
      const isReconnect = this.hasConnectedOnce;
      this.hasConnectedOnce = true;
      this.retryDelayMs = 1000;
      this.frameCounter = 0;
      this.lastSession = null;
      this.lastHzStamp = performance.now();
      this.lastMsgAt = this.lastHzStamp;
      if (isReconnect) {
        this.onReconnect?.();
      }
      this.store.setLinkStatus('online', this.store.telemetryHz);
      // Negotiate lean strip & delta-session stream immediately (saves ~45-65% WS JSON bandwidth & GC)
      this.send(
        {
          type: 'set_params',
          include_strips: this.store.layers.vectors || this.store.layers.cpMap,
          delta_session: true,
        },
        true,
      );
      if (this.store.policies.length === 0) void this.fetchPolicies();
      if (!this.store.expSummary) void this.fetchExperimentsSummary();
      if (!this.store.configBounds) void this.fetchConfig();

      // Silent-stream staleness watchdog: detect half-open TCP drops within 4.5s
      this.watchdogTimer = window.setInterval(() => {
        if (this.disposed || this.ws !== ws) return;
        if (ws.readyState === WebSocket.OPEN && performance.now() - this.lastMsgAt > 4500) {
          this.store.addLog('warn', 'SYS', '遥测流超时无响应 (>4.5s)，正在主动重建链路...');
          try {
            ws.close();
          } catch {
            // Ignore
          }
        }
      }, 1500);
    };

    ws.onclose = () => {
      if (this.disposed || this.ws !== ws) return;
      if (this.watchdogTimer !== null) {
        window.clearInterval(this.watchdogTimer);
        this.watchdogTimer = null;
      }
      this.ws = null;
      this.lastSession = null;
      this.onDisconnect?.();
      this.store.setLinkStatus('reconnecting', 0);
      const wait = this.retryDelayMs;
      this.retryDelayMs = Math.min(5000, Math.round(this.retryDelayMs * 1.5));
      this.reconnectTimer = window.setTimeout(() => this.connect(), wait);
    };

    ws.onerror = () => {
      // onclose handles reconnect backoff cleanly
    };

    ws.onmessage = (ev) => {
      if (this.ws !== ws) return;
      let frame: SimFrame | null = null;
      try {
        const parsed: unknown = JSON.parse(ev.data);
        if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
          return;
        }
        const rec = parsed as Record<string, unknown>;
        if (rec.type === 'error') {
          this.store.addLog('warn', 'SYS', `后端 WS 拒绝异常指令: ${String(rec.message ?? 'unknown')}`);
          return;
        }
        frame = this.rehydrateDeltaFrame(parsed as Partial<SimFrame>);
      } catch {
        return;
      }
      if (!frame) return;
      const now = performance.now();
      this.lastMsgAt = now;
      this.frameCounter += 1;
      if (now - this.lastHzStamp >= 1000) {
        const hz = Math.round((this.frameCounter * 1000) / (now - this.lastHzStamp));
        this.frameCounter = 0;
        this.lastHzStamp = now;
        this.store.setLinkStatus('online', hz);
      }
      this.onRawLiveFrame?.(frame, now);
      this.store.ingestLiveFrame(frame);
    };
  }

  /** Rehydrate delta WS frame by attaching the last authoritative SessionState snapshot without mutating input. */
  public rehydrateDeltaFrame(raw: unknown): SimFrame | null {
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
      return null;
    }
    const obj = raw as Partial<SimFrame>;
    if (obj.session) {
      this.lastSession = obj.session;
      return obj as SimFrame;
    }
    if (this.lastSession) {
      return { ...obj, session: this.lastSession } as SimFrame;
    }
    return null;
  }

  public dispose(): void {
    this.disposed = true;
    this.lastSession = null;
    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (this.watchdogTimer !== null) {
      window.clearInterval(this.watchdogTimer);
      this.watchdogTimer = null;
    }
    if (this.ws) {
      this.ws.onopen = null;
      this.ws.onclose = null;
      this.ws.onerror = null;
      this.ws.onmessage = null;
      this.ws.close();
      this.ws = null;
    }
    this.pendingPolicyForceRefresh = false;
  }

  public send(payload: Record<string, unknown>, silentOffline = false): boolean {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      // Drop backpressured high-frequency RC ticks so control commands stay responsive
      if ((payload.type === 'rc_input' || payload.type === 'rc_heartbeat') && this.ws.bufferedAmount > 65536) {
        return false;
      }
      try {
        this.ws.send(JSON.stringify(payload));
        return true;
      } catch {
        return false;
      }
    }
    if (!silentOffline && payload.type !== 'rc_input' && payload.type !== 'rc_heartbeat') {
      const now = performance.now();
      if (now - this.lastOfflineToastAt > 1800) {
        this.lastOfflineToastAt = now;
        this.store.showToast('测控链路未连接，指令未下发', 'warn');
      }
    }
    return false;
  }

  public sendRcHeartbeat(): boolean {
    return this.send({ type: 'rc_heartbeat' }, true);
  }

  public setIncludeStrips(enabled: boolean): boolean {
    return this.send({ type: 'set_params', include_strips: enabled }, true);
  }

  public setParams(params: Record<string, unknown>): boolean {
    return this.send({ type: 'set_params', ...params });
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
    void this.fetchPolicies(true);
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

  private async fetchWithTimeout(url: string, timeoutMs = 8000): Promise<Response> {
    const ctrl = new AbortController();
    const timer = window.setTimeout(() => ctrl.abort(), timeoutMs);
    try {
      return await fetch(url, { signal: ctrl.signal });
    } finally {
      window.clearTimeout(timer);
    }
  }

  public async fetchPolicies(forceRefresh = false): Promise<void> {
    if (this.policiesInFlight) {
      if (forceRefresh) this.pendingPolicyForceRefresh = true;
      return;
    }
    this.policiesInFlight = true;
    try {
      const url = forceRefresh ? '/api/policies?refresh=1' : '/api/policies';
      const res = await this.fetchWithTimeout(url, 8000);
      if (!res.ok) {
        this.store.addLog('warn', 'SYS', `拉取策略列表失败 (HTTP ${res.status})`);
        return;
      }
      const data = (await res.json()) as { policies: PolicyDescriptor[] };
      this.store.setPolicies(data.policies ?? []);
    } catch {
      this.store.addLog('warn', 'SYS', '策略列表拉取超时或网络异常');
    } finally {
      this.policiesInFlight = false;
      if (this.pendingPolicyForceRefresh && !this.disposed) {
        this.pendingPolicyForceRefresh = false;
        void this.fetchPolicies(true);
      }
    }
  }

  public async fetchConfig(): Promise<void> {
    if (this.configInFlight) return;
    this.configInFlight = true;
    try {
      const res = await this.fetchWithTimeout('/api/config', 8000);
      if (!res.ok) return;
      const data = (await res.json()) as BackendConfig;
      if (data?.bounds) {
        this.store.setConfigBounds(data.bounds);
      }
    } catch {
      // Non-fatal: sliders fall back to compiled HTML bounds
    } finally {
      this.configInFlight = false;
    }
  }

  public async fetchExperimentsSummary(): Promise<void> {
    if (this.expInFlight) return;
    this.expInFlight = true;
    try {
      const res = await this.fetchWithTimeout('/api/experiments/summary', 8000);
      if (!res.ok) {
        this.store.setExperimentsError(true);
        return;
      }
      const data = (await res.json()) as ExperimentsSummary;
      this.store.setExperimentsSummary(data);
    } catch {
      this.store.setExperimentsError(true);
    } finally {
      this.expInFlight = false;
    }
  }
}
