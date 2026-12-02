import type { SimFrame } from '../types';

export type LogLevel = 'info' | 'ok' | 'warn' | 'error';
export type LogCategory = 'SYS' | 'CTRL' | 'SAFETY' | 'ENV';

export interface LogEntry {
  id: number;
  wallTime: string;
  simTime: number;
  level: LogLevel;
  category: LogCategory;
  message: string;
}

export type AlertId =
  | 'stall'
  | 'failsafe'
  | 'fault'
  | 'low_batt'
  | 'low_soc'
  | 'root_overload'
  | 'motor_overtemp'
  | 'glide'
  | 'ground_effect'
  | 'thermal';

export interface ActiveAlert {
  id: AlertId;
  label: string;
  severity: 'danger' | 'warn' | 'info' | 'ok';
}

interface AlertRule {
  id: AlertId;
  label: string;
  severity: 'danger' | 'warn' | 'info' | 'ok';
  onDelayMs: number;    // Sustained trigger required before lighting
  minHoldMs: number;    // Minimum hold once lit to prevent flicker
  enterMsg: string;
  exitMsg: string;
  category: LogCategory;
  enterLevel: LogLevel;
  testEnter: (f: SimFrame) => boolean;
  testExit: (f: SimFrame) => boolean;
}

interface AlertRuntime {
  active: boolean;
  pendingSince: number | null;
  activatedAt: number;
}

const RULES: AlertRule[] = [
  {
    id: 'failsafe',
    label: 'RC 失控保护 · 经典缓降',
    severity: 'danger',
    onDelayMs: 0,
    minHoldMs: 1200,
    enterMsg: 'RC 链路失控触发 Failsafe，已切换经典底座自动缓降',
    exitMsg: 'RC 链路恢复正常，退出失控保护',
    category: 'SAFETY',
    enterLevel: 'error',
    testEnter: (f) => f.control_mode === 'rc' && f.rc.failsafe,
    testExit: (f) => !(f.control_mode === 'rc' && f.rc.failsafe),
  },
  {
    id: 'stall',
    label: '失速抖振 STALL',
    severity: 'danger',
    onDelayMs: 180,
    minHoldMs: 1400,
    enterMsg: '机翼大攻角失速告警 (stall_ratio > 22%)',
    exitMsg: '气动附着恢复，失速告警解除',
    category: 'SAFETY',
    enterLevel: 'error',
    testEnter: (f) => f.flight_phase !== 'IDLE' && f.telemetry.stall_ratio > 0.22,
    testExit: (f) => f.flight_phase === 'IDLE' || f.telemetry.stall_ratio < 0.12,
  },
  {
    id: 'root_overload',
    label: '翼根弯矩超载 >85%',
    severity: 'danger',
    onDelayMs: 150,
    minHoldMs: 1400,
    enterMsg: '碳纤翼根结构弯矩超过 85% 许用载荷',
    exitMsg: '翼根结构载荷回落至安全包线 (< 72%)',
    category: 'SAFETY',
    enterLevel: 'error',
    testEnter: (f) => f.flight_phase !== 'IDLE' && f.structural.root_load_pct > 85,
    testExit: (f) => f.flight_phase === 'IDLE' || f.structural.root_load_pct < 72,
  },
  {
    id: 'fault',
    label: '单翼执行器降效',
    severity: 'danger',
    onDelayMs: 0,
    minHoldMs: 1200,
    enterMsg: '检测到单翼变距舵机效能下降 (< 95%)',
    exitMsg: '四翼变距舵机效能恢复至正常',
    category: 'SAFETY',
    enterLevel: 'error',
    testEnter: (f) => Math.min(...f.servo_health) < 0.95,
    testExit: (f) => Math.min(...f.servo_health) >= 0.98,
  },
  {
    id: 'low_batt',
    label: '2S 电池低压 <7.0V',
    severity: 'warn',
    onDelayMs: 250,
    minHoldMs: 2000,
    enterMsg: '2S LiPo 负载电压低于 7.0V，建议换电或返航',
    exitMsg: '电池电压恢复正常包线',
    category: 'SAFETY',
    enterLevel: 'warn',
    testEnter: (f) => !f.session?.infinite_battery && f.powertrain.low_voltage,
    testExit: (f) => Boolean(f.session?.infinite_battery) || (!f.powertrain.low_voltage && f.powertrain.voltage_V > 7.2),
  },
  {
    id: 'low_soc',
    label: '电池余量告警 <15%',
    severity: 'warn',
    onDelayMs: 250,
    minHoldMs: 2000,
    enterMsg: '2S LiPo 剩余电量低于 15%，请准备返航降落',
    exitMsg: '电池电量已恢复 (> 20%)',
    category: 'SAFETY',
    enterLevel: 'warn',
    testEnter: (f) => !f.session?.infinite_battery && f.powertrain.soc_pct < 15,
    testExit: (f) => Boolean(f.session?.infinite_battery) || f.powertrain.soc_pct > 20,
  },
  {
    id: 'motor_overtemp',
    label: '电机温升告警 >75°C',
    severity: 'warn',
    onDelayMs: 300,
    minHoldMs: 2000,
    enterMsg: '驱动电机绕组温度超过 75°C，请降低高频满载输出',
    exitMsg: '驱动电机温度回落至安全区间 (< 68°C)',
    category: 'SAFETY',
    enterLevel: 'warn',
    testEnter: (f) => f.powertrain.motor_temp_C > 75,
    testExit: (f) => f.powertrain.motor_temp_C < 68,
  },
  {
    id: 'glide',
    label: '无动力滑翔 GLIDE',
    severity: 'info',
    onDelayMs: 160,
    minHoldMs: 1200,
    enterMsg: '进入低能耗无动力滑翔包线 (施密特滞环锁存)',
    exitMsg: '退出滑翔态，恢复主动扑翼驱动',
    category: 'CTRL',
    enterLevel: 'info',
    testEnter: (f) =>
      f.control_mode !== 'manual'
      && f.flight_phase === 'FLYING'
      && !(f.control_mode === 'rc' && f.rc.arm_state === 'kill')
      && (f.glide_flag || Boolean(f.session?.glide_latched) || f.f_act_hz < 0.5),
    testExit: (f) =>
      f.control_mode === 'manual'
      || f.flight_phase !== 'FLYING'
      || (f.control_mode === 'rc' && f.rc.arm_state === 'kill')
      || (!f.glide_flag && !f.session?.glide_latched && f.f_act_hz >= 1.5),
  },
  {
    id: 'ground_effect',
    label: '近地增升效应',
    severity: 'ok',
    onDelayMs: 220,
    minHoldMs: 1200,
    enterMsg: '进入近地气垫增升区 (+6% 升力增益)',
    exitMsg: '离地高度抬升，退出近地增升区',
    category: 'ENV',
    enterLevel: 'info',
    testEnter: (f) => f.control_mode !== 'manual' && f.flight_phase !== 'IDLE' && f.physics.ground_effect_pct > 6.0,
    testExit: (f) => f.control_mode === 'manual' || f.flight_phase === 'IDLE' || f.physics.ground_effect_pct < 2.5,
  },
  {
    id: 'thermal',
    label: '热气流抬升',
    severity: 'warn',
    onDelayMs: 220,
    minHoldMs: 1200,
    enterMsg: '进入上升热气流柱，获得额外垂直抬升',
    exitMsg: '飞离上升热气流柱',
    category: 'ENV',
    enterLevel: 'info',
    testEnter: (f) => f.physics.thermal_updraft_mps > 0.55,
    testExit: (f) => f.physics.thermal_updraft_mps < 0.25,
  },
];

/**
 * Avionics-grade Annunciator Debounce & Hysteresis Engine.
 * Eliminates 40 Hz flicker by requiring sustained entry delay, hysteresis exit margins,
 * and minimum hold time once lit, while emitting single clean edge-triggered log events.
 */
export class AlertEngine {
  private states = new Map<AlertId, AlertRuntime>();
  private lastMode: string | null = null;
  private lastTaskId: number | null = null;

  private lastSimT: number | null = null;
  private lastWallMs: number | null = null;
  private accumMs = 0;

  constructor() {
    for (const r of RULES) {
      this.states.set(r.id, { active: false, pendingSince: null, activatedAt: 0 });
    }
  }

  public reset(): void {
    this.lastSimT = null;
    this.lastWallMs = null;
    this.accumMs = 0;
    for (const r of RULES) {
      this.states.set(r.id, { active: false, pendingSince: null, activatedAt: 0 });
    }
  }

  public update(
    frame: SimFrame,
    wallNowMs: number,
    onLog: (level: LogLevel, category: LogCategory, message: string, simT: number) => void,
  ): ActiveAlert[] {
    // Advance debounce clock in simulation time while running; use bounded wall-clock fallback when paused
    // so resolved alerts (e.g., resetting battery or fault while paused) expire cleanly instead of freezing.
    const dtWallMs = this.lastWallMs !== null ? Math.max(0, Math.min(500, wallNowMs - this.lastWallMs)) : 0;
    this.lastWallMs = wallNowMs;

    if (this.lastSimT !== null) {
      const dtSim = frame.t - this.lastSimT;
      if (dtSim > 0 && dtSim < 2.0) {
        this.accumMs += dtSim * 1000;
      } else if (dtSim >= 2.0) {
        // Large forward sim-time discontinuity (reconnect / replay scrub): use bounded wall-clock
        // delta instead of clamping to 2000 ms, which would instantaneously collapse debounce windows.
        this.accumMs += Math.min(100, dtWallMs);
      } else if (dtSim < -0.5) {
        this.reset();
        this.lastWallMs = wallNowMs;
      } else if (!frame.running) {
        this.accumMs += dtWallMs;
      }
    }
    this.lastSimT = frame.t;
    const nowMs = this.accumMs;
    // Track control mode & task transitions cleanly
    if (this.lastMode !== null && this.lastMode !== frame.control_mode) {
      onLog('info', 'CTRL', `主控模式切换: ${this.lastMode.toUpperCase()} → ${frame.control_mode.toUpperCase()}`, frame.t);
    }
    this.lastMode = frame.control_mode;

    if (
      this.lastTaskId !== null
      && this.lastTaskId !== frame.task_id
      && (frame.control_mode === 'residual_rl' || frame.control_mode === 'classical')
    ) {
      onLog('info', 'CTRL', `基准任务切换至 T${frame.task_id} (${frame.task_name})`, frame.t);
    }
    this.lastTaskId = frame.task_id;

    const out: ActiveAlert[] = [];
    for (const rule of RULES) {
      const st = this.states.get(rule.id)!;
      if (!st.active) {
        if (rule.testEnter(frame)) {
          if (st.pendingSince === null) st.pendingSince = nowMs;
          if (nowMs - st.pendingSince >= rule.onDelayMs) {
            st.active = true;
            st.activatedAt = nowMs;
            st.pendingSince = null;
            onLog(rule.enterLevel, rule.category, rule.enterMsg, frame.t);
          }
        } else {
          st.pendingSince = null;
        }
      } else {
        const heldLongEnough = nowMs - st.activatedAt >= rule.minHoldMs;
        if (heldLongEnough && rule.testExit(frame)) {
          st.active = false;
          st.pendingSince = null;
          onLog('ok', rule.category, rule.exitMsg, frame.t);
        }
      }

      if (st.active) {
        out.push({ id: rule.id, label: rule.label, severity: rule.severity });
      }
    }
    return out;
  }
}
