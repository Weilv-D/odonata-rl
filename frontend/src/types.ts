export type ControlMode = 'manual' | 'classical' | 'residual_rl' | 'rc' | 'waypoint';
export type PrimaryMode = 'autonomous' | 'rc' | 'waypoint' | 'manual';
export type FlightPhase = 'IDLE' | 'TAKEOFF' | 'FLYING' | 'LANDING' | 'RTH' | 'CRASHED';
export type RunMode = 'continuous' | 'timed';
export type FlightAction = 'takeoff' | 'land' | 'rth' | 'reset_air' | 'reset_ground' | 'emergency_kill' | 'recover_crash' | 'abort_hold';
export type CameraPreset = 'chase' | 'fpv' | 'iso' | 'front' | 'side' | 'top' | 'wake';

export interface PolicyDescriptor {
  id: string;
  label: string;
  path: string | null;
  compatible: boolean;
  encoder: string;
  history_len: number;
  base_mode: string;
  actor_params: number;
  reason: string;
}

export interface BenchmarkResult {
  completed: boolean;
  survived: boolean;
  duration_s: number;
  elapsed_s: number;
  task_id: number;
  task_name: string;
  policy_label: string;
  alpha_rl: number;
  mean_pos_err_m: number;
  max_pos_err_m: number;
  mean_power_W: number;
  stall_pct: number;
  crash_reason: string;
}

export interface FreeEnvelopeCmd {
  target_speed: number;
  target_alt: number;
  target_yaw_deg: number;
  glide: boolean;
}
export type TrailColorMode = 'speed' | 'power' | 'stall' | 'altitude';
export type RCFlightSubMode = 'pos_hold' | 'stabilize' | 'glide';
export type RCArmState = 'kill' | 'armed' | 'rth';
export type ManualPreset = 'hover' | 'cruise' | 'stall' | 'glide';
export type LinkStatus = 'connecting' | 'online' | 'reconnecting';
export type LeftDockTab = 'control' | 'environment';
export type RightDockTab = 'telemetry' | 'airframe' | 'lab';
export type WaypointClickMode = 'direct' | 'append';
export type InstrumentSize = 'md' | 'lg';
export type RCLayoutMode = 'split' | 'docked';
export type RCStickSize = 'md' | 'lg';
export type ToastTone = 'info' | 'ok' | 'warn' | 'danger';

export interface WindTunnelSample {
  id: number;
  freq: number;
  dphi: number;
  airspeed: number;
  pitch: number;
  liftN: number;
  lwRatio: number;
  thrustN: number;
  powerW: number;
  stallPct: number;
}

export interface StripTelemetry {
  w: number;
  j: number;
  fx: number;
  fy: number;
  fz: number;
  aoa: number;
  st: boolean;
}

export interface ManualCmd {
  freq: number;
  dphi_deg: number;
  airspeed: number;
  theta_FL_deg: number;
  theta_FR_deg: number;
  theta_HL_deg: number;
  theta_HR_deg: number;
  abd_pitch_deg: number;
  abd_yaw_deg: number;
  body_pitch_deg: number;
  body_roll_deg: number;
}

export interface SessionState {
  alpha_rl_setting: number;
  glide_latched: boolean;
  infinite_battery: boolean;
  low_batt_landing: boolean;
  free_env: FreeEnvelopeCmd;
  wind_base: [number, number, number];
  turb_sigma: number;
  wind_user_override: boolean;
  mass_scale: number;
  aero_scale: number;
  fault_wing: number;
  fault_health: number;
  fault_stuck_deg: number;
  waypoint_patrol: boolean;
  waypoint_idx: number;
  active_waypoint: [number, number, number];
  waypoints: [number, number, number][];
  manual: ManualCmd;
}

export interface RMATelemetry {
  available: boolean;
  encoder: string;
  history_len: number;
  wind_true_mps: [number, number, number];
  wind_est_mps: [number, number, number];
  tw_true: number;
  tw_est: number;
  health_true: [number, number, number, number];
  health_est: [number, number, number, number];
}

export interface AeroTelemetry {
  lift_total_N: number;
  lift_fore_N: number;
  lift_hind_N: number;
  thrust_N: number;
  power_W: number;
  airspeed_mps: number;
  max_aoa_deg: number;
  stall_ratio: number;
  wing_stalled?: [boolean, boolean, boolean, boolean];
  wake_dw_mps: number;
  pos_err_m: number;
  weight_N: number;
}

export interface PhysicsState {
  inertial_recoil_on: boolean;
  ground_effect_on: boolean;
  boundary_shear_on: boolean;
  thermal_on: boolean;
  thermal_center: [number, number];
  thermal_radius: number;
  thermal_updraft_mps: number;
  recoil_y_N: number;
  ground_effect_pct: number;
  on_ground: boolean;
  balance_force_N: [number, number, number];
  balance_torque_Nm: [number, number, number];
}

export interface StructuralState {
  root_bending_Nm: [number, number, number, number];
  root_twist_Nm: [number, number, number, number];
  wing_bend_deg: [number, number, number, number];
  root_load_pct: number;
}

export interface PowertrainState {
  soc_pct: number;
  mah_used: number;
  cap_mah: number;
  voltage_V: number;
  current_A: number;
  elec_power_W: number;
  motor_temp_C: number;
  endurance_min: number;
  low_voltage: boolean;
}

export interface RCTelemetry {
  pwm: number[];
  submode: RCFlightSubMode;
  alpha_switch: number;
  dphi_knob_deg: number;
  arm_state: RCArmState;
  failsafe: boolean;
  rssi_pct: number;
  source: string;
}

export interface SensorComparison {
  noise_on: boolean;
  gyro_true: [number, number, number];
  gyro_filt: [number, number, number];
  gyro_meas: [number, number, number];
  accel_true: [number, number, number];
  accel_filt: [number, number, number];
  accel_meas: [number, number, number];
}

export interface SimFrame {
  t: number;
  ep_t: number;
  running: boolean;
  time_scale: number;
  stream_hz?: number;
  rust_accel?: boolean;
  control_mode: ControlMode;
  primary_mode?: 'auto' | 'rc' | 'waypoint' | 'wind_tunnel';
  flight_phase: FlightPhase;
  crash_reason: string;
  run_mode: RunMode;
  benchmark_duration_s: number;
  benchmark_result: BenchmarkResult | null;
  policy_loaded: boolean;
  policy_id: string;
  policy_label: string;
  policy_status_msg: string;
  free_flight: boolean;
  task_id: number;
  task_name: string;
  alpha_rl: number;
  alpha_override_reason: string;
  pos: [number, number, number];
  vel: [number, number, number];
  quat: [number, number, number, number]; // [w, x, y, z]
  euler_deg: [number, number, number];    // [pitch_up, roll_right, yaw_left]
  target_pos: [number, number, number];
  target_speed: number;
  glide_flag: boolean;
  psi_f: number;
  psi_h: number;
  dphi_actual_deg: number;
  f_act_hz: number;
  theta_act_deg: [number, number, number, number];
  abd_act_deg: [number, number];
  servo_health: [number, number, number, number];
  cmd_total: number[];
  cmd_base: number[];
  res_action: number[];
  wind_world: [number, number, number];
  session: SessionState;
  rma: RMATelemetry;
  telemetry: AeroTelemetry;
  physics: PhysicsState;
  structural: StructuralState;
  powertrain: PowertrainState;
  rc: RCTelemetry;
  sensors: SensorComparison;
  strips: StripTelemetry[];
  ref_path?: [number, number, number][];
}

export interface GhostSnapshot {
  label: string;
  mode: ControlMode;
  alphaRl: number;
  points: [number, number, number][];
  meanPosErr: number;
  meanPowerW: number;
  meanStallPct: number;
}

export interface UVLMSweepPoint {
  dphi_deg: number;
  mean_lift_total: number;
  mean_lift_fore: number;
  mean_lift_hind: number;
  mean_thrust_total: number;
  mean_power_total: number;
  lift_ripple_rms: number;
  induced_power_factor: number;
}

export type MetricRecord = Record<string, number | [number, number] | string | boolean | null>;

export interface ExperimentsSummary {
  uvlm: {
    calibrated_params: Record<string, number>;
    cruise_sweep: UVLMSweepPoint[];
    hover_sweep: UVLMSweepPoint[];
  } | null;
  sysid: {
    servo_identified: Record<string, number>;
    loadcell_identified: Record<string, number>;
  } | null;
  rl_ablation: {
    actor_params: number;
    gpu_name?: string;
    encoder_type?: string;
    history_len?: number;
    classical_base?: Record<string, MetricRecord>;
    asymmetric_residual?: Record<string, MetricRecord>;
    aggregated_results?: Record<string, Record<string, MetricRecord>>;
  } | null;
  ablation_matrix?: Record<string, unknown> | null;
  ood_summary?: Record<string, unknown> | null;
  flagship_selection?: Record<string, unknown> | null;
}

export interface VisualLayerState {
  vectors: boolean;
  wind: boolean;
  vortex: boolean;
  cpMap: boolean;
  trails: boolean;
  refPath: boolean;
  instruments: boolean;
  trailColor: TrailColorMode;
}

export interface BackendBounds {
  manual?: Record<string, [number, number]>;
  wind_base?: [number, number];
  turb_sigma?: [number, number];
  mass_scale?: [number, number];
  aero_scale?: [number, number];
  time_scale?: [number, number];
  alpha_rl?: [number, number];
  fault_health?: [number, number];
  fault_stuck_deg?: [number, number];
  waypoint_xz?: [number, number];
  waypoint_y?: [number, number];
  free_env?: {
    target_speed?: [number, number];
    target_alt?: [number, number];
    target_yaw_deg?: [number, number];
  };
}

export interface BackendConfig {
  summary?: Record<string, unknown>;
  aero?: Record<string, unknown>;
  bounds?: BackendBounds;
}

export function toPrimaryMode(mode: ControlMode): PrimaryMode {
  if (mode === 'residual_rl' || mode === 'classical') return 'autonomous';
  return mode;
}
