use pyo3::prelude::*;

const DEG2RAD: f32 = std::f32::consts::PI / 180.0;
const RAD2DEG: f32 = 180.0 / std::f32::consts::PI;
const TWO_PI: f32 = 2.0 * std::f32::consts::PI;
const MAX_STRIPS: usize = 16;

#[inline(always)]
fn clampf(x: f32, lo: f32, hi: f32) -> f32 {
    x.max(lo).min(hi)
}

#[inline(always)]
fn rem_euclid_2pi(x: f32) -> f32 {
    x.rem_euclid(TWO_PI)
}

#[inline(always)]
fn quat_mul(q1: [f32; 4], q2: [f32; 4]) -> [f32; 4] {
    [
        q1[0] * q2[0] - q1[1] * q2[1] - q1[2] * q2[2] - q1[3] * q2[3],
        q1[0] * q2[1] + q1[1] * q2[0] + q1[2] * q2[3] - q1[3] * q2[2],
        q1[0] * q2[2] - q1[1] * q2[3] + q1[2] * q2[0] + q1[3] * q2[1],
        q1[0] * q2[3] + q1[1] * q2[2] - q1[2] * q2[1] + q1[3] * q2[0],
    ]
}

#[inline(always)]
fn quat_normalize(q: [f32; 4]) -> [f32; 4] {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
        .sqrt()
        .max(1e-8);
    let inv = 1.0 / n;
    [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv]
}

#[inline(always)]
pub fn quat_to_rotmat(q: [f32; 4]) -> [[f32; 3]; 3] {
    let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
    let (xx, yy, zz) = (x * x, y * y, z * z);
    let (xy, xz, yz) = (x * y, x * z, y * z);
    let (wx, wy, wz) = (w * x, w * y, w * z);
    [
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
        [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
    ]
}

/// Fast xoshiro128++ PRNG + Box-Muller normal generator for Dryden turbulence.
struct FastRng {
    s: [u32; 4],
    spare: Option<f32>,
}

impl FastRng {
    fn new(seed: u64) -> Self {
        let mut x = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut next_u32 = || {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 32) as u32
        };
        Self {
            s: [next_u32(), next_u32(), next_u32(), next_u32()],
            spare: None,
        }
    }

    #[inline(always)]
    fn next_u32(&mut self) -> u32 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(7)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 9;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(11);
        result
    }

    #[inline(always)]
    fn next_uniform(&mut self) -> f32 {
        // Uniform in (0, 1]
        let u = (self.next_u32() >> 8) as f32 * (1.0 / 16_777_216.0);
        u.max(1e-7)
    }

    #[inline(always)]
    fn next_normal(&mut self) -> f32 {
        if let Some(v) = self.spare.take() {
            return v;
        }
        let u1 = self.next_uniform();
        let u2 = self.next_uniform();
        let r = (-2.0 * u1.ln()).sqrt();
        let th = TWO_PI * u2;
        self.spare = Some(r * th.sin());
        r * th.cos()
    }
}

#[pyclass]
pub struct RustUbetSim {
    // --- Static geometry & physics constants ---
    n_strips: usize,
    dt: f32,
    delay_steps: usize,
    wake_ring_len: usize,
    wake_delay_max: f32,

    // Wing strip tables [4][MAX_STRIPS]
    t_r: [[f32; MAX_STRIPS]; 4],
    t_chord: [[f32; MAX_STRIPS]; 4],
    t_darea: [[f32; MAX_STRIPS]; 4],
    t_darea_tl: [[f32; MAX_STRIPS]; 4],
    t_zqc: [[f32; MAX_STRIPS]; 4],
    t_builtin_tw: [[f32; MAX_STRIPS]; 4],
    t_rigid_tw: [[f32; MAX_STRIPS]; 4],
    t_rot_coeff: [[f32; MAX_STRIPS]; 4],
    t_am_coeff: [[f32; MAX_STRIPS]; 4],
    t_fore_wake_denom: [[f32; MAX_STRIPS]; 2],

    // Per-wing constants [4]
    t_side: [f32; 4],
    t_is_hind: [f32; 4],
    t_zmount: [f32; 4],
    t_ymount: [f32; 4],
    t_base_dih: [f32; 4],
    t_amp_nom: [f32; 4],
    t_wing_mass: [f32; 4],
    t_wing_rcg: [f32; 4],

    // Scalar config constants
    freq_min: f32,
    freq_max: f32,
    dphi_min: f32,
    dphi_max: f32,
    pitch_servo_max: f32,
    abdomen_pitch_max: f32,
    abdomen_yaw_max: f32,
    root_x: f32,
    tandem_gap: f32,
    abdomen_arm: f32,
    abdomen_cg_shift: f32,
    mass_nom: f32,
    gravity: f32,
    inertia_vec: [f32; 3],
    drag_area: [f32; 3],
    rot_damp_coeff: [f32; 3],
    feather_freq_ref: f32,
    feather_amp_nom: f32,

    // Aero calibration scalars
    servo_tau: f32,
    pll_gain: f32,
    wake_downwash_gain: f32,
    alpha_zero_lift: f32,
    cd0: f32,
    ct_lev: f32,
    cd_max: f32,
    stall_angle: f32,
    stall_smoothness: f32,
    optimal_phase_deg: f32,
    swirl_recovery_gain: f32,
    inphase_lift_boost: f32,

    // Precomputed loop constants
    cos_g: f32,
    sin_g: f32,
    stroke_cant: f32,
    v_hover_ind: f32,
    k_motor: f32,
    omega_h_max: f32,
    cl_att_slope: f32,
    inv_pi_ar_e: f32,
    inv_phase_bw: f32,
    inv_32: f32,
    half_rho: f32,
    tail_q_coeff: f32,
    ge_span_inv: f32,
    hover_sup_extra: f32,
    gear_cos_pref: f32,
    gear_sin_pref: f32,
    feath_lpf_alpha: f32,
    dmah_scale: f32,
    motor_therm_alpha: f32,
    bus_power_alpha: f32,
    batt_cap_mah: f32,

    // IMU 2nd-order Butterworth LPF coeffs
    lpf_b0: f32,
    lpf_b1: f32,
    lpf_b2: f32,
    lpf_a1: f32,
    lpf_a2: f32,

    // Feature toggles & thermal
    pub enable_inertial_recoil: bool,
    pub enable_ground_effect: bool,
    pub enable_boundary_shear: bool,
    pub enable_thermal: bool,
    pub thermal_center: [f32; 2],
    pub thermal_radius: f32,
    pub thermal_strength: f32,

    // --- Dynamic state (B=1) ---
    pub pos: [f32; 3],
    pub vel: [f32; 3],
    pub quat: [f32; 4],
    pub omega: [f32; 3],
    pub psi_f: f32,
    pub psi_h: f32,
    pub sim_time: f32,

    pub f_act: f32,
    pub theta_act: [f32; 4],
    pub abd_act: [f32; 2],
    pub u_fwd_filt: f32,
    cmd_delay_buf: Vec<[f32; 6]>,
    delay_ptr: usize,

    wake_ring: Vec<[[f32; MAX_STRIPS]; 2]>,
    wake_ptr: usize,

    pub wind_base: [f32; 3],
    pub wind_turb: [f32; 3],
    pub wind_gust: [f32; 3],
    pub turb_sigma: f32,

    pub mass_scale: f32,
    pub aero_scale: f32,
    pub wake_scale: f32,
    pub cg_offset_z: f32,
    pub servo_tau_scale: f32,
    pub servo_health: [f32; 4],
    pub servo_stuck_val: [f32; 4],

    // IMU biquad state
    pub imu_omega_filt: [f32; 3],
    pub imu_accel_filt: [f32; 3],
    imu_w_x1: [f32; 3],
    imu_w_x2: [f32; 3],
    imu_w_y1: [f32; 3],
    imu_w_y2: [f32; 3],
    imu_a_x1: [f32; 3],
    imu_a_x2: [f32; 3],
    imu_a_y1: [f32; 3],
    imu_a_y2: [f32; 3],

    // Latest diagnostic telemetry
    pub last_lift_total: f32,
    pub last_lift_fore: f32,
    pub last_lift_hind: f32,
    pub last_thrust: f32,
    pub last_power: f32,
    pub last_max_aoa_deg: f32,
    pub last_stall_ratio: f32,
    pub last_wake_dw: f32,
    pub last_body_accel: [f32; 3],
    pub last_force_body: [f32; 3],
    pub last_torque_body: [f32; 3],
    pub last_force_world: [f32; 3],
    pub last_dphi_actual_deg: f32,
    pub last_recoil_y: f32,
    pub last_ground_effect_pct: f32,
    pub last_on_ground: bool,
    pub last_impact_vy: f32,
    pub last_root_bending_nm: [f32; 4],
    pub last_root_twist_nm: [f32; 4],
    pub last_wing_bend_deg: [f32; 4],
    pub last_root_load_pct: f32,
    pub last_thermal_updraft: f32,
    pub last_wind_world: [f32; 3],

    pub last_strip_forces: [[[f32; 3]; MAX_STRIPS]; 4],
    pub last_strip_aoa_deg: [[f32; MAX_STRIPS]; 4],
    pub last_strip_stalled: [[bool; MAX_STRIPS]; 4],
    pub last_wing_stalled: [bool; 4],

    // Battery & thermal
    pub batt_soc: f32,
    pub batt_mah_used: f32,
    pub batt_voltage_v: f32,
    pub batt_current_a: f32,
    pub elec_power_w: f32,
    pub motor_temp_c: f32,
    pub endurance_min: f32,

    rng: FastRng,
}

fn fill_4x_ns(flat: &[f32], ns: usize) -> [[f32; MAX_STRIPS]; 4] {
    let mut out = [[0.0f32; MAX_STRIPS]; 4];
    for w in 0..4 {
        for j in 0..ns {
            out[w][j] = flat[w * ns + j];
        }
    }
    out
}

fn fill_2x_ns(flat: &[f32], ns: usize) -> [[f32; MAX_STRIPS]; 2] {
    let mut out = [[0.0f32; MAX_STRIPS]; 2];
    for w in 0..2 {
        for j in 0..ns {
            out[w][j] = flat[w * ns + j];
        }
    }
    out
}

#[pymethods]
impl RustUbetSim {
    #[new]
    #[pyo3(signature = (
        n_strips, dt, delay_steps, wake_ring_len,
        t_r, t_chord, t_darea, t_darea_tl, t_zqc, t_builtin_tw, t_rigid_tw,
        t_rot_coeff, t_am_coeff, t_fore_wake_denom,
        t_side, t_is_hind, t_zmount, t_ymount, t_base_dih, t_amp_nom, t_wing_mass, t_wing_rcg,
        scalars, inertia_vec, drag_area, rot_damp_coeff, lpf_coeffs, seed=42
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        n_strips: usize,
        dt: f32,
        delay_steps: usize,
        wake_ring_len: usize,
        t_r: Vec<f32>,
        t_chord: Vec<f32>,
        t_darea: Vec<f32>,
        t_darea_tl: Vec<f32>,
        t_zqc: Vec<f32>,
        t_builtin_tw: Vec<f32>,
        t_rigid_tw: Vec<f32>,
        t_rot_coeff: Vec<f32>,
        t_am_coeff: Vec<f32>,
        t_fore_wake_denom: Vec<f32>,
        t_side: [f32; 4],
        t_is_hind: [f32; 4],
        t_zmount: [f32; 4],
        t_ymount: [f32; 4],
        t_base_dih: [f32; 4],
        t_amp_nom: [f32; 4],
        t_wing_mass: [f32; 4],
        t_wing_rcg: [f32; 4],
        scalars: Vec<f32>,
        inertia_vec: [f32; 3],
        drag_area: [f32; 3],
        rot_damp_coeff: [f32; 3],
        lpf_coeffs: [f32; 5],
        seed: u64,
    ) -> PyResult<Self> {
        if n_strips == 0 || n_strips > MAX_STRIPS {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "n_strips must be in 1..={MAX_STRIPS}, got {n_strips}"
            )));
        }
        if !(dt.is_finite() && dt > 0.0) {
            return Err(pyo3::exceptions::PyValueError::new_err("dt must be positive and finite"));
        }
        let exp4 = 4 * n_strips;
        let exp2 = 2 * n_strips;
        for (name, len, exp) in [
            ("t_r", t_r.len(), exp4),
            ("t_chord", t_chord.len(), exp4),
            ("t_darea", t_darea.len(), exp4),
            ("t_darea_tl", t_darea_tl.len(), exp4),
            ("t_zqc", t_zqc.len(), exp4),
            ("t_builtin_tw", t_builtin_tw.len(), exp4),
            ("t_rigid_tw", t_rigid_tw.len(), exp4),
            ("t_rot_coeff", t_rot_coeff.len(), exp4),
            ("t_am_coeff", t_am_coeff.len(), exp4),
            ("t_fore_wake_denom", t_fore_wake_denom.len(), exp2),
        ] {
            if len != exp {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "{name} length {len} != expected {exp}"
                )));
            }
        }
        if scalars.len() < 46 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "scalars must have at least 46 elements",
            ));
        }
        let batt_cap_mah = if scalars.len() > 46 { scalars[46] } else { 450.0 };
        for (name, val) in [
            ("mass_nom", scalars[11]),
            ("feather_freq_ref", scalars[13]),
            ("stall_smoothness", scalars[23]),
            ("batt_cap_mah", batt_cap_mah),
        ] {
            if !(val.is_finite() && val > 0.0) {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "{name} must be finite and > 0, got {val}"
                )));
            }
        }
        if !inertia_vec.iter().all(|&v| v.is_finite() && v > 0.0) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "inertia_vec components must all be finite and > 0",
            ));
        }
        if !t_fore_wake_denom.iter().all(|&v| v.is_finite() && v > 0.0) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "t_fore_wake_denom entries must all be finite and > 0",
            ));
        }
        Ok(Self {
            n_strips,
            dt,
            delay_steps: delay_steps.max(1),
            wake_ring_len: wake_ring_len.max(16),
            wake_delay_max: (wake_ring_len.max(16) - 2) as f32,

            t_r: fill_4x_ns(&t_r, n_strips),
            t_chord: fill_4x_ns(&t_chord, n_strips),
            t_darea: fill_4x_ns(&t_darea, n_strips),
            t_darea_tl: fill_4x_ns(&t_darea_tl, n_strips),
            t_zqc: fill_4x_ns(&t_zqc, n_strips),
            t_builtin_tw: fill_4x_ns(&t_builtin_tw, n_strips),
            t_rigid_tw: fill_4x_ns(&t_rigid_tw, n_strips),
            t_rot_coeff: fill_4x_ns(&t_rot_coeff, n_strips),
            t_am_coeff: fill_4x_ns(&t_am_coeff, n_strips),
            t_fore_wake_denom: fill_2x_ns(&t_fore_wake_denom, n_strips),

            t_side,
            t_is_hind,
            t_zmount,
            t_ymount,
            t_base_dih,
            t_amp_nom,
            t_wing_mass,
            t_wing_rcg,

            freq_min: scalars[0],
            freq_max: scalars[1],
            dphi_min: scalars[2],
            dphi_max: scalars[3],
            pitch_servo_max: scalars[4],
            abdomen_pitch_max: scalars[5],
            abdomen_yaw_max: scalars[6],
            root_x: scalars[7],
            tandem_gap: scalars[8],
            abdomen_arm: scalars[9],
            abdomen_cg_shift: scalars[10],
            mass_nom: scalars[11],
            gravity: scalars[12],
            feather_freq_ref: scalars[13],
            feather_amp_nom: scalars[14],

            servo_tau: scalars[15],
            pll_gain: scalars[16],
            wake_downwash_gain: scalars[17],
            alpha_zero_lift: scalars[18],
            cd0: scalars[19],
            ct_lev: scalars[20],
            cd_max: scalars[21],
            stall_angle: scalars[22],
            stall_smoothness: scalars[23],
            optimal_phase_deg: scalars[24],
            swirl_recovery_gain: scalars[25],
            inphase_lift_boost: scalars[26],

            cos_g: scalars[27],
            sin_g: scalars[28],
            stroke_cant: scalars[29],
            v_hover_ind: scalars[30],
            k_motor: scalars[31],
            omega_h_max: scalars[32],
            cl_att_slope: scalars[33],
            inv_pi_ar_e: scalars[34],
            inv_phase_bw: scalars[35],
            inv_32: scalars[36],
            half_rho: scalars[37],
            tail_q_coeff: scalars[38],
            ge_span_inv: scalars[39],
            hover_sup_extra: scalars[40],
            gear_cos_pref: scalars[41],
            gear_sin_pref: scalars[42],
            feath_lpf_alpha: scalars[43],
            dmah_scale: scalars[44],
            motor_therm_alpha: scalars[45],
            bus_power_alpha: 1.0 - (-dt / 0.12f32).exp(),
            batt_cap_mah: if scalars.len() > 46 { scalars[46] } else { 450.0 },

            inertia_vec,
            drag_area,
            rot_damp_coeff,

            lpf_b0: lpf_coeffs[0],
            lpf_b1: lpf_coeffs[1],
            lpf_b2: lpf_coeffs[2],
            lpf_a1: lpf_coeffs[3],
            lpf_a2: lpf_coeffs[4],

            enable_inertial_recoil: true,
            enable_ground_effect: true,
            enable_boundary_shear: false,
            enable_thermal: false,
            thermal_center: [3.5, 4.5],
            thermal_radius: 2.2,
            thermal_strength: 2.4,

            pos: [0.0, 1.5, 0.0],
            vel: [0.0; 3],
            quat: [1.0, 0.0, 0.0, 0.0],
            omega: [0.0; 3],
            psi_f: 0.0,
            psi_h: 90.0 * DEG2RAD,
            sim_time: 0.0,

            f_act: 12.0,
            theta_act: [0.0; 4],
            abd_act: [0.0; 2],
            u_fwd_filt: 0.0,
            cmd_delay_buf: vec![[0.0; 6]; delay_steps.max(1)],
            delay_ptr: 0,

            wake_ring: vec![[[0.0; MAX_STRIPS]; 2]; wake_ring_len.max(16)],
            wake_ptr: 0,

            wind_base: [0.0; 3],
            wind_turb: [0.0; 3],
            wind_gust: [0.0; 3],
            turb_sigma: 0.0,

            mass_scale: 1.0,
            aero_scale: 1.0,
            wake_scale: 1.0,
            cg_offset_z: 0.0,
            servo_tau_scale: 1.0,
            servo_health: [1.0; 4],
            servo_stuck_val: [0.0; 4],

            imu_omega_filt: [0.0; 3],
            imu_accel_filt: [0.0; 3],
            imu_w_x1: [0.0; 3],
            imu_w_x2: [0.0; 3],
            imu_w_y1: [0.0; 3],
            imu_w_y2: [0.0; 3],
            imu_a_x1: [0.0; 3],
            imu_a_x2: [0.0; 3],
            imu_a_y1: [0.0; 3],
            imu_a_y2: [0.0; 3],

            last_lift_total: scalars[11] * scalars[12],
            last_lift_fore: scalars[11] * scalars[12] * 0.48,
            last_lift_hind: scalars[11] * scalars[12] * 0.52,
            last_thrust: 0.0,
            last_power: 0.0,
            last_max_aoa_deg: 0.0,
            last_stall_ratio: 0.0,
            last_wake_dw: 0.0,
            last_body_accel: [0.0; 3],
            last_force_body: [0.0; 3],
            last_torque_body: [0.0; 3],
            last_force_world: [0.0; 3],
            last_dphi_actual_deg: 90.0,
            last_recoil_y: 0.0,
            last_ground_effect_pct: 0.0,
            last_on_ground: false,
            last_impact_vy: 0.0,
            last_root_bending_nm: [0.0; 4],
            last_root_twist_nm: [0.0; 4],
            last_wing_bend_deg: [0.0; 4],
            last_root_load_pct: 0.0,
            last_thermal_updraft: 0.0,
            last_wind_world: [0.0; 3],

            last_strip_forces: [[[0.0; 3]; MAX_STRIPS]; 4],
            last_strip_aoa_deg: [[0.0; MAX_STRIPS]; 4],
            last_strip_stalled: [[false; MAX_STRIPS]; 4],
            last_wing_stalled: [false; 4],

            batt_soc: 1.0,
            batt_mah_used: 0.0,
            batt_voltage_v: 8.35,
            batt_current_a: 0.0,
            elec_power_w: 1.4,
            motor_temp_c: 26.0,
            endurance_min: 12.0,

            rng: FastRng::new(seed),
        })
    }

    /// Synchronize full dynamic state from Python VectorizedDragonflySim (B=1).
    #[allow(clippy::too_many_arguments)]
    pub fn sync_state_from_py(
        &mut self,
        pos: [f32; 3],
        vel: [f32; 3],
        quat: [f32; 4],
        omega: [f32; 3],
        psi_f: f32,
        psi_h: f32,
        sim_time: f32,
        f_act: f32,
        theta_act: [f32; 4],
        abd_act: [f32; 2],
        u_fwd_filt: f32,
        cmd_delay_flat: Vec<f32>,
        delay_ptr: usize,
        wake_ring_flat: Vec<f32>,
        wake_ptr: usize,
        wind_base: [f32; 3],
        wind_turb: [f32; 3],
        wind_gust: [f32; 3],
        turb_sigma: f32,
        mass_scale: f32,
        aero_scale: f32,
        wake_scale: f32,
        cg_offset_z: f32,
        servo_tau_scale: f32,
        servo_health: [f32; 4],
        servo_stuck_val: [f32; 4],
        imu_state: Vec<f32>,
        batt_state: [f32; 7],
        toggles: [bool; 4],
        thermal_params: [f32; 4],
    ) -> PyResult<()> {
        let exp_delay = self.delay_steps * 6;
        let ns = self.n_strips;
        let exp_wake = self.wake_ring_len * 2 * ns;
        if cmd_delay_flat.len() < exp_delay {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "cmd_delay_flat length {} < expected {exp_delay}",
                cmd_delay_flat.len()
            )));
        }
        if wake_ring_flat.len() < exp_wake {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "wake_ring_flat length {} < expected {exp_wake}",
                wake_ring_flat.len()
            )));
        }
        if imu_state.len() < 30 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "imu_state length {} < expected 30",
                imu_state.len()
            )));
        }
        self.pos = pos;
        self.vel = vel;
        self.quat = quat;
        self.omega = omega;
        self.psi_f = psi_f;
        self.psi_h = psi_h;
        self.sim_time = sim_time;
        self.f_act = f_act;
        self.theta_act = theta_act;
        self.abd_act = abd_act;
        self.u_fwd_filt = u_fwd_filt;
        self.last_impact_vy = 0.0;

        for i in 0..self.delay_steps {
            let base = i * 6;
            self.cmd_delay_buf[i] = [
                cmd_delay_flat[base],
                cmd_delay_flat[base + 1],
                cmd_delay_flat[base + 2],
                cmd_delay_flat[base + 3],
                cmd_delay_flat[base + 4],
                cmd_delay_flat[base + 5],
            ];
        }
        self.delay_ptr = delay_ptr % self.delay_steps;

        for slot in 0..self.wake_ring_len {
            let sbase = slot * 2 * ns;
            for w in 0..2 {
                for j in 0..ns {
                    self.wake_ring[slot][w][j] = wake_ring_flat[sbase + w * ns + j];
                }
            }
        }
        self.wake_ptr = wake_ptr % self.wake_ring_len;

        self.wind_base = wind_base;
        self.wind_turb = wind_turb;
        self.wind_gust = wind_gust;
        self.turb_sigma = turb_sigma;

        self.mass_scale = mass_scale;
        self.aero_scale = aero_scale;
        self.wake_scale = wake_scale;
        self.cg_offset_z = cg_offset_z;
        self.servo_tau_scale = servo_tau_scale;
        self.servo_health = servo_health;
        self.servo_stuck_val = servo_stuck_val;

        self.imu_omega_filt = [imu_state[0], imu_state[1], imu_state[2]];
        self.imu_accel_filt = [imu_state[3], imu_state[4], imu_state[5]];
        self.imu_w_x1 = [imu_state[6], imu_state[7], imu_state[8]];
        self.imu_w_x2 = [imu_state[9], imu_state[10], imu_state[11]];
        self.imu_w_y1 = [imu_state[12], imu_state[13], imu_state[14]];
        self.imu_w_y2 = [imu_state[15], imu_state[16], imu_state[17]];
        self.imu_a_x1 = [imu_state[18], imu_state[19], imu_state[20]];
        self.imu_a_x2 = [imu_state[21], imu_state[22], imu_state[23]];
        self.imu_a_y1 = [imu_state[24], imu_state[25], imu_state[26]];
        self.imu_a_y2 = [imu_state[27], imu_state[28], imu_state[29]];

        self.batt_soc = batt_state[0];
        self.batt_mah_used = batt_state[1];
        self.batt_voltage_v = batt_state[2];
        self.batt_current_a = batt_state[3];
        self.elec_power_w = batt_state[4];
        self.motor_temp_c = batt_state[5];
        self.endurance_min = batt_state[6];

        self.enable_inertial_recoil = toggles[0];
        self.enable_ground_effect = toggles[1];
        self.enable_boundary_shear = toggles[2];
        self.enable_thermal = toggles[3];
        self.thermal_center = [thermal_params[0], thermal_params[1]];
        self.thermal_radius = thermal_params[2];
        self.thermal_strength = thermal_params[3];
        Ok(())
    }

    /// Lightweight per-step environment parameter sync (wind/DR/faults/toggles) before step_n.
    #[allow(clippy::too_many_arguments)]
    pub fn set_runtime_params(
        &mut self,
        wind_base: [f32; 3],
        wind_gust: [f32; 3],
        turb_sigma: f32,
        mass_scale: f32,
        aero_scale: f32,
        wake_scale: f32,
        cg_offset_z: f32,
        servo_tau_scale: f32,
        servo_health: [f32; 4],
        servo_stuck_val: [f32; 4],
        toggles: [bool; 4],
        thermal_params: [f32; 4],
    ) {
        self.wind_base = wind_base;
        self.wind_gust = wind_gust;
        self.turb_sigma = turb_sigma;
        self.mass_scale = mass_scale;
        self.aero_scale = aero_scale;
        self.wake_scale = wake_scale;
        self.cg_offset_z = cg_offset_z;
        self.servo_tau_scale = servo_tau_scale;
        self.servo_health = servo_health;
        self.servo_stuck_val = servo_stuck_val;
        self.enable_inertial_recoil = toggles[0];
        self.enable_ground_effect = toggles[1];
        self.enable_boundary_shear = toggles[2];
        self.enable_thermal = toggles[3];
        self.thermal_center = [thermal_params[0], thermal_params[1]];
        self.thermal_radius = thermal_params[2];
        self.thermal_strength = thermal_params[3];
    }

    /// Surgical mid-flight state patch (pose/actuators/wind_turb/battery/accel) WITHOUT touching
    /// internal delay queue, wake ring buffer, or IMU biquad filter history.
    #[pyo3(signature = (pos, vel, quat, omega, psi_f, psi_h, sim_time, f_act, theta_act, abd_act, u_fwd_filt, wind_turb, batt_state, last_body_accel=None, last_on_ground=None, last_impact_vy=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn patch_dynamic_state(
        &mut self,
        pos: [f32; 3],
        vel: [f32; 3],
        quat: [f32; 4],
        omega: [f32; 3],
        psi_f: f32,
        psi_h: f32,
        sim_time: f32,
        f_act: f32,
        theta_act: [f32; 4],
        abd_act: [f32; 2],
        u_fwd_filt: f32,
        wind_turb: [f32; 3],
        batt_state: [f32; 7],
        last_body_accel: Option<[f32; 3]>,
        last_on_ground: Option<bool>,
        last_impact_vy: Option<f32>,
    ) {
        self.pos = pos;
        self.vel = vel;
        self.quat = quat;
        self.omega = omega;
        self.psi_f = psi_f;
        self.psi_h = psi_h;
        self.sim_time = sim_time;
        self.f_act = f_act;
        self.theta_act = theta_act;
        self.abd_act = abd_act;
        self.u_fwd_filt = u_fwd_filt;
        self.wind_turb = wind_turb;
        self.batt_soc = batt_state[0];
        self.batt_mah_used = batt_state[1];
        self.batt_voltage_v = batt_state[2];
        self.batt_current_a = batt_state[3];
        self.elec_power_w = batt_state[4];
        self.motor_temp_c = batt_state[5];
        self.endurance_min = batt_state[6];
        if let Some(a) = last_body_accel {
            self.last_body_accel = a;
        }
        if let Some(g) = last_on_ground {
            self.last_on_ground = g;
        }
        if let Some(iv) = last_impact_vy {
            self.last_impact_vy = iv;
        }
    }

    /// Atomically purge any NaN/Inf across ALL dynamic states, filters, rings, strips & telemetry.
    pub fn sanitize_nan_state(&mut self) {
        let clean = |v: f32, d: f32| if v.is_finite() { v } else { d };
        let clean3 = |a: &mut [f32; 3], d: [f32; 3]| {
            for k in 0..3 {
                a[k] = clean(a[k], d[k]);
            }
        };
        let clean4 = |a: &mut [f32; 4], d: [f32; 4]| {
            for k in 0..4 {
                a[k] = clean(a[k], d[k]);
            }
        };
        clean3(&mut self.pos, [0.0, 1.5, 0.0]);
        self.pos[1] = clampf(self.pos[1], 0.10, 50.0);
        clean3(&mut self.vel, [0.0; 3]);
        if !self.quat.iter().all(|v| v.is_finite())
            || (self.quat[0] * self.quat[0]
                + self.quat[1] * self.quat[1]
                + self.quat[2] * self.quat[2]
                + self.quat[3] * self.quat[3])
                < 1e-8
        {
            self.quat = [1.0, 0.0, 0.0, 0.0];
        } else {
            self.quat = quat_normalize(self.quat);
        }
        clean3(&mut self.omega, [0.0; 3]);
        self.psi_f = clean(self.psi_f, 0.0);
        self.psi_h = clean(self.psi_h, 0.0);
        self.sim_time = clean(self.sim_time, 0.0);
        self.f_act = clean(self.f_act, 0.0);
        clean4(&mut self.theta_act, [0.0; 4]);
        self.abd_act[0] = clean(self.abd_act[0], 0.0);
        self.abd_act[1] = clean(self.abd_act[1], 0.0);
        self.u_fwd_filt = clean(self.u_fwd_filt, 0.0);
        for slot in &mut self.cmd_delay_buf {
            for x in slot.iter_mut() {
                *x = clean(*x, 0.0);
            }
        }
        for slot in &mut self.wake_ring {
            for w in slot.iter_mut() {
                for x in w.iter_mut() {
                    *x = clean(*x, 0.0);
                }
            }
        }
        clean3(&mut self.wind_base, [0.0; 3]);
        clean3(&mut self.wind_turb, [0.0; 3]);
        clean3(&mut self.wind_gust, [0.0; 3]);
        self.turb_sigma = clean(self.turb_sigma, 0.0).max(0.0);
        self.mass_scale = clampf(clean(self.mass_scale, 1.0), 0.1, 10.0);
        self.aero_scale = clampf(clean(self.aero_scale, 1.0), 0.1, 10.0);
        self.wake_scale = clampf(clean(self.wake_scale, 1.0), 0.0, 10.0);
        self.cg_offset_z = clean(self.cg_offset_z, 0.0);
        self.servo_tau_scale = clampf(clean(self.servo_tau_scale, 1.0), 0.1, 10.0);
        for k in 0..4 {
            self.servo_health[k] = clampf(clean(self.servo_health[k], 1.0), 0.0, 1.0);
            self.servo_stuck_val[k] = clean(self.servo_stuck_val[k], 0.0);
        }
        clean3(&mut self.imu_omega_filt, [0.0; 3]);
        clean3(&mut self.imu_accel_filt, [0.0, self.gravity, 0.0]);
        clean3(&mut self.imu_w_x1, [0.0; 3]);
        clean3(&mut self.imu_w_x2, [0.0; 3]);
        clean3(&mut self.imu_w_y1, [0.0; 3]);
        clean3(&mut self.imu_w_y2, [0.0; 3]);
        clean3(&mut self.imu_a_x1, [0.0, self.gravity, 0.0]);
        clean3(&mut self.imu_a_x2, [0.0, self.gravity, 0.0]);
        clean3(&mut self.imu_a_y1, [0.0, self.gravity, 0.0]);
        clean3(&mut self.imu_a_y2, [0.0, self.gravity, 0.0]);
        clean3(&mut self.last_body_accel, [0.0; 3]);
        clean3(&mut self.last_force_body, [0.0; 3]);
        clean3(&mut self.last_torque_body, [0.0; 3]);
        clean3(&mut self.last_force_world, [0.0; 3]);
        clean3(&mut self.last_wind_world, [0.0; 3]);
        self.last_lift_total = clean(self.last_lift_total, 0.0);
        self.last_lift_fore = clean(self.last_lift_fore, 0.0);
        self.last_lift_hind = clean(self.last_lift_hind, 0.0);
        self.last_thrust = clean(self.last_thrust, 0.0);
        self.last_power = clean(self.last_power, 0.0);
        self.last_max_aoa_deg = clean(self.last_max_aoa_deg, 0.0);
        self.last_stall_ratio = clean(self.last_stall_ratio, 0.0);
        self.last_wake_dw = clean(self.last_wake_dw, 0.0);
        self.last_recoil_y = clean(self.last_recoil_y, 0.0);
        self.last_ground_effect_pct = clean(self.last_ground_effect_pct, 0.0);
        self.last_thermal_updraft = clean(self.last_thermal_updraft, 0.0);
        self.last_impact_vy = clean(self.last_impact_vy, 0.0);
        clean4(&mut self.last_root_bending_nm, [0.0; 4]);
        clean4(&mut self.last_root_twist_nm, [0.0; 4]);
        clean4(&mut self.last_wing_bend_deg, [0.0; 4]);
        self.last_root_load_pct = clean(self.last_root_load_pct, 0.0);
        for w in 0..4 {
            self.last_wing_stalled[w] = false;
            for j in 0..self.n_strips {
                clean3(&mut self.last_strip_forces[w][j], [0.0; 3]);
                self.last_strip_aoa_deg[w][j] = clean(self.last_strip_aoa_deg[w][j], 0.0);
                self.last_strip_stalled[w][j] = false;
            }
        }
        self.batt_soc = clampf(clean(self.batt_soc, 1.0), 0.0, 1.0);
        self.batt_mah_used = clean(self.batt_mah_used, 0.0).max(0.0);
        self.batt_voltage_v = clean(self.batt_voltage_v, 7.4);
        self.batt_current_a = clean(self.batt_current_a, 0.0);
        self.elec_power_w = clean(self.elec_power_w, 1.4);
        self.motor_temp_c = clean(self.motor_temp_c, 26.0);
        self.endurance_min = clean(self.endurance_min, 0.0);
    }

    /// Directly overwrite tethered wind-tunnel pose & laminar flow state.
    pub fn set_tethered_state(
        &mut self,
        pos: [f32; 3],
        quat: [f32; 4],
        airspeed: f32,
        body_pitch_rad: f32,
    ) {
        self.pos = pos;
        self.vel = [0.0; 3];
        self.quat = quat;
        self.omega = [0.0; 3];
        self.wind_turb = [0.0; 3];
        self.turb_sigma = 0.0;
        self.wind_base = [0.0, 0.0, -airspeed];
        self.u_fwd_filt = airspeed * body_pitch_rad.cos();
    }

    /// Execute `n_sub` consecutive 500 Hz substeps in one FFI call.
    /// Returns `(power_sum, stall_ratio_sum)` accumulated across the `n_sub` substeps.
    /// When `noise_override` is provided (length >= n_sub), uses exact Gaussian draws for parity tests.
    #[pyo3(signature = (cmd, n_sub, free_flight=true, compute_telemetry_last=true, update_battery=true, noise_override=None))]
    pub fn step_n(
        &mut self,
        cmd: [f32; 8],
        n_sub: usize,
        free_flight: bool,
        compute_telemetry_last: bool,
        update_battery: bool,
        noise_override: Option<Vec<[f32; 3]>>,
    ) -> (f32, f32) {
        let mut pwr_sum = 0.0f32;
        let mut stall_sum = 0.0f32;
        for s_i in 0..n_sub {
            let noise = match &noise_override {
                Some(v) if s_i < v.len() => Some(v[s_i]),
                _ => None,
            };
            let comp_tel = compute_telemetry_last && (s_i + 1 == n_sub);
            self.step_one(cmd, free_flight, comp_tel, update_battery, noise);
            pwr_sum += self.last_power;
            stall_sum += self.last_stall_ratio;
        }
        (pwr_sum, stall_sum)
    }

    /// Export compact flat state vector (76 floats) + on_ground bool + per-wing stall flags.
    pub fn read_compact_state(&self) -> (Vec<f32>, bool, [bool; 4]) {
        let mut out = Vec::with_capacity(76);
        // [0..3] pos, [3..6] vel, [6..10] quat, [10..13] omega
        out.extend_from_slice(&self.pos);
        out.extend_from_slice(&self.vel);
        out.extend_from_slice(&self.quat);
        out.extend_from_slice(&self.omega);
        // [13..16] psi_f, psi_h, sim_time
        out.push(self.psi_f);
        out.push(self.psi_h);
        out.push(self.sim_time);
        // [16..24] f_act, theta_act[4], abd_act[2], u_fwd_filt
        out.push(self.f_act);
        out.extend_from_slice(&self.theta_act);
        out.extend_from_slice(&self.abd_act);
        out.push(self.u_fwd_filt);
        // [24..27] wind_turb, [27..30] last_wind_world
        out.extend_from_slice(&self.wind_turb);
        out.extend_from_slice(&self.last_wind_world);
        // [30..36] imu_omega_filt[3], imu_accel_filt[3]
        out.extend_from_slice(&self.imu_omega_filt);
        out.extend_from_slice(&self.imu_accel_filt);
        // [36..45] last_body_accel[3], last_force_body[3], last_torque_body[3]
        out.extend_from_slice(&self.last_body_accel);
        out.extend_from_slice(&self.last_force_body);
        out.extend_from_slice(&self.last_torque_body);
        // [45..56] scalar telemetry
        out.push(self.last_lift_total);
        out.push(self.last_lift_fore);
        out.push(self.last_lift_hind);
        out.push(self.last_thrust);
        out.push(self.last_power);
        out.push(self.last_max_aoa_deg);
        out.push(self.last_stall_ratio);
        out.push(self.last_wake_dw);
        out.push(self.last_recoil_y);
        out.push(self.last_ground_effect_pct);
        out.push(self.last_thermal_updraft);
        // [56..69] structural loads
        out.extend_from_slice(&self.last_root_bending_nm);
        out.extend_from_slice(&self.last_root_twist_nm);
        out.extend_from_slice(&self.last_wing_bend_deg);
        out.push(self.last_root_load_pct);
        // [69..77] battery + impact_vy
        out.push(self.batt_soc);
        out.push(self.batt_mah_used);
        out.push(self.batt_voltage_v);
        out.push(self.batt_current_a);
        out.push(self.elec_power_w);
        out.push(self.motor_temp_c);
        out.push(self.endurance_min);
        out.push(self.last_impact_vy);
        (out, self.last_on_ground, self.last_wing_stalled)
    }

    /// Export per-strip diagnostics only when needed (include_strips=True).
    pub fn read_strips(&self) -> (Vec<f32>, Vec<f32>, Vec<bool>) {
        let ns = self.n_strips;
        let mut forces = Vec::with_capacity(4 * ns * 3);
        let mut aoas = Vec::with_capacity(4 * ns);
        let mut stalled = Vec::with_capacity(4 * ns);
        for w in 0..4 {
            for j in 0..ns {
                let f = self.last_strip_forces[w][j];
                forces.push(f[0]);
                forces.push(f[1]);
                forces.push(f[2]);
                aoas.push(self.last_strip_aoa_deg[w][j]);
                stalled.push(self.last_strip_stalled[w][j]);
            }
        }
        (forces, aoas, stalled)
    }

    /// Export internal ring/filter pointers & buffers for rare full-fidelity sync back to Python.
    pub fn read_internal_ptrs(&self) -> (usize, usize) {
        (self.delay_ptr, self.wake_ptr)
    }
}

impl RustUbetSim {
    #[inline]
    fn step_one(
        &mut self,
        cmd: [f32; 8],
        free_flight: bool,
        compute_telemetry: bool,
        update_battery: bool,
        noise_opt: Option<[f32; 3]>,
    ) {
        let dt = self.dt;
        let ns = self.n_strips;

        // 1) Clamp physical actuator commands
        let f_cmd = clampf(cmd[0], self.freq_min, self.freq_max);
        let dphi_cmd_rad = clampf(cmd[1], self.dphi_min, self.dphi_max) * DEG2RAD;
        let theta_cmd = [
            clampf(cmd[2], -self.pitch_servo_max, self.pitch_servo_max),
            clampf(cmd[3], -self.pitch_servo_max, self.pitch_servo_max),
            clampf(cmd[4], -self.pitch_servo_max, self.pitch_servo_max),
            clampf(cmd[5], -self.pitch_servo_max, self.pitch_servo_max),
        ];
        let abd_cmd = [
            clampf(cmd[6], -self.abdomen_pitch_max, self.abdomen_pitch_max),
            clampf(cmd[7], -self.abdomen_yaw_max, self.abdomen_yaw_max),
        ];

        // 2) Pure transport delay + 1st-order actuator lag + fault mask
        let delayed_6 = self.cmd_delay_buf[self.delay_ptr];
        self.cmd_delay_buf[self.delay_ptr] = [
            theta_cmd[0],
            theta_cmd[1],
            theta_cmd[2],
            theta_cmd[3],
            abd_cmd[0],
            abd_cmd[1],
        ];
        self.delay_ptr = (self.delay_ptr + 1) % self.delay_steps;

        self.f_act += (f_cmd - self.f_act) * self.k_motor;
        let tau_servo = (self.servo_tau * self.servo_tau_scale).max(0.005);
        let k_servo = 1.0 - (-dt / tau_servo).exp();
        for (w, &d_th) in delayed_6.iter().enumerate().take(4) {
            let eff_th = self.servo_health[w] * d_th
                + (1.0 - self.servo_health[w]) * self.servo_stuck_val[w];
            self.theta_act[w] += (eff_th - self.theta_act[w]) * k_servo;
        }
        self.abd_act[0] += (delayed_6[4] - self.abd_act[0]) * k_servo;
        self.abd_act[1] += (delayed_6[5] - self.abd_act[1]) * k_servo;

        // 3) Brushless crank phases + Electronic PLL phase tracking
        let omega_base = TWO_PI * self.f_act;
        let dphi_err = dphi_cmd_rad - (self.psi_h - self.psi_f);
        let phase_err = dphi_err.sin().atan2(dphi_err.cos());
        let active_mask = if self.f_act > 0.25 { 1.0f32 } else { 0.0f32 };
        let omega_f = omega_base;
        let omega_h = clampf(
            omega_base + active_mask * self.pll_gain * phase_err,
            0.0,
            self.omega_h_max,
        );

        self.psi_f = rem_euclid_2pi(self.psi_f + omega_f * dt);
        self.psi_h = rem_euclid_2pi(self.psi_h + omega_h * dt);
        self.sim_time += dt;

        let dphi_actual_rad = rem_euclid_2pi(self.psi_h - self.psi_f);
        let dphi_sym_deg = if dphi_actual_rad > std::f32::consts::PI {
            (TWO_PI - dphi_actual_rad) * RAD2DEG
        } else {
            dphi_actual_rad * RAD2DEG
        };
        self.last_dphi_actual_deg = dphi_sym_deg;

        // 4) Spatial 3D Wind (Dryden Turbulence + Boundary-Layer Shear + Optional Thermal Column)
        let v_speed = (self.vel[0] * self.vel[0]
            + self.vel[1] * self.vel[1]
            + self.vel[2] * self.vel[2])
            .sqrt()
            .max(2.0);
        let alpha_w = (-dt * 0.25 * v_speed).exp();
        let gain_w = (1.0 - alpha_w * alpha_w).max(0.0).sqrt() * self.turb_sigma;
        let noise = match noise_opt {
            Some(n) => n,
            None => {
                if self.turb_sigma > 0.0 {
                    [
                        self.rng.next_normal(),
                        self.rng.next_normal(),
                        self.rng.next_normal(),
                    ]
                } else {
                    [0.0; 3]
                }
            }
        };
        let axis_scale = [1.0f32, 0.65, 1.0];
        for k in 0..3 {
            self.wind_turb[k] = alpha_w * self.wind_turb[k] + gain_w * axis_scale[k] * noise[k];
        }

        let mut wind_w = if self.enable_boundary_shear {
            let h_ref = clampf(self.pos[1], 0.25, 12.0);
            let shear_fac = (h_ref * 0.5).powf(0.15);
            [
                self.wind_base[0] * shear_fac + self.wind_turb[0] + self.wind_gust[0],
                self.wind_base[1] * shear_fac + self.wind_turb[1] + self.wind_gust[1],
                self.wind_base[2] * shear_fac + self.wind_turb[2] + self.wind_gust[2],
            ]
        } else {
            [
                self.wind_base[0] + self.wind_turb[0] + self.wind_gust[0],
                self.wind_base[1] + self.wind_turb[1] + self.wind_gust[1],
                self.wind_base[2] + self.wind_turb[2] + self.wind_gust[2],
            ]
        };

        if self.enable_thermal {
            let dx = self.pos[0] - self.thermal_center[0];
            let dz = self.pos[2] - self.thermal_center[1];
            let r2 = dx * dx + dz * dz;
            let alt_env =
                clampf(self.pos[1], 0.0, 1.0) * clampf((10.5 - self.pos[1]) / 1.5, 0.0, 1.0);
            let thermal_w = self.thermal_strength
                * (-r2 / (self.thermal_radius * self.thermal_radius)).exp()
                * alt_env;
            wind_w[1] += thermal_w;
            self.last_thermal_updraft = thermal_w;
        } else {
            self.last_thermal_updraft = 0.0;
        }
        self.last_wind_world = wind_w;

        let rot = quat_to_rotmat(self.quat);
        let v_air_w = [
            wind_w[0] - self.vel[0],
            wind_w[1] - self.vel[1],
            wind_w[2] - self.vel[2],
        ];
        // Rt * v_air_w
        let v_air_b = [
            rot[0][0] * v_air_w[0] + rot[1][0] * v_air_w[1] + rot[2][0] * v_air_w[2],
            rot[0][1] * v_air_w[0] + rot[1][1] * v_air_w[1] + rot[2][1] * v_air_w[2],
            rot[0][2] * v_air_w[0] + rot[1][2] * v_air_w[1] + rot[2][2] * v_air_w[2],
        ];

        // 5) 4-Wing Unsteady Blade-Element Aerodynamics
        let u_fwd_inst = -v_air_b[2];
        self.u_fwd_filt += (u_fwd_inst - self.u_fwd_filt) * self.feath_lpf_alpha;
        let u_fwd_pos = self.u_fwd_filt.max(0.0);
        let cruise_w = 1.0 - (-((u_fwd_pos * 0.4) * (u_fwd_pos * 0.4))).exp();

        let amp_scale = clampf(self.f_act / 2.2, 0.0, 1.0);
        let amp_gain = 1.10 - 0.45 * cruise_w;
        let freq_ratio = clampf(self.f_act / self.feather_freq_ref, 0.0, 1.15);
        let hover_act = clampf(self.f_act * 0.125, 0.0, 1.0);
        let pron_amp = self.feather_amp_nom * freq_ratio * cruise_w;
        let sup_amp = self.feather_amp_nom * freq_ratio
            + self.hover_sup_extra * (1.0 - cruise_w) * hover_act;

        let c_eta = 2.0 * (1.0 - cruise_w) + 0.5 * cruise_w;
        let inv_tanh_c = 1.0 / c_eta.tanh();
        let scale_eta = c_eta * inv_tanh_c;
        let p_sum_half = 0.5 * (pron_amp + sup_amp);
        let p_diff_half = 0.5 * (sup_amp - pron_amp);
        let pitch_eff_gain = 0.22 + 0.78 * cruise_w;

        let cg_z = self.cg_offset_z - self.abdomen_cg_shift * self.abd_act[0].sin();
        let cos_g = self.cos_g;
        let sin_g = self.sin_g;
        let wx = self.omega[0];
        let wy = self.omega[1];
        let wz = self.omega[2];

        // Fractional-delay forewing downwash interpolation setup
        let u_fwd_smooth = (u_fwd_pos * u_fwd_pos) / (u_fwd_pos + 0.35);
        let u_conv = clampf(u_fwd_smooth + 0.65 * self.v_hover_ind, 1.2, 16.0);
        let delay_f = clampf((self.tandem_gap / u_conv) / dt, 1.0, self.wake_delay_max);
        let i0 = delay_f.floor() as usize;
        let w_lin = delay_f - (i0 as f32);
        let wlen = self.wake_ring_len;
        let slot0 = (self.wake_ptr + wlen - (i0 % wlen)) % wlen;
        let slot1 = (self.wake_ptr + wlen - ((i0 + 1) % wlen)) % wlen;
        let dw_gain = self.wake_downwash_gain * self.wake_scale;

        // Tandem phase multipliers
        let swirl_arg = (dphi_sym_deg - self.optimal_phase_deg) * self.inv_phase_bw;
        let swirl_env = (-0.5 * swirl_arg * swirl_arg).exp();
        let inphase_arg = dphi_sym_deg * self.inv_32;
        let inphase_env = (-0.5 * inphase_arg * inphase_arg).exp();
        let inphase_lift_mult = 1.0 + self.inphase_lift_boost * inphase_env * active_mask;

        // Ground effect
        let k_ge = if self.enable_ground_effect && free_flight {
            let h_agl = (self.pos[1] - 0.12).max(0.04);
            let ge_ratio = h_agl * self.ge_span_inv;
            let k = 1.0 + 0.24 / (1.0 + ge_ratio * ge_ratio);
            self.last_ground_effect_pct = (k - 1.0) * 100.0;
            k
        } else {
            self.last_ground_effect_pct = 0.0;
            1.0
        };

        let aero_mult = self.aero_scale;
        let stall_aoa_thresh = 18.0 + 24.0 * hover_act;
        let check_stall_speed = u_fwd_inst > 2.4;

        let psi_w_arr = [self.psi_f, self.psi_f, self.psi_h, self.psi_h];
        let wdot_w_arr = [omega_f, omega_f, omega_h, omega_h];

        let mut f_wings = [0.0f32; 3];
        let mut tau_wings = [0.0f32; 3];
        let mut f_fore_b = [0.0f32; 3];
        let mut f_hind_b = [0.0f32; 3];
        let mut total_power = 0.0f32;
        let mut stalled_count: u32 = 0;
        let mut max_aoa_deg = 0.0f32;
        let mut sum_hind_dw = 0.0f32;
        let mut w_ind_fore = [[0.0f32; MAX_STRIPS]; 2];
        let mut sum_w_ind_fore = 0.0f32;

        // Save per-wing kinematics for inertial recoil
        let mut beta_w = [0.0f32; 4];
        let mut bdot_w = [0.0f32; 4];
        let mut bddot_w = [0.0f32; 4];
        let mut max_abs_root_bend = 0.0f32;

        for w in 0..4 {
            let psi_w = psi_w_arr[w];
            let wdot_w = wdot_w_arr[w];
            let side = self.t_side[w];
            let is_hind = w >= 2;
            let swirl_drag_mult =
                1.0 - self.swirl_recovery_gain * swirl_env * active_mask * self.t_is_hind[w];

            let amp_mod = clampf(1.0 + amp_gain * self.theta_act[w], 0.48, 1.55);
            let amp_eff = self.t_amp_nom[w] * amp_scale * amp_mod;

            let cos_psi = psi_w.cos();
            let sin_psi = psi_w.sin();

            let beta = self.t_base_dih[w] + amp_eff * cos_psi;
            let beta_dot = -amp_eff * wdot_w * sin_psi;
            let beta_ddot = -amp_eff * (wdot_w * wdot_w) * cos_psi;
            beta_w[w] = beta;
            bdot_w[w] = beta_dot;
            bddot_w[w] = beta_ddot;

            let cos_b = beta.cos();
            let sin_b = beta.sin();

            let t_eta = (c_eta * sin_psi).tanh();
            let sech2_eta = 1.0 - t_eta * t_eta;
            let eta = t_eta * inv_tanh_c;
            let eta_dpsi = scale_eta * sech2_eta * cos_psi;
            let eta_ddpsi = -scale_eta * sech2_eta * (sin_psi + 2.0 * c_eta * t_eta * (cos_psi * cos_psi));

            let h_wave = p_diff_half - p_sum_half * eta;
            let h_dpsi = -p_sum_half * eta_dpsi;
            let h_ddpsi = -p_sum_half * eta_ddpsi;
            let theta_pitch_eff = self.theta_act[w] * pitch_eff_gain;

            let ym = self.t_ymount[w];
            let zm = self.t_zmount[w];
            let mut root_bend = 0.0f32;
            let mut root_twist = 0.0f32;
            let mut wing_stalled = false;

            #[allow(clippy::needless_range_loop)]
            for j in 0..ns {
                let r = self.t_r[w][j];
                let r_sin_b = r * sin_b;
                let r_cos_b = r * cos_b;
                let px = side * (self.root_x + r_cos_b);
                let py = ym + r_sin_b * cos_g;
                let pz = zm - r_sin_b * sin_g + self.t_zqc[w][j];

                let r_cos_b_bdot = r_cos_b * beta_dot;
                let vx_fl = -side * r_sin_b * beta_dot;
                let vy_fl = r_cos_b_bdot * cos_g;
                let vz_fl = -r_cos_b_bdot * sin_g;

                let rigid_tw = self.t_rigid_tw[w][j];
                let theta_loc = theta_pitch_eff + self.t_builtin_tw[w][j] + h_wave * rigid_tw;
                let theta_loc_s = theta_loc - self.stroke_cant;
                let theta_dot = clampf(h_dpsi * rigid_tw * wdot_w, -45.0, 45.0);
                let theta_ddot = clampf(h_ddpsi * rigid_tw * (wdot_w * wdot_w), -400.0, 400.0);

                let rx = px;
                let ry = py;
                let rz = pz - cg_z;

                let vx_rot = wy * rz - wz * ry;
                let vy_rot = wz * rx - wx * rz;
                let vz_rot = wx * ry - wy * rx;

                let w_wake = if is_hind {
                    let fw = w - 2;
                    let delayed_dw = (1.0 - w_lin) * self.wake_ring[slot0][fw][j]
                        + w_lin * self.wake_ring[slot1][fw][j];
                    let hd = clampf(delayed_dw * dw_gain, -3.5, 3.5);
                    sum_hind_dw += hd;
                    hd
                } else {
                    0.0
                };

                let vrel_x = v_air_b[0] - vx_rot - vx_fl;
                let vrel_y = v_air_b[1] - vy_rot - vy_fl - w_wake;
                let vrel_z = v_air_b[2] - vz_rot - vz_fl;

                let vrel_y_s = vrel_y * cos_g - vrel_z * sin_g;
                let vrel_z_s = vrel_y * sin_g + vrel_z * cos_g;

                let u_in = -vrel_z_s;
                let w_up = vrel_y_s * cos_b - side * vrel_x * sin_b;
                let v_rel_sq = u_in * u_in + w_up * w_up + 1e-6;
                let v_rel = v_rel_sq.sqrt();
                let phi_in = w_up.atan2(u_in);

                let alpha_raw = theta_loc_s + phi_in;
                let alpha_eff = alpha_raw.sin().atan2(alpha_raw.cos());

                let cl_att = self.cl_att_slope * (alpha_eff - self.alpha_zero_lift).sin();
                let cd_att = self.cd0 + (cl_att * cl_att) * self.inv_pi_ar_e;

                let sin_a = alpha_eff.sin();
                let cl_lev = self.ct_lev * (2.0 * alpha_eff).sin();
                let cd_lev = self.cd0 + self.cd_max * (sin_a * sin_a);

                let stall_arg = (alpha_eff.abs() - self.stall_angle) / self.stall_smoothness;
                let w_stall = 1.0 / (1.0 + (-stall_arg).exp());
                let cl = (1.0 - w_stall) * cl_att + w_stall * cl_lev;
                let cd = (1.0 - w_stall) * cd_att + w_stall * cd_lev;

                let q_aero = (self.half_rho * v_rel_sq) * aero_mult;
                let dl_trans = q_aero * self.t_darea_tl[w][j] * cl * inphase_lift_mult * k_ge;
                let dd_trans = q_aero * self.t_darea[w][j] * cd * swirl_drag_mult;

                let cos_th = theta_loc_s.cos();
                let sin_th = theta_loc_s.sin();
                let u_chord = u_in * cos_th - w_up * sin_th;
                let u_sign = (u_chord / 0.6).tanh();
                let df_rot = clampf(
                    self.t_rot_coeff[w][j] * v_rel * theta_dot * u_sign * aero_mult,
                    -1.5,
                    1.5,
                );

                let a_strip_n = (r * beta_ddot) * cos_th - 0.25 * self.t_chord[w][j] * theta_ddot;
                let df_am = clampf(-self.t_am_coeff[w][j] * a_strip_n, -1.5, 1.5);

                let cos_phi = phi_in.cos();
                let sin_phi = phi_in.sin();
                let df_unsteady = df_rot + df_am;
                let df_n = dl_trans * cos_phi + dd_trans * sin_phi + df_unsteady * cos_th;
                let df_z_s = dl_trans * sin_phi - dd_trans * cos_phi - df_unsteady * sin_th;

                let df_x = -side * df_n * sin_b;
                let df_y_s = df_n * cos_b;
                let df_y = df_y_s * cos_g + df_z_s * sin_g;
                let df_z = -df_y_s * sin_g + df_z_s * cos_g;

                f_wings[0] += df_x;
                f_wings[1] += df_y;
                f_wings[2] += df_z;
                if is_hind {
                    f_hind_b[0] += df_x;
                    f_hind_b[1] += df_y;
                    f_hind_b[2] += df_z;
                } else {
                    f_fore_b[0] += df_x;
                    f_fore_b[1] += df_y;
                    f_fore_b[2] += df_z;
                    let w_ind = clampf(
                        df_y / (self.t_fore_wake_denom[w][j] * v_rel.max(1.5)),
                        -4.0,
                        4.0,
                    );
                    w_ind_fore[w][j] = w_ind;
                    sum_w_ind_fore += w_ind;
                }

                tau_wings[0] += ry * df_z - rz * df_y;
                tau_wings[1] += rz * df_x - rx * df_z;
                tau_wings[2] += rx * df_y - ry * df_x;

                let dp = (-(df_n * r * beta_dot)).max(0.0)
                    + (df_rot * 0.25 * self.t_chord[w][j] * theta_dot).abs();
                total_power += dp;

                let aoa_abs = alpha_eff.abs() * RAD2DEG;
                let is_st = check_stall_speed && (aoa_abs > stall_aoa_thresh);
                if is_st {
                    stalled_count += 1;
                    wing_stalled = true;
                }

                if compute_telemetry {
                    root_bend += r * df_n;
                    root_twist += 0.12 * self.t_chord[w][j] * df_n;
                    if aoa_abs > max_aoa_deg {
                        max_aoa_deg = aoa_abs;
                    }
                    self.last_strip_forces[w][j] = [df_x, df_y, df_z];
                    self.last_strip_aoa_deg[w][j] = alpha_eff * RAD2DEG;
                    self.last_strip_stalled[w][j] = is_st;
                }
            }

            self.last_wing_stalled[w] = wing_stalled;
            if compute_telemetry {
                self.last_root_bending_nm[w] = root_bend;
                self.last_root_twist_nm[w] = root_twist;
                self.last_wing_bend_deg[w] = clampf(root_bend * (1.0 / 0.032), -16.0, 16.0);
                let ab = root_bend.abs();
                if ab > max_abs_root_bend {
                    max_abs_root_bend = ab;
                }
            }
        }

        // Write forewing induced downwash into wake ring buffer
        self.wake_ring[self.wake_ptr] = w_ind_fore;
        self.wake_ptr = (self.wake_ptr + 1) % self.wake_ring_len;

        // 4-Wing Flapping Inertial Recoil on Thorax
        let (f_recoil, tau_recoil) = if self.enable_inertial_recoil {
            let mut fx_s = 0.0f32;
            let mut fy_s = 0.0f32;
            let mut fz_s = 0.0f32;
            let mut tx_s = 0.0f32;
            let mut ty_s = 0.0f32;
            let mut tz_s = 0.0f32;
            for w in 0..4 {
                let cb = beta_w[w].cos();
                let sb = beta_w[w].sin();
                let bd2 = bdot_w[w] * bdot_w[w];
                let rcg = self.t_wing_rcg[w];
                let mw = self.t_wing_mass[w];
                let side = self.t_side[w];

                let ang_t = rcg * (cb * bddot_w[w] - sb * bd2);
                let ax_cg = -side * rcg * (sb * bddot_w[w] + cb * bd2);
                let ay_cg = ang_t * cos_g;
                let az_cg = -ang_t * sin_g;

                let fx_i = -mw * ax_cg;
                let fy_i = -mw * ay_cg;
                let fz_i = -mw * az_cg;
                fx_s += fx_i;
                fy_s += fy_i;
                fz_s += fz_i;

                let rcg_sb = rcg * sb;
                let rx_cg = side * (self.root_x + rcg * cb);
                let ry_cg = self.t_ymount[w] + rcg_sb * cos_g;
                let rz_cg = self.t_zmount[w] - rcg_sb * sin_g - cg_z;
                tx_s += ry_cg * fz_i - rz_cg * fy_i;
                ty_s += rz_cg * fx_i - rx_cg * fz_i;
                tz_s += rx_cg * fy_i - ry_cg * fx_i;
            }
            let fy_rec = clampf(fy_s, -6.0, 6.0);
            self.last_recoil_y = fy_rec;
            (
                [clampf(fx_s, -4.0, 4.0), fy_rec, clampf(fz_s, -4.0, 4.0)],
                [
                    clampf(tx_s, -0.18, 0.18),
                    clampf(ty_s, -0.18, 0.18),
                    clampf(tz_s, -0.18, 0.18),
                ],
            )
        } else {
            self.last_recoil_y = 0.0;
            ([0.0; 3], [0.0; 3])
        };

        // 6) Fuselage parasitic drag + Articulated 7-segment abdomen tail aerodynamics
        let v_air_mag =
            (v_air_b[0] * v_air_b[0] + v_air_b[1] * v_air_b[1] + v_air_b[2] * v_air_b[2] + 1e-6)
                .sqrt();
        let f_body_drag = [
            self.half_rho * v_air_mag * v_air_b[0] * self.drag_area[0],
            self.half_rho * v_air_mag * v_air_b[1] * self.drag_area[1],
            self.half_rho * v_air_mag * v_air_b[2] * self.drag_area[2],
        ];

        let mean_dw = clampf(sum_w_ind_fore / ((2 * ns) as f32), -2.0, 4.0);
        let v_slip = (1.35 * self.v_hover_ind) * hover_act;
        let v_tail_z = u_fwd_inst + v_slip;
        let v_tail_y = v_air_b[1] - 0.35 * mean_dw - self.omega[0] * self.abdomen_arm;
        let v_tail_x = v_air_b[0] + self.omega[1] * self.abdomen_arm;
        let v_tail_eff_sq =
            v_tail_z * v_tail_z + v_tail_y * v_tail_y + v_tail_x * v_tail_x + 0.6;

        let q_tail = self.tail_q_coeff * v_tail_eff_sq;
        let v_tail_z_safe = v_tail_z.max(0.5);
        let alpha_tail_p = clampf(v_tail_y.atan2(v_tail_z_safe) - self.abd_act[0], -0.7, 0.7);
        let alpha_tail_y = clampf(v_tail_x.atan2(v_tail_z_safe) - self.abd_act[1], -0.7, 0.7);
        let f_tail_y = q_tail * (2.4 * alpha_tail_p);
        let f_tail_x = q_tail * (2.8 * alpha_tail_y);

        let f_total_b = [
            f_wings[0] + f_body_drag[0] + f_tail_x + f_recoil[0],
            f_wings[1] + f_body_drag[1] + f_tail_y + f_recoil[1],
            f_wings[2] + f_body_drag[2] + f_recoil[2],
        ];
        let tau_total_b = [
            tau_wings[0] + self.abdomen_arm * f_tail_y - self.rot_damp_coeff[0] * self.omega[0]
                + tau_recoil[0],
            tau_wings[1] - self.abdomen_arm * f_tail_x - self.rot_damp_coeff[1] * self.omega[1]
                + tau_recoil[1],
            tau_wings[2] - self.rot_damp_coeff[2] * self.omega[2] + tau_recoil[2],
        ];
        self.last_force_body = f_total_b;
        self.last_torque_body = tau_total_b;

        // 7) 6-DoF Rigid-Body Integration + Landing Gear Contact
        let mass_eff = self.mass_nom * self.mass_scale;
        let inv_mass = 1.0 / mass_eff;
        let f_total_w = [
            rot[0][0] * f_total_b[0] + rot[0][1] * f_total_b[1] + rot[0][2] * f_total_b[2],
            rot[1][0] * f_total_b[0] + rot[1][1] * f_total_b[1] + rot[1][2] * f_total_b[2],
            rot[2][0] * f_total_b[0] + rot[2][1] * f_total_b[1] + rot[2][2] * f_total_b[2],
        ];
        self.last_force_world = f_total_w;

        if free_flight {
            let on_ground = self.pos[1] <= 0.125;
            self.last_on_ground = on_ground;
            let (f_gear_w, tau_gear_b) = if on_ground {
                let pen = (0.125 - self.pos[1]).max(0.0);
                let fn_g = (110.0 * pen - 11.0 * self.vel[1]).max(0.0);
                let fx_g = -clampf(3.2 * self.vel[0], -1.8, 1.8);
                let fz_g = -clampf(3.2 * self.vel[2], -1.8, 1.8);

                let pitch_err = rot[1][2] * self.gear_cos_pref - rot[1][1] * self.gear_sin_pref;
                let roll_err = rot[1][0] * self.gear_cos_pref;
                let tau_gx = 0.14 * pitch_err - 0.015 * self.omega[0];
                let tau_gz = -0.14 * roll_err - 0.015 * self.omega[2];
                ([fx_g, fn_g, fz_g], [tau_gx, 0.0, tau_gz])
            } else {
                ([0.0; 3], [0.0; 3])
            };

            let f_gear_b = [
                rot[0][0] * f_gear_w[0] + rot[1][0] * f_gear_w[1] + rot[2][0] * f_gear_w[2],
                rot[0][1] * f_gear_w[0] + rot[1][1] * f_gear_w[1] + rot[2][1] * f_gear_w[2],
                rot[0][2] * f_gear_w[0] + rot[1][2] * f_gear_w[1] + rot[2][2] * f_gear_w[2],
            ];
            let accel_w = [
                (f_total_w[0] + f_gear_w[0]) * inv_mass,
                (f_total_w[1] + f_gear_w[1]) * inv_mass - self.gravity,
                (f_total_w[2] + f_gear_w[2]) * inv_mass,
            ];
            self.last_body_accel = [
                (f_total_b[0] + f_gear_b[0]) * inv_mass,
                (f_total_b[1] + f_gear_b[1]) * inv_mass,
                (f_total_b[2] + f_gear_b[2]) * inv_mass,
            ];

            for ((p, v), &a) in self
                .pos
                .iter_mut()
                .zip(self.vel.iter_mut())
                .zip(accel_w.iter())
            {
                *v += a * dt;
                *p += *v * dt;
            }
            if self.pos[1] > 0.18 {
                self.last_impact_vy = 0.0;
            } else if self.pos[1] <= 0.125 && self.vel[1] < self.last_impact_vy {
                self.last_impact_vy = self.vel[1];
            }
            if self.pos[1] < 0.10 {
                self.pos[1] = 0.10;
                if self.vel[1] < 0.0 {
                    self.vel[1] = 0.0;
                }
            }

            let ix = self.inertia_vec[0] * self.mass_scale;
            let iy = self.inertia_vec[1] * self.mass_scale;
            let iz = self.inertia_vec[2] * self.mass_scale;
            let iw = [ix * self.omega[0], iy * self.omega[1], iz * self.omega[2]];
            let gyro = [
                self.omega[1] * iw[2] - self.omega[2] * iw[1],
                self.omega[2] * iw[0] - self.omega[0] * iw[2],
                self.omega[0] * iw[1] - self.omega[1] * iw[0],
            ];
            self.omega[0] = clampf(
                self.omega[0] + ((tau_total_b[0] + tau_gear_b[0] - gyro[0]) / ix) * dt,
                -22.0,
                22.0,
            );
            self.omega[1] = clampf(
                self.omega[1] + ((tau_total_b[1] + tau_gear_b[1] - gyro[1]) / iy) * dt,
                -22.0,
                22.0,
            );
            self.omega[2] = clampf(
                self.omega[2] + ((tau_total_b[2] + tau_gear_b[2] - gyro[2]) / iz) * dt,
                -22.0,
                22.0,
            );

            let w_norm = (self.omega[0] * self.omega[0]
                + self.omega[1] * self.omega[1]
                + self.omega[2] * self.omega[2])
                .sqrt();
            let half_angle = 0.5 * w_norm * dt;
            let sinc_fac = if w_norm > 1e-6 {
                half_angle.sin() / w_norm
            } else {
                0.5 * dt
            };
            let dq = [
                half_angle.cos(),
                self.omega[0] * sinc_fac,
                self.omega[1] * sinc_fac,
                self.omega[2] * sinc_fac,
            ];
            self.quat = quat_normalize(quat_mul(self.quat, dq));
        } else {
            self.last_on_ground = false;
            self.last_body_accel = [
                f_total_b[0] * inv_mass,
                f_total_b[1] * inv_mass,
                f_total_b[2] * inv_mass,
            ];
        }

        // 8) 500 Hz onboard IMU anti-aliasing biquad LPF
        for k in 0..3 {
            let wy0 = self.lpf_b0 * self.omega[k]
                + self.lpf_b1 * self.imu_w_x1[k]
                + self.lpf_b2 * self.imu_w_x2[k]
                - self.lpf_a1 * self.imu_w_y1[k]
                - self.lpf_a2 * self.imu_w_y2[k];
            self.imu_w_x2[k] = self.imu_w_x1[k];
            self.imu_w_x1[k] = self.omega[k];
            self.imu_w_y2[k] = self.imu_w_y1[k];
            self.imu_w_y1[k] = wy0;
            self.imu_omega_filt[k] = wy0;

            let ay0 = self.lpf_b0 * self.last_body_accel[k]
                + self.lpf_b1 * self.imu_a_x1[k]
                + self.lpf_b2 * self.imu_a_x2[k]
                - self.lpf_a1 * self.imu_a_y1[k]
                - self.lpf_a2 * self.imu_a_y2[k];
            self.imu_a_x2[k] = self.imu_a_x1[k];
            self.imu_a_x1[k] = self.last_body_accel[k];
            self.imu_a_y2[k] = self.imu_a_y1[k];
            self.imu_a_y1[k] = ay0;
            self.imu_accel_filt[k] = ay0;
        }

        // Lightweight scalar telemetry (all vertical lift quantities in unified world +Y frame)
        let lift_fore_w = rot[1][0] * f_fore_b[0] + rot[1][1] * f_fore_b[1] + rot[1][2] * f_fore_b[2];
        let lift_hind_w = rot[1][0] * f_hind_b[0] + rot[1][1] * f_hind_b[1] + rot[1][2] * f_hind_b[2];
        self.last_lift_total = f_total_w[1];
        self.last_lift_fore = lift_fore_w;
        self.last_lift_hind = lift_hind_w;
        self.last_thrust = f_wings[2] + f_body_drag[2];
        self.last_power = total_power;
        self.last_stall_ratio = (stalled_count as f32) / ((4 * ns) as f32);
        self.last_wake_dw = sum_hind_dw / ((2 * ns) as f32);

        if compute_telemetry {
            self.last_root_load_pct = clampf(max_abs_root_bend * (100.0 / 0.45), 0.0, 180.0);
            self.last_max_aoa_deg = max_aoa_deg;
        }

        // 9) 2S 7.4V 450mAh LiPo + Brushless ESC + Servo Electrical & Thermal Model
        if update_battery {
            let mean_abs_th = 0.25
                * (self.theta_act[0].abs()
                    + self.theta_act[1].abs()
                    + self.theta_act[2].abs()
                    + self.theta_act[3].abs());
            let p_servo = 0.65 + 2.4 * mean_abs_th;
            let p_elec_inst = self.last_power * (1.0 / 0.72) + p_servo + 1.40;
            // DC-bus capacitor & rotor-inertia smoothing (tau = 0.12 s) filters intra-stroke power spikes
            let p_elec = self.elec_power_w + (p_elec_inst - self.elec_power_w) * self.bus_power_alpha;
            let v_oc = 6.60 + 1.75 * self.batt_soc;
            let r_int = 0.085f32;
            let disc = (v_oc * v_oc - (4.0 * r_int) * p_elec).max(0.0);
            let curr_a = clampf((v_oc - disc.sqrt()) * (1.0 / (2.0 * r_int)), 0.1, 14.0);
            let v_load = clampf(v_oc - curr_a * r_int, 6.0, 8.40);
            let dmah = curr_a * self.dmah_scale;
            self.batt_mah_used = clampf(self.batt_mah_used + dmah, 0.0, self.batt_cap_mah);
            self.batt_soc = clampf(1.0 - self.batt_mah_used / self.batt_cap_mah, 0.0, 1.0);
            self.batt_voltage_v = v_load;
            self.batt_current_a = curr_a;
            self.elec_power_w = p_elec;
            let t_eq = 26.0 + (3.2 * 0.28) * p_elec;
            self.motor_temp_c += (t_eq - self.motor_temp_c) * self.motor_therm_alpha;
            let rem_mah = (self.batt_cap_mah - self.batt_mah_used).max(0.0);
            self.endurance_min = clampf((rem_mah * 0.06) / curr_a.max(0.15), 0.0, 45.0);
        }
    }
}
