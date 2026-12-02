use pyo3::prelude::*;

use crate::ubet::quat_to_rotmat;

#[inline(always)]
fn clampf(x: f32, lo: f32, hi: f32) -> f32 {
    x.max(lo).min(hi)
}

#[inline(always)]
fn quat_to_euler_yxz(q: [f32; 4]) -> (f32, f32, f32) {
    let r = quat_to_rotmat(q);
    let pitch_up = clampf(r[1][2], -0.99999, 0.99999).asin();
    let yaw_left = r[0][2].atan2(r[2][2]);
    let roll_right = r[1][0].atan2(r[1][1]);
    (pitch_up, roll_right, yaw_left)
}

#[inline(always)]
fn euler_rates_from_omega(omega: [f32; 3], pitch_up: f32, roll_right: f32) -> [f32; 3] {
    let cp_c = pitch_up.cos().max(0.3);
    let sp = pitch_up.sin();
    let cr = roll_right.cos();
    let sr = roll_right.sin();
    let pitch_rate = -cr * omega[0] + sr * omega[1];
    let yaw_rate = (sr * omega[0] + cr * omega[1]) / cp_c;
    let roll_rate = omega[2] - sp * yaw_rate;
    [pitch_rate, yaw_rate, roll_rate]
}

#[inline(always)]
fn solve_spd2(g: [[f32; 2]; 2], rhs: [f32; 2]) -> [f32; 2] {
    let a = g[0][0].max(1e-12);
    let b = g[0][1];
    let d = g[1][1].max(1e-12);
    let det = (a * d - b * b).max(1e-12);
    [(d * rhs[0] - b * rhs[1]) / det, (-b * rhs[0] + a * rhs[1]) / det]
}

#[inline(always)]
fn solve_spd3(g: [[f32; 3]; 3], rhs: [f32; 3]) -> [f32; 3] {
    let l00 = g[0][0].max(1e-12).sqrt();
    let l10 = g[1][0] / l00;
    let l20 = g[2][0] / l00;

    let l11 = (g[1][1] - l10 * l10).max(1e-12).sqrt();
    let l21 = (g[2][1] - l20 * l10) / l11;

    let l22 = (g[2][2] - l20 * l20 - l21 * l21).max(1e-12).sqrt();

    let z0 = rhs[0] / l00;
    let z1 = (rhs[1] - l10 * z0) / l11;
    let z2 = (rhs[2] - l20 * z0 - l21 * z1) / l22;

    let x2 = z2 / l22;
    let x1 = (z1 - l21 * x2) / l11;
    let x0 = (z0 - l10 * x1 - l20 * x2) / l00;
    [x0, x1, x2]
}

#[inline(always)]
fn solve_spd4(g: [[f32; 4]; 4], rhs: [f32; 4]) -> [f32; 4] {
    let l00 = g[0][0].max(1e-12).sqrt();
    let l10 = g[1][0] / l00;
    let l20 = g[2][0] / l00;
    let l30 = g[3][0] / l00;

    let l11 = (g[1][1] - l10 * l10).max(1e-12).sqrt();
    let l21 = (g[2][1] - l20 * l10) / l11;
    let l31 = (g[3][1] - l30 * l10) / l11;

    let l22 = (g[2][2] - l20 * l20 - l21 * l21).max(1e-12).sqrt();
    let l32 = (g[3][2] - l30 * l20 - l31 * l21) / l22;

    let l33 = (g[3][3] - l30 * l30 - l31 * l31 - l32 * l32).max(1e-12).sqrt();

    let z0 = rhs[0] / l00;
    let z1 = (rhs[1] - l10 * z0) / l11;
    let z2 = (rhs[2] - l20 * z0 - l21 * z1) / l22;
    let z3 = (rhs[3] - l30 * z0 - l31 * z1 - l32 * z2) / l33;

    let x3 = z3 / l33;
    let x2 = (z2 - l32 * x3) / l22;
    let x1 = (z1 - l21 * x2 - l31 * x3) / l11;
    let x0 = (z0 - l10 * x1 - l20 * x2 - l30 * x3) / l00;
    [x0, x1, x2, x3]
}

struct PlantSample1 {
    b_alloc: [[f32; 6]; 4],
    d_l_df: f32,
    d_t_df: f32,
    d_m_df: f32,
    d_f_dp: f32,
    d_l_dp: f32,
    d_m_dp: f32,
    d_t_dc: f32,
    d_l_dc: f32,
    yaw0: f32,
    roll0: f32,
}

#[pyclass]
pub struct RustClassicalController {
    // --- IdentifiedPlant tables ---
    n_f: usize,
    u_grid: Vec<f32>,
    f_grid: Vec<f32>,
    f_lo: Vec<f32>,
    f_hi: Vec<f32>,
    f_opt: Vec<f32>,
    coll_opt: Vec<f32>,
    pitch_opt: Vec<f32>,
    coll_grid: Vec<f32>,
    dp_grid: Vec<f32>,
    pitch_grid: Vec<f32>,
    b_grid: Vec<f32>,     // (n_u, n_f, 5, 6)
    y0_grid: Vec<f32>,    // (n_u, n_f, 5)
    slope_d_l_df: Vec<f32>,
    slope_d_t_df: Vec<f32>,
    slope_d_m_df: Vec<f32>,
    slope_d_l_dp: Vec<f32>,
    slope_d_f_dp: Vec<f32>,
    slope_d_m_dp: Vec<f32>,
    b_glide: [[f32; 6]; 5],
    y0_glide: [f32; 5],
    glide_coll: f32,
    glide_dp: f32,
    glide_pitch: f32,
    glide_d_l_dp: f32,
    glide_d_f_dp: f32,
    glide_d_m_dp: f32,
    dphi_hover_deg: f32,
    dphi_cruise_deg: f32,
    dphi_blend_start: f32,
    dphi_blend_end: f32,

    // --- Controller parameters ---
    control_dt: f32,
    mass: f32,
    freq_max: f32,
    inertia: [f32; 3],
    lim6: [f32; 6],
    w_range: [f32; 6],
    row_scale: [f32; 4],
    pass2_weights: [f32; 4],
    alloc_eps: f32,
    alloc_tol: f32,

    k_pos: [f32; 3],
    k_vel: [f32; 3],
    k_ff_acc: f32,
    lookahead_dt: f32,
    a_ff_max: f32,
    a_lo: [f32; 3],
    a_hi: [f32; 3],
    t_vel_lpf: f32,
    t_sched: f32,

    t_int: f32,
    t_track: f32,
    i_v_max: [f32; 3],
    t_relax: f32,
    enable_anti_windup: bool,

    kp_pitch: f32,
    kd_pitch: f32,
    kp_roll: f32,
    kd_roll: f32,
    kp_yaw: f32,
    kd_yaw: f32,
    pitch_rate_max: f32,
    roll_rate_max: f32,
    alpha_max: [f32; 3],
    t_int_pitch: f32,
    t_track_pitch: f32,
    i_pitch_max: f32,
    k_ff_pitch_aero: f32,
    yaw_abd_only: bool,
    yaw_wing_budget_rad: f32,
    coll_lift_assist_rad: f32,

    notch_q: f32,
    notch_min_hz: f32,
    notch_max_hz: f32,
    notch_bypass_hz: f32,
    enable_notch: bool,

    k_roll: f32,
    roll_max: f32,
    pitch_min: f32,
    pitch_max: f32,
    roll_barrier_rad: f32,
    pitch_barrier_hi: f32,
    pitch_barrier_lo: f32,
    glide_blend_tau: f32,

    // --- B=1 internal controller state ---
    glide_latched: bool,
    glide_w: f32,
    integ_v: [f32; 3],
    integ_pitch: f32,
    rate_x1: [f32; 3],
    rate_x2: [f32; 3],
    rate_y1: [f32; 3],
    rate_y2: [f32; 3],
    f_notch: f32,
    sched_u: f32,
    vel_filt: [f32; 3],
    state_fresh: bool,
    yaw_prev: f32,
}

#[pymethods]
impl RustClassicalController {
    #[new]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        _n_u: usize,
        n_f: usize,
        u_grid: Vec<f32>,
        f_grid: Vec<f32>,
        f_lo: Vec<f32>,
        f_hi: Vec<f32>,
        f_opt: Vec<f32>,
        coll_opt: Vec<f32>,
        _dp_opt: Vec<f32>,
        pitch_opt: Vec<f32>,
        coll_grid: Vec<f32>,
        dp_grid: Vec<f32>,
        pitch_grid: Vec<f32>,
        b_grid: Vec<f32>,
        y0_grid: Vec<f32>,
        slope_d_l_df: Vec<f32>,
        slope_d_t_df: Vec<f32>,
        slope_d_m_df: Vec<f32>,
        slope_d_l_dp: Vec<f32>,
        slope_d_f_dp: Vec<f32>,
        slope_d_m_dp: Vec<f32>,
        b_glide_flat: Vec<f32>,
        y0_glide: [f32; 5],
        glide_scalars: Vec<f32>,
        ctrl_params: Vec<f32>,
        ctrl_bools: [bool; 3],
        inertia: [f32; 3],
        lim6: [f32; 6],
        row_scale: [f32; 4],
    ) -> PyResult<Self> {
        if _n_u < 2 || n_f < 2 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "n_u and n_f must be >= 2",
            ));
        }
        let nf_grid = _n_u.checked_mul(n_f).ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err("n_u * n_f overflow")
        })?;
        let b_grid_exp = nf_grid.checked_mul(30).ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err("b_grid size overflow")
        })?;
        let y0_grid_exp = nf_grid.checked_mul(5).ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err("y0_grid size overflow")
        })?;
        for (name, len, exp) in [
            ("u_grid", u_grid.len(), _n_u),
            ("f_grid", f_grid.len(), n_f),
            ("f_lo", f_lo.len(), _n_u),
            ("f_hi", f_hi.len(), _n_u),
            ("f_opt", f_opt.len(), _n_u),
            ("coll_opt", coll_opt.len(), _n_u),
            ("dp_opt", _dp_opt.len(), _n_u),
            ("pitch_opt", pitch_opt.len(), _n_u),
            ("coll_grid", coll_grid.len(), nf_grid),
            ("dp_grid", dp_grid.len(), nf_grid),
            ("pitch_grid", pitch_grid.len(), nf_grid),
            ("b_grid", b_grid.len(), b_grid_exp),
            ("y0_grid", y0_grid.len(), y0_grid_exp),
            ("slope_d_l_df", slope_d_l_df.len(), nf_grid),
            ("slope_d_t_df", slope_d_t_df.len(), nf_grid),
            ("slope_d_m_df", slope_d_m_df.len(), nf_grid),
            ("slope_d_l_dp", slope_d_l_dp.len(), nf_grid),
            ("slope_d_f_dp", slope_d_f_dp.len(), nf_grid),
            ("slope_d_m_dp", slope_d_m_dp.len(), nf_grid),
            ("b_glide_flat", b_glide_flat.len(), 30),
        ] {
            if len != exp {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "{name} length {len} != expected {exp}"
                )));
            }
        }
        if !u_grid.iter().all(|v| v.is_finite()) || !u_grid.windows(2).all(|w| w[1] > w[0]) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "u_grid must be finite and strictly ascending",
            ));
        }
        if !f_grid.iter().all(|v| v.is_finite()) || !f_grid.windows(2).all(|w| w[1] > w[0]) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "f_grid must be finite and strictly ascending",
            ));
        }
        if glide_scalars.len() < 10 || ctrl_params.len() < 55 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "glide_scalars (>=10) or ctrl_params (>=55) length insufficient",
            ));
        }
        let is_pos = |v: f32| v.is_finite() && v > 0.0;
        let positive_divisors = [
            ("control_dt", ctrl_params[0]),
            ("mass", ctrl_params[1]),
            ("k_vel[1]", ctrl_params[7]),
            ("t_sched", ctrl_params[19]),
            ("t_int", ctrl_params[20]),
            ("t_track", ctrl_params[21]),
            ("t_relax", ctrl_params[25]),
            ("kd_pitch", ctrl_params[27]),
            ("kd_roll", ctrl_params[29]),
            ("kd_yaw", ctrl_params[31]),
            ("t_int_pitch", ctrl_params[37]),
            ("t_track_pitch", ctrl_params[38]),
            ("yaw_wing_budget_rad", ctrl_params[41]),
            ("notch_q", ctrl_params[43]),
            ("k_roll", ctrl_params[47]),
            ("glide_blend_tau", ctrl_params[54]),
        ];
        for (name, val) in positive_divisors {
            if !is_pos(val) {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "{name} must be finite and > 0, got {val}"
                )));
            }
        }
        if !inertia.iter().all(|&v| is_pos(v)) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "inertia components must all be finite and > 0",
            ));
        }
        if !lim6.iter().all(|&v| is_pos(v)) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "lim6 components must all be finite and > 0",
            ));
        }
        if !row_scale.iter().all(|&v| is_pos(v)) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "row_scale components must all be finite and > 0",
            ));
        }
        if !(ctrl_params[42].is_finite() && ctrl_params[42] >= 0.0) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "coll_lift_assist_rad must be finite and >= 0",
            ));
        }
        if !(glide_scalars[8].is_finite()
            && glide_scalars[9].is_finite()
            && glide_scalars[9] > glide_scalars[8])
        {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "dphi_blend_end must be finite and > dphi_blend_start",
            ));
        }
        let mut b_glide = [[0.0f32; 6]; 5];
        for r in 0..5 {
            for c in 0..6 {
                b_glide[r][c] = b_glide_flat[r * 6 + c];
            }
        }
        let w_range = [
            lim6[0] * lim6[0],
            lim6[1] * lim6[1],
            lim6[2] * lim6[2],
            lim6[3] * lim6[3],
            lim6[4] * lim6[4],
            lim6[5] * lim6[5],
        ];
        Ok(Self {
            n_f,
            u_grid,
            f_grid,
            f_lo,
            f_hi,
            f_opt,
            coll_opt,
            pitch_opt,
            coll_grid,
            dp_grid,
            pitch_grid,
            b_grid,
            y0_grid,
            slope_d_l_df,
            slope_d_t_df,
            slope_d_m_df,
            slope_d_l_dp,
            slope_d_f_dp,
            slope_d_m_dp,
            b_glide,
            y0_glide,
            glide_coll: glide_scalars[0],
            glide_dp: glide_scalars[1],
            glide_pitch: glide_scalars[2],
            glide_d_l_dp: glide_scalars[3],
            glide_d_f_dp: glide_scalars[4],
            glide_d_m_dp: glide_scalars[5],
            dphi_hover_deg: glide_scalars[6],
            dphi_cruise_deg: glide_scalars[7],
            dphi_blend_start: glide_scalars[8],
            dphi_blend_end: glide_scalars[9],

            control_dt: ctrl_params[0],
            mass: ctrl_params[1],
            freq_max: ctrl_params[2],
            inertia,
            lim6,
            w_range,
            row_scale,
            pass2_weights: [1.0, 1.0, 0.35, 1.0],
            alloc_eps: 1e-4,
            alloc_tol: 1e-4,

            k_pos: [ctrl_params[3], ctrl_params[4], ctrl_params[5]],
            k_vel: [ctrl_params[6], ctrl_params[7], ctrl_params[8]],
            k_ff_acc: ctrl_params[9],
            lookahead_dt: ctrl_params[10],
            a_ff_max: ctrl_params[11],
            a_lo: [ctrl_params[12], ctrl_params[13], ctrl_params[14]],
            a_hi: [ctrl_params[15], ctrl_params[16], ctrl_params[17]],
            t_vel_lpf: ctrl_params[18],
            t_sched: ctrl_params[19],

            t_int: ctrl_params[20],
            t_track: ctrl_params[21],
            i_v_max: [ctrl_params[22], ctrl_params[23], ctrl_params[24]],
            t_relax: ctrl_params[25],
            enable_anti_windup: ctrl_bools[0],

            kp_pitch: ctrl_params[26],
            kd_pitch: ctrl_params[27],
            kp_roll: ctrl_params[28],
            kd_roll: ctrl_params[29],
            kp_yaw: ctrl_params[30],
            kd_yaw: ctrl_params[31],
            pitch_rate_max: ctrl_params[32],
            roll_rate_max: ctrl_params[33],
            alpha_max: [ctrl_params[34], ctrl_params[35], ctrl_params[36]],
            t_int_pitch: ctrl_params[37],
            t_track_pitch: ctrl_params[38],
            i_pitch_max: ctrl_params[39],
            k_ff_pitch_aero: ctrl_params[40],
            yaw_abd_only: ctrl_bools[1],
            yaw_wing_budget_rad: ctrl_params[41],
            coll_lift_assist_rad: ctrl_params[42],

            notch_q: ctrl_params[43],
            notch_min_hz: ctrl_params[44],
            notch_max_hz: ctrl_params[45],
            notch_bypass_hz: ctrl_params[46],
            enable_notch: ctrl_bools[2],

            k_roll: ctrl_params[47],
            roll_max: ctrl_params[48],
            pitch_min: ctrl_params[49],
            pitch_max: ctrl_params[50],
            roll_barrier_rad: ctrl_params[51],
            pitch_barrier_hi: ctrl_params[52],
            pitch_barrier_lo: ctrl_params[53],
            glide_blend_tau: ctrl_params[54],

            glide_latched: false,
            glide_w: 0.0,
            integ_v: [0.0; 3],
            integ_pitch: 0.0,
            rate_x1: [0.0; 3],
            rate_x2: [0.0; 3],
            rate_y1: [0.0; 3],
            rate_y2: [0.0; 3],
            f_notch: 0.0,
            sched_u: 0.0,
            vel_filt: [0.0; 3],
            state_fresh: true,
            yaw_prev: 0.0,
        })
    }

    pub fn reset(&mut self) {
        self.glide_latched = false;
        self.glide_w = 0.0;
        self.integ_v = [0.0; 3];
        self.integ_pitch = 0.0;
        self.rate_x1 = [0.0; 3];
        self.rate_x2 = [0.0; 3];
        self.rate_y1 = [0.0; 3];
        self.rate_y2 = [0.0; 3];
        self.f_notch = 0.0;
        self.sched_u = 0.0;
        self.vel_filt = [0.0; 3];
        self.state_fresh = true;
        self.yaw_prev = 0.0;
    }

    pub fn is_glide_latched(&self) -> bool {
        self.glide_latched
    }

    /// Compute 8-DoF base command and trim for B=1. Returns (cmd[8], trim[8]).
    #[pyo3(signature = (
        pos, vel, quat, omega,
        target_pos, target_vel, target_yaw, glide_flag, use_pos_ctrl,
        lookahead_pos=None, update_latch=true, integ_scale=1.0, flap_freq=None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn compute_action(
        &mut self,
        pos: [f32; 3],
        vel: [f32; 3],
        quat: [f32; 4],
        omega: [f32; 3],
        target_pos: [f32; 3],
        target_vel: [f32; 3],
        target_yaw: f32,
        glide_flag: f32,
        use_pos_ctrl: f32,
        lookahead_pos: Option<[f32; 3]>,
        update_latch: bool,
        integ_scale: f32,
        flap_freq: Option<f32>,
    ) -> ([f32; 8], [f32; 8]) {
        let dt = self.control_dt;
        let m = self.mass;
        let sc = integ_scale;

        let (pitch_up, roll_right, yaw_left) = quat_to_euler_yxz(quat);
        let cp = pitch_up.cos();
        let sp = pitch_up.sin();
        let cr = roll_right.cos();
        let sr = roll_right.sin();
        let raw_rates = euler_rates_from_omega(omega, pitch_up, roll_right);
        let f_for_notch = flap_freq.unwrap_or(self.f_notch);
        let filt_rates = self.filter_rates(raw_rates, update_latch, f_for_notch);
        let (pitch_rate, yaw_rate, roll_rate) = (filt_rates[0], filt_rates[1], filt_rates[2]);

        let cy = yaw_left.cos();
        let sy = yaw_left.sin();
        let to_heading = |v: [f32; 3]| -> [f32; 3] {
            [v[0] * cy - v[2] * sy, v[1], v[0] * sy + v[2] * cy]
        };

        let fresh = self.state_fresh;
        let v_filt = if update_latch && self.t_vel_lpf > 1e-6 {
            let kv = (dt / self.t_vel_lpf).min(1.0);
            let vf = if fresh {
                vel
            } else {
                [
                    self.vel_filt[0] + (vel[0] - self.vel_filt[0]) * kv,
                    self.vel_filt[1] + (vel[1] - self.vel_filt[1]) * kv,
                    self.vel_filt[2] + (vel[2] - self.vel_filt[2]) * kv,
                ]
            };
            self.vel_filt = vf;
            vf
        } else {
            vel
        };

        // 1) Outer loop
        let pe0 = clampf(target_pos[0] - pos[0], -4.5, 4.5);
        let pe1 = clampf(target_pos[1] - pos[1], -3.0, 3.0);
        let pe2 = clampf(target_pos[2] - pos[2], -4.5, 4.5);
        let v_from_pos = [
            target_vel[0] + self.k_pos[0] * pe0,
            target_vel[1] + self.k_pos[1] * pe1,
            target_vel[2] + self.k_pos[2] * pe2,
        ];
        let v_des = [
            use_pos_ctrl * v_from_pos[0] + (1.0 - use_pos_ctrl) * target_vel[0],
            use_pos_ctrl * v_from_pos[1] + (1.0 - use_pos_ctrl) * target_vel[1],
            use_pos_ctrl * v_from_pos[2] + (1.0 - use_pos_ctrl) * target_vel[2],
        ];
        let vel_err = to_heading([
            v_des[0] - v_filt[0],
            v_des[1] - v_filt[1],
            v_des[2] - v_filt[2],
        ]);

        let (a_ff_h, yaw_rate_ff) = if let Some(la) = lookahead_pos {
            if self.k_ff_acc > 0.0 {
                let dt_l = self.lookahead_dt;
                let inv = 2.0 / (dt_l * dt_l);
                let a_ff_w = [
                    inv * (la[0] - target_pos[0] - target_vel[0] * dt_l),
                    inv * (la[1] - target_pos[1] - target_vel[1] * dt_l),
                    inv * (la[2] - target_pos[2] - target_vel[2] * dt_l),
                ];
                let ah = to_heading(a_ff_w);
                let a_ff = [
                    clampf(ah[0], -self.a_ff_max, self.a_ff_max) * use_pos_ctrl * self.k_ff_acc,
                    clampf(ah[1], -self.a_ff_max, self.a_ff_max) * use_pos_ctrl * self.k_ff_acc,
                    clampf(ah[2], -self.a_ff_max, self.a_ff_max) * use_pos_ctrl * self.k_ff_acc,
                ];
                let vx_r = target_vel[0];
                let vz_r = target_vel[2];
                let ax_r = a_ff_w[0];
                let az_r = a_ff_w[2];
                let yrf = clampf(
                    (vz_r * ax_r - vx_r * az_r) / (vx_r * vx_r + vz_r * vz_r + 0.5),
                    -2.5,
                    2.5,
                ) * use_pos_ctrl;
                (a_ff, yrf)
            } else {
                ([0.0; 3], 0.0)
            }
        } else {
            ([0.0; 3], 0.0)
        };

        let a_pd = [
            clampf(self.k_vel[0] * vel_err[0] + a_ff_h[0], self.a_lo[0], self.a_hi[0]),
            clampf(self.k_vel[1] * vel_err[1] + a_ff_h[1], self.a_lo[1], self.a_hi[1]),
            clampf(self.k_vel[2] * vel_err[2] + a_ff_h[2], self.a_lo[2], self.a_hi[2]),
        ];

        let u_h = (v_filt[0] * sy + v_filt[2] * cy).max(0.0);
        let (qw, qx, qy, qz) = (quat[0], quat[1], quat[2], quat[3]);
        let vb_fwd = 2.0 * (qx * qz - qw * qy) * v_filt[0]
            + 2.0 * (qy * qz + qw * qx) * v_filt[1]
            + (1.0 - 2.0 * (qx * qx + qy * qy)) * v_filt[2];
        let u_fwd = vb_fwd.max(0.0);

        // 2) Glide envelope guard
        let y_pred = pos[1] + 0.5 * v_filt[1].min(0.0);
        let glide_req = glide_flag > 0.5;
        let enter_glide = glide_req && (y_pred > 1.50) && (u_h > 4.9);
        let exit_glide =
            (!glide_req) || (y_pred < 1.15) || (u_h < 4.2) || (vel_err[1] > 2.4 / self.k_vel[1]);
        let k_blend = (dt / self.glide_blend_tau).min(1.0);
        let w_prev = self.glide_w;
        let is_glide = if self.glide_latched {
            !exit_glide
        } else {
            enter_glide
        };
        let w_g = w_prev + ((if is_glide { 1.0 } else { 0.0 }) - w_prev) * k_blend;
        if update_latch {
            self.glide_latched = is_glide;
            self.glide_w = w_g;
        }

        // 3) Airspeed scheduling
        let u_s = if update_latch {
            let us = if fresh {
                u_h
            } else {
                self.sched_u + (u_h - self.sched_u) * (dt / self.t_sched).min(1.0)
            };
            self.sched_u = us;
            us
        } else {
            u_h
        };
        let c = self.cruise_blend(u_s);
        let h = 1.0 - c;
        let f_opt = self.interp_u(&self.f_opt, u_s);
        let coll_opt = self.interp_u(&self.coll_opt, u_s);
        let pitch_opt = self.interp_u(&self.pitch_opt, u_s);
        let sched = self.sample_plant(u_s, f_opt, w_g);
        let d_l_df = sched.d_l_df.max(0.02);
        let d_t_df = sched.d_t_df.max(0.02);

        // 4) Heading-frame velocity integrator
        let i_v_stored = self.integ_v;
        let i_v = if update_latch {
            let dyaw = if fresh {
                0.0
            } else {
                let d = yaw_left - self.yaw_prev;
                d.sin().atan2(d.cos())
            };
            self.yaw_prev = yaw_left;
            self.state_fresh = false;
            let cd = dyaw.cos();
            let sd = dyaw.sin();
            [
                i_v_stored[0] * cd - i_v_stored[2] * sd,
                i_v_stored[1],
                i_v_stored[0] * sd + i_v_stored[2] * cd,
            ]
        } else {
            i_v_stored
        };

        let a_left = clampf(a_pd[0] + i_v[0], self.a_lo[0], self.a_hi[0]);
        let a_up = clampf(a_pd[1] + i_v[1], self.a_lo[1], self.a_hi[1]);
        let a_fwd = clampf(a_pd[2] + i_v[2], self.a_lo[2], self.a_hi[2]);

        // 5) Flap frequency
        let f_y = m * a_up;
        let f_z = m * a_fwd;
        let df_dem = h * f_y / d_l_df + c * f_z / d_t_df;
        let (f_lo, f_hi) = self.freq_bounds(u_s);
        let f_max_lim = f_hi.min(self.freq_max);
        let f_flap_0 = clampf(f_opt + df_dem, f_lo, f_max_lim);
        let y_l_est = f_y - (1.0 - w_g) * h * (f_flap_0 - f_opt) * d_l_df;
        let y_l_cap = self.coll_lift_assist_rad * sched.d_l_dc.max(0.5);
        let df_assist = (1.0 - w_g) * (y_l_est - y_l_cap).max(0.0) / d_l_df;
        let df_dem_tot = df_dem + df_assist;
        let f_floor = if pos[1] < 1.25 && a_up > 0.5 && w_g < 0.5 {
            f_lo.max(f_opt - 0.5)
        } else {
            f_lo
        };
        let f_flap = clampf(f_opt + df_dem_tot, f_floor, f_max_lim);
        let f_cmd = if is_glide { 0.0 } else { f_flap };
        let df = f_flap - f_opt;
        let served = if df_dem_tot.abs() > 1e-6 {
            df / df_dem_tot
        } else {
            1.0
        };

        // 6) Trim & effectiveness at operating point
        let plant = self.sample_plant(u_s, f_flap, w_g);
        let d_f_dp = plant.d_f_dp.min(-0.3);
        let (coll_g, dp_t, pitch_g) = self.lookup_trim(u_s, f_flap);
        let pitch_fix = -plant.d_t_dc * (coll_opt - coll_g) / d_f_dp;
        let coll_f = h * coll_opt + c * coll_g;
        let pitch_f = h * (pitch_g + pitch_fix) + c * pitch_opt;
        let coll_t = (1.0 - w_g) * coll_f + w_g * self.glide_coll;
        let dp_trim = (1.0 - w_g) * dp_t + w_g * self.glide_dp;
        let pitch_t = (1.0 - w_g) * pitch_f + w_g * self.glide_pitch;
        let dphi_cmd = self.dphi_deg(u_s);

        // 7) Attitude commands & lift feedforward
        let pitch_des_f = clampf(pitch_f + h * f_z / d_f_dp, self.pitch_min, self.pitch_max);
        let h_margin = clampf((pos[1] - 1.40) / 0.80, 0.0, 1.0);
        let v_deficit = (5.4 - u_fwd).max(0.0);
        let glide_corr = clampf(0.065 * a_up - 0.10 * v_deficit * h_margin, -0.10, 0.22);
        let pitch_des_g = clampf(self.glide_pitch + glide_corr, self.pitch_min, self.pitch_max);
        let pitch_des = (1.0 - w_g) * pitch_des_f + w_g * pitch_des_g;
        let pitch_off = pitch_des - pitch_t;
        let y_l = f_y - (1.0 - w_g) * h * df * d_l_df - pitch_off * plant.d_l_dp;

        let roll_des = clampf(-self.k_roll * a_left, -self.roll_max, self.roll_max);
        let yd = target_yaw - yaw_left;
        let yaw_err = yd.sin().atan2(yd.cos());

        // 8) Inner attitude loop
        let e_p = pitch_des - pitch_up;
        let pr_des = clampf(
            (self.kp_pitch / self.kd_pitch) * e_p,
            -self.pitch_rate_max,
            self.pitch_rate_max,
        );
        let a_p_pd = self.kd_pitch * (pr_des - pitch_rate);
        let i_p = self.integ_pitch;
        let mut i_p_eff = if pitch_up > self.pitch_max && i_p > 0.0 {
            0.0
        } else {
            i_p
        };
        if pitch_up < self.pitch_min && i_p_eff < 0.0 {
            i_p_eff = 0.0;
        }
        let p_hi_ex = (pitch_up - self.pitch_barrier_hi).max(0.0);
        let p_lo_ex = (self.pitch_barrier_lo - pitch_up).max(0.0);
        let a_p_bar = -(170.0 * p_hi_ex
            + 320.0 * p_hi_ex * p_hi_ex
            + 18.0 * p_hi_ex * pitch_rate.max(0.0))
            + (140.0 * p_lo_ex + 240.0 * p_lo_ex * p_lo_ex);
        let a_p = clampf(
            a_p_pd + i_p_eff + a_p_bar,
            -self.alpha_max[0],
            self.alpha_max[0],
        );

        let e_r = roll_des - roll_right;
        let rr_des = clampf(
            (self.kp_roll / self.kd_roll) * e_r,
            -self.roll_rate_max,
            self.roll_rate_max,
        );
        let a_r_pd = self.kd_roll * (rr_des - roll_rate);
        let r_ex = (roll_right.abs() - self.roll_barrier_rad).max(0.0);
        let r_sgn = if roll_right > 0.0 {
            1.0
        } else if roll_right < 0.0 {
            -1.0
        } else {
            0.0
        };
        let a_r_bar = -r_sgn * (120.0 * r_ex + 220.0 * r_ex * r_ex);
        let a_r = clampf(a_r_pd + a_r_bar, -self.alpha_max[1], self.alpha_max[1]);
        let a_y = clampf(
            self.kp_yaw * yaw_err + self.kd_yaw * (yaw_rate_ff - yaw_rate),
            -self.alpha_max[2],
            self.alpha_max[2],
        );

        let (ixx, iyy, izz) = (self.inertia[0], self.inertia[1], self.inertia[2]);
        let b = plant.b_alloc;
        let (a_y_kin, tau_y_cmd) = if self.yaw_abd_only {
            let tau_y_max = b[2][5].max(0.005) * self.lim6[5];
            let a_y_cap = tau_y_max / (iyy * cp.max(0.35));
            let kin_w = clampf(1.0 - (roll_right.abs() - 0.20) / 0.25, 0.0, 1.0);
            let ayk = clampf(a_y, -a_y_cap, a_y_cap) * kin_w;
            let tyc = iyy * (sr * a_p + cr * cp * a_y) - plant.yaw0;
            (ayk, tyc)
        } else {
            let ty_raw = iyy * (sr * a_p + cr * cp * a_y) - plant.yaw0;
            (a_y, self.cap_yaw_demand(&b, ty_raw))
        };

        let alpha_x = -cr * a_p + sr * cp * a_y_kin;
        let alpha_z = a_r + sp * a_y_kin;
        let tau_p_ff =
            self.k_ff_pitch_aero * (plant.d_m_dp * pitch_off + (1.0 - w_g) * plant.d_m_df * df);
        let y_vec = [y_l, ixx * alpha_x - tau_p_ff, tau_y_cmd, izz * alpha_z - plant.roll0];

        // 9) Allocation
        let trim6 = [
            coll_t + dp_trim,
            coll_t + dp_trim,
            coll_t - dp_trim,
            coll_t - dp_trim,
            0.0,
            0.0,
        ];
        let mut lo6 = [0.0f32; 6];
        let mut hi6 = [0.0f32; 6];
        for k in 0..6 {
            lo6[k] = -self.lim6[k] - trim6[k];
            hi6[k] = self.lim6[k] - trim6[k];
        }
        let du = self.allocate(&b, y_vec, lo6, hi6, self.yaw_abd_only);
        let mut realized = [0.0f32; 4];
        for r in 0..4 {
            let mut s = 0.0;
            for col in 0..6 {
                s += b[r][col] * du[col];
            }
            realized[r] = s;
        }

        let cmd = [
            f_cmd,
            dphi_cmd,
            trim6[0] + du[0],
            trim6[1] + du[1],
            trim6[2] + du[2],
            trim6[3] + du[3],
            trim6[4] + du[4],
            trim6[5] + du[5],
        ];
        let trim_out = [
            f_cmd, dphi_cmd, trim6[0], trim6[1], trim6[2], trim6[3], trim6[4], trim6[5],
        ];

        if !update_latch {
            return (cmd, trim_out);
        }

        // 10-11) Anti-windup integrators
        let a_up_real = ((1.0 - w_g) * h * df * d_l_df + realized[0] + pitch_off * plant.d_l_dp) / m;
        let a_fwd_real = (1.0 - w_g) * (served * c * a_fwd + (pitch_des_f - pitch_f) * d_f_dp / m);
        let a_left_real = -roll_des / self.k_roll;
        let a_real = [a_left_real, a_up_real, a_fwd_real];
        let a_p_real = -cr * (realized[1] + tau_p_ff) / ixx;

        let idle = (1.0 - sc) * dt / self.t_relax;
        let mut new_iv = [0.0f32; 3];
        for k in 0..3 {
            let mut d_iv = if self.enable_anti_windup {
                let sat_v = (a_pd[k] + i_v[k]) - a_real[k];
                let pushing = (sat_v > 0.05 && vel_err[k] > 0.0)
                    || (sat_v < -0.05 && vel_err[k] < 0.0);
                let beyond = (a_pd[k] >= self.a_hi[k] && vel_err[k] > 0.0)
                    || (a_pd[k] <= self.a_lo[k] && vel_err[k] < 0.0)
                    || pushing;
                let mut unwind = if sat_v * i_v[k] > 0.0 {
                    sat_v / self.t_track * dt
                } else {
                    0.0
                };
                if i_v[k] >= 0.0 {
                    unwind = unwind.min(i_v[k]);
                } else {
                    unwind = unwind.max(i_v[k]);
                }
                let grow = if beyond {
                    0.0
                } else {
                    self.k_vel[k] / self.t_int * vel_err[k] * dt
                };
                sc * (grow - unwind)
            } else {
                sc * (self.k_vel[k] / self.t_int * vel_err[k] * dt)
            };
            d_iv -= idle * i_v[k];
            if k == 2 {
                d_iv -= i_v[2] * w_g * dt / self.t_relax;
            }
            new_iv[k] = clampf(i_v[k] + d_iv, -self.i_v_max[k], self.i_v_max[k]);
        }
        self.integ_v = new_iv;

        let mut d_ip = if self.enable_anti_windup {
            let sat_p = (a_p_pd + i_p) - a_p_real;
            let pushing_p = (sat_p > 0.5 && e_p > 0.0) || (sat_p < -0.5 && e_p < 0.0);
            let beyond_p = (a_p_pd >= self.alpha_max[0] && e_p > 0.0)
                || (a_p_pd <= -self.alpha_max[0] && e_p < 0.0)
                || pushing_p;
            let mut unwind_p = if sat_p * i_p > 0.0 {
                sat_p / self.t_track_pitch * dt
            } else {
                0.0
            };
            if i_p >= 0.0 {
                unwind_p = unwind_p.min(i_p);
            } else {
                unwind_p = unwind_p.max(i_p);
            }
            let grow_p = if beyond_p {
                0.0
            } else {
                self.kp_pitch / self.t_int_pitch * e_p * dt
            };
            sc * (grow_p - unwind_p)
        } else {
            sc * (self.kp_pitch / self.t_int_pitch * e_p * dt)
        };
        d_ip -= idle * i_p;
        self.integ_pitch = clampf(i_p + d_ip, -self.i_pitch_max, self.i_pitch_max);
        self.f_notch = if is_glide { 0.0 } else { f_flap };

        (cmd, trim_out)
    }

    #[pyo3(signature = (quat, omega, throttle_unit, pitch_stick, roll_stick, yaw_stick, dphi_deg, glide=false, disarmed=false, vel=None, update_latch=true, flap_freq=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn compute_stabilize_rc_action(
        &mut self,
        quat: [f32; 4],
        omega: [f32; 3],
        throttle_unit: f32,
        pitch_stick: f32,
        roll_stick: f32,
        yaw_stick: f32,
        dphi_deg: f32,
        glide: bool,
        disarmed: bool,
        vel: Option<[f32; 3]>,
        update_latch: bool,
        flap_freq: Option<f32>,
    ) -> ([f32; 8], [f32; 8]) {
        if disarmed {
            let mut out = [0.0f32; 8];
            out[1] = clampf(dphi_deg, 0.0, 180.0);
            return (out, out);
        }
        let (pitch_up, roll_right, yaw_left) = quat_to_euler_yxz(quat);
        let cp = pitch_up.cos();
        let sp = pitch_up.sin();
        let cr = roll_right.cos();
        let sr = roll_right.sin();
        let raw_rates = euler_rates_from_omega(omega, pitch_up, roll_right);

        let f_cmd = if glide {
            0.0
        } else {
            clampf(throttle_unit * self.freq_max, 0.0, self.freq_max)
        };
        let is_glide = glide || f_cmd < 0.25;
        let f_for_notch = flap_freq.unwrap_or(if is_glide { 0.0 } else { f_cmd });
        let filt_rates = self.filter_rates(raw_rates, update_latch, f_for_notch);
        let (pitch_rate, yaw_rate, roll_rate) = (filt_rates[0], filt_rates[1], filt_rates[2]);
        if update_latch {
            self.f_notch = if is_glide { 0.0 } else { f_cmd };
        }
        let u_h = match vel {
            Some(v) => (v[0] * yaw_left.sin() + v[2] * yaw_left.cos()).max(0.0),
            None => 0.0,
        };
        let (f_lo, f_hi) = self.freq_bounds(u_h);
        let (mut coll_t, mut dp_trim, mut pitch_t) =
            self.lookup_trim(u_h, clampf(f_cmd, f_lo, f_hi));
        if is_glide {
            coll_t = self.glide_coll;
            dp_trim = self.glide_dp;
            pitch_t = self.glide_pitch;
        }
        let dphi_cmd = if glide {
            self.dphi_deg(u_h)
        } else {
            clampf(dphi_deg, 0.0, 180.0)
        };

        let pitch_des = clampf(pitch_t - 0.45 * pitch_stick, self.pitch_min, self.pitch_max);
        let roll_des = clampf(0.62 * roll_stick, -self.roll_max, self.roll_max);
        let yaw_rate_des = 2.2 * yaw_stick;

        // Cascaded rate-capped PD + envelope protection barriers (consistent with compute_action)
        let e_p = pitch_des - pitch_up;
        let pr_des = clampf(
            (self.kp_pitch / self.kd_pitch) * e_p,
            -self.pitch_rate_max,
            self.pitch_rate_max,
        );
        let p_hi_ex = (pitch_up - self.pitch_barrier_hi).max(0.0);
        let p_lo_ex = (self.pitch_barrier_lo - pitch_up).max(0.0);
        let a_p_bar = -(170.0 * p_hi_ex
            + 320.0 * p_hi_ex * p_hi_ex
            + 18.0 * p_hi_ex * pitch_rate.max(0.0))
            + (140.0 * p_lo_ex + 240.0 * p_lo_ex * p_lo_ex);
        let a_p = clampf(
            self.kd_pitch * (pr_des - pitch_rate) + a_p_bar,
            -self.alpha_max[0],
            self.alpha_max[0],
        );

        let e_r = roll_des - roll_right;
        let rr_des = clampf(
            (self.kp_roll / self.kd_roll) * e_r,
            -self.roll_rate_max,
            self.roll_rate_max,
        );
        let r_ex = (roll_right.abs() - self.roll_barrier_rad).max(0.0);
        let r_sgn = if roll_right > 0.0 {
            1.0
        } else if roll_right < 0.0 {
            -1.0
        } else {
            0.0
        };
        let a_r_bar = -r_sgn * (120.0 * r_ex + 220.0 * r_ex * r_ex);
        let a_r = clampf(
            self.kd_roll * (rr_des - roll_rate) + a_r_bar,
            -self.alpha_max[1],
            self.alpha_max[1],
        );

        // Yaw rate channel uses rate gain kd_yaw (not angle gain kp_yaw)
        let a_y = clampf(
            self.kd_yaw * (yaw_rate_des - yaw_rate),
            -self.alpha_max[2],
            self.alpha_max[2],
        );
        let (ixx, iyy, izz) = (self.inertia[0], self.inertia[1], self.inertia[2]);
        let w_g = if is_glide { 1.0 } else { 0.0 };
        let plant = self.sample_plant(u_h, f_cmd, w_g);
        let b = plant.b_alloc;
        let tau_p_ff = self.k_ff_pitch_aero * plant.d_m_dp * (pitch_des - pitch_t);
        let (a_y_kin, tau_y_cmd) = if self.yaw_abd_only {
            let tau_y_max = b[2][5].max(0.005) * self.lim6[5];
            let a_y_cap = tau_y_max / (iyy * cp.max(0.35));
            let kin_w = clampf(1.0 - (roll_right.abs() - 0.20) / 0.25, 0.0, 1.0);
            let ayk = clampf(a_y, -a_y_cap, a_y_cap) * kin_w;
            let tyc = iyy * (sr * a_p + cr * cp * a_y) - plant.yaw0;
            (ayk, tyc)
        } else {
            let tau_y_raw = iyy * (sr * a_p + cr * cp * a_y) - plant.yaw0;
            (a_y, self.cap_yaw_demand(&b, tau_y_raw))
        };
        let y_vec = [
            0.0,
            ixx * (-cr * a_p + sr * cp * a_y_kin) - tau_p_ff,
            tau_y_cmd,
            izz * (a_r + sp * a_y_kin) - plant.roll0,
        ];
        let trim6 = [
            coll_t + dp_trim,
            coll_t + dp_trim,
            coll_t - dp_trim,
            coll_t - dp_trim,
            0.0,
            0.0,
        ];
        let mut lo6 = [0.0f32; 6];
        let mut hi6 = [0.0f32; 6];
        for k in 0..6 {
            lo6[k] = -self.lim6[k] - trim6[k];
            hi6[k] = self.lim6[k] - trim6[k];
        }
        let du = self.allocate(&b, y_vec, lo6, hi6, self.yaw_abd_only);
        let cmd = [
            f_cmd,
            dphi_cmd,
            trim6[0] + du[0],
            trim6[1] + du[1],
            trim6[2] + du[2],
            trim6[3] + du[3],
            trim6[4] + du[4],
            trim6[5] + du[5],
        ];
        let trim_out = [
            f_cmd, dphi_cmd, trim6[0], trim6[1], trim6[2], trim6[3], trim6[4], trim6[5],
        ];
        (cmd, trim_out)
    }
}

impl RustClassicalController {
    #[inline(always)]
    fn cruise_blend(&self, u: f32) -> f32 {
        clampf(
            (u - self.dphi_blend_start) / (self.dphi_blend_end - self.dphi_blend_start),
            0.0,
            1.0,
        )
    }

    #[inline(always)]
    fn dphi_deg(&self, u: f32) -> f32 {
        let c = self.cruise_blend(u);
        (1.0 - c) * self.dphi_hover_deg + c * self.dphi_cruise_deg
    }

    #[inline(always)]
    fn segment(query: f32, grid: &[f32]) -> (usize, f32) {
        let n = grid.len();
        let pos = grid.partition_point(|&v| v < query);
        let idx = (pos as isize - 1).clamp(0, n as isize - 2) as usize;
        let w = clampf((query - grid[idx]) / (grid[idx + 1] - grid[idx]), 0.0, 1.0);
        (idx, w)
    }

    #[inline(always)]
    fn interp_u(&self, table: &[f32], airspeed: f32) -> f32 {
        let (idx, w) = Self::segment(airspeed, &self.u_grid);
        let v0 = table[idx];
        let v1 = table[idx + 1];
        v0 + (v1 - v0) * w
    }

    #[inline(always)]
    fn freq_bounds(&self, airspeed: f32) -> (f32, f32) {
        let (idx, w) = Self::segment(airspeed, &self.u_grid);
        let lo = self.f_lo[idx] + (self.f_lo[idx + 1] - self.f_lo[idx]) * w;
        let hi = self.f_hi[idx] + (self.f_hi[idx + 1] - self.f_hi[idx]) * w;
        (lo, hi)
    }

    #[inline(always)]
    fn bilinear_1(&self, table: &[f32], iu: usize, wu: f32, jf: usize, wf: f32) -> f32 {
        let nf = self.n_f;
        let a = iu * nf + jf;
        let b = (iu + 1) * nf + jf;
        let lo = table[a] * (1.0 - wf) + table[a + 1] * wf;
        let hi = table[b] * (1.0 - wf) + table[b + 1] * wf;
        lo * (1.0 - wu) + hi * wu
    }

    #[inline(always)]
    fn lookup_trim(&self, airspeed: f32, freq_hz: f32) -> (f32, f32, f32) {
        let (iu, wu) = Self::segment(airspeed, &self.u_grid);
        let f_lo = self.f_lo[iu] + (self.f_lo[iu + 1] - self.f_lo[iu]) * wu;
        let f_hi = self.f_hi[iu] + (self.f_hi[iu + 1] - self.f_hi[iu]) * wu;
        let (jf, wf) = Self::segment(clampf(freq_hz, f_lo, f_hi), &self.f_grid);
        (
            self.bilinear_1(&self.coll_grid, iu, wu, jf, wf),
            self.bilinear_1(&self.dp_grid, iu, wu, jf, wf),
            self.bilinear_1(&self.pitch_grid, iu, wu, jf, wf),
        )
    }

    #[inline]
    fn sample_plant(&self, airspeed: f32, freq_hz: f32, glide_w: f32) -> PlantSample1 {
        let (iu, wu) = Self::segment(airspeed, &self.u_grid);
        let f_lo = self.f_lo[iu] + (self.f_lo[iu + 1] - self.f_lo[iu]) * wu;
        let f_hi = self.f_hi[iu] + (self.f_hi[iu + 1] - self.f_hi[iu]) * wu;
        let (jf, wf) = Self::segment(clampf(freq_hz, f_lo, f_hi), &self.f_grid);

        let nf = self.n_f;
        let base_00 = (iu * nf + jf) * 30;
        let base_01 = (iu * nf + jf + 1) * 30;
        let base_10 = ((iu + 1) * nf + jf) * 30;
        let base_11 = ((iu + 1) * nf + jf + 1) * 30;

        let mut b_full = [[0.0f32; 6]; 5];
        let om_wu = 1.0 - wu;
        let om_wf = 1.0 - wf;
        let om_wg = 1.0 - glide_w;
        for (r, (b_row, glide_row)) in b_full.iter_mut().zip(self.b_glide.iter()).enumerate() {
            for (c, (cell, &g_cell)) in b_row.iter_mut().zip(glide_row.iter()).enumerate() {
                let off = r * 6 + c;
                let lo = self.b_grid[base_00 + off] * om_wf + self.b_grid[base_01 + off] * wf;
                let hi = self.b_grid[base_10 + off] * om_wf + self.b_grid[base_11 + off] * wf;
                let val = lo * om_wu + hi * wu;
                *cell = val * om_wg + g_cell * glide_w;
            }
        }

        let y0_00 = (iu * nf + jf) * 5;
        let y0_01 = (iu * nf + jf + 1) * 5;
        let y0_10 = ((iu + 1) * nf + jf) * 5;
        let y0_11 = ((iu + 1) * nf + jf + 1) * 5;
        let mut y0 = [0.0f32; 5];
        for (r, (y_out, &yg)) in y0.iter_mut().zip(self.y0_glide.iter()).enumerate() {
            let lo = self.y0_grid[y0_00 + r] * om_wf + self.y0_grid[y0_01 + r] * wf;
            let hi = self.y0_grid[y0_10 + r] * om_wf + self.y0_grid[y0_11 + r] * wf;
            *y_out = (lo * om_wu + hi * wu) * om_wg + yg * glide_w;
        }

        let d_l_df = self.bilinear_1(&self.slope_d_l_df, iu, wu, jf, wf) * om_wg;
        let d_t_df = self.bilinear_1(&self.slope_d_t_df, iu, wu, jf, wf) * om_wg;
        let d_m_df = self.bilinear_1(&self.slope_d_m_df, iu, wu, jf, wf) * om_wg;
        let d_l_dp = self.bilinear_1(&self.slope_d_l_dp, iu, wu, jf, wf) * om_wg
            + glide_w * self.glide_d_l_dp;
        let d_f_dp = self.bilinear_1(&self.slope_d_f_dp, iu, wu, jf, wf) * om_wg
            + glide_w * self.glide_d_f_dp;
        let d_m_dp = self.bilinear_1(&self.slope_d_m_dp, iu, wu, jf, wf) * om_wg
            + glide_w * self.glide_d_m_dp;

        let d_l_dc = b_full[0][0] + b_full[0][1] + b_full[0][2] + b_full[0][3];
        let d_t_dc = b_full[1][0] + b_full[1][1] + b_full[1][2] + b_full[1][3];

        PlantSample1 {
            b_alloc: [b_full[0], b_full[2], b_full[3], b_full[4]],
            d_l_df,
            d_t_df,
            d_m_df,
            d_f_dp,
            d_l_dp,
            d_m_dp,
            d_t_dc,
            d_l_dc,
            yaw0: y0[3],
            roll0: y0[4],
        }
    }

    #[inline]
    fn filter_rates(&mut self, raw: [f32; 3], update: bool, f_act: f32) -> [f32; 3] {
        if !update || !self.enable_notch {
            return raw;
        }
        let fs = 1.0 / self.control_dt;
        let w = 2.0 * std::f32::consts::PI * clampf(f_act, self.notch_min_hz, self.notch_max_hz) / fs;
        let cw = w.cos();
        let a0 = 1.0 + w.sin() / (2.0 * self.notch_q);
        let b0 = 1.0 / a0;
        let b1 = -2.0 * cw / a0;
        let a2 = (2.0 - a0) / a0;
        let mut y = [0.0f32; 3];
        for k in 0..3 {
            y[k] = b0 * (raw[k] + self.rate_x2[k])
                + b1 * self.rate_x1[k]
                - b1 * self.rate_y1[k]
                - a2 * self.rate_y2[k];
            self.rate_x2[k] = self.rate_x1[k];
            self.rate_x1[k] = raw[k];
            self.rate_y2[k] = self.rate_y1[k];
            self.rate_y1[k] = y[k];
        }
        let blend = clampf(
            (f_act - self.notch_bypass_hz) / (self.notch_min_hz - self.notch_bypass_hz),
            0.0,
            1.0,
        );
        [
            blend * y[0] + (1.0 - blend) * raw[0],
            blend * y[1] + (1.0 - blend) * raw[1],
            blend * y[2] + (1.0 - blend) * raw[2],
        ]
    }

    fn cap_yaw_demand(&self, b: &[[f32; 6]; 4], tau_y: f32) -> f32 {
        let mut bs = [[0.0f32; 6]; 4];
        let mut m = [[0.0f32; 6]; 4];
        for r in 0..4 {
            let inv = 1.0 / self.row_scale[r];
            for c in 0..6 {
                bs[r][c] = b[r][c] * inv;
                m[r][c] = bs[r][c] * self.w_range[c];
            }
        }
        let mut g = [[0.0f32; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                let mut s = 0.0;
                for c in 0..6 {
                    s += m[i][c] * bs[j][c];
                }
                g[i][j] = s + if i == j { self.alloc_eps } else { 0.0 };
            }
        }
        let rhs_y = [0.0, 0.0, tau_y / self.row_scale[2], 0.0];
        let lam = solve_spd4(g, rhs_y);
        let mut du_y = [0.0f32; 6];
        for c in 0..6 {
            du_y[c] = m[0][c] * lam[0] + m[1][c] * lam[1] + m[2][c] * lam[2] + m[3][c] * lam[3];
        }
        let wing_peak = du_y[0]
            .abs()
            .max(du_y[1].abs())
            .max(du_y[2].abs())
            .max(du_y[3].abs())
            / self.yaw_wing_budget_rad;
        let peak_norm = wing_peak.max(du_y[5].abs() / self.lim6[5]);
        let scale = (1.0 / peak_norm.max(1e-6)).min(1.0);
        tau_y * scale
    }

    fn allocate(
        &self,
        b: &[[f32; 6]; 4],
        y: [f32; 4],
        lo: [f32; 6],
        hi: [f32; 6],
        yaw_abd_only: bool,
    ) -> [f32; 6] {
        let mut bs = [[0.0f32; 6]; 4];
        let mut ys = [0.0f32; 4];
        for r in 0..4 {
            let inv = 1.0 / self.row_scale[r];
            ys[r] = y[r] * inv;
            for c in 0..6 {
                bs[r][c] = b[r][c] * inv;
            }
        }

        if yaw_abd_only {
            let du_ay = clampf(y[2] / b[2][5].max(0.005), lo[5], hi[5]);

            // Priority 1: [pitch (row 1), roll (row 3)] on servos 0..5
            let b_pr = [
                [bs[1][0], bs[1][1], bs[1][2], bs[1][3], bs[1][4]],
                [bs[3][0], bs[3][1], bs[3][2], bs[3][3], bs[3][4]],
            ];
            let y_pr = [ys[1], ys[3]];
            let mut m_pr = [[0.0f32; 5]; 2];
            for r in 0..2 {
                for c in 0..5 {
                    m_pr[r][c] = b_pr[r][c] * self.w_range[c];
                }
            }
            let mut g_pr = [[0.0f32; 2]; 2];
            for i in 0..2 {
                for j in 0..2 {
                    let mut s = 0.0;
                    for c in 0..5 {
                        s += m_pr[i][c] * b_pr[j][c];
                    }
                    g_pr[i][j] = s + if i == j { self.alloc_eps } else { 0.0 };
                }
            }
            let lam_pr = solve_spd2(g_pr, y_pr);
            let mut du_pr = [0.0f32; 5];
            for c in 0..5 {
                let raw = m_pr[0][c] * lam_pr[0] + m_pr[1][c] * lam_pr[1];
                du_pr[c] = clampf(raw, lo[c], hi[c]);
            }

            // Pass 2 saturation redistribution for [pitch, roll]
            let mut res_pr = y_pr;
            for r in 0..2 {
                for c in 0..5 {
                    res_pr[r] -= b_pr[r][c] * du_pr[c];
                }
            }
            let mut b_pr2 = [[0.0f32; 5]; 2];
            let mut m_pr2 = [[0.0f32; 5]; 2];
            for c in 0..5 {
                let free = du_pr[c] > lo[c] + self.alloc_tol && du_pr[c] < hi[c] - self.alloc_tol;
                let mask = if free { 1.0 } else { 0.0 };
                for r in 0..2 {
                    b_pr2[r][c] = b_pr[r][c] * mask;
                    m_pr2[r][c] = b_pr2[r][c] * self.w_range[c];
                }
            }
            let mut g_pr2 = [[0.0f32; 2]; 2];
            for i in 0..2 {
                for j in 0..2 {
                    let mut s = 0.0;
                    for c in 0..5 {
                        s += m_pr2[i][c] * b_pr2[j][c];
                    }
                    g_pr2[i][j] = s + if i == j { self.alloc_eps } else { 0.0 };
                }
            }
            let lam_pr2 = solve_spd2(g_pr2, res_pr);
            for c in 0..5 {
                let d2 = m_pr2[0][c] * lam_pr2[0] + m_pr2[1][c] * lam_pr2[1];
                du_pr[c] += clampf(d2, lo[c] - du_pr[c], hi[c] - du_pr[c]);
            }

            // Priority 2: remaining lift in nullspace of [pitch, roll]
            let b_lpr = [
                [bs[0][0], bs[0][1], bs[0][2], bs[0][3], bs[0][4]],
                b_pr[0],
                b_pr[1],
            ];
            let mut y_l_rem = ys[0];
            for c in 0..5 {
                y_l_rem -= bs[0][c] * du_pr[c];
            }
            let mut m_lpr = [[0.0f32; 5]; 3];
            for r in 0..3 {
                for c in 0..5 {
                    m_lpr[r][c] = b_lpr[r][c] * self.w_range[c];
                }
            }
            let mut g_lpr = [[0.0f32; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    let mut s = 0.0;
                    for c in 0..5 {
                        s += m_lpr[i][c] * b_lpr[j][c];
                    }
                    g_lpr[i][j] = s + if i == j { self.alloc_eps } else { 0.0 };
                }
            }
            let lam_l = solve_spd3(g_lpr, [y_l_rem, 0.0, 0.0]);
            let mut du_l = [0.0f32; 5];
            let mut s_lift = 1.0f32;
            for c in 0..5 {
                du_l[c] = m_lpr[0][c] * lam_l[0] + m_lpr[1][c] * lam_l[1] + m_lpr[2][c] * lam_l[2];
                let hi_rem = (hi[c] - du_pr[c]).max(0.0);
                let lo_rem = (lo[c] - du_pr[c]).min(0.0);
                if du_l[c] > 1e-7 {
                    s_lift = s_lift.min(hi_rem / du_l[c]);
                } else if du_l[c] < -1e-7 {
                    s_lift = s_lift.min(lo_rem / du_l[c]);
                }
            }
            s_lift = clampf(s_lift, 0.0, 1.0);
            return [
                clampf(du_pr[0] + s_lift * du_l[0], lo[0], hi[0]),
                clampf(du_pr[1] + s_lift * du_l[1], lo[1], hi[1]),
                clampf(du_pr[2] + s_lift * du_l[2], lo[2], hi[2]),
                clampf(du_pr[3] + s_lift * du_l[3], lo[3], hi[3]),
                clampf(du_pr[4] + s_lift * du_l[4], lo[4], hi[4]),
                du_ay,
            ];
        }

        // General 4x6 2-pass Cholesky allocator
        let solve6 = |bm: &[[f32; 6]; 4], rhs: [f32; 4]| -> [f32; 6] {
            let mut m = [[0.0f32; 6]; 4];
            for r in 0..4 {
                for c in 0..6 {
                    m[r][c] = bm[r][c] * self.w_range[c];
                }
            }
            let mut g = [[0.0f32; 4]; 4];
            for i in 0..4 {
                for j in 0..4 {
                    let mut s = 0.0;
                    for c in 0..6 {
                        s += m[i][c] * bm[j][c];
                    }
                    g[i][j] = s + if i == j { self.alloc_eps } else { 0.0 };
                }
            }
            let lam = solve_spd4(g, rhs);
            let mut out = [0.0f32; 6];
            for c in 0..6 {
                out[c] = m[0][c] * lam[0] + m[1][c] * lam[1] + m[2][c] * lam[2] + m[3][c] * lam[3];
            }
            out
        };

        let raw1 = solve6(&bs, ys);
        let mut du = [0.0f32; 6];
        for c in 0..6 {
            du[c] = clampf(raw1[c], lo[c], hi[c]);
        }
        let mut res = ys;
        for r in 0..4 {
            for c in 0..6 {
                res[r] -= bs[r][c] * du[c];
            }
            res[r] *= self.pass2_weights[r];
        }
        let mut bs2 = [[0.0f32; 6]; 4];
        for c in 0..6 {
            let free = du[c] > lo[c] + self.alloc_tol && du[c] < hi[c] - self.alloc_tol;
            let mask = if free { 1.0 } else { 0.0 };
            for r in 0..4 {
                bs2[r][c] = bs[r][c] * mask * self.pass2_weights[r];
            }
        }
        let du2 = solve6(&bs2, res);
        for c in 0..6 {
            du[c] += clampf(du2[c], lo[c] - du[c], hi[c] - du[c]);
        }
        du
    }
}
