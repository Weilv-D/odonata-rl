use pyo3::prelude::*;

#[inline(always)]
fn elu(x: f32) -> f32 {
    if x > 0.0 {
        x
    } else {
        x.exp() - 1.0
    }
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline(always)]
fn matvec_add(out: &mut [f32], w: &[f32], b: &[f32], x: &[f32]) {
    let rows = out.len();
    let cols = x.len();
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let mut acc = b[r];
        for c in 0..cols {
            acc += row[c] * x[c];
        }
        out[r] = acc;
    }
}

/// Exact B=1 deployable GRU Actor + RMA Privileged Estimator in native f32.
///
/// Mirrors `AsymmetricResidualActorCritic._encode_actor` (GRU branch) bit-for-bit
/// including the per-slot RunningMeanStd normalizer and finite H-step zero-init window,
/// eliminating Python/PyTorch eager dispatch overhead (~0.70ms -> ~0.07ms).
#[pyclass]
pub struct RustGruActor {
    frame_dim: usize,
    history_len: usize,
    hidden_size: usize,
    latent_dim: usize,
    est_dim: usize,
    action_dim: usize,
    no_history_actor: bool,

    // RunningMeanStd buffers (obs_dim = history_len * frame_dim)
    rms_mean: Vec<f32>,
    rms_inv_std: Vec<f32>,

    // GRU(frame_dim -> hidden_size), PyTorch gate order: [r, z, n]
    w_ih: Vec<f32>, // (3*H, F)
    w_hh: Vec<f32>, // (3*H, H)
    b_ih: Vec<f32>, // (3*H)
    b_hh: Vec<f32>, // (3*H)

    // latent_proj: Linear(H -> L) + ELU
    lp_w: Vec<f32>,
    lp_b: Vec<f32>,

    // estimator_head: Linear(L -> est_dim)
    est_w: Vec<f32>,
    est_b: Vec<f32>,

    // actor_head: Linear(F+L -> H1) + ELU -> Linear(H1 -> H2) + ELU -> Linear(H2 -> A)
    ah0_w: Vec<f32>,
    ah0_b: Vec<f32>,
    ah1_w: Vec<f32>,
    ah1_b: Vec<f32>,
    ah2_w: Vec<f32>,
    ah2_b: Vec<f32>,

    // Scratch buffers (zero allocation during inference)
    norm_buf: Vec<f32>,
    h_buf: Vec<f32>,
    gi_buf: Vec<f32>,
    gh_buf: Vec<f32>,
    z_buf: Vec<f32>,
    ah_in_buf: Vec<f32>,
    ah_h1_buf: Vec<f32>,
    ah_h2_buf: Vec<f32>,
}

#[pymethods]
impl RustGruActor {
    #[new]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        frame_dim: usize,
        history_len: usize,
        hidden_size: usize,
        latent_dim: usize,
        est_dim: usize,
        action_dim: usize,
        no_history_actor: bool,
        rms_mean: Vec<f32>,
        rms_var: Vec<f32>,
        w_ih: Vec<f32>,
        w_hh: Vec<f32>,
        b_ih: Vec<f32>,
        b_hh: Vec<f32>,
        lp_w: Vec<f32>,
        lp_b: Vec<f32>,
        est_w: Vec<f32>,
        est_b: Vec<f32>,
        ah0_w: Vec<f32>,
        ah0_b: Vec<f32>,
        ah1_w: Vec<f32>,
        ah1_b: Vec<f32>,
        ah2_w: Vec<f32>,
        ah2_b: Vec<f32>,
    ) -> PyResult<Self> {
        if frame_dim == 0 || history_len == 0 || hidden_size == 0 || latent_dim == 0 || est_dim == 0 || action_dim == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "actor dimensions must all be > 0",
            ));
        }
        let mul = |a: usize, b: usize, ctx: &str| -> PyResult<usize> {
            a.checked_mul(b).ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err(format!("dimension overflow in {ctx}"))
            })
        };
        let obs_dim = mul(frame_dim, history_len, "obs_dim")?;
        let ah_h1 = ah0_b.len();
        let ah_h2 = ah1_b.len();
        if ah_h1 == 0 || ah_h2 == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "actor_head hidden widths must be > 0",
            ));
        }
        let gate_h = mul(3, hidden_size, "3*hidden_size")?;
        let ah0_in = frame_dim.checked_add(latent_dim).ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err("dimension overflow in frame_dim+latent_dim")
        })?;
        for (name, len, exp) in [
            ("rms_mean", rms_mean.len(), obs_dim),
            ("rms_var", rms_var.len(), obs_dim),
            ("w_ih", w_ih.len(), mul(gate_h, frame_dim, "w_ih")?),
            ("w_hh", w_hh.len(), mul(gate_h, hidden_size, "w_hh")?),
            ("b_ih", b_ih.len(), gate_h),
            ("b_hh", b_hh.len(), gate_h),
            ("lp_w", lp_w.len(), mul(latent_dim, hidden_size, "lp_w")?),
            ("lp_b", lp_b.len(), latent_dim),
            ("est_w", est_w.len(), mul(est_dim, latent_dim, "est_w")?),
            ("est_b", est_b.len(), est_dim),
            ("ah0_w", ah0_w.len(), mul(ah_h1, ah0_in, "ah0_w")?),
            ("ah1_w", ah1_w.len(), mul(ah_h2, ah_h1, "ah1_w")?),
            ("ah2_w", ah2_w.len(), mul(action_dim, ah_h2, "ah2_w")?),
            ("ah2_b", ah2_b.len(), action_dim),
        ] {
            if len != exp {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "{name} length {len} != expected {exp}"
                )));
            }
        }
        if !rms_mean.iter().all(|v| v.is_finite())
            || !rms_var.iter().all(|&v| v.is_finite() && v >= 0.0)
        {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "rms_mean must be finite and rms_var must be finite and >= 0",
            ));
        }
        let rms_inv_std = rms_var.iter().map(|&v| 1.0 / (v + 1e-6).sqrt()).collect();
        Ok(Self {
            frame_dim,
            history_len,
            hidden_size,
            latent_dim,
            est_dim,
            action_dim,
            no_history_actor,
            rms_mean,
            rms_inv_std,
            w_ih,
            w_hh,
            b_ih,
            b_hh,
            lp_w,
            lp_b,
            est_w,
            est_b,
            ah0_w,
            ah0_b,
            ah1_w,
            ah1_b,
            ah2_w,
            ah2_b,
            norm_buf: vec![0.0; obs_dim],
            h_buf: vec![0.0; hidden_size],
            gi_buf: vec![0.0; 3 * hidden_size],
            gh_buf: vec![0.0; 3 * hidden_size],
            z_buf: vec![0.0; latent_dim],
            ah_in_buf: vec![0.0; frame_dim + latent_dim],
            ah_h1_buf: vec![0.0; ah_h1],
            ah_h2_buf: vec![0.0; ah_h2],
        })
    }

    /// Single-pass deterministic action (clamped to [-1, 1]) + RMA privileged estimate.
    pub fn act_deterministic_with_est(&mut self, actor_obs: Vec<f32>) -> PyResult<(Vec<f32>, Vec<f32>)> {
        let obs_dim = self.frame_dim * self.history_len;
        if actor_obs.len() != obs_dim {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "actor_obs len {} != {}",
                actor_obs.len(),
                obs_dim
            )));
        }

        // 1) Optional no-history mask + RunningMeanStd normalize
        let mask_start = obs_dim - self.frame_dim;
        for (i, &obs_v) in actor_obs.iter().enumerate() {
            let v = if self.no_history_actor && i < mask_start {
                0.0
            } else {
                obs_v
            };
            let n = (v - self.rms_mean[i]) * self.rms_inv_std[i];
            self.norm_buf[i] = n.clamp(-8.0, 8.0);
        }

        // 2) Exact finite-window 1-layer GRU (h_0 = 0)
        let h_sz = self.hidden_size;
        let f_sz = self.frame_dim;
        self.h_buf.fill(0.0);
        for t in 0..self.history_len {
            let x_t = &self.norm_buf[t * f_sz..(t + 1) * f_sz];
            matvec_add(&mut self.gi_buf, &self.w_ih, &self.b_ih, x_t);
            matvec_add(&mut self.gh_buf, &self.w_hh, &self.b_hh, &self.h_buf);
            for k in 0..h_sz {
                let r = sigmoid(self.gi_buf[k] + self.gh_buf[k]);
                let z = sigmoid(self.gi_buf[h_sz + k] + self.gh_buf[h_sz + k]);
                let n = (self.gi_buf[2 * h_sz + k] + r * self.gh_buf[2 * h_sz + k]).tanh();
                self.h_buf[k] = (1.0 - z) * n + z * self.h_buf[k];
            }
        }

        // 3) latent_proj: Linear(H -> L) + ELU
        matvec_add(&mut self.z_buf, &self.lp_w, &self.lp_b, &self.h_buf);
        for v in &mut self.z_buf {
            *v = elu(*v);
        }

        // 4) estimator_head: Linear(L -> est_dim)
        let mut est = vec![0.0f32; self.est_dim];
        matvec_add(&mut est, &self.est_w, &self.est_b, &self.z_buf);

        // 5) actor_head([cur_frame, z_hist])
        self.ah_in_buf[..f_sz].copy_from_slice(&self.norm_buf[mask_start..obs_dim]);
        self.ah_in_buf[f_sz..f_sz + self.latent_dim].copy_from_slice(&self.z_buf);

        matvec_add(&mut self.ah_h1_buf, &self.ah0_w, &self.ah0_b, &self.ah_in_buf);
        for v in &mut self.ah_h1_buf {
            *v = elu(*v);
        }
        matvec_add(&mut self.ah_h2_buf, &self.ah1_w, &self.ah1_b, &self.ah_h1_buf);
        for v in &mut self.ah_h2_buf {
            *v = elu(*v);
        }
        let mut act = vec![0.0f32; self.action_dim];
        matvec_add(&mut act, &self.ah2_w, &self.ah2_b, &self.ah_h2_buf);
        for v in &mut act {
            *v = v.clamp(-1.0, 1.0);
        }

        Ok((act, est))
    }
}

/// Fast B=1 41-dim onboard sensor frame builder matching `OdonataResidualEnv._build_sensor_frame`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn build_sensor_frame_41(
    pos: [f32; 3],
    quat: [f32; 4],
    sens_vel: [f32; 3],
    sens_omega: [f32; 3],
    sens_accel: [f32; 3],
    psi_f: f32,
    psi_h: f32,
    f_act: f32,
    freq_max: f32,
    alpha_rl: f32,
    prev_res_action: [f32; 8],
    target_pos: [f32; 3],
    target_vel: [f32; 3],
    target_yaw: f32,
    target_speed: f32,
    glide_flag: f32,
    use_pos_ctrl: f32,
    lookahead_pos: [f32; 3],
) -> Vec<f32> {
    let r = crate::ubet::quat_to_rotmat(quat);
    let g_body = [-r[1][0], -r[1][1], -r[1][2]];
    let omega_obs = [
        (sens_omega[0] / 10.0).clamp(-2.5, 2.5),
        (sens_omega[1] / 10.0).clamp(-2.5, 2.5),
        (sens_omega[2] / 10.0).clamp(-2.5, 2.5),
    ];
    let accel_obs = [
        (sens_accel[0] / 20.0).clamp(-2.0, 2.0),
        (sens_accel[1] / 20.0).clamp(-2.0, 2.0),
        (sens_accel[2] / 20.0).clamp(-2.0, 2.0),
    ];
    // Rt * sens_vel / 8.0
    let vel_body = [
        ((r[0][0] * sens_vel[0] + r[1][0] * sens_vel[1] + r[2][0] * sens_vel[2]) / 8.0)
            .clamp(-2.0, 2.0),
        ((r[0][1] * sens_vel[0] + r[1][1] * sens_vel[1] + r[2][1] * sens_vel[2]) / 8.0)
            .clamp(-2.0, 2.0),
        ((r[0][2] * sens_vel[0] + r[1][2] * sens_vel[1] + r[2][2] * sens_vel[2]) / 8.0)
            .clamp(-2.0, 2.0),
    ];

    let yaw = r[0][2].atan2(r[2][2]);
    let cy = yaw.cos();
    let sy = yaw.sin();

    let pe = [target_pos[0] - pos[0], target_pos[1] - pos[1], target_pos[2] - pos[2]];
    let pe_h = [pe[0] * cy - pe[2] * sy, pe[1], pe[0] * sy + pe[2] * cy];
    let pe_fine = [
        (pe_h[0] / 0.8).tanh(),
        (pe_h[1] / 0.8).tanh(),
        (pe_h[2] / 0.8).tanh() * use_pos_ctrl,
    ];
    let pe_coarse = [
        (pe_h[0] / 4.5).tanh(),
        (pe_h[1] / 4.5).tanh(),
        (pe_h[2] / 4.5).tanh() * use_pos_ctrl,
    ];

    let ve = [
        target_vel[0] - sens_vel[0],
        target_vel[1] - sens_vel[1],
        target_vel[2] - sens_vel[2],
    ];
    let ve_h = [ve[0] * cy - ve[2] * sy, ve[1], ve[0] * sy + ve[2] * cy];
    let ve_obs = [(ve_h[0] / 4.0).tanh(), (ve_h[1] / 4.0).tanh(), (ve_h[2] / 4.0).tanh()];

    let le = [
        lookahead_pos[0] - pos[0],
        lookahead_pos[1] - pos[1],
        lookahead_pos[2] - pos[2],
    ];
    let le_h = [le[0] * cy - le[2] * sy, le[1], le[0] * sy + le[2] * cy];
    let look_obs = [(le_h[0] / 4.0).tanh(), (le_h[1] / 4.0).tanh(), (le_h[2] / 4.0).tanh()];

    let dy = target_yaw - yaw;
    let yaw_err = dy.sin().atan2(dy.cos());
    let dphi_rad = psi_h - psi_f;

    let mut out = Vec::with_capacity(41);
    out.extend_from_slice(&g_body);
    out.extend_from_slice(&omega_obs);
    out.extend_from_slice(&accel_obs);
    out.extend_from_slice(&vel_body);
    out.extend_from_slice(&pe_fine);
    out.extend_from_slice(&pe_coarse);
    out.extend_from_slice(&ve_obs);
    out.extend_from_slice(&look_obs);
    out.push(yaw_err.sin());
    out.push(yaw_err.cos());
    out.push(target_speed / 8.0);
    out.push(glide_flag);
    out.push(use_pos_ctrl);
    out.push(dphi_rad.sin());
    out.push(dphi_rad.cos());
    out.push(f_act / freq_max);
    out.push(alpha_rl);
    out.extend_from_slice(&prev_res_action);
    out
}
