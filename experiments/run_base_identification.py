"""Offline identification of the ODONATA-M200 trim schedule and control-effectiveness matrices.

Tethered (body-fixed) cycle-averaged evaluations of the 500 Hz UBET plant give, per forward
airspeed on a grid:
  1. the power-optimal level trim: flap frequency, collective and differential wing pitch, and
     the body pitch that zeroes the forward force at level flight (lift = weight),
  2. a glide trim (f = 0 Hz) with minimum drag,
  3. the effectiveness matrix B that maps the six servo commands
     [theta_FL, theta_FR, theta_HL, theta_HR, abd_pitch, abd_yaw] onto
     [lift, forward force, pitch moment, yaw moment, roll moment] about each trim, plus the
     lift / thrust / pitch-moment slopes with flap frequency and with body pitch.

The classical base controller reads these tables at runtime (backend/control/base_model.py).

Outputs:
  experiments/results/trim_schedule.json
  experiments/results/control_effectiveness.json
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Callable, Dict, List, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.aero.config import OdonataConfig, DEG2RAD
from backend.aero.ubet_sim import VectorizedDragonflySim, euler_to_quat_yxz, quat_to_rotmat

OUT_DIR = ROOT / "experiments" / "results"

AIRSPEED_GRID: List[float] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.5]  # m/s
FREQ_CANDIDATES: List[float] = [6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0]  # Hz
GLIDE_AIRSPEED: float = 6.8  # m/s

# Operating-point selection: among the converged candidates of an airspeed, the power-optimal one
# can shut the hindwings down (large fore-hind offset drives their pitch far negative). Prefer the
# lowest-power candidate whose wings keep stroke-amplitude margin on both sides.
FORE_PITCH_MAX_DEG: float = 25.0
HIND_PITCH_MIN_DEG: float = -10.0

# Tethered steps per evaluation: half is warm-up, the rest covers >= 8 stroke cycles even at 6 Hz
FLAP_STEPS: int = 1400
GLIDE_STEPS: int = 600

# Trim unknowns [theta_coll, theta_dp, body_pitch] bounds [rad]
TRIM_LO = np.array([-0.25, -0.30, -0.20])
TRIM_HI = np.array([0.35, 0.30, 1.00])
SCALE = np.array([0.05, 0.05, 0.005])  # residual scales: forces [N], pitch moment [N*m]
CONVERGED = np.array([0.02, 0.02, 0.002])

OUTPUT_NAMES = ["lift_N", "fwd_force_N", "pitch_moment_Nm", "yaw_moment_Nm", "roll_moment_Nm"]
ACTUATOR_NAMES = ["theta_FL", "theta_FR", "theta_HL", "theta_HR", "abd_pitch", "abd_yaw"]


def load_calibrated_config() -> OdonataConfig:
    cfg = OdonataConfig()
    cal_path = OUT_DIR / "calibrated_aero.json"
    if cal_path.exists():
        for k, v in json.loads(cal_path.read_text(encoding="utf-8")).items():
            if hasattr(cfg.aero, k):
                setattr(cfg.aero, k, float(v))
    return cfg


def dphi_schedule_deg(airspeed: np.ndarray) -> np.ndarray:
    """Fore-hind phase shift at each airspeed: counter-stroking hover -> 90 deg cruise."""
    c = np.clip((airspeed - 1.8) / 3.4, 0.0, 1.0)
    return (1.0 - c) * 180.0 + c * 90.0


@torch.no_grad()
def tether_batch(
    cfg: OdonataConfig,
    quat: torch.Tensor,
    wind_base: torch.Tensor,
    f_cmd: torch.Tensor,
    dphi_deg: torch.Tensor,
    theta4: torch.Tensor,
    abd2: torch.Tensor,
    n_steps: int,
    device: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cycle-averaged world force (n,3), body torque (n,3) and aero power (n,) at fixed attitudes.

    The first half of `n_steps` is warm-up. Flapping envs are averaged over whole stroke cycles
    detected from the forewing crank phase; envs at 0 Hz use a plain time average.
    """
    n = quat.shape[0]
    dev = torch.device("cpu" if n <= 128 else device)
    sim = VectorizedDragonflySim(cfg, num_envs=n, dt=0.002, device=dev)
    sim.reset()
    q_dev = quat.to(dev)
    w_dev = wind_base.to(dev)
    th_dev = theta4.to(dev)
    sim.quat[:] = q_dev
    sim.f_act[:] = f_cmd.to(dev)
    sim.psi_h[:] = dphi_deg.to(dev) * DEG2RAD
    sim.theta_act[:] = th_dev
    sim.cmd_delay_buf[:, :, 0:4] = th_dev.unsqueeze(1)
    sim.abd_act[:] = abd2.to(dev)
    sim.set_wind(wind_base=w_dev, snap_feath_filter=True)
    cmd = torch.cat([f_cmd.unsqueeze(1), dphi_deg.unsqueeze(1), theta4, abd2], dim=1).to(dev)

    # Complete-cycle sums (skipping the first partial cycle after half), step counts, and plain time sums
    acc = torch.zeros((n, 7), device=dev)
    csum = torch.zeros((n, 7), device=dev)
    csteps = torch.zeros((n,), device=dev)
    steps_cyc = torch.zeros((n,), device=dev)
    ncyc = torch.zeros((n,), device=dev)
    seen_wrap = torch.zeros((n,), dtype=torch.bool, device=dev)
    tsum = torch.zeros((n, 7), device=dev)
    half, tcnt = n_steps // 2, 0
    prev = sim.psi_f.clone()
    for k in range(n_steps):
        out = sim.step(cmd, free_flight=False, compute_telemetry=False, update_battery=False)
        psi = sim.psi_f
        if k < half:
            prev = psi.clone()
            continue
        vals = torch.cat([out["force_world"], out["torque_body"], sim.last_power.unsqueeze(1)], dim=1)
        wrapped = psi < prev
        if torch.any(wrapped):
            complete = wrapped & seen_wrap
            if torch.any(complete):
                acc[complete] += csum[complete]
                steps_cyc[complete] += csteps[complete]
                ncyc[complete] += 1.0
            seen_wrap |= wrapped
            csum[wrapped] = 0.0
            csteps[wrapped] = 0.0
        csum += vals
        csteps += 1.0
        tsum += vals
        tcnt += 1
        prev = psi.clone()
    mean = torch.where(
        (ncyc >= 3.0).unsqueeze(1), acc / steps_cyc.clamp(min=1.0).unsqueeze(1), tsum / tcnt
    )
    return mean[:, 0:3].cpu().numpy(), mean[:, 3:6].cpu().numpy(), mean[:, 6].cpu().numpy()


def _tether_raw(
    pitch: np.ndarray,
    airspeed: np.ndarray,
    f_hz: np.ndarray,
    theta4: np.ndarray,
    abd2: np.ndarray,
    cfg: OdonataConfig,
    n_steps: int,
    device: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tethered evaluation in an airstream along world -Z (flight direction +Z)."""
    dev = torch.device(device)
    n = pitch.shape[0]
    zero = torch.zeros(n, device=dev)
    quat = euler_to_quat_yxz(torch.tensor(pitch, dtype=torch.float32, device=dev), zero, zero)
    wind = torch.zeros((n, 3), device=dev)
    wind[:, 2] = -torch.tensor(airspeed, dtype=torch.float32, device=dev)
    return tether_batch(
        cfg,
        quat,
        wind,
        torch.tensor(f_hz, dtype=torch.float32, device=dev),
        torch.tensor(dphi_schedule_deg(airspeed), dtype=torch.float32, device=dev),
        torch.tensor(theta4, dtype=torch.float32, device=dev),
        torch.tensor(abd2, dtype=torch.float32, device=dev),
        n_steps,
        device,
    )


def _tether(
    x: np.ndarray,
    airspeed: np.ndarray,
    f_hz: np.ndarray,
    abd2: np.ndarray,
    cfg: OdonataConfig,
    n_steps: int,
    device: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows x = [theta_coll, theta_dp, body_pitch]: forewings get +theta_dp, hindwings -theta_dp."""
    coll, dp = x[:, 0], x[:, 1]
    theta4 = np.stack([coll + dp, coll + dp, coll - dp, coll - dp], axis=1)
    return _tether_raw(x[:, 2], airspeed, f_hz, theta4, abd2, cfg, n_steps, device)


def _trim_residual(
    x: np.ndarray, airspeed: np.ndarray, f_hz: np.ndarray, cfg: OdonataConfig, n_steps: int, device: str
) -> np.ndarray:
    fw, tau, _ = _tether(x, airspeed, f_hz, np.zeros((x.shape[0], 2)), cfg, n_steps, device)
    return np.stack(
        [(fw[:, 1] - cfg.weight) / SCALE[0], fw[:, 2] / SCALE[1], tau[:, 0] / SCALE[2]], axis=1
    )


def _levenberg_marquardt(
    residual_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    x0: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    fd_step: np.ndarray,
    max_iter: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Batched Levenberg-Marquardt: every row of x0 is an independent least-squares problem.

    `residual_fn(x, idx)` evaluates rows `idx` of the candidate set. A row stops moving once its
    scaled residual is below 1 in every component or its damping reaches 1e7.
    """
    m, p = x0.shape
    x, r = x0.copy(), residual_fn(x0, np.arange(m))
    lam = np.full(m, 1e-2)
    eye = np.eye(p)
    for _ in range(max_iter):
        active = (np.max(np.abs(r), axis=1) >= 1.0) & (lam <= 1e7)
        if not np.any(active):
            break
        idx_all = np.nonzero(active)[0]
        xs = [x[idx_all]]
        for j in range(p):
            xp = x[idx_all].copy()
            xp[:, j] += fd_step[j]
            xs.append(xp)
        rs = residual_fn(np.concatenate(xs, axis=0), np.tile(idx_all, p + 1)).reshape(p + 1, idx_all.size, p)
        jac = np.stack([(rs[j + 1] - rs[0]) / fd_step[j] for j in range(p)], axis=2)  # (m, p, p)

        norm = np.linalg.norm(r[idx_all], axis=1)
        pending = np.ones(idx_all.size, dtype=bool)
        for _attempt in range(4):
            loc = np.nonzero(pending)[0]
            if loc.size == 0:
                break
            rows = idx_all[loc]
            jl, rl = jac[loc], r[rows]
            hess = np.einsum("mji,mjk->mik", jl, jl)
            grad = np.einsum("mji,mj->mi", jl, rl)
            hess += lam[rows, None, None] * (np.trace(hess, axis1=1, axis2=2)[:, None, None] + 1e-9) * eye
            step = -np.linalg.solve(hess, grad[..., None])[..., 0]
            cand = np.clip(x[rows] + step, lo, hi)
            rc = residual_fn(cand, rows)
            better = np.linalg.norm(rc, axis=1) < norm[loc]
            x[rows[better]] = cand[better]
            r[rows[better]] = rc[better]
            lam[rows[better]] = np.maximum(lam[rows[better]] / 3.0, 1e-6)
            lam[rows[~better]] *= 6.0
            pending[loc[better]] = False
            pending[loc[lam[rows] > 1e7]] = False
    return x, r


def solve_flapping_trims(cfg: OdonataConfig, device: str, n_steps: int) -> Dict[str, np.ndarray]:
    """Level-flight trims (lift = weight, zero forward force, zero pitch moment) for every (U, f) pair."""
    n_f = len(FREQ_CANDIDATES)
    us = np.repeat(np.array(AIRSPEED_GRID), n_f)
    fs = np.tile(np.array(FREQ_CANDIDATES), len(AIRSPEED_GRID))
    x0 = np.stack(
        [np.full(us.size, 0.05), np.zeros(us.size), np.clip(0.62 - 0.10 * us, 0.08, 0.62)], axis=1
    )
    x, r = _levenberg_marquardt(
        lambda xx, idx: _trim_residual(xx, us[idx], fs[idx], cfg, n_steps, device),
        x0,
        TRIM_LO,
        TRIM_HI,
        np.full(3, 3.0 * DEG2RAD),
        12,
    )
    fw, tau, power = _tether(x, us, fs, np.zeros((us.size, 2)), cfg, n_steps, device)
    return dict(
        airspeed=us, f_hz=fs, x=x, residual=r, lift=fw[:, 1], fwd=fw[:, 2],
        pitch_moment=tau[:, 0], yaw_moment=tau[:, 1], roll_moment=tau[:, 2], power=power,
    )


def _balanced(p: Dict[str, object]) -> bool:
    fore = float(p["theta_coll"]) + float(p["theta_dp"])
    hind = float(p["theta_coll"]) - float(p["theta_dp"])
    return (fore <= FORE_PITCH_MAX_DEG * DEG2RAD) and (hind >= HIND_PITCH_MIN_DEG * DEG2RAD)


def select_trims(tr: Dict[str, np.ndarray], cfg: OdonataConfig) -> List[Dict[str, object]]:
    """Per airspeed: the converged, wing-balanced candidate with the lowest cycle-averaged aero power.

    Falls back to the lowest-power converged candidate when no candidate is wing-balanced.
    """
    sel: List[Dict[str, object]] = []
    for u in AIRSPEED_GRID:
        idx = np.nonzero(np.isclose(tr["airspeed"], u))[0]
        ok = idx[
            (np.abs(tr["lift"][idx] - cfg.weight) < CONVERGED[0])
            & (np.abs(tr["fwd"][idx]) < CONVERGED[1])
            & (np.abs(tr["pitch_moment"][idx]) < CONVERGED[2])
            & (np.max(np.abs(tr["residual"][idx]), axis=1) < 1.0)
        ]

        def entry(k: int) -> Dict[str, object]:
            return dict(
                airspeed=float(u),
                f_hz=float(tr["f_hz"][k]),
                theta_coll=float(tr["x"][k, 0]),
                theta_dp=float(tr["x"][k, 1]),
                pitch=float(tr["x"][k, 2]),
                dphi_deg=float(dphi_schedule_deg(np.array([u]))[0]),
                lift=float(tr["lift"][k]),
                fwd_force=float(tr["fwd"][k]),
                pitch_moment=float(tr["pitch_moment"][k]),
                yaw_moment=float(tr["yaw_moment"][k]),
                roll_moment=float(tr["roll_moment"][k]),
                power=float(tr["power"][k]),
                n_converged_candidates=int(ok.size),
            )

        entries = [entry(k) for k in ok]
        if not entries:
            k = int(idx[np.argmin(tr["power"][idx])])
            e = entry(k)
            e["n_converged_candidates"] = 0
            e["wing_balanced"] = False
            sel.append(e)
            continue
        pool = [e for e in entries if _balanced(e)] or entries
        best = min(pool, key=lambda e: e["power"])
        best["wing_balanced"] = bool(_balanced(best))
        sel.append(best)
    return sel


def solve_glide_trim(cfg: OdonataConfig, device: str, n_steps: int) -> Dict[str, float]:
    """Glide trim at f = 0 Hz: lift = weight and zero pitch moment; body pitch scanned for minimum drag."""
    pitches = np.arange(0.03, 0.32, 0.02)
    m = pitches.size
    us, fs = np.full(m, GLIDE_AIRSPEED), np.zeros(m)

    def residual(x2: np.ndarray, idx: np.ndarray) -> np.ndarray:
        xx = np.concatenate([x2, pitches[idx][:, None]], axis=1)
        fw, tau, _ = _tether(xx, us[idx], fs[idx], np.zeros((idx.size, 2)), cfg, n_steps, device)
        return np.stack([(fw[:, 1] - cfg.weight) / SCALE[0], tau[:, 0] / SCALE[2]], axis=1)

    x0 = np.stack([np.full(m, 0.06), np.zeros(m)], axis=1)
    x2, _ = _levenberg_marquardt(residual, x0, TRIM_LO[:2], TRIM_HI[:2], np.full(2, 3.0 * DEG2RAD), 10)
    xx = np.concatenate([x2, pitches[:, None]], axis=1)
    fw, tau, power = _tether(xx, us, fs, np.zeros((m, 2)), cfg, n_steps, device)
    best = int(np.argmin(np.abs(fw[:, 2])))
    return dict(
        airspeed=float(GLIDE_AIRSPEED),
        f_hz=0.0,
        theta_coll=float(x2[best, 0]),
        theta_dp=float(x2[best, 1]),
        pitch=float(pitches[best]),
        dphi_deg=float(dphi_schedule_deg(np.array([GLIDE_AIRSPEED]))[0]),
        lift=float(fw[best, 1]),
        fwd_force=float(fw[best, 2]),
        pitch_moment=float(tau[best, 0]),
        power=float(power[best]),
    )


def identify_effectiveness(
    cfg: OdonataConfig, points: List[Dict[str, object]], device: str, n_steps: int
) -> List[Dict[str, object]]:
    """Central-difference effectiveness about each trim point.

    Per point: B (5 outputs x 6 servos); the [lift, thrust, pitch-moment] slope with flap
    frequency (flapping points only); the [lift, forward-force, pitch-moment] slope with body pitch.
    """
    d_servo, d_abd, d_f, d_pitch = 5.0 * DEG2RAD, 10.0 * DEG2RAD, 0.5, 3.0 * DEG2RAD
    kinds: List[str] = []
    ks: List[int] = []
    signs: List[float] = []
    pitches: List[float] = []
    fs: List[float] = []
    theta4: List[List[float]] = []
    abd2: List[List[float]] = []
    pidx: List[int] = []
    for i, pt in enumerate(points):
        coll, dp = float(pt["theta_coll"]), float(pt["theta_dp"])
        th0 = [coll + dp, coll + dp, coll - dp, coll - dp]
        specs: List[Tuple[str, int, float, float, float, List[float], List[float]]] = [
            ("base", 0, 0.0, float(pt["pitch"]), float(pt["f_hz"]), th0, [0.0, 0.0])
        ]
        for k in range(4):
            for s in (-1.0, 1.0):
                th = list(th0)
                th[k] += s * d_servo
                specs.append(("theta", k, s, float(pt["pitch"]), float(pt["f_hz"]), th, [0.0, 0.0]))
        for k in range(2):
            for s in (-1.0, 1.0):
                ab = [0.0, 0.0]
                ab[k] = s * d_abd
                specs.append(("abd", k, s, float(pt["pitch"]), float(pt["f_hz"]), th0, ab))
        if float(pt["f_hz"]) > 0.0:
            for s in (-1.0, 1.0):
                specs.append(("f", 0, s, float(pt["pitch"]), float(pt["f_hz"]) + s * d_f, th0, [0.0, 0.0]))
        for s in (-1.0, 1.0):
            specs.append(("pitch", 0, s, float(pt["pitch"]) + s * d_pitch, float(pt["f_hz"]), th0, [0.0, 0.0]))
        for kind, k, s, p, f, th, ab in specs:
            kinds.append(kind)
            ks.append(k)
            signs.append(s)
            pitches.append(p)
            fs.append(f)
            theta4.append(th)
            abd2.append(ab)
            pidx.append(i)

    kinds_a, ks_a, signs_a, pidx_a = np.array(kinds), np.array(ks), np.array(signs), np.array(pidx)
    pitches_a, fs_a = np.array(pitches), np.array(fs)
    us = np.array([float(points[i]["airspeed"]) for i in pidx_a])
    fw, tau, power = _tether_raw(
        pitches_a, us, fs_a, np.array(theta4), np.array(abd2), cfg, n_steps, device
    )
    y = np.concatenate([fw[:, 1:3], tau], axis=1)  # (n, 5): lift, fwd force, tau_x, tau_y, tau_z
    deltas = {"theta": d_servo, "abd": d_abd, "f": d_f, "pitch": d_pitch}

    results: List[Dict[str, object]] = []
    for i in range(len(points)):
        mask = pidx_a == i

        def val(kind: str, k: int, s: float, mask: np.ndarray = mask) -> np.ndarray:
            sel = mask & (kinds_a == kind) & (ks_a == k) & (signs_a == s)
            return y[np.nonzero(sel)[0][0]]

        def deriv(kind: str, k: int) -> np.ndarray:
            return (val(kind, k, 1.0) - val(kind, k, -1.0)) / (2.0 * deltas[kind])

        mat = np.zeros((5, 6))
        for k in range(4):
            mat[:, k] = deriv("theta", k)
        for k in range(2):
            mat[:, 4 + k] = deriv("abd", k)
        dpitch = deriv("pitch", 0)
        rec: Dict[str, object] = dict(
            B=mat,
            y0=val("base", 0, 0.0),
            power=float(power[np.nonzero(mask & (kinds_a == "base"))[0][0]]),
            dLift_dpitch=float(dpitch[0]),
            dFwd_dpitch=float(dpitch[1]),
            dPitchMoment_dpitch=float(dpitch[2]),
        )
        if float(points[i]["f_hz"]) > 0.0:
            df = deriv("f", 0)
            rec.update(dLift_df=float(df[0]), dThrust_df=float(df[1]), dPitchMoment_df=float(df[2]))
        results.append(rec)
    return results


def _r(v: float, nd: int = 6) -> float:
    return round(float(v), nd)


GRID_KEYS = ("airspeed", "f_hz", "x", "residual", "lift", "fwd", "pitch_moment", "yaw_moment", "roll_moment", "power")
GLIDE_KEYS = ("airspeed", "f_hz", "theta_coll", "theta_dp", "pitch", "dphi_deg", "lift", "fwd_force", "pitch_moment", "power")


def solve_trims(
    cfg: OdonataConfig, device: str, n_flap: int, n_glide: int
) -> Tuple[Dict[str, np.ndarray], Dict[str, float], float, bool]:
    """Level-flight and glide trims; the ten-minute tethered solve is cached in the system temp dir.

    The tethered plant is deterministic, so the cache is exact for the same aero parameters, grids,
    bounds and step counts. Returns (grid, glide, seconds, from_cache).
    """
    ubet_sha = hashlib.sha256((ROOT / "backend" / "aero" / "ubet_sim.py").read_bytes()).hexdigest()[:16]
    cfg_sha = hashlib.sha256((ROOT / "backend" / "aero" / "config.py").read_bytes()).hexdigest()[:16]
    key = hashlib.sha1(
        json.dumps(
            {"ubet_sha": ubet_sha, "cfg_sha": cfg_sha, "aero": asdict(cfg.aero), "mass": cfg.mass,
             "u": AIRSPEED_GRID, "f": FREQ_CANDIDATES, "n": [n_flap, n_glide],
             "lo": TRIM_LO.tolist(), "hi": TRIM_HI.tolist()},
            sort_keys=True,
        ).encode()
    ).hexdigest()[:12]
    cache = Path(tempfile.gettempdir()) / f"odonata_base_trims_{key}.npz"
    if cache.exists():
        d = np.load(cache)
        return {k: d["grid_" + k] for k in GRID_KEYS}, {k: float(d["glide_" + k]) for k in GLIDE_KEYS}, 0.0, True
    t0 = time.perf_counter()
    grid = solve_flapping_trims(cfg, device, n_flap)
    glide = solve_glide_trim(cfg, device, n_glide)
    np.savez(
        cache,
        **{"grid_" + k: np.asarray(grid[k]) for k in GRID_KEYS},
        **{"glide_" + k: np.asarray(float(glide[k])) for k in GLIDE_KEYS},
    )
    return grid, glide, time.perf_counter() - t0, False


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = load_calibrated_config()
    print(f"=== ODONATA-M200 Base Identification on {device.upper()} ===")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    n_flap, n_glide = FLAP_STEPS, GLIDE_STEPS

    t0 = time.perf_counter()
    grid, glide, t_trims, from_cache = solve_trims(cfg, device, n_flap, n_glide)
    flapping = select_trims(grid, cfg)
    n_u, n_f = len(AIRSPEED_GRID), len(FREQ_CANDIDATES)
    conv_grid = (np.max(np.abs(grid["residual"]), axis=1) < 1.0).astype(int).reshape(n_u, n_f)
    print(f"\n[1/3] Trims ({t_trims:.1f}s{', cached' if from_cache else ''})   W = {cfg.weight:.3f} N")
    print("   selected operating point per airspeed: lowest power among converged, wing-balanced candidates")
    print("   U(m/s)   f(Hz)  coll(deg)  dp(deg)  fore(deg) hind(deg)  pitch(deg)  dphi(deg)  lift(N)  fwd(N)  pitch(Nm)  power(W)  conv  balanced")
    for p in flapping:
        print(
            f"   {p['airspeed']:5.2f}   {p['f_hz']:5.1f}   {p['theta_coll'] / DEG2RAD:+7.2f}  {p['theta_dp'] / DEG2RAD:+6.2f}"
            f"   {(p['theta_coll'] + p['theta_dp']) / DEG2RAD:+7.2f}  {(p['theta_coll'] - p['theta_dp']) / DEG2RAD:+7.2f}"
            f"     {p['pitch'] / DEG2RAD:6.2f}     {p['dphi_deg']:5.0f}    {p['lift']:6.3f}  {p['fwd_force']:+6.3f}"
            f"   {p['pitch_moment']:+8.5f}   {p['power']:6.2f}    {p['n_converged_candidates']}     {p['wing_balanced']}"
        )
    print("\n   Converged (U, f) cells and trim pitch [deg]; '.' = no level trim exists")
    print("     U\\f  " + "".join(f"{f:7.1f}" for f in FREQ_CANDIDATES))
    for i_u, u in enumerate(AIRSPEED_GRID):
        cells = "".join(
            f"{grid['x'][i_u * n_f + i_f, 2] / DEG2RAD:7.1f}" if conv_grid[i_u, i_f] else "      ."
            for i_f in range(n_f)
        )
        print(f"   {u:6.2f}  " + cells)

    print("\n[2/3] Glide trim")
    print(
        f"   U = {glide['airspeed']:.1f} m/s, f = 0 Hz, coll = {glide['theta_coll'] / DEG2RAD:+.2f} deg,"
        f" dp = {glide['theta_dp'] / DEG2RAD:+.2f} deg, pitch = {glide['pitch'] / DEG2RAD:.2f} deg,"
        f" lift = {glide['lift']:.3f} N, drag = {abs(glide['fwd_force']):.3f} N,"
        f" pitch moment = {glide['pitch_moment']:+.5f} Nm"
    )

    t2 = time.perf_counter()
    # Effectiveness at every converged (U, f) cell (plus glide), so the controller can interpolate it
    # over the same (airspeed, frequency) grid as the trim
    cells: List[Dict[str, object]] = []
    cell_idx: List[Tuple[int, int]] = []
    for i_u in range(n_u):
        for i_f in range(n_f):
            if conv_grid[i_u, i_f]:
                k = i_u * n_f + i_f
                cells.append(
                    dict(airspeed=AIRSPEED_GRID[i_u], f_hz=FREQ_CANDIDATES[i_f],
                         theta_coll=grid["x"][k, 0], theta_dp=grid["x"][k, 1], pitch=grid["x"][k, 2])
                )
                cell_idx.append((i_u, i_f))
    eff = identify_effectiveness(cfg, cells + [glide], device, n_flap)
    glide_eff = eff[-1]
    B_grid = np.zeros((n_u, n_f, 5, 6))
    y0_grid = np.zeros((n_u, n_f, 5))
    slope_keys = ["dLift_dpitch", "dFwd_dpitch", "dPitchMoment_dpitch"]
    flap_keys = ["dLift_df", "dThrust_df", "dPitchMoment_df"] + slope_keys
    slope_grid = {k: np.zeros((n_u, n_f)) for k in flap_keys}
    for (i_u, i_f), e in zip(cell_idx, eff):
        B_grid[i_u, i_f] = e["B"]
        y0_grid[i_u, i_f] = e["y0"]
        for k in flap_keys:
            slope_grid[k][i_u, i_f] = e[k]
    print(f"\n[3/3] Effectiveness at {len(cells)} converged cells + glide ({time.perf_counter() - t2:.1f}s)")

    def grid_of(col: int, nd: int) -> List[List[float]]:
        return [[_r(v, nd) for v in grid["x"][i_u * n_f:(i_u + 1) * n_f, col]] for i_u in range(n_u)]

    trim_json = {
        "source": "experiments/run_base_identification.py",
        "mass_kg": _r(cfg.mass),
        "weight_N": _r(cfg.weight, 4),
        "airspeed_grid_mps": AIRSPEED_GRID,
        "dphi_schedule": {"hover_deg": 180.0, "cruise_deg": 90.0, "blend_start_mps": 1.8, "blend_end_mps": 5.2},
        "flapping_grid": {
            "airspeed_mps": AIRSPEED_GRID,
            "f_hz": FREQ_CANDIDATES,
            "theta_coll_rad": grid_of(0, 6),
            "theta_dp_rad": grid_of(1, 6),
            "pitch_rad": grid_of(2, 6),
            "power_W": [[_r(v, 4) for v in grid["power"][i_u * n_f:(i_u + 1) * n_f]] for i_u in range(n_u)],
            "converged": [[int(v) for v in row] for row in conv_grid],
        },
        "flapping": {
            "f_hz": [_r(p["f_hz"], 3) for p in flapping],
            "theta_coll_rad": [_r(p["theta_coll"]) for p in flapping],
            "theta_dp_rad": [_r(p["theta_dp"]) for p in flapping],
            "pitch_rad": [_r(p["pitch"]) for p in flapping],
            "dphi_deg": [_r(p["dphi_deg"], 2) for p in flapping],
            "power_W": [_r(p["power"], 4) for p in flapping],
            "lift_N": [_r(p["lift"], 5) for p in flapping],
            "fwd_force_N": [_r(p["fwd_force"], 5) for p in flapping],
            "pitch_moment_Nm": [_r(p["pitch_moment"], 6) for p in flapping],
            "yaw_moment_Nm": [_r(p["yaw_moment"], 6) for p in flapping],
            "roll_moment_Nm": [_r(p["roll_moment"], 6) for p in flapping],
            "n_converged_candidates": [int(p["n_converged_candidates"]) for p in flapping],
            "wing_balanced": [bool(p["wing_balanced"]) for p in flapping],
            "selection_rule": "lowest power among converged candidates with fore pitch <= %.0f deg and hind pitch >= %.0f deg"
            % (FORE_PITCH_MAX_DEG, HIND_PITCH_MIN_DEG),
        },
        "glide": {k: _r(v, 6) if isinstance(v, float) else v for k, v in glide.items()},
    }
    (OUT_DIR / "trim_schedule.json").write_text(json.dumps(trim_json, indent=2), encoding="utf-8")

    eff_json = {
        "source": "experiments/run_base_identification.py",
        "outputs": OUTPUT_NAMES,
        "actuators": ACTUATOR_NAMES,
        "airspeed_grid_mps": AIRSPEED_GRID,
        "f_hz": FREQ_CANDIDATES,
        "converged": [[int(v) for v in row] for row in conv_grid],
        "B_flapping_grid": [[[[_r(v) for v in row] for row in cell] for cell in row_u] for row_u in B_grid],
        "B_glide": [[_r(v) for v in row] for row in glide_eff["B"]],
        "flapping_grid": {k: [[_r(v, 5) for v in row] for row in slope_grid[k]] for k in flap_keys},
        "glide": {k: _r(glide_eff[k], 5) for k in slope_keys},
        "trim_outputs_grid": [[[_r(v, 6) for v in cell] for cell in row_u] for row_u in y0_grid],
        "trim_outputs_glide": [_r(v, 6) for v in glide_eff["y0"]],
        # Selected operating points (reference for tables / figures)
        "B_flapping": [[[_r(v) for v in row] for row in B_grid[i_u, FREQ_CANDIDATES.index(p["f_hz"])]] for i_u, p in enumerate(flapping)],
        "flapping": {k: [_r(slope_grid[k][i_u, FREQ_CANDIDATES.index(p["f_hz"])], 5) for i_u, p in enumerate(flapping)] for k in flap_keys},
    }
    (OUT_DIR / "control_effectiveness.json").write_text(json.dumps(eff_json, indent=2), encoding="utf-8")

    # Tables are on disk before the verbose report, so a reporting problem cannot lose the solve
    print("\n   rows: lift(N) fwd(N) pitch(Nm) yaw(Nm) roll(Nm) per rad of [theta_FL theta_FR theta_HL theta_HR abd_pitch abd_yaw]")
    for i_u, p in enumerate(flapping):
        i_f = FREQ_CANDIDATES.index(p["f_hz"])
        print(f"   U = {p['airspeed']:.1f} m/s, f = {p['f_hz']:.0f} Hz")
        for name, row in zip(OUTPUT_NAMES, B_grid[i_u, i_f]):
            print(f"      {name:16s} " + " ".join(f"{v:+8.4f}" for v in row))
        print("      slopes: " + "   ".join(f"{k}={slope_grid[k][i_u, i_f]:+.4f}" for k in flap_keys))
    print("   glide")
    for name, row in zip(OUTPUT_NAMES, glide_eff["B"]):
        print(f"      {name:16s} " + " ".join(f"{v:+8.4f}" for v in row))
    print("      slopes: " + "   ".join(f"{k}={glide_eff[k]:+.4f}" for k in slope_keys))

    print(f"\nSaved {OUT_DIR / 'trim_schedule.json'} and {OUT_DIR / 'control_effectiveness.json'}")
    print(f"Total {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
