"""Identified plant model of ODONATA-M200 used by the classical base controller.

Loads the tethered-identification tables written by experiments/run_base_identification.py:

  experiments/results/trim_schedule.json
      level-flight trim grid over (airspeed, flap frequency): wing collective, fore-hind pitch
      offset and the body pitch that zeroes the forward force; the selected operating point per
      airspeed (lowest power among the wing-balanced converged candidates); the minimum-drag glide trim
  experiments/results/control_effectiveness.json
      B (5 outputs x 6 servos), the lift / thrust / pitch-moment slopes with frequency and body
      pitch, and the forces and moments at the trim point, on the same (airspeed, frequency) grid;
      the same quantities for glide

Outputs are ordered [lift, forward force, pitch moment, yaw moment, roll moment] and servos
[theta_FL, theta_FR, theta_HL, theta_HR, abd_pitch, abd_yaw]. Every lookup is a batched tensor
operation: piecewise-linear in airspeed, bilinear in (airspeed, frequency), flat outside the grid.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch

from backend.aero.config import OdonataConfig

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS_DIR = ROOT / "experiments" / "results"

OUTPUT_NAMES = ("lift_N", "fwd_force_N", "pitch_moment_Nm", "yaw_moment_Nm", "roll_moment_Nm")
ACTUATOR_NAMES = ("theta_FL", "theta_FR", "theta_HL", "theta_HR", "abd_pitch", "abd_yaw")
# Rows of B kept by the allocator: lift, pitch moment, yaw moment, roll moment
ALLOCATION_ROWS = (0, 2, 3, 4)
ROW_LIFT, ROW_FWD = 0, 1
FLAP_SLOPES = ("dLift_df", "dThrust_df", "dPitchMoment_df", "dLift_dpitch", "dFwd_dpitch", "dPitchMoment_dpitch")


def _complete_grids(grids: List[np.ndarray], valid: np.ndarray) -> Tuple[List[np.ndarray], np.ndarray]:
    """Make every (airspeed, frequency) grid usable everywhere on the grid.

    An airspeed row without any converged cell takes the row of the nearest airspeed that has one.
    Remaining invalid cells take the nearest converged cell of their own row.
    """
    valid = valid.copy()
    out = [g.copy() for g in grids]
    rows = np.nonzero(valid.any(axis=1))[0]
    if rows.size == 0:
        raise ValueError("identification grid has no converged cell")
    for i in np.nonzero(~valid.any(axis=1))[0]:
        src = int(rows[np.argmin(np.abs(rows - i))])
        valid[i] = valid[src]
        for g in out:
            g[i] = g[src]
    for i in range(valid.shape[0]):
        idx = np.nonzero(valid[i])[0]
        for j in np.nonzero(~valid[i])[0]:
            near = int(idx[np.argmin(np.abs(idx - j))])
            for g in out:
                g[i, j] = g[i, near]
    return out, valid


def _valid_bounds(f_grid: np.ndarray, valid: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Lowest / highest converged frequency of each airspeed row."""
    idx = [np.nonzero(row)[0] for row in valid]
    return (
        np.asarray([f_grid[r[0]] for r in idx], dtype=np.float64),
        np.asarray([f_grid[r[-1]] for r in idx], dtype=np.float64),
    )


class PlantSample:
    """Identified plant at one (airspeed, frequency, glide weight) per environment; tensors of shape (B, ...)."""

    __slots__ = ("B", "Bfull", "dLdf", "dTdf", "dMdf", "dFdp", "dLdp", "dMdp", "dTdc", "dLdc", "yaw0", "roll0")


class IdentifiedPlant:
    """Torch tensors of the identified trim and effectiveness grids, with batched lookups."""

    def __init__(self, cfg: OdonataConfig, results_dir: Optional[Path] = None) -> None:
        self.cfg = cfg
        rdir = Path(results_dir) if results_dir is not None else DEFAULT_RESULTS_DIR
        trim_path, eff_path = rdir / "trim_schedule.json", rdir / "control_effectiveness.json"
        for p in (trim_path, eff_path):
            if not p.exists():
                raise FileNotFoundError(
                    f"Identified plant table {p} is missing. Run experiments/run_base_identification.py first."
                )
        trim = json.loads(trim_path.read_text(encoding="utf-8"))
        eff = json.loads(eff_path.read_text(encoding="utf-8"))
        if tuple(eff["outputs"]) != OUTPUT_NAMES or tuple(eff["actuators"]) != ACTUATOR_NAMES:
            raise ValueError("control_effectiveness.json output / actuator order does not match the base controller")
        u_grid = np.asarray(trim["airspeed_grid_mps"], dtype=np.float64)
        if not np.array_equal(u_grid, np.asarray(eff["airspeed_grid_mps"], dtype=np.float64)):
            raise ValueError("trim_schedule.json and control_effectiveness.json use different airspeed grids")
        grid, egrid = trim["flapping_grid"], eff["flapping_grid"]
        f_grid = np.asarray(grid["f_hz"], dtype=np.float64)
        if not np.array_equal(f_grid, np.asarray(eff["f_hz"], dtype=np.float64)):
            raise ValueError("trim_schedule.json and control_effectiveness.json use different frequency grids")
        valid = np.asarray(grid["converged"], dtype=bool)
        shape = (u_grid.size, f_grid.size)
        if valid.shape != shape or not np.array_equal(valid, np.asarray(eff["converged"], dtype=bool)):
            raise ValueError("trim and effectiveness grids disagree on the converged cells")
        self.n_u, self.n_f = int(u_grid.size), int(f_grid.size)

        keys = ("theta_coll_rad", "theta_dp_rad", "pitch_rad")
        raw: List[np.ndarray] = [np.asarray(grid[k], dtype=np.float64) for k in keys]
        raw.append(np.asarray(eff["B_flapping_grid"], dtype=np.float64))
        raw.append(np.asarray(eff["trim_outputs_grid"], dtype=np.float64))
        slope_keys = list(FLAP_SLOPES)
        raw.extend(np.asarray(egrid[k], dtype=np.float64) for k in slope_keys)
        for g in raw:
            if g.shape[:2] != shape:
                raise ValueError("identification grid has the wrong shape")
        filled, valid = _complete_grids(raw, valid)
        f_lo, f_hi = _valid_bounds(f_grid, valid)
        opt, glide, ds = trim["flapping"], trim["glide"], trim["dphi_schedule"]
        t = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32))  # noqa: E731
        self.u_grid, self.f_grid = t(u_grid), t(f_grid)
        self.f_lo, self.f_hi = t(f_lo), t(f_hi)
        self.coll_grid, self.dp_grid, self.pitch_grid = (t(g) for g in filled[0:3])
        self.B_grid, self.y0_grid = t(filled[3]), t(filled[4])
        self.slope_grid = {k: t(g) for k, g in zip(slope_keys, filled[5:])}
        self.f_opt, self.coll_opt, self.dp_opt, self.pitch_opt = (
            t(opt["f_hz"]), t(opt["theta_coll_rad"]), t(opt["theta_dp_rad"]), t(opt["pitch_rad"])
        )
        self.B_glide = t(eff["B_glide"])
        self.y0_glide = t(eff["trim_outputs_glide"])
        self.glide_coll, self.glide_dp, self.glide_pitch = (
            float(glide["theta_coll"]), float(glide["theta_dp"]), float(glide["pitch"])
        )
        self._glide_slopes = {k: float(v) for k, v in eff["glide"].items()}
        self.dphi_hover_deg, self.dphi_cruise_deg = float(ds["hover_deg"]), float(ds["cruise_deg"])
        self.dphi_blend_start, self.dphi_blend_end = float(ds["blend_start_mps"]), float(ds["blend_end_mps"])
        self.weight_n = float(trim["weight_N"])
        self.device = torch.device("cpu")

    def to(self, device: str | torch.device) -> "IdentifiedPlant":
        self.device = torch.device(device)
        for name, val in vars(self).items():
            if isinstance(val, torch.Tensor):
                setattr(self, name, val.to(self.device))
            elif isinstance(val, dict):
                setattr(self, name, {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in val.items()})
        return self

    # ------------------------------------------------------------------ scheduling helpers
    def cruise_blend(self, airspeed: torch.Tensor) -> torch.Tensor:
        """0 in hover, 1 in cruise; ramps over the phase-shift blend band of the identification."""
        return torch.clamp((airspeed - self.dphi_blend_start) / (self.dphi_blend_end - self.dphi_blend_start), 0.0, 1.0)

    def dphi_deg(self, airspeed: torch.Tensor) -> torch.Tensor:
        c = self.cruise_blend(airspeed)
        return (1.0 - c) * self.dphi_hover_deg + c * self.dphi_cruise_deg

    # ------------------------------------------------------------------ interpolation
    def _segment(self, query: torch.Tensor, grid: torch.Tensor, n: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Left index and in-cell weight of `query` on the ascending 1-D `grid`; flat outside."""
        idx = torch.searchsorted(grid, query.contiguous()).sub(1).clamp_(0, n - 2)
        w = ((query - grid[idx]) / (grid[idx + 1] - grid[idx])).clamp(0.0, 1.0)
        return idx, w

    def segment_u(self, airspeed: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Precompute airspeed grid cell `(iu, wu)` once per control step to avoid redundant searchsorted calls."""
        return self._segment(airspeed, self.u_grid, self.n_u)

    def interp_u_seg(self, table: torch.Tensor, iu: torch.Tensor, wu: torch.Tensor) -> torch.Tensor:
        """Piecewise-linear interpolation of a per-airspeed table using precomputed `(iu, wu)`."""
        v0, v1 = table[iu], table[iu + 1]
        return v0 + (v1 - v0) * wu.reshape(-1, *([1] * (table.dim() - 1)))

    def interp_u(self, table: torch.Tensor, airspeed: torch.Tensor) -> torch.Tensor:
        """Piecewise-linear interpolation of a per-airspeed table (n_u, ...) at (B,) airspeeds."""
        idx, w = self._segment(airspeed, self.u_grid, self.n_u)
        return self.interp_u_seg(table, idx, w)

    def freq_bounds(
        self,
        airspeed: torch.Tensor,
        u_seg: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Lowest / highest flap frequency with an identified level trim at each airspeed."""
        iu, wu = self.segment_u(airspeed) if u_seg is None else u_seg
        return self.interp_u_seg(self.f_lo, iu, wu), self.interp_u_seg(self.f_hi, iu, wu)

    def _cell(self, table: torch.Tensor, iu: torch.Tensor, jf: torch.Tensor, wf: torch.Tensor) -> torch.Tensor:
        return table[iu, jf] * (1.0 - wf) + table[iu, jf + 1] * wf

    def _bilinear(
        self, table: torch.Tensor, iu: torch.Tensor, wu: torch.Tensor, jf: torch.Tensor, wf: torch.Tensor
    ) -> torch.Tensor:
        """Bilinear lookup in a (n_u, n_f, ...) grid; weights are broadcast over the trailing dims."""
        tail = [1] * (table.dim() - 2)
        wf, wu = wf.reshape(-1, *tail), wu.reshape(-1, *tail)
        lo = self._cell(table, iu, jf, wf)
        hi = self._cell(table, iu + 1, jf, wf)
        return lo * (1.0 - wu) + hi * wu

    def lookup_trim(
        self,
        airspeed: torch.Tensor,
        freq_hz: torch.Tensor,
        u_seg: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        f_bounds: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Bilinear tethered trim lookup (collective, fore-hind offset, body pitch) at (airspeed, frequency).

        The frequency is confined to the identified band of that airspeed before interpolation.
        """
        iu, wu = self.segment_u(airspeed) if u_seg is None else u_seg
        f_lo, f_hi = self.freq_bounds(airspeed, u_seg=(iu, wu)) if f_bounds is None else f_bounds
        jf, wf = self._segment(torch.minimum(torch.maximum(freq_hz, f_lo), f_hi), self.f_grid, self.n_f)
        return (
            self._bilinear(self.coll_grid, iu, wu, jf, wf),
            self._bilinear(self.dp_grid, iu, wu, jf, wf),
            self._bilinear(self.pitch_grid, iu, wu, jf, wf),
        )

    def sample(
        self,
        airspeed: torch.Tensor,
        freq_hz: torch.Tensor,
        glide_w: torch.Tensor,
        u_seg: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        f_bounds: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> PlantSample:
        """Effectiveness matrix, force slopes and trim moments at (airspeed, frequency) per environment.

        `B` holds the allocator rows [lift, pitch, yaw, roll] (B, 4, 6); the frequency slopes are
        zero in glide; everything blends linearly with `glide_w` toward the glide identification.
        """
        s = PlantSample()
        iu, wu = self.segment_u(airspeed) if u_seg is None else u_seg
        f_lo, f_hi = self.freq_bounds(airspeed, u_seg=(iu, wu)) if f_bounds is None else f_bounds
        jf, wf = self._segment(torch.minimum(torch.maximum(freq_hz, f_lo), f_hi), self.f_grid, self.n_f)
        w1, w2 = glide_w.reshape(-1, 1, 1), glide_w.reshape(-1, 1)

        def slope(key: str, glide_value: float) -> torch.Tensor:
            return self._bilinear(self.slope_grid[key], iu, wu, jf, wf) * (1.0 - glide_w) + glide_w * glide_value

        B_full = self._bilinear(self.B_grid, iu, wu, jf, wf) * (1.0 - w1) + self.B_glide.unsqueeze(0) * w1
        y0 = self._bilinear(self.y0_grid, iu, wu, jf, wf) * (1.0 - w2) + self.y0_glide.unsqueeze(0) * w2
        s.Bfull = B_full
        s.B = B_full[:, list(ALLOCATION_ROWS), :]
        s.dLdf, s.dTdf = slope("dLift_df", 0.0), slope("dThrust_df", 0.0)
        s.dMdf = slope("dPitchMoment_df", 0.0)
        s.dLdp = slope("dLift_dpitch", self._glide_slopes["dLift_dpitch"])
        s.dFdp = slope("dFwd_dpitch", self._glide_slopes["dFwd_dpitch"])
        s.dMdp = slope("dPitchMoment_dpitch", self._glide_slopes["dPitchMoment_dpitch"])
        s.dLdc = B_full[:, ROW_LIFT, 0:4].sum(dim=-1)
        s.dTdc = B_full[:, ROW_FWD, 0:4].sum(dim=-1)
        s.yaw0, s.roll0 = y0[:, 3], y0[:, 4]
        return s
