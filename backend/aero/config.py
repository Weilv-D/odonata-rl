"""ODONATA-M200: Medium Bionic 4-Wing Dragonfly Ornithopter Platform Specification.

Reference class: Festo BionicOpter-scale (~0.66 m wingspan, 200 g mass, 8-16 Hz flapping).
Coordinate system (Right-handed, Y-up, aligned with Three.js):
  +X : Port / Left wing
  +Y : Up (gravity = [0, -g, 0])
  +Z : Forward / Nose
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, Tuple


DEG2RAD: float = math.pi / 180.0
RAD2DEG: float = 180.0 / math.pi


@dataclass(frozen=True)
class WingSpec:
    """Geometric and structural specification of a single wing pair (fore or hind)."""
    name: str
    is_hind: bool
    half_span: float        # Wing length from root hinge to tip [m]
    z_mount: float          # Longitudinal mount offset in body frame (+Z forward) [m]
    y_mount: float          # Vertical mount offset in body frame (+Y up) [m]
    base_dihedral: float    # Rest dihedral angle [rad]
    stroke_amp_nom: float   # Nominal half stroke amplitude [rad]
    root_chord: float       # Root chord [m]
    max_chord: float        # Peak chord [m]
    pitch_axis_frac: float  # Pitch axis location from LE (fraction of chord)
    mass_per_wing: float    # Single wing mass [kg]


@dataclass
class AeroCalibration:
    """Unsteady aerodynamic & tandem-wake parameters calibrated via offline UVLM + SysID."""
    # Translational & LEV coefficients (Berman & Wang 2007; Sane & Dickinson 2002)
    cl_slope_factor: float = 0.94     # Finite-wing lift slope scaling
    ct_lev: float = 1.82              # Post-stall LEV translational lift coeff: C_L_lev = C_T * sin(2*alpha)
    cd0: float = 0.024                # Zero-lift profile drag at Re ~ 2-4e4
    cd_max: float = 1.95              # Flat-plate normal drag coeff at alpha = 90 deg
    alpha_zero_lift: float = -2.0 * DEG2RAD
    stall_angle: float = 16.5 * DEG2RAD
    stall_smoothness: float = 3.5 * DEG2RAD

    # Rotational circulation (3D finite-wing & Theodorsen wake-lag effective coefficient:
    # 2D inviscid pi*(0.75 - x_hat_0) = pi/2 scaled by |C(k)| ~ 0.55 and AR/(AR+2) ~ 0.76)
    c_rot: float = 0.65
    c_rot_drag: float = 0.25          # Rotational damping factor

    # 3D finite-wing effective added-mass scaling (tapered wing tip relief & viscous shedding)
    added_mass_scale: float = 0.45

    # Forewing -> Hindwing tandem wake interaction (calibrated against UVLM!)
    wake_downwash_gain: float = 0.46  # Fraction of forewing induced downwash impinging on hindwing
    swirl_recovery_gain: float = 0.16 # Induced-power/drag reduction at optimal phase (Usherwood & Lehmann 2008)
    optimal_phase_deg: float = 82.0   # Hindwing-leading optimal phase for swirl recovery [deg]
    phase_bandwidth_deg: float = 48.0 # Gaussian angular bandwidth of swirl recovery [deg]
    inphase_lift_boost: float = 0.08  # Mutual bound-vortex lift amplification near dPhi = 0 deg

    # Actuator dynamics (calibrated by Benchtop SysID)
    servo_tau: float = 0.022          # Wing-pitch & abdomen micro-servo 1st-order time constant [s]
    servo_delay: float = 0.010        # Pure transport delay [s]
    motor_tau: float = 0.035          # Brushless crank drive speed time constant [s]
    pll_gain: float = 14.0            # Electronic phase-lock loop convergence gain [rad/s]


@dataclass
class OdonataConfig:
    """Complete physical, geometric, and actuation specification of ODONATA-M200."""
    # Air & Gravity
    rho: float = 1.225
    mu_air: float = 1.81e-5
    gravity: float = 9.81

    # Mass & Inertia (200 g class, 0.66 m wingspan, 0.44 m length)
    mass: float = 0.200
    inertia: Tuple[float, float, float] = (1.85e-3, 2.60e-3, 1.15e-3)  # (Ixx, Iyy, Izz) [kg*m^2]

    # Geometry
    root_x: float = 0.025             # Lateral hinge offset from centerline [m]
    body_cda: float = 0.0032          # Parasitic fuselage drag area [m^2]
    body_side_area: float = 0.0085    # Lateral fuselage aerodynamic area for side-gust damping [m^2]
    abdomen_arm: float = 0.215        # Effective aerodynamic moment arm of 7-segment abdomen [m]
    abdomen_area: float = 0.0052      # Effective abdomen + cerci fin area [m^2]
    abdomen_cg_shift: float = 0.014   # Max longitudinal CG shift from abdomen pitch [m]
    stroke_plane_cant: float = 32.0 * DEG2RAD  # Fixed forward cant of crank stroke plane (Wakeling & Ellington 1997)

    # Discretization
    n_strips: int = 8                 # Blade-element strips per wing (4 * 8 = 32 strips)

    # Wings
    fore: WingSpec = field(default_factory=lambda: WingSpec(
        name="fore", is_hind=False,
        half_span=0.305, z_mount=0.062, y_mount=0.018,
        base_dihedral=4.0 * DEG2RAD, stroke_amp_nom=38.0 * DEG2RAD,
        root_chord=0.060, max_chord=0.086, pitch_axis_frac=0.25,
        mass_per_wing=0.0095,
    ))
    hind: WingSpec = field(default_factory=lambda: WingSpec(
        name="hind", is_hind=True,
        half_span=0.285, z_mount=-0.052, y_mount=0.014,
        base_dihedral=2.0 * DEG2RAD, stroke_amp_nom=38.0 * DEG2RAD,
        root_chord=0.088, max_chord=0.094, pitch_axis_frac=0.25,
        mass_per_wing=0.0105,
    ))

    # Command / Actuator limits (8-DoF physical action space)
    freq_min: float = 0.0             # 0 Hz = locked glide
    freq_max: float = 16.5            # Max burst flapping frequency [Hz]
    dphi_min: float = 0.0             # [deg] 0 = in-phase
    dphi_max: float = 180.0           # [deg] 180 = counter-stroking
    pitch_servo_max: float = 35.0 * DEG2RAD    # Independent wing root pitch trim [rad]
    feather_amp_nom: float = 28.0 * DEG2RAD    # Nominal cyclic feathering amplitude at f_ref [rad]
    feather_freq_ref: float = 12.0             # Reference frequency for full feathering [Hz]
    abdomen_pitch_max: float = 25.0 * DEG2RAD
    abdomen_yaw_max: float = 25.0 * DEG2RAD

    # Calibrated unsteady aero & actuator parameters
    aero: AeroCalibration = field(default_factory=AeroCalibration)

    @property
    def weight(self) -> float:
        return self.mass * self.gravity

    @property
    def tandem_gap(self) -> float:
        return self.fore.z_mount - self.hind.z_mount

    @property
    def total_wingspan(self) -> float:
        return 2.0 * (self.root_x + self.fore.half_span)

    def chord_at(self, s: float, is_hind: bool) -> float:
        """Bio-inspired dragonfly planform chord c(s) for s in [0, 1]."""
        s_clamped = max(0.0, min(1.0, s))
        tip_taper = (max(0.002, 1.0 - s_clamped ** 3.6)) ** 0.44
        if not is_hind:
            belly = 0.060 + 0.028 * math.sin(math.pi * (s_clamped ** 0.78))
            return max(0.020, belly * tip_taper)
        else:
            anal_lobe = 0.032 * math.exp(-(((s_clamped - 0.16) / 0.28) ** 2))
            base = 0.062 + 0.021 * math.sin(math.pi * (s_clamped ** 0.85)) + anal_lobe
            return max(0.022, base * tip_taper)

    def le_offset_at(self, s: float, is_hind: bool) -> float:
        """Leading-edge longitudinal offset z_LE(s) relative to wing mount [m], with nodus kink."""
        s_clamped = max(0.0, min(1.0, s))
        nodus = -0.014 * (s_clamped - 0.52) if s_clamped > 0.52 else 0.006 * math.sin(math.pi * s_clamped / 0.52)
        sweep = (-0.024 * (s_clamped ** 1.8)) if is_hind else (-0.011 * (s_clamped ** 2.0))
        return 0.020 + nodus + sweep

    def wing_area_and_mac(self) -> Tuple[float, float, float]:
        """Compute total 4-wing area [m^2], mean aerodynamic chord [m], and effective aspect ratio."""
        n = 80
        sum_a = 0.0
        sum_c2 = 0.0
        for is_h in (False, True):
            r_span = self.hind.half_span if is_h else self.fore.half_span
            dr = r_span / n
            for i in range(n):
                c = self.chord_at((i + 0.5) / n, is_h)
                sum_a += 2.0 * c * dr
                sum_c2 += 2.0 * c * c * dr
        mac = sum_c2 / max(sum_a, 1e-9)
        ar = (self.total_wingspan ** 2) / (sum_a * 0.5)
        return sum_a, mac, ar

    def to_summary_dict(self) -> Dict[str, float]:
        area, mac, ar = self.wing_area_and_mac()
        return {
            "wingspan_m": round(self.total_wingspan, 4),
            "mass_kg": self.mass,
            "weight_N": round(self.weight, 4),
            "total_wing_area_m2": round(area, 5),
            "wing_loading_N_m2": round(self.weight / area, 2),
            "mac_m": round(mac, 4),
            "aspect_ratio": round(ar, 2),
            "tandem_gap_m": round(self.tandem_gap, 4),
            "tandem_gap_chords": round(self.tandem_gap / mac, 2),
        }
