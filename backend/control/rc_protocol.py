"""Standard 8-Channel RC Protocol, Futaba SBUS & TBS CRSF (ELRS) Decoders, and Failsafe Watchdog.

Unified Software + Hardware-in-the-Loop (HIL) RC channel mapping (PWM 1000-2000 us):
  CH1 (Aileron / Roll)     : 1000 (-1.0 Left)  .. 1500 (0.0) .. 2000 (+1.0 Right)
  CH2 (Elevator / Pitch)   : 1000 (-1.0 Back)  .. 1500 (0.0) .. 2000 (+1.0 Forward)
  CH3 (Throttle / Climb)   : 1000 (0.0 Min)    .. 1500 (Mid) .. 2000 (+1.0 Max)
  CH4 (Rudder / Yaw)       : 1000 (-1.0 Right) .. 1500 (0.0) .. 2000 (+1.0 Left)
  CH5 (Flight Mode 3-pos)  : <1300 POS-HOLD | 1300..1700 STABILIZE | >1700 GLIDE (0 Hz)
  CH6 (Alpha_RL 3-pos)     : <1300 0.0 (Classical) | 1300..1700 0.5 (Blend) | >1700 1.0 (Full RL)
  CH7 (Phase Shift Knob)   : 1000 (0 deg) .. 2000 (180 deg) manual dPhi override in STABILIZE
  CH8 (Safety Arm/RTH)     : <1300 KILL (Disarmed) | 1300..1700 ARMED | >1700 RTH (Return-to-Home)
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Dict, List, Literal, Tuple


RCFlightSubMode = Literal["pos_hold", "stabilize", "glide"]
RCArmState = Literal["kill", "armed", "rth"]


def clamp(v: float, lo: float, hi: float) -> float:
    if not math.isfinite(v):
        return lo if (v == float("-inf")) else (hi if (v == float("inf")) else 0.5 * (lo + hi))
    return lo if v < lo else (hi if v > hi else v)


def apply_deadband_expo(x: float, deadband: float = 0.04, expo: float = 0.25) -> float:
    """Apply symmetric center deadband and cubic expo curve for smooth RC piloting."""
    x = clamp(x, -1.0, 1.0)
    if abs(x) <= deadband:
        return 0.0
    scaled = (abs(x) - deadband) / (1.0 - deadband)
    curved = (1.0 - expo) * scaled + expo * (scaled ** 3)
    return curved if x >= 0.0 else -curved


def pwm_to_bipolar(pwm: int) -> float:
    return clamp((pwm - 1500.0) / 500.0, -1.0, 1.0)


def pwm_to_unit(pwm: int) -> float:
    return clamp((pwm - 1000.0) / 1000.0, 0.0, 1.0)


def bipolar_to_pwm(x: float) -> int:
    return int(round(clamp(1500.0 + 500.0 * clamp(x, -1.0, 1.0), 1000.0, 2000.0)))


def unit_to_pwm(x: float) -> int:
    return int(round(clamp(1000.0 + 1000.0 * clamp(x, 0.0, 1.0), 1000.0, 2000.0)))


# --- Real Hardware Protocol Encoders / Decoders (SBUS & CRSF/ELRS) ---

def crc8_dvb_s2(data: bytes) -> int:
    """Standard CRC-8 DVB-S2 (poly 0xD5) used by TBS Crossfire / ExpressLRS CRSF frames."""
    crc = 0
    for b in data:
        crc ^= b
        for _ in range(8):
            if crc & 0x80:
                crc = ((crc << 1) ^ 0xD5) & 0xFF
            else:
                crc = (crc << 1) & 0xFF
    return crc


def encode_sbus_frame(
    channels_pwm: List[int],
    frame_lost: bool = False,
    failsafe: bool = False,
) -> bytes:
    """Encode up to 16 PWM (1000-2000 us) channels into a standard 25-byte Futaba SBUS frame."""
    ch16 = [1500] * 16
    for i, v in enumerate(channels_pwm[:16]):
        ch16[i] = int(clamp(v, 1000, 2000))
    # Map 1000..2000 us -> standard SBUS 11-bit range 172..1811
    raw11 = [int(round(172 + (v - 1000) * (1639.0 / 1000.0))) & 0x07FF for v in ch16]

    bits = 0
    for i, val in enumerate(raw11):
        bits |= val << (11 * i)
    payload = bits.to_bytes(22, byteorder="little")
    flags = (0x04 if frame_lost else 0x00) | (0x08 if failsafe else 0x00)
    return bytes([0x0F]) + payload + bytes([flags, 0x00])


def decode_sbus_frame(frame: bytes) -> Tuple[List[int], bool, bool]:
    """Decode a 25-byte Futaba SBUS frame into (channels_pwm[16], frame_lost, failsafe)."""
    if len(frame) != 25 or frame[0] != 0x0F or frame[24] != 0x00:
        raise ValueError("Invalid SBUS frame header/footer or length != 25")
    bits = int.from_bytes(frame[1:23], byteorder="little")
    pwms: List[int] = []
    for i in range(16):
        raw = (bits >> (11 * i)) & 0x07FF
        pwm = int(round(1000.0 + (raw - 172.0) * (1000.0 / 1639.0)))
        pwms.append(int(clamp(pwm, 1000, 2000)))
    flags = frame[23]
    frame_lost = bool(flags & 0x04)
    failsafe = bool(flags & 0x08)
    return pwms, frame_lost, failsafe


def encode_crsf_rc_frame(channels_pwm: List[int]) -> bytes:
    """Encode 16 PWM channels into a standard TBS CRSF/ELRS 0x16 RC_CHANNELS_PACKED frame."""
    ch16 = [1500] * 16
    for i, v in enumerate(channels_pwm[:16]):
        ch16[i] = int(clamp(v, 1000, 2000))
    raw11 = [int(round(172 + (v - 1000) * (1639.0 / 1000.0))) & 0x07FF for v in ch16]

    bits = 0
    for i, val in enumerate(raw11):
        bits |= val << (11 * i)
    payload = bits.to_bytes(22, byteorder="little")
    body = bytes([0x16]) + payload
    crc = crc8_dvb_s2(body)
    return bytes([0xC8, len(body) + 1]) + body + bytes([crc])


def decode_crsf_rc_frame(frame: bytes) -> List[int]:
    """Decode a TBS CRSF/ELRS 0x16 frame with sync-byte & CRC8-DVB-S2 verification -> channels_pwm[16]."""
    if len(frame) != 26 or frame[0] not in (0xC8, 0xEE, 0xEA, 0xEC) or frame[1] != 24 or frame[2] != 0x16:
        raise ValueError("Invalid CRSF RC frame sync byte, length, or packet type != 0x16")
    body = frame[2:25]
    if crc8_dvb_s2(body) != frame[25]:
        raise ValueError("CRSF CRC8-DVB-S2 checksum mismatch")
    bits = int.from_bytes(frame[3:25], byteorder="little")
    pwms: List[int] = []
    for i in range(16):
        raw = (bits >> (11 * i)) & 0x07FF
        pwm = int(round(1000.0 + (raw - 172.0) * (1000.0 / 1639.0)))
        pwms.append(int(clamp(pwm, 1000, 2000)))
    return pwms


@dataclass
class RCState:
    """Decoded 8-channel RC transmitter state with Failsafe watchdog & RSSI telemetry."""
    # Default safe armed center: POS-HOLD, alpha_RL=1.0, dPhi=90 deg, ARMED
    pwm: List[int] = field(default_factory=lambda: [1500, 1500, 1500, 1500, 1000, 2000, 1500, 1500])
    last_rx_time: float = field(default_factory=time.monotonic)
    failsafe_forced: bool = False
    failsafe_timeout_s: float = 0.65
    rssi_pct: int = 98
    source: str = "virtual"  # "keyboard" | "virtual" | "gamepad" | "sbus" | "crsf"

    def update_from_normalized(
        self,
        roll: float = 0.0,
        pitch: float = 0.0,
        throttle: float = 0.5,
        yaw: float = 0.0,
        flight_mode: RCFlightSubMode = "pos_hold",
        alpha_switch: float = 1.0,
        dphi_deg: float = 90.0,
        arm_state: RCArmState = "armed",
        source: str = "virtual",
    ) -> None:
        fm = flight_mode if flight_mode in ("pos_hold", "stabilize", "glide") else self.flight_submode
        arm = arm_state if arm_state in ("kill", "armed", "rth") else self.arm_state
        alpha_safe = clamp(alpha_switch, 0.0, 1.0) if math.isfinite(alpha_switch) else 0.0
        ch5 = 1000 if fm == "pos_hold" else (1500 if fm == "stabilize" else 2000)
        ch6 = 1000 if alpha_safe < 0.25 else (1500 if alpha_safe < 0.75 else 2000)
        ch7 = unit_to_pwm(clamp(dphi_deg, 0.0, 180.0) / 180.0)
        ch8 = 1000 if arm == "kill" else (1500 if arm == "armed" else 2000)
        self.pwm = [
            bipolar_to_pwm(roll),
            bipolar_to_pwm(pitch),
            unit_to_pwm(throttle),
            bipolar_to_pwm(yaw),
            ch5,
            ch6,
            ch7,
            ch8,
        ]
        self.source = source
        self.last_rx_time = time.monotonic()

    def update_from_pwm(self, pwms: List[int], source: str = "sbus", failsafe_flag: bool = False) -> None:
        if len(pwms) < 8:
            raise ValueError(f"Expected at least 8 PWM channels, got {len(pwms)}")
        self.pwm = [int(clamp(v, 1000, 2000)) for v in pwms[:8]]
        self.source = source
        self.failsafe_forced = failsafe_flag
        self.last_rx_time = time.monotonic()

    def heartbeat(self) -> None:
        self.last_rx_time = time.monotonic()

    @property
    def is_failsafe(self) -> bool:
        if self.failsafe_forced:
            return True
        return (time.monotonic() - self.last_rx_time) > self.failsafe_timeout_s

    @property
    def roll(self) -> float:
        return apply_deadband_expo(pwm_to_bipolar(self.pwm[0]))

    @property
    def pitch(self) -> float:
        return apply_deadband_expo(pwm_to_bipolar(self.pwm[1]))

    @property
    def throttle_unit(self) -> float:
        return pwm_to_unit(self.pwm[2])

    @property
    def throttle_bipolar(self) -> float:
        return apply_deadband_expo(pwm_to_bipolar(self.pwm[2]))

    @property
    def yaw(self) -> float:
        return apply_deadband_expo(pwm_to_bipolar(self.pwm[3]))

    @property
    def flight_submode(self) -> RCFlightSubMode:
        if self.pwm[4] < 1300:
            return "pos_hold"
        if self.pwm[4] < 1700:
            return "stabilize"
        return "glide"

    @property
    def alpha_rl_switch(self) -> float:
        if self.pwm[5] < 1300:
            return 0.0
        if self.pwm[5] < 1700:
            return 0.5
        return 1.0

    @property
    def dphi_knob_deg(self) -> float:
        return round(pwm_to_unit(self.pwm[6]) * 180.0, 1)

    @property
    def arm_state(self) -> RCArmState:
        if self.pwm[7] < 1300:
            return "kill"
        if self.pwm[7] < 1700:
            return "armed"
        return "rth"

    def to_telemetry_dict(self) -> Dict[str, object]:
        fs = self.is_failsafe
        return {
            "pwm": list(self.pwm),
            "submode": self.flight_submode,
            "alpha_switch": 0.0 if fs else self.alpha_rl_switch,
            "dphi_knob_deg": self.dphi_knob_deg,
            "arm_state": self.arm_state,
            "failsafe": fs,
            "rssi_pct": 0 if fs else self.rssi_pct,
            "source": self.source,
        }
