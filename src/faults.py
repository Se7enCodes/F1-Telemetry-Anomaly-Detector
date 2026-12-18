"""
src/faults.py
Realistic physical fault injectors for held-out F1 telemetry evaluation.
Operates on raw channel dict/array before feature derivation so physics stay coupled.
"""
from __future__ import annotations
import numpy as np


def inject_brake_fade(
    lap_raw: dict[str, np.ndarray],
    severity: float = 0.35,
    zone: str = "braking",
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """
    Simulates progressive brake fade / glazing:
    Where Brake > 0.5, deceleration is attenuated (Speed drops more slowly),
    keeping RPM/gear coupled to the higher speed.
    Returns (faulted_lap_dict, ground_truth_mask[500]).
    """
    out = {k: v.copy() for k, v in lap_raw.items()}
    n = len(out["Speed"])
    mask = np.zeros(n, dtype=bool)

    brake_idx = np.where(out["Brake"] > 0.5)[0]
    if len(brake_idx) == 0:
        return out, mask

    # Target either the heaviest braking zone or all braking zones
    if zone == "single_corner":
        # First major braking zone
        splits = np.where(np.diff(brake_idx) > 3)[0] + 1
        zones = np.split(brake_idx, splits)
        target_idx = max(zones, key=len)
    else:
        target_idx = brake_idx

    # Attenuate speed drop across target braking indices
    speed = out["Speed"].copy()
    for i in target_idx:
        if i > 0 and speed[i] < speed[i - 1]:
            dv = speed[i - 1] - speed[i]
            speed[i] = speed[i - 1] - dv * (1.0 - severity)
            # Propagate carried speed briefly into corner exit
            for j in range(1, 6):
                if i + j < n:
                    speed[i + j] += dv * severity * np.exp(-0.4 * j)
    out["Speed"] = speed
    mask[target_idx] = True
    return out, mask


def inject_power_clipping(
    lap_raw: dict[str, np.ndarray],
    rpm_drop: float = 900.0,
    speed_drop_pct: float = 0.06,
    zone: str = "straight",
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """
    Simulates MGU-K / ICE derating or power-unit clipping at full throttle:
    Throttle stays at ~100% on a straight, but RPM and Speed plateau/drop.
    """
    out = {k: v.copy() for k, v in lap_raw.items()}
    n = len(out["Speed"])
    mask = np.zeros(n, dtype=bool)

    full_throttle = np.where((out["Throttle"] > 95.0) & (out["Speed"] > 240.0))[0]
    if len(full_throttle) == 0:
        return out, mask

    splits = np.where(np.diff(full_throttle) > 3)[0] + 1
    straights = np.split(full_throttle, splits)
    target = max(straights, key=len) if zone == "straight" else full_throttle

    # Apply clipping over the second half of the straight
    half = target[len(target) // 2 :]
    ramp = np.linspace(0.2, 1.0, len(half))
    out["RPM"][half] -= rpm_drop * ramp
    out["Speed"][half] *= (1.0 - speed_drop_pct * ramp)
    mask[half] = True
    return out, mask


def inject_sensor_drift(
    lap_raw: dict[str, np.ndarray],
    channel: str = "RPM",
    bias_sigma: float = 1200.0,
    start_frac: float = 0.4,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """
    Simulates gradual transducer bias/drift on a single channel (breaking
    multivariate correlation with Speed/Gear/Throttle).
    """
    out = {k: v.copy() for k, v in lap_raw.items()}
    n = len(out["Speed"])
    start_idx = int(n * start_frac)
    mask = np.zeros(n, dtype=bool)

    drift = np.linspace(0.0, bias_sigma, n - start_idx)
    out[channel][start_idx:] += drift
    mask[start_idx:] = True
    return out, mask