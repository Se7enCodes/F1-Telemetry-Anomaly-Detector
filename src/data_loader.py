"""Phase 1: FastF1 ingestion, clean-lap filtering, spatial grid alignment.

Output of build_dataset():
    X    : float array (n_laps, n_points, n_channels)  -- distance-aligned telemetry
    meta : DataFrame, one row per lap in X (same order)
    xy   : float array (n_laps, n_points, 2)           -- track coords, plotting only
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# ---- DESIGN DECISIONS (yours to change) -------------------------------------
N_POINTS = 500
CONT_CHANNELS = ["Speed", "RPM", "Throttle"]       # linearly interpolated
DISC_CHANNELS = ["nGear", "Brake", "DRS"]          # nearest-sample (no fractional gears)
CHANNELS = CONT_CHANNELS + DISC_CHANNELS
# X, Y are kept separately: they describe track geometry, not car dynamics.
# -----------------------------------------------------------------------------


def enable_cache(path: str = "cache") -> None:
    import fastf1

    Path(path).mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(path)


def load_session(year: int, gp: str, kind: str = "R"):
    import fastf1

    session = fastf1.get_session(year, gp, kind)
    session.load(telemetry=True, laps=True, weather=False, messages=False)
    return session


def select_clean_laps(laps: pd.DataFrame) -> pd.DataFrame:
    """Keep only full green-flag, non-pit, non-first laps.

    TrackStatus is a string of status codes seen during the lap
    ('1' = clear); requiring == '1' drops any lap touched by yellow/SC/VSC/red.
    """
    mask = (
        (laps["LapNumber"] > 1)
        & laps["PitInTime"].isna()
        & laps["PitOutTime"].isna()
        & (laps["TrackStatus"] == "1")
        & laps["LapTime"].notna()
    )
    if "IsAccurate" in laps.columns:
        mask &= laps["IsAccurate"].fillna(False).astype(bool)
    return laps[mask]


def resample_lap(tel: pd.DataFrame, grid: np.ndarray) -> np.ndarray:
    """Resample one lap's telemetry (needs a 'Distance' column) onto `grid` (metres).

    Returns (len(grid), len(CHANNELS)). Grid points beyond the lap's measured
    distance are clamped to the final sample by np.interp.
    """
    d = tel["Distance"].to_numpy(dtype=float)
    d = np.maximum.accumulate(d)                       # enforce non-decreasing
    d, keep = np.unique(d, return_index=True)          # np.interp needs increasing x

    out = np.empty((len(grid), len(CHANNELS)))
    for j, ch in enumerate(CHANNELS):
        v = tel[ch].to_numpy(dtype=float)[keep]
        if ch in CONT_CHANNELS:
            out[:, j] = np.interp(grid, d, v)
        else:
            idx = np.searchsorted(d, grid).clip(0, len(d) - 1)
            left = (idx - 1).clip(0)
            use_left = np.abs(grid - d[left]) < np.abs(grid - d[idx])
            out[:, j] = v[np.where(use_left, left, idx)]
    return out


def _resample_xy(tel: pd.DataFrame, grid: np.ndarray) -> np.ndarray:
    d = np.maximum.accumulate(tel["Distance"].to_numpy(dtype=float))
    d, keep = np.unique(d, return_index=True)
    return np.column_stack(
        [np.interp(grid, d, tel[c].to_numpy(dtype=float)[keep]) for c in ("X", "Y")]
    )


def build_dataset(session, driver: str, n_points: int = N_POINTS):
    laps = select_clean_laps(session.laps.pick_drivers(driver))
    if laps.empty:
        raise ValueError(f"No clean laps for {driver}")

    tels, rows = [], []
    for _, lap in laps.iterrows():
        tel = lap.get_telemetry()                      # merged car+position, has Distance
        if len(tel) < 50 or tel[CHANNELS + ["X", "Y"]].isna().all().any():
            continue
        tels.append(tel)
        rows.append(
            dict(
                lap=int(lap["LapNumber"]),
                stint=lap["Stint"],
                compound=lap["Compound"],
                tyre_life=lap["TyreLife"],
                lap_time_s=lap["LapTime"].total_seconds(),
                lap_dist_m=float(tel["Distance"].iloc[-1]),
            )
        )

    meta = pd.DataFrame(rows)
    # DECISION: common grid length = median measured lap distance.
    track_len = float(meta["lap_dist_m"].median())
    grid = np.linspace(0.0, track_len, n_points)

    X = np.stack([resample_lap(t, grid) for t in tels])
    xy = np.stack([_resample_xy(t, grid) for t in tels])
    return X, meta, xy, grid


def save_dataset(path: str, X, meta, xy, grid) -> None:
    np.savez_compressed(path, X=X, xy=xy, grid=grid, channels=np.array(CHANNELS))
    meta.to_csv(Path(path).with_suffix(".meta.csv"), index=False)