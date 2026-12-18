"""Phase 2a: feature engineering, lap splitting, per-position standardization.

Pipeline:  X (laps, pos, channels) -> build_features -> F (laps, pos, feats)
           -> BaselineScaler (per-position, per-group z-score from FIT laps)
           -> Z (laps, pos, feats) -> to_rows -> (laps*pos, feats) for PCA
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# ---- DESIGN DECISIONS -------------------------------------------------------
FEATURES = ["Speed", "Throttle", "Brake", "nGear", "RPM", "LongAccel"]  # [DEFAULT] set
BASELINE_GROUP = "compound"     # [DECIDED] per-stint/compound baseline centering ("compound" or "stint")
SPLIT_MODE = "interleaved"      # [DEFAULT] "interleaved" or "early"
SPLIT_PATTERN = ("fit", "fit", "calib", "fit", "test")   # interleaved: ~60/20/20 within each group
EARLY_FRACTIONS = (0.6, 0.2, 0.2)                        # early mode: fit / calib / test
REL_STD_FLOOR = 0.25            # [DEFAULT] sigma floor = 0.25 * median per-position sigma of the feature
ABS_STD_FLOOR = {"Brake": 0.25, "nGear": 0.25}           # [DEFAULT] binary/discrete features
KMH_TO_MS = 1.0 / 3.6
# -----------------------------------------------------------------------------


def load_dataset(npz_path: str):
    """Load what Phase 1's save_dataset() wrote."""
    z = np.load(npz_path, allow_pickle=False)
    meta = pd.read_csv(Path(npz_path).with_suffix(".meta.csv"))
    return z["X"], meta, z["xy"], z["grid"], [str(c) for c in z["channels"]]


def build_features(X: np.ndarray, grid: np.ndarray, channels: list[str], features=FEATURES):
    """Select raw channels and add derived ones. Returns (F, feature_names)."""
    idx = {c: i for i, c in enumerate(channels)}
    speed_ms = X[:, :, idx["Speed"]] * KMH_TO_MS
    cols = []
    for f in features:
        if f == "LongAccel":
            # a = dv/dt = v * dv/ds  (distance grid, so differentiate w.r.t. metres)
            cols.append(speed_ms * np.gradient(speed_ms, grid, axis=1))
        else:
            cols.append(X[:, :, idx[f]])
    return np.stack(cols, axis=-1), list(features)


def assign_split(meta: pd.DataFrame, group_col: str = BASELINE_GROUP,
                 mode: str = SPLIT_MODE, pattern=SPLIT_PATTERN,
                 fractions=EARLY_FRACTIONS) -> np.ndarray:
    """Label every lap 'fit' / 'calib' / 'test' within each group.

    fit   : fits the per-position scaler and the PCA (the 'baseline laps')
    calib : held-out healthy laps -> control limits
    test  : held-out healthy laps -> honest false-alarm check + fault injection
    """
    split = np.empty(len(meta), dtype=object)
    for _, g in meta.groupby(group_col):
        order = g.sort_values("lap").index.to_numpy()
        n = len(order)
        if mode == "interleaved":
            labels = [pattern[i % len(pattern)] for i in range(n)]
        elif mode == "early":
            n_fit = int(round(fractions[0] * n))
            n_cal = int(round(fractions[1] * n))
            labels = ["fit"] * n_fit + ["calib"] * n_cal + ["test"] * max(0, n - n_fit - n_cal)
            labels = labels[:n]
        else:
            raise ValueError(f"unknown split mode {mode!r}")
        split[order] = labels
    return split


class BaselineScaler:
    """Per-group, per-position z-scoring: z = (f - mu[g, pos]) / sigma[g, pos]."""

    def __init__(self, group_col: str = BASELINE_GROUP):
        self.group_col = group_col
        self.mu: dict = {}
        self.sd: dict = {}
        self.names: list[str] = []

    def fit(self, F: np.ndarray, meta: pd.DataFrame, fit_mask: np.ndarray, names: list[str]):
        self.names = list(names)
        groups = meta[self.group_col].to_numpy()
        for g in np.unique(groups):
            sel = (groups == g) & fit_mask
            if sel.sum() < 3:
                raise ValueError(f"group {g!r}: only {sel.sum()} fit laps, need >= 3")
            mu = F[sel].mean(axis=0)                       # (pos, feats)
            sd = F[sel].std(axis=0, ddof=1)
            floor = np.array(
                [max(REL_STD_FLOOR * np.median(sd[:, j]), ABS_STD_FLOOR.get(n, 1e-6))
                 for j, n in enumerate(self.names)]
            )
            self.mu[g], self.sd[g] = mu, np.maximum(sd, floor)
        return self

    def transform(self, F: np.ndarray, meta: pd.DataFrame) -> np.ndarray:
        groups = meta[self.group_col].to_numpy()
        Z = np.empty_like(F, dtype=float)
        for i, g in enumerate(groups):
            if g not in self.mu:
                raise KeyError(f"no baseline for group {g!r}")
            Z[i] = (F[i] - self.mu[g]) / self.sd[g]
        return Z


def to_rows(Z: np.ndarray) -> np.ndarray:
    """(laps, pos, feats) -> (laps*pos, feats). Row order: lap-major."""
    return Z.reshape(-1, Z.shape[-1])