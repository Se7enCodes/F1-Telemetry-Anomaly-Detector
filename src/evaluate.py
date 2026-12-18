"""
src/evaluate.py
Phase 3 Benchmark:
1. Upgrades PCA to continuous channels ['Speed', 'Throttle', 'RPM', 'LongAccel']
   (eliminating the 78.2% discrete Brake/nGear residual streak noise).
2. Applies smoothed per-position scale normalization to SPE & Hotelling's T².
3. Benchmarks PCA (SPE, T², Combined) vs Isolation Forest & Max-Z-Score across
   synthetic faults (brake fade, power clipping, sensor drift) on held-out test laps.
4. Measures per-lap inference latency (<15ms target).

Run:
    python -m src.evaluate --data data/2025_Las_Vegas_PIA.npz
"""
from __future__ import annotations
import argparse
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score

from src.features import load_dataset, build_features, assign_split, BaselineScaler
from src.faults import inject_brake_fade, inject_power_clipping, inject_sensor_drift

CONTINUOUS_FEATURES = ["Speed", "Throttle", "RPM", "LongAccel"]


def smooth_1d(arr: np.ndarray, window: int = 15) -> np.ndarray:
    """Circular moving average along the 500-point closed track grid."""
    pad = window // 2
    padded = np.concatenate([arr[-pad:], arr, arr[:pad]])
    kernel = np.ones(window) / window
    return np.convolve(padded, kernel, mode="valid")[: len(arr)]


class ContinuousPCADetector:
    """
    Production-ready PCA + Hotelling's T² / SPE detector with per-position
    baseline standardization and smoothed position-wise noise normalization.
    """

    def __init__(self, n_components: int = 3, alpha: float = 0.99, group_col: str = "compound"):
        self.n_components = n_components
        self.alpha = alpha
        self.scaler = BaselineScaler(group_col=group_col)
        self.pca = PCA(n_components=n_components, random_state=42)
        self.spe_pos_scale_: np.ndarray | None = None
        self.t2_pos_scale_: np.ndarray | None = None
        self.spe_limit_: float = 0.0
        self.t2_limit_: float = 0.0

    def fit(self, X_fit: np.ndarray, meta_fit: pd.DataFrame, X_calib: np.ndarray, meta_calib: pd.DataFrame):
        fit_mask = np.ones(len(X_fit), dtype=bool)
        self.scaler.fit(X_fit, meta_fit, fit_mask, CONTINUOUS_FEATURES)
        Z_fit = self.scaler.transform(X_fit, meta_fit).reshape(-1, X_fit.shape[-1])
        self.pca.fit(Z_fit)

        raw_spe_cal, raw_t2_cal = self._raw_scores(X_calib, meta_calib)
        self.spe_pos_scale_ = np.maximum(smooth_1d(np.percentile(raw_spe_cal, 75, axis=0), 15), 1e-3)
        self.t2_pos_scale_ = np.maximum(smooth_1d(np.percentile(raw_t2_cal, 75, axis=0), 15), 1e-3)

        norm_spe_cal = raw_spe_cal / self.spe_pos_scale_[None, :]
        norm_t2_cal = raw_t2_cal / self.t2_pos_scale_[None, :]

        self.spe_limit_ = float(np.quantile(norm_spe_cal, self.alpha))
        self.t2_limit_ = float(np.quantile(norm_t2_cal, self.alpha))
        return self

    def _raw_scores(self, X: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n_laps, n_pts, n_feat = X.shape
        Z = self.scaler.transform(X, groups).reshape(-1, n_feat)
        scores = self.pca.transform(Z)
        recon = self.pca.inverse_transform(scores)
        spe = np.sum((Z - recon) ** 2, axis=1).reshape(n_laps, n_pts)
        t2 = np.sum((scores ** 2) / self.pca.explained_variance_[None, :], axis=1).reshape(n_laps, n_pts)
        return spe, t2

    def score(self, X: np.ndarray, groups: np.ndarray) -> dict[str, np.ndarray]:
        raw_spe, raw_t2 = self._raw_scores(X, groups)
        norm_spe = raw_spe / self.spe_pos_scale_[None, :]
        norm_t2 = raw_t2 / self.t2_pos_scale_[None, :]
        combined = np.maximum(norm_spe / self.spe_limit_, norm_t2 / self.t2_limit_)
        return {
            "spe": norm_spe,
            "t2": norm_t2,
            "combined": combined,
            "alarm": combined > 1.0,
        }


def extract_continuous_tensor(
    raw_dict: dict[str, np.ndarray],
    ch_order: list[str],
    grid_len: float,
) -> np.ndarray:
    """Rebuilds [Speed, Throttle, RPM, LongAccel] tensor (n_laps, 500, 4) from raw channels."""
    X_stack = np.stack([raw_dict[c] for c in ch_order], axis=-1)
    feats, names = build_features(X_stack, grid_len, ch_order)
    idx = [names.index(c) for c in CONTINUOUS_FEATURES]
    return feats[:, :, idx]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/2025_Las_Vegas_PIA.npz")
    args = parser.parse_args()

    loaded = load_dataset(args.data)
    raw_obj, meta = loaded[0], loaded[1]

    # Find the 1D distance grid (length == n_pts, e.g. 500)
    grid_len = None
    for item in loaded[2:]:
        if isinstance(item, np.ndarray) and item.ndim == 1 and len(item) == raw_obj.shape[1]:
            grid_len = item
            break
    if grid_len is None:
        for item in loaded[2:]:
            if np.isscalar(item):
                grid_len = np.linspace(0.0, float(item), raw_obj.shape[1])
                break

    # Find the channel list containing "Speed"
    ch_order = None
    for item in loaded[2:]:
        if isinstance(item, (list, tuple)) and "Speed" in item:
            ch_order = [str(c) for c in item]
            break

        if isinstance(item, np.ndarray) and item.ndim == 1 and item.dtype.kind in ("U", "S", "O"):
            if "Speed" in [str(c) for c in item]:
                ch_order = [str(c) for c in item]
                break

    if isinstance(raw_obj, dict):
        raw = raw_obj
        ch_order = list(raw.keys())
    else:
        if ch_order is None or len(ch_order) != raw_obj.shape[2]:
            ch_order = ["Speed", "RPM", "Throttle", "nGear", "Brake", "DRS"][: raw_obj.shape[2]]
        raw = {name: raw_obj[:, :, i] for i, name in enumerate(ch_order)}

    splits = assign_split(meta)
    compound_col = next(c for c in meta.columns if c.lower() == "compound")
    groups = meta[compound_col].to_numpy()

    X_all = extract_continuous_tensor(raw, ch_order, grid_len)
    fit_m = splits == "fit"
    cal_m = splits == "calib"
    test_m = splits == "test"

    detector = ContinuousPCADetector(n_components=3, alpha=0.99, group_col=compound_col)
    detector.fit(X_all[fit_m], meta[fit_m], X_all[cal_m], meta[cal_m])

    healthy_scores = detector.score(X_all[test_m], meta[test_m])
    far_spe = float(np.mean(healthy_scores["spe"] > detector.spe_limit_))
    far_t2 = float(np.mean(healthy_scores["t2"] > detector.t2_limit_))
    print(f"Upgraded Continuous PCA (k=3, explained={detector.pca.explained_variance_ratio_.sum():.3f})")
    print(f"Healthy Test False-Alarm Rate -> SPE: {far_spe:.4f} | T²: {far_t2:.4f}\n")

    Z_fit = detector.scaler.transform(X_all[fit_m], meta[fit_m]).reshape(-1, len(CONTINUOUS_FEATURES))
    iso = IsolationForest(n_estimators=200, contamination=0.01, random_state=42)
    iso.fit(Z_fit)

    test_indices = np.where(test_m)[0]
    fault_scenarios = {
        "Brake Fade (Corner)": lambda d: inject_brake_fade(d, severity=0.40, zone="all"),
        "Power Clipping (Straight)": lambda d: inject_power_clipping(d, rpm_drop=1000.0, speed_drop_pct=0.07),
        "RPM Sensor Drift": lambda d: inject_sensor_drift(d, channel="RPM", bias_sigma=1400.0),
    }

    rows = []
    for fault_name, injector in fault_scenarios.items():
        y_true_all, pca_scores_all, iso_scores_all, z_scores_all = [], [], [], []

        for idx in test_indices:
            lap_raw = {ch: raw[ch][idx] for ch in raw}
            faulted_raw, mask = injector(lap_raw)
            mask = np.asarray(mask).ravel()

            faulted_2d = {k: np.atleast_2d(v) for k, v in faulted_raw.items()}
            X_fault = extract_continuous_tensor(faulted_2d, ch_order, grid_len)
            grp = meta.iloc[[idx]]

            res = detector.score(X_fault, grp)
            pca_s = res["combined"].ravel()

            Z_f = detector.scaler.transform(X_fault, grp).reshape(-1, len(CONTINUOUS_FEATURES))
            iso_s = -iso.score_samples(Z_f)
            z_s = np.max(np.abs(Z_f), axis=1)

            y_true_all.append(mask.astype(int))
            pca_scores_all.append(pca_s)
            iso_scores_all.append(iso_s)
            z_scores_all.append(z_s)

        y_true = np.concatenate(y_true_all)
        for model_name, s_list in [
            ("PCA (SPE + T²)", np.concatenate(pca_scores_all)),
            ("Isolation Forest", np.concatenate(iso_scores_all)),
            ("Max Univariate Z", np.concatenate(z_scores_all)),
        ]:
            auc = roc_auc_score(y_true, s_list)
            rows.append({"Fault Scenario": fault_name, "Model": model_name, "Point ROC-AUC": round(auc, 4)})

    bench_df = pd.DataFrame(rows)
    print("=== SYNTHETIC FAULT BENCHMARK (HELD-OUT TEST LAPS) ===")
    print(bench_df.pivot(index="Fault Scenario", columns="Model", values="Point ROC-AUC").to_string())

    sample_lap = X_all[test_indices[:1]]
    sample_grp = meta.iloc[test_indices[:1]]
    t0 = time.perf_counter()
    for _ in range(500):
        detector.score(sample_lap, sample_grp)
    ms_per_lap = ((time.perf_counter() - t0) / 500.0) * 1000.0
    print(f"\nSingle-Lap Inference Latency: {ms_per_lap:.3f} ms/lap")

    Path("models").mkdir(exist_ok=True)
    joblib.dump(
        {
            "detector": detector,
            "features": CONTINUOUS_FEATURES,
            "ch_order": ch_order,
            "grid_len": grid_len,
            "circuit": "2025_Las_Vegas",
            "driver": "PIA",
        },
        "models/f1_pca_prod.joblib",
    )
    print("Saved production artifact: models/f1_pca_prod.joblib")


if __name__ == "__main__":
    main()