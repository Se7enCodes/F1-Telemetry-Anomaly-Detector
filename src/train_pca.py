"""Phase 2b: fit PCA on per-point baseline rows, compute SPE / Hotelling T^2,
control limits, per-lap summaries, and detrended PC1 drift.

Usage:  python -m src.train_pca --data data/2025_Las_Vegas_PIA.npz
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA

from src.features import BaselineScaler, assign_split, build_features, load_dataset, to_rows

# ---- DESIGN DECISIONS -------------------------------------------------------
N_COMPONENTS = 0.90      # [DEFAULT] float = cumulative variance target, int = fixed k
LIMIT_ALPHA = 0.99       # [DEFAULT] control-limit confidence (roadmap: 99th percentile)
DRIFT_GROUP = "stint"    # [DECIDED] detrend linear lap-number progression within stints
# -----------------------------------------------------------------------------


def spe_limit_jm(resid_eig: np.ndarray, alpha: float) -> float:
    """Jackson-Mudholkar analytical SPE limit from the discarded eigenvalues."""
    t1, t2, t3 = (float(np.sum(resid_eig ** i)) for i in (1, 2, 3))
    h0 = 1 - 2 * t1 * t3 / (3 * t2 ** 2)
    ca = stats.norm.ppf(alpha)
    return t1 * (ca * np.sqrt(2 * t2 * h0 ** 2) / t1 + 1 + t2 * h0 * (h0 - 1) / t1 ** 2) ** (1 / h0)


def detrend_by_group(summary: pd.DataFrame, value_col: str, group_col: str):
    """Remove a per-group linear trend in lap number from `value_col`.

    NOTE (identifiability): within a stint, tyre age and fuel load are both linear in
    lap number, so this removes the LINEAR part of tyre wear along with fuel burn and
    track evolution. What remains (resid) is non-linear behaviour: knees/cliffs.
    """
    out = summary.copy()
    out[f"{value_col}_trend"] = np.nan
    out[f"{value_col}_resid"] = np.nan
    slopes = {}
    for g, idx in summary.groupby(group_col).groups.items():
        sub = summary.loc[idx].sort_values("lap")
        if len(sub) < 3:
            continue
        slope, icpt = np.polyfit(sub["lap"], sub[value_col], 1)
        trend = slope * sub["lap"] + icpt
        out.loc[sub.index, f"{value_col}_trend"] = trend
        out.loc[sub.index, f"{value_col}_resid"] = sub[value_col] - trend
        slopes[g] = dict(slope_per_lap=float(slope), resid_std=float((sub[value_col] - trend).std(ddof=2)))
    return out, slopes


def fit_and_score(X, meta, grid, channels, n_components=N_COMPONENTS, alpha=LIMIT_ALPHA):
    meta = meta.reset_index(drop=True).copy()
    meta["split"] = assign_split(meta)
    fit_mask = (meta["split"] == "fit").to_numpy()
    calib_mask = (meta["split"] == "calib").to_numpy()

    F, names = build_features(X, grid, channels)
    scaler = BaselineScaler().fit(F, meta, fit_mask, names)
    Z = scaler.transform(F, meta)
    n_laps, n_pos, n_feat = Z.shape

    # --- choose k from the full spectrum of the fit rows
    rows_fit = to_rows(Z[fit_mask])
    full = PCA(n_components=None).fit(rows_fit)
    if isinstance(n_components, float):
        k = int(np.searchsorted(np.cumsum(full.explained_variance_ratio_), n_components) + 1)
    else:
        k = int(n_components)
    k = min(k, n_feat - 1)              # keep >= 1 residual dim, otherwise SPE is identically 0
    pca = PCA(n_components=k).fit(rows_fit)
    eig = pca.explained_variance_

    # --- per-point statistics for every lap
    rows_all = to_rows(Z)
    scores = pca.transform(rows_all)
    spe = ((rows_all - pca.inverse_transform(scores)) ** 2).sum(axis=1).reshape(n_laps, n_pos)
    t2 = ((scores ** 2) / eig).sum(axis=1).reshape(n_laps, n_pos)
    scores = scores.reshape(n_laps, n_pos, k)

    # --- control limits: empirical (held-out calib laps) and analytical (reference)
    limits = dict(
        spe_emp=float(np.quantile(spe[calib_mask], alpha)),
        t2_emp=float(np.quantile(t2[calib_mask], alpha)),
        spe_jm=float(spe_limit_jm(full.explained_variance_[k:], alpha)),
        t2_chi2=float(stats.chi2.ppf(alpha, k)),
    )

    # --- per-lap summary + detrended PC1 drift
    summary = meta[["lap", "stint", "compound", "tyre_life", "lap_time_s", "split"]].copy()
    summary["mean_spe"] = spe.mean(axis=1)
    summary["mean_t2"] = t2.mean(axis=1)
    summary["frac_spe_over"] = (spe > limits["spe_emp"]).mean(axis=1)
    summary["frac_t2_over"] = (t2 > limits["t2_emp"]).mean(axis=1)
    summary["pc1_mean"] = scores[:, :, 0].mean(axis=1)
    summary["pc1_rms"] = np.sqrt((scores[:, :, 0] ** 2).mean(axis=1))
    summary, slopes = detrend_by_group(summary, "pc1_mean", DRIFT_GROUP)

    return dict(summary=summary, scaler=scaler, pca=pca, k=k, eig_full=full.explained_variance_,
                names=names, limits=limits, spe=spe, t2=t2, scores=scores, Z=Z, slopes=slopes,
                alpha=alpha)


def report(res):
    s, L = res["summary"], res["limits"]
    ratio = res["eig_full"] / res["eig_full"].sum()
    print(f"\nFeatures: {res['names']}")
    print(f"PCA: k={res['k']}  explained={ratio[:res['k']].sum():.3f}  per-PC={np.round(ratio, 3).tolist()}")
    print("\nControl limits (alpha=%.2f):" % res["alpha"])
    for key, v in L.items():
        print(f"  {key:8s} {v:.3f}")
    print("\nFalse-alarm sanity (fraction of POINTS over empirical limit; expect ~1-2% on healthy held-out):")
    print(s.groupby("split")[["frac_spe_over", "frac_t2_over"]].mean().round(4).to_string())
    print("\nPC loadings (rows = PCs, cols = features):")
    print(pd.DataFrame(res["pca"].components_, columns=res["names"],
                       index=[f"PC{i+1}" for i in range(res["k"])]).round(3).to_string())
    print("\nFor comparison, fraction of points over the ANALYTICAL limits:")
    for sp in ("calib", "test"):
        m = (s["split"] == sp).to_numpy()
        print(f"  {sp}: SPE > jm {np.mean(res['spe'][m] > L['spe_jm']):.3f}   "
              f"T2 > chi2 {np.mean(res['t2'][m] > L['t2_chi2']):.3f}")
    print("\nPC1 drift per stint (raw slope per lap, residual std after detrend):")
    for g, d in res["slopes"].items():
        print(f"  stint {g}: slope={d['slope_per_lap']:+.4f}/lap  resid_std={d['resid_std']:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="path to the Phase 1 .npz")
    args = ap.parse_args()

    X, meta, xy, grid, channels = load_dataset(args.data)
    res = fit_and_score(X, meta, grid, channels)
    report(res)

    Path("models").mkdir(exist_ok=True)
    joblib.dump(dict(scaler=res["scaler"], pca=res["pca"], limits=res["limits"],
                     names=res["names"], k=res["k"]), "models/pca_model.joblib")
    res["summary"].to_csv("data/phase2_lap_summary.csv", index=False)
    np.savez_compressed("data/phase2_pointwise.npz", spe=res["spe"], t2=res["t2"],
                        scores=res["scores"], grid=grid)
    print("\nSaved: models/pca_model.joblib, data/phase2_lap_summary.csv, data/phase2_pointwise.npz")


if __name__ == "__main__":
    main()