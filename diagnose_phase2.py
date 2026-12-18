"""Phase 2 diagnostics: what drives SPE, and does any PC track lap time?

Usage:  python diagnose_phase2.py --data data/2025_Las_Vegas_PIA.npz
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.features import load_dataset
from src.train_pca import fit_and_score


def spe_by_feature(res):
    """Per-feature squared residual, shape (laps, pos, feats)."""
    pca, k = res["pca"], res["k"]
    n_laps, n_pos, n_feat = res["Z"].shape
    rows = res["Z"].reshape(-1, n_feat)
    recon = pca.inverse_transform(res["scores"].reshape(-1, k))
    return ((rows - recon) ** 2).reshape(n_laps, n_pos, n_feat)


def pc_vs_laptime(res):
    """Per stint and PC: slope, and Spearman with lap time (raw and both detrended)."""
    s = res["summary"]
    pc_mean = res["scores"].mean(axis=1)                      # (laps, k)
    out = []
    for stint, idx in s.groupby("stint").groups.items():
        sub = s.loc[idx].sort_values("lap")
        lap, lt = sub["lap"].to_numpy(), sub["lap_time_s"].to_numpy()
        lt_res = lt - np.polyval(np.polyfit(lap, lt, 1), lap)
        for j in range(res["k"]):
            y = pc_mean[sub.index, j]
            slope = np.polyfit(lap, y, 1)[0]
            y_res = y - np.polyval(np.polyfit(lap, y, 1), lap)
            out.append(dict(stint=stint, PC=f"PC{j+1}", slope_per_lap=slope,
                            rho_vs_laptime=stats.spearmanr(y, lt)[0],
                            rho_detrended=stats.spearmanr(y_res, lt_res)[0]))
    return pd.DataFrame(out)


def diagnose(res, grid):
    contrib = spe_by_feature(res)                              # (laps, pos, feats)
    names = res["names"]
    total = contrib.sum(axis=(0, 1))
    pos_mean = res["spe"].mean(axis=0)                         # (pos,)
    noisy = pos_mean >= np.quantile(pos_mean, 0.9)
    print("\nShare of total SPE by feature (all points | top-10% noisiest positions):")
    print(pd.DataFrame({"all": total / total.sum(),
                        "noisy_10pct": contrib[:, noisy].sum(axis=(0, 1)) / contrib[:, noisy].sum()},
                       index=names).round(3).to_string())
    lim = res["limits"]["spe_emp"]
    exceed = res["spe"] > lim
    rate = exceed.mean(axis=0)
    order = np.argsort(rate)[::-1]
    top = order[: max(1, int(0.05 * len(rate)))]
    print(f"\nAlarm concentration (SPE > empirical limit {lim:.2f}): top 5% of positions hold "
          f"{exceed[:, top].sum() / max(exceed.sum(), 1):.1%} of all alarms")
    print("Top positions:  distance_m  mean_SPE  alarm_rate")
    for i in order[:8]:
        print(f"                {grid[i]:9.0f}  {pos_mean[i]:8.2f}  {rate[i]:10.2f}")
    print("\nPC mean-per-lap vs lap time (Spearman). PC sign is arbitrary.")
    print("  rho_vs_laptime: raw.  rho_detrended: both series linearly detrended within the stint.")
    print(pc_vs_laptime(res).round(3).to_string(index=False))

    fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    kernel = np.ones(5) / 5
    for j, n in enumerate(names):
        ax[0].plot(grid, np.convolve(contrib[:, :, j].mean(axis=0), kernel, mode="same"), label=n)
    ax[0].set_ylabel("mean squared residual"); ax[0].legend(ncol=3, fontsize=8)
    ax[0].set_title("SPE contribution by feature along the lap (5-pt smoothed)")
    ax[1].plot(grid, pos_mean, c="k"); ax[1].set_ylabel("mean SPE"); ax[1].set_xlabel("distance (m)")
    plt.tight_layout(); plt.savefig("data/phase2_spe_by_feature.png", dpi=130); plt.show()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True)
    a = ap.parse_args()
    X, meta, xy, grid, channels = load_dataset(a.data)
    diagnose(fit_and_score(X, meta, grid, channels), grid)