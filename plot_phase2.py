"""Quick diagnostics. Run after train_pca:  python plot_phase2.py"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

s = pd.read_csv("data/phase2_lap_summary.csv")
pw = np.load("data/phase2_pointwise.npz")

fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))

for st, d in s.groupby("stint"):
    d = d.sort_values("lap")
    ax[0].plot(d["lap"], d["pc1_mean"], "o-", label=f"stint {st:.0f} raw")
    ax[0].plot(d["lap"], d["pc1_mean_resid"], "x--", label=f"stint {st:.0f} detrended")
ax[0].axhline(0, c="k", lw=0.5); ax[0].set_xlabel("lap"); ax[0].set_ylabel("mean PC1 score"); ax[0].legend(fontsize=7)
ax[0].set_title("PC1 drift: raw vs detrended")

im = ax[1].imshow(pw["spe"], aspect="auto", origin="lower", vmax=np.quantile(pw["spe"], 0.995),
                  extent=[pw["grid"][0], pw["grid"][-1], 0, len(s)])
ax[1].set_xlabel("distance (m)"); ax[1].set_ylabel("lap index"); ax[1].set_title("SPE heatmap (laps x track)")
plt.colorbar(im, ax=ax[1])

for sp, d in s.groupby("split"):
    ax[2].scatter(d["lap"], d["frac_spe_over"], label=sp)
ax[2].axhline(0.01, c="r", ls="--", lw=0.8, label="expected 1%")
ax[2].set_xlabel("lap"); ax[2].set_ylabel("fraction of points over SPE limit")
ax[2].legend(); ax[2].set_title("Per-lap alarm rate by split")

plt.tight_layout(); plt.savefig("data/phase2_diagnostics.png", dpi=130); plt.show()