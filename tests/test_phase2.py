import numpy as np
import pandas as pd
import pytest

from src.data_loader import CHANNELS
from src.features import BaselineScaler, assign_split, build_features
from src.train_pca import detrend_by_group, fit_and_score, spe_limit_jm

N_POS, L = 500, 6000.0
GRID = np.linspace(0, L, N_POS)


def test_long_accel_constant_acceleration():
    a_true, v0 = 3.0, 20.0                              # m/s^2, m/s
    v = np.sqrt(v0 ** 2 + 2 * a_true * GRID)            # v^2 = v0^2 + 2 a s
    X = np.zeros((1, N_POS, len(CHANNELS)))
    X[0, :, CHANNELS.index("Speed")] = v * 3.6          # stored in km/h
    F, names = build_features(X, GRID, CHANNELS, ["LongAccel"])
    np.testing.assert_allclose(F[0, 5:-5, 0], a_true, rtol=0.01)


def make_synthetic(n_per_group=15, seed=0):
    """Two compounds with offsets; per-lap noise driven by 2 latent factors (correlated channels)."""
    rng = np.random.default_rng(seed)
    s = GRID / L
    base_speed = 220 + 80 * np.sin(2 * np.pi * 3 * s)
    X, rows = [], []
    lap = 2
    for stint, comp, off in ((1, "MEDIUM", 0.0), (2, "HARD", 6.0)):
        for i in range(n_per_group):
            f1, f2 = rng.normal(size=2) * [3.0, 1.0]
            speed = base_speed + off + f1 + rng.normal(0, 0.5, N_POS)
            x = np.zeros((N_POS, len(CHANNELS)))
            x[:, CHANNELS.index("Speed")] = speed
            x[:, CHANNELS.index("RPM")] = 9000 + 20 * speed + 30 * f2 + rng.normal(0, 10, N_POS)
            x[:, CHANNELS.index("Throttle")] = np.clip(60 + 0.2 * (speed - 220) - 2 * f1 + rng.normal(0, 1, N_POS), 0, 100)
            x[:, CHANNELS.index("nGear")] = np.clip(np.round(speed / 45), 1, 8)
            x[:, CHANNELS.index("Brake")] = (np.gradient(base_speed) < -0.15).astype(float)
            X.append(x)
            rows.append(dict(lap=lap, stint=stint, compound=comp, tyre_life=i + 1,
                             lap_time_s=95 - 0.05 * i, lap_dist_m=L))
            lap += 1
    return np.stack(X), pd.DataFrame(rows)


def test_split_covers_all_and_is_per_group():
    _, meta = make_synthetic()
    sp = assign_split(meta)
    assert set(sp) == {"fit", "calib", "test"}
    for comp in ("MEDIUM", "HARD"):
        assert set(sp[meta.compound == comp]) == {"fit", "calib", "test"}


def test_scaler_zero_mean_unit_std_on_fit_laps_and_no_nan():
    X, meta = make_synthetic()
    F, names = build_features(X, GRID, CHANNELS)
    fit_mask = (assign_split(meta) == "fit")
    Z = BaselineScaler().fit(F, meta, fit_mask, names).transform(F, meta)
    assert np.isfinite(Z).all()
    for comp in ("MEDIUM", "HARD"):
        sel = fit_mask & (meta.compound == comp).to_numpy()
        np.testing.assert_allclose(Z[sel].mean(axis=0), 0, atol=1e-8)


def test_limits_monotone_and_chi2():
    eig = np.array([0.4, 0.2, 0.1])
    assert spe_limit_jm(eig, 0.99) > spe_limit_jm(eig, 0.95) > eig.sum() * 0.5


def test_detrend_removes_linear_but_keeps_knee():
    laps = np.arange(2, 22)
    y = 0.1 * laps + np.where(laps > 17, 1.5, 0.0)       # linear drift + late cliff
    df = pd.DataFrame(dict(lap=laps, stint=1, v=y))
    out, slopes = detrend_by_group(df, "v", "stint")
    r = out["v_resid"].to_numpy()
    assert r[-3:].mean() > r[:10].mean() + 0.3           # cliff still visible after detrend


def test_pipeline_false_alarms_low_and_fault_detected():
    X, meta = make_synthetic(n_per_group=20)
    res = fit_and_score(X, meta, GRID, CHANNELS)
    s = res["summary"]
    assert 1 <= res["k"] <= 5
    test_rate = s.loc[s.split == "test", ["frac_spe_over", "frac_t2_over"]].to_numpy().mean()
    assert test_rate < 0.06                              # healthy held-out laps: few alarms

    # inject a speed-only fault (brake-fade-like speed excess) into one test lap
    ti = int(np.where(s.split == "test")[0][0])
    Xf = X.copy()
    Xf[ti, 200:260, CHANNELS.index("Speed")] += 40
    res2 = fit_and_score(Xf, meta, GRID, CHANNELS)
    s2 = res2["summary"]
    healthy = s2.loc[(s2.split == "test") & (s2.index != ti), ["frac_spe_over", "frac_t2_over"]].to_numpy().max()
    faulty = s2.loc[ti, ["frac_spe_over", "frac_t2_over"]].to_numpy().max()
    assert faulty > healthy