import numpy as np
import pandas as pd

from src.data_loader import CHANNELS, resample_lap, select_clean_laps


def _fake_tel(n, length, seed):
    rng = np.random.default_rng(seed)
    d = np.sort(rng.uniform(0, length, n))
    d[0] = 0.0
    return pd.DataFrame(
        dict(
            Distance=d,
            Speed=100 + 0.05 * d,                      # known linear ramp
            RPM=9000 + 0 * d,
            Throttle=50 + 0 * d,
            nGear=np.where(d < length / 2, 3, 5),
            Brake=np.zeros(n, dtype=bool),
            DRS=np.zeros(n),
        )
    )


def test_shape_and_ramp_recovery():
    grid = np.linspace(0, 5000, 500)
    out = resample_lap(_fake_tel(800, 5000, 0), grid)
    assert out.shape == (500, len(CHANNELS))
    np.testing.assert_allclose(out[:, 0], 100 + 0.05 * grid, rtol=0.02)


def test_different_sampling_same_grid():
    grid = np.linspace(0, 5000, 500)
    a = resample_lap(_fake_tel(600, 5000, 1), grid)
    b = resample_lap(_fake_tel(900, 5000, 2), grid)
    assert a.shape == b.shape


def test_gear_stays_discrete():
    grid = np.linspace(0, 5000, 500)
    gear = resample_lap(_fake_tel(800, 5000, 3), grid)[:, CHANNELS.index("nGear")]
    assert set(np.unique(gear)) <= {3.0, 5.0}


def test_clean_lap_filter():
    t = pd.Timedelta(seconds=90)
    laps = pd.DataFrame(
        dict(
            LapNumber=[1, 2, 3, 4, 5],
            PitInTime=[pd.NaT, pd.NaT, pd.Timedelta(1), pd.NaT, pd.NaT],
            PitOutTime=[pd.NaT] * 5,
            TrackStatus=["1", "1", "1", "12", "1"],
            LapTime=[t] * 5,
            IsAccurate=[True] * 5,
        )
    )
    assert list(select_clean_laps(laps)["LapNumber"]) == [2, 5]
    