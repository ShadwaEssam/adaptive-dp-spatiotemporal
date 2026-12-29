"""Smoke tests on synthetic data (no Gowalla needed): python -m pytest -q"""
import numpy as np, pandas as pd, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from adaptive_dp import config as C
from adaptive_dp.mechanism import (eps_i_from_combined, rescale_to_target_mean_exact, run_seeds)
from adaptive_dp.signals import compute_signals, compute_signals_e2e


def synth(n=3000, seed=0):
    r = np.random.default_rng(seed)
    lat = np.concatenate([r.normal(37.78, 0.004, n // 2), r.uniform(C.SF_LAT_MIN, C.SF_LAT_MAX, n - n // 2)])
    lon = np.concatenate([r.normal(-122.41, 0.004, n // 2), r.uniform(C.SF_LON_MIN, C.SF_LON_MAX, n - n // 2)])
    return pd.DataFrame({'latitude': lat, 'longitude': lon})


def test_exact_mean_matching():
    c = np.random.default_rng(1).uniform(0, 1, 5000)
    assert abs(rescale_to_target_mean_exact(c, 0.4).mean() - 0.4) < 1e-5


def test_signals_ranges():
    df = synth()
    nd, w, _ = compute_signals(df, C.PRIMARY_LAT, C.PRIMARY_LON)
    assert nd.min() >= 0 and nd.max() <= 1 and w.min() >= 0 and w.max() <= 1
    nd, w, _ = compute_signals_e2e(df, C.PRIMARY_LAT, C.PRIMARY_LON)
    assert len(nd) == len(w) == len(df)


def test_fixed_beats_adaptive_at_matched_mean():
    """Jensen: a fixed epsilon at the same mean has lower expected displacement."""
    df = synth()
    lats, lons = df['latitude'].values, df['longitude'].values
    nd, w, _ = compute_signals(df, C.PRIMARY_LAT, C.PRIMARY_LON)
    eps = eps_i_from_combined(C.LAMBDA * nd + (1 - C.LAMBDA) * w)
    assert eps.var() > 0
    adaptive = run_seeds(lats, lons, eps, C.SEEDS[:10])[0]
    fixed = run_seeds(lats, lons, np.full(len(df), eps.mean()), C.SEEDS[:10])[0]
    assert fixed < adaptive
