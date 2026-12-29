"""End-to-end DP-grid variant vs fixed budget at matched total budget (paper Sections 3.7, 4.6).

Total budget = 2*eps_g + mean(eps_i): the grid release has L1 sensitivity 2, so its noise scale is
2/eps_g and its privacy cost is counted as 2*eps_g in the comparison (see Theorem S2).
"""
from common import base_parser
import numpy as np
from scipy.stats import ttest_rel
from adaptive_dp import config as C
from adaptive_dp.data import load_sf_subset
from adaptive_dp.mechanism import eps_i_from_combined, run_seeds
from adaptive_dp.signals import compute_signals_e2e

a = base_parser(__doc__).parse_args()
df = load_sf_subset(a.data)
lats, lons = df['latitude'].values, df['longitude'].values
for lat, lon in C.TASK_LOCATIONS:
    nd, wk, _ = compute_signals_e2e(df, lat, lon, rng=np.random.default_rng(0))
    eps_i = eps_i_from_combined(C.LAMBDA * nd + (1 - C.LAMBDA) * wk)
    e2e = run_seeds(lats, lons, eps_i, return_per_seed=True)
    b_mean = 2 * C.E2E_EPS_G + eps_i.mean()
    b_ceiling = 2 * C.E2E_EPS_G + C.EPS_MAX
    fm = run_seeds(lats, lons, np.full(len(df), b_mean), return_per_seed=True)
    fc = run_seeds(lats, lons, np.full(len(df), b_ceiling), return_per_seed=True)
    print(f"({lat},{lon}) total_mean_budget={b_mean:.4f} ceiling={b_ceiling:.2f}")
    print(f"  e2e            {np.mean(e2e):.4f} km")
    print(f"  fixed @ mean   {np.mean(fm):.4f} km (p={ttest_rel(fm, e2e)[1]:.4g})")
    print(f"  fixed @ ceiling{np.mean(fc):.4f} km (p={ttest_rel(fc, e2e)[1]:.4g})")
