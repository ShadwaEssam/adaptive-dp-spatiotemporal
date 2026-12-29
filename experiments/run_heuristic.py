"""Heuristic mechanism: ablation, multi-location table, baselines, adaptive vs fixed, tail statistics.
Corresponds to paper Sections 4.3-4.5."""
from common import base_parser
import numpy as np
from scipy.stats import ttest_rel, pearsonr, spearmanr
from adaptive_dp import config as C
from adaptive_dp.data import load_sf_subset
from adaptive_dp.geo import haversine_km
from adaptive_dp.mechanism import (eps_i_from_combined, combined_target_from_eps_target,
                                   rescale_to_target_mean_exact, run_seeds, displacement_km)
from adaptive_dp.signals import compute_signals, local_density_dbscan

ap = base_parser(__doc__)
ap.add_argument('--dbscan-eps', type=float, default=C.DBSCAN_EPS)
ap.add_argument('--alpha', type=float, default=C.ALPHA)
a = ap.parse_args()

df = load_sf_subset(a.data)
lats, lons = df['latitude'].values, df['longitude'].values
print(f"Loaded {len(df)} records")
rho = local_density_dbscan(df, a.dbscan_eps)   # density does not depend on the task location


def signals(lat, lon, d_cap=None):
    return compute_signals(df, lat, lon, a.dbscan_eps, a.alpha, d_cap=d_cap, rho=rho)


print("\n== Ablation at the primary location (mean-matched to the density-only allocation) ==")
nd, wk, rho_0 = signals(C.PRIMARY_LAT, C.PRIMARY_LON)
print(f"corr(distance, density): Pearson {pearsonr(nd, wk)[0]:.4f}, Spearman {spearmanr(nd, wk)[0]:.4f}")
raw = {'Linear avg': C.LAMBDA * nd + (1 - C.LAMBDA) * wk, 'Min': np.minimum(nd, wk),
       'Geometric mean': np.sqrt(nd * wk), 'Density-only': C.LAMBDA * 0.5 + (1 - C.LAMBDA) * wk,
       'Distance-only': C.LAMBDA * nd + (1 - C.LAMBDA) * 0.5}
target = raw['Density-only'].mean()
per_seed = {}
for name, comb in raw.items():
    eps = eps_i_from_combined(rescale_to_target_mean_exact(comb, target))
    per_seed[name] = run_seeds(lats, lons, eps, return_per_seed=True)
    print(f"  {name:<15} {np.mean(per_seed[name]):.4f} +/- {np.std(per_seed[name]):.4f} km")
best = min(['Density-only', 'Distance-only'], key=lambda n: np.mean(per_seed[n]))
for name in ['Linear avg', 'Min', 'Geometric mean']:
    t, p = ttest_rel(per_seed[name], per_seed[best])
    print(f"  {name} vs {best}: t={t:.3f}, p={p:.4g}")

print("\n== Multi-location: adaptive vs distance-only vs fixed (mean-matched) vs fixed at eps_max ==")
for lat, lon in C.TASK_LOCATIONS:
    nd, wk, _ = signals(lat, lon)
    eps_i = eps_i_from_combined(C.LAMBDA * nd + (1 - C.LAMBDA) * wk)
    mean_eps = eps_i.mean()
    ours = run_seeds(lats, lons, eps_i, return_per_seed=True)
    dist_only = rescale_to_target_mean_exact(nd, combined_target_from_eps_target(mean_eps))
    dist = run_seeds(lats, lons, eps_i_from_combined(dist_only), return_per_seed=True)
    fixed_mean = run_seeds(lats, lons, np.full(len(df), mean_eps), return_per_seed=True)
    fixed_max = run_seeds(lats, lons, np.full(len(df), C.EPS_MAX), return_per_seed=True)
    print(f"\n({lat}, {lon}) mean eps_i={mean_eps:.4f}, cumulative={np.mean(ours) * len(df):.2f} km")
    print(f"  adaptive        {np.mean(ours):.4f} km")
    print(f"  distance-only   {np.mean(dist):.4f} km (p={ttest_rel(dist, ours)[1]:.4g})")
    print(f"  fixed @ mean    {np.mean(fixed_mean):.4f} km (p={ttest_rel(fixed_mean, ours)[1]:.4g})")
    print(f"  fixed @ eps_max {np.mean(fixed_max):.4f} km (p={ttest_rel(fixed_max, ours)[1]:.4g})")

print("\n== Primary-location baselines at their natural parameterization ==")
nd, wk, _ = signals(C.PRIMARY_LAT, C.PRIMARY_LON)
eps_i = eps_i_from_combined(C.LAMBDA * nd + (1 - C.LAMBDA) * wk)
print(f"  adaptive (mean eps {eps_i.mean():.4f}): {run_seeds(lats, lons, eps_i)[0]:.4f} km")
print(f"  fixed-eps Laplace (eps=1.0, also the cluster-static allocation): "
      f"{run_seeds(lats, lons, np.full(len(df), 1.0))[0]:.4f} km")
print(f"  distance-only (natural range): {run_seeds(lats, lons, eps_i_from_combined(nd))[0]:.4f} km")

print("\n== Tail statistics (pooled over seeds) ==")
for lat, lon in C.TASK_LOCATIONS:
    nd, wk, _ = signals(lat, lon)
    eps_i = eps_i_from_combined(C.LAMBDA * nd + (1 - C.LAMBDA) * wk)
    pooled = np.concatenate([displacement_km(lats, lons, eps_i, s) for s in C.SEEDS])
    print(f"  ({lat},{lon}): mean={pooled.mean():.4f}, p95={np.percentile(pooled, 95):.4f}, "
          f"p99={np.percentile(pooled, 99):.4f}, max={pooled.max():.4f}, "
          f">1km={100 * np.mean(pooled > 1):.4f}%, >2km={100 * np.mean(pooled > 2):.4f}%")
