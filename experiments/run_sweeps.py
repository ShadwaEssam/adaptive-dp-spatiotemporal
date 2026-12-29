"""Sensitivity sweeps: DBSCAN eps and sigmoid slope alpha (paper Section 4.2)."""
from common import base_parser
from adaptive_dp import config as C
from adaptive_dp.data import load_sf_subset
from adaptive_dp.mechanism import eps_i_from_combined, run_seeds
from adaptive_dp.signals import compute_signals, local_density_dbscan

ap = base_parser(__doc__)
a = ap.parse_args()
df = load_sf_subset(a.data)
lats, lons = df['latitude'].values, df['longitude'].values
print("DBSCAN eps sweep (alpha=1)")
for e in [0.005, 0.01, 0.015, 0.02, 0.03]:
    nd, wk, rho_0 = compute_signals(df, C.PRIMARY_LAT, C.PRIMARY_LON, e, 1)
    m, s = run_seeds(lats, lons, eps_i_from_combined(C.LAMBDA * nd + (1 - C.LAMBDA) * wk))
    print(f"  eps={e}: rho_0={rho_0:.2f}, error={m:.4f} +/- {s:.4f} km")
rho = local_density_dbscan(df, C.DBSCAN_EPS)
print(f"alpha sweep (DBSCAN eps={C.DBSCAN_EPS})")
for al in [1, 2, 4, 8]:
    nd, wk, rho_0 = compute_signals(df, C.PRIMARY_LAT, C.PRIMARY_LON, C.DBSCAN_EPS, al, rho=rho)
    m, s = run_seeds(lats, lons, eps_i_from_combined(C.LAMBDA * nd + (1 - C.LAMBDA) * wk))
    print(f"  alpha={al}: rho_0={rho_0:.2f}, error={m:.4f} +/- {s:.4f} km")
