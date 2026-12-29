"""Chunk-size sensitivity of the final implementation (paper Section 3.4, "Chunk-Based Processing").

For each chunk size, DBSCAN density is recomputed with the final definition of rho_0 (median of one
density value per record), then the adaptive mechanism is run at the primary task location over the
30 seeds. Reports rho_0, mean epsilon, mean perturbation error, and the relative difference from the
unchunked run (chunk size = number of records).

The last row (unchunked) runs DBSCAN on all records at once and needs more memory than the chunked rows.
"""
import numpy as np
from common import base_parser
from adaptive_dp import config as C
from adaptive_dp.data import load_sf_subset
from adaptive_dp.mechanism import eps_i_from_combined, run_seeds
from adaptive_dp.signals import compute_signals

CHUNK_SIZES = [2_500, 5_000, 10_000, 20_000, 50_000]


def run(df, chunk_sizes=CHUNK_SIZES, lat=C.PRIMARY_LAT, lon=C.PRIMARY_LON):
    lats, lons = df['latitude'].values, df['longitude'].values
    rows = []
    for cs in list(chunk_sizes) + [len(df)]:
        nd, wk, rho_0 = compute_signals(df, lat, lon, chunk_size=cs)
        eps = eps_i_from_combined(C.LAMBDA * nd + (1 - C.LAMBDA) * wk)
        m, s = run_seeds(lats, lons, eps)
        rows.append((cs, rho_0, float(np.mean(eps)), m, s))
    ref = rows[-1][3]
    print(f"{'chunk':>9} {'rho_0':>9} {'mean eps':>9} {'error (km)':>11} {'std':>8} {'vs unchunked':>13}")
    for cs, rho_0, me, m, s in rows:
        tag = 'unchunked' if cs == len(df) else str(cs)
        print(f"{tag:>9} {rho_0:9.2f} {me:9.4f} {m:11.4f} {s:8.4f} {100 * (m - ref) / ref:12.2f}%")
    return rows


if __name__ == '__main__':
    ap = base_parser(__doc__)
    a = ap.parse_args()
    run(load_sf_subset(a.data))
