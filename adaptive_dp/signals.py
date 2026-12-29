"""Distance and density signals: the DBSCAN heuristic mechanism and the DP-grid variant."""
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.neighbors import BallTree
from . import config as C
from .geo import haversine_km, EARTH_RADIUS_KM


def cluster_density_from_labels(sub_df, labels):
    """Points per km^2 of each DBSCAN cluster (bounding-box area)."""
    out = {}
    for cl in set(labels):
        if cl == -1:
            continue
        members = sub_df.iloc[labels == cl]
        lat_span_km = (members['latitude'].max() - members['latitude'].min()) * 111.0
        mean_lat = members['latitude'].mean()
        lon_span_km = (members['longitude'].max() - members['longitude'].min()) * 111.0 * np.cos(np.radians(mean_lat))
        area_km2 = max(lat_span_km * lon_span_km, 1e-6)
        out[cl] = len(members) / area_km2
    return out


def noise_point_density(sub_df, is_noise_mask):
    """Density of DBSCAN noise points: neighbours within NOISE_POINT_RADIUS_KM per km^2."""
    if not is_noise_mask.any():
        return np.array([])
    noise_rad = np.radians(sub_df.loc[is_noise_mask, ['latitude', 'longitude']].values)
    all_rad = np.radians(sub_df[['latitude', 'longitude']].values)
    tree = BallTree(all_rad, metric='haversine')
    counts = tree.query_radius(noise_rad, r=C.NOISE_POINT_RADIUS_KM / EARTH_RADIUS_KM, count_only=True)
    return counts / (np.pi * C.NOISE_POINT_RADIUS_KM ** 2)


def local_density_dbscan(df, dbscan_eps=C.DBSCAN_EPS, chunk_size=C.CHUNK_SIZE):
    """One density value per record, from chunked DBSCAN. Independent of the task location."""
    df = df.reset_index(drop=True)
    rho = np.empty(len(df))
    for start in range(0, len(df), chunk_size):
        chunk = df.iloc[start:start + chunk_size]
        labels = DBSCAN(eps=dbscan_eps, min_samples=C.DBSCAN_MIN_SAMPLES).fit(
            chunk[['latitude', 'longitude']].values).labels_
        cluster_density = cluster_density_from_labels(chunk, labels)
        noise_density = noise_point_density(chunk, labels == -1)
        ni = 0
        for i, cl in enumerate(labels):
            if cl == -1:
                rho[start + i] = noise_density[ni]; ni += 1
            else:
                rho[start + i] = cluster_density[cl]
    return rho


def density_weight(rho, alpha=C.ALPHA):
    """Sigmoid density weight; rho_0 is the median of one value per record."""
    rho_0 = np.median(rho)
    exponent = np.clip(-alpha * (rho - rho_0), -700, 700)
    return 1.0 / (1.0 + np.exp(exponent)), rho_0


def compute_signals(df, task_lat, task_lon, dbscan_eps=C.DBSCAN_EPS, alpha=C.ALPHA, d_cap=None, rho=None,
                    chunk_size=C.CHUNK_SIZE):
    """Heuristic mechanism: (normalized_distance, density_weight, rho_0).

    Pass a precomputed `rho` (from local_density_dbscan) to avoid re-running DBSCAN for
    each task location; density does not depend on the task location.
    """
    df = df.reset_index(drop=True)
    d = haversine_km(df['latitude'].values, df['longitude'].values, task_lat, task_lon)
    if d_cap is None:
        d_cap = d.max()
    nd = np.clip(d / d_cap, 0.0, 1.0)
    if rho is None:
        rho = local_density_dbscan(df, dbscan_eps, chunk_size)
    w, rho_0 = density_weight(rho, alpha)
    return nd, w, rho_0


# ---------------- end-to-end DP-grid variant ----------------

D_MAX_FIXED = haversine_km(C.SF_LAT_MIN, C.SF_LON_MIN, C.SF_LAT_MAX, C.SF_LON_MAX)


def build_dp_grid_density(df, cell_deg, eps_g, rng):
    """Release grid counts with Laplace noise of scale (L1 sensitivity 2)/eps_g; return noisy density grid."""
    lon_edges = np.arange(C.SF_LON_MIN, C.SF_LON_MAX + cell_deg, cell_deg)
    lat_edges = np.arange(C.SF_LAT_MIN, C.SF_LAT_MAX + cell_deg, cell_deg)
    true_counts, _, _ = np.histogram2d(df['latitude'].values, df['longitude'].values, bins=[lat_edges, lon_edges])
    noise = rng.laplace(0, C.GRID_L1_SENSITIVITY / eps_g, size=true_counts.shape)
    noisy = np.clip(true_counts + noise, 0, None)
    mean_lat = (C.SF_LAT_MIN + C.SF_LAT_MAX) / 2
    area_km2 = (cell_deg * 111.0) * (cell_deg * 111.0 * np.cos(np.radians(mean_lat)))
    return lat_edges, lon_edges, noisy / area_km2


def compute_signals_e2e(df, task_lat, task_lon, cell_deg=C.E2E_CELL_DEG, eps_g=C.E2E_EPS_G,
                        alpha=C.E2E_ALPHA, rng=None):
    rng = np.random.default_rng(0) if rng is None else rng
    d = haversine_km(df['latitude'].values, df['longitude'].values, task_lat, task_lon)
    nd = np.clip(d / D_MAX_FIXED, 0.0, 1.0)
    lat_edges, lon_edges, grid = build_dp_grid_density(df, cell_deg, eps_g, rng)
    li = np.clip(np.digitize(df['latitude'].values, lat_edges) - 1, 0, len(lat_edges) - 2)
    lj = np.clip(np.digitize(df['longitude'].values, lon_edges) - 1, 0, len(lon_edges) - 2)
    w, rho_0 = density_weight(grid[li, lj], alpha)
    return nd, w, rho_0
