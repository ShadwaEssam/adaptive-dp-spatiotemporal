"""Budget allocation, budget matching and the Laplace perturbation step."""
import numpy as np
from . import config as C
from .geo import haversine_km


def eps_i_from_combined(combined):
    """epsilon_i = eps_min + (eps_max - eps_min) * C, with C in [0, 1]."""
    return C.EPS_MIN + (C.EPS_MAX - C.EPS_MIN) * combined


def combined_target_from_eps_target(eps_target):
    """Inverse of eps_i_from_combined, for matching on the combined weight."""
    return (eps_target - C.EPS_MIN) / (C.EPS_MAX - C.EPS_MIN)


def rescale_to_target_mean_exact(combined, target_mean, tol=1e-7, max_iter=200):
    """Shift `combined` by a constant (then clip to [0, 1]) so its mean equals target_mean (bisection)."""
    lo, hi = -1.0, 1.0
    shift = 0.0
    for _ in range(max_iter):
        shift = (lo + hi) / 2
        achieved = np.clip(combined + shift, 0.0, 1.0).mean()
        if abs(achieved - target_mean) < tol:
            break
        if achieved < target_mean:
            lo = shift
        else:
            hi = shift
    return np.clip(combined + shift, 0.0, 1.0)


def perturb(lats, lons, eps_array, rng):
    """Add independent Laplace noise to latitude and longitude.

    The noise scale is SENSITIVITY_KM / epsilon_i kilometres per coordinate, converted to
    degrees. This is a per-coordinate Laplace mechanism, not the planar Laplace of
    Andres et al. (2013).
    """
    scale_km = C.SENSITIVITY_KM / np.maximum(eps_array, C.EPS_FLOOR)
    lat_noisy = lats + rng.laplace(0, scale_km) / 111.0
    lon_noisy = lons + rng.laplace(0, scale_km) / (111.0 * np.cos(np.radians(lats)))
    return lat_noisy, lon_noisy


def displacement_km(lats, lons, eps_array, seed):
    lat_n, lon_n = perturb(lats, lons, eps_array, np.random.default_rng(seed))
    return haversine_km(lats, lons, lat_n, lon_n)


def run_seeds(lats, lons, eps_array, seeds=None, return_per_seed=False):
    """Mean displacement (km) per seed; returns (mean, std) over seeds or the per-seed list."""
    seeds = C.SEEDS if seeds is None else seeds
    per_seed = [displacement_km(lats, lons, eps_array, s).mean() for s in seeds]
    if return_per_seed:
        return per_seed
    return float(np.mean(per_seed)), float(np.std(per_seed))
