"""Constants used by every experiment (values as reported in the paper, Table 3)."""

# San Francisco bounding box and task locations
SF_LON_MIN, SF_LON_MAX = -122.52, -122.36
SF_LAT_MIN, SF_LAT_MAX = 37.70, 37.84
PRIMARY_LAT, PRIMARY_LON = 37.78, -122.41
TASK_LOCATIONS = [
    (37.7800, -122.4100), (37.7400, -122.4800), (37.8400, -122.3600),
    (37.7700, -122.3900), (37.8000, -122.4400),
]

# Adaptive budget range and signal weight
EPS_MIN, EPS_MAX = 0.1, 1.0
LAMBDA = 0.5
EPS_FLOOR = 0.05            # numerical floor on epsilon when computing the noise scale

# Noise calibration: Laplace scale = SENSITIVITY_KM / epsilon_i (kilometres)
SENSITIVITY_KM = 0.05

# Density signal (heuristic mechanism)
DBSCAN_EPS = 0.02           # in degrees of lat/lon, as passed to sklearn DBSCAN
DBSCAN_MIN_SAMPLES = 10
ALPHA = 1                   # sigmoid slope
CHUNK_SIZE = 10000
NOISE_POINT_RADIUS_KM = 0.5

# End-to-end DP-grid variant (adopted configuration)
E2E_CELL_DEG = 0.02
E2E_ALPHA = 0.0001
E2E_EPS_G = 0.1
GRID_L1_SENSITIVITY = 2.0   # relocation adjacency: one record changes two cells by 1 each

# Evaluation
N_SEEDS = 30
SEEDS = list(range(42, 42 + N_SEEDS))

# POI recommendation
MIN_EVENTS_PER_USER = 10
MIN_VISITS_PER_POI = 5
TOP_N = 10
TEST_FRACTION = 0.2
